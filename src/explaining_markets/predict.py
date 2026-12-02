"""Predict the market-reaction percentile for each focal asset."""

from __future__ import annotations

import asyncio
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import httpx
from openai import AsyncOpenAI, OpenAI, OpenAIError
from pydantic import BaseModel, Field

from explaining_markets.config import deepseek_model, openai_model
from explaining_markets.event_utils import neutral_predictions
from explaining_markets.lexical import facts_text, load_model, predict_text
from explaining_markets.research_costs import price_factor,request_bound,usd

_openai: OpenAI | None = None  # lazy: importing this file must not require a key
_openai_warned = False         # one-shot warning when no key is configured

# Fetching materials, the complete LLM request (including its SDK retry), and
# submitting must fit inside the five-minute window. Research uses zero retries.
SUMMARY_TIMEOUT_SECONDS = 15.0
LLM_TIMEOUT_SECONDS = 210.0
LLM_MAX_RETRIES = 0


def predict(event: dict, *, spending=None, trace=None) -> list[dict]:
    """Return predictions for one Explaining Markets event.

    `event` is the verified webhook payload. Useful fields:
      event["event_type"]          e.g. "EARNINGS_RELEASE"
      event["focal_assets"]        list of {"identifier_type", "identifier_value"}
      event["information_url"]     short-lived signed URL to the event's materials
                                   (a JSON bundle of items; see `format_materials`)
      event["prediction_deadline"] ISO timestamp; submit before this fires

    Required return: a list of dicts, one per focal asset:
      [{"identifier_value": "AAPL", "predicted_percentile": 0.71}, ...]

    `predicted_percentile` is a float in [0, 1] — where you predict the asset's
    next-day abnormal (market-adjusted) return will rank across all of the
    quarter's event outcomes: 0 = the quarter's most negative reaction,
    0.50 = median, 1 = its most positive. It's a cross-sectional rank across the
    quarter's events, not a percentile within the asset's own history.
    """
    model_deadline = time.monotonic() + 240.0
    predictor = os.environ.get("EM_PREDICTOR", "llm")
    if predictor not in ("llm", "lexical"):
        raise ValueError("EM_PREDICTOR must be llm or lexical")
    if predictor == "llm" and not (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        return neutral_predictions(event)

    summary = httpx.get(event["information_url"], timeout=SUMMARY_TIMEOUT_SECONDS)
    summary.raise_for_status()
    summary_json = summary.json()
    if trace is not None:
        trace.update(materials={"items":[item for item in summary_json.get("items",[])
                                         if isinstance(item,dict) and item.get("id") in (FACTS_ID,PREVIEW_ID,OPTION_STATS_ID)]},
                     lexical_shadow=_lexical_prediction(summary_json),assets=[])

    # One model call per focal asset, in series — so the LLM budget below is
    # per asset, not per event. Today every event carries a single asset; if
    # that changes and you need several, run them concurrently rather than
    # raising the timeout.
    predictions = []
    for asset in event["focal_assets"]:
        source = predictor
        audit = {}
        if predictor == "lexical":
            value = _lexical_prediction(summary_json)
        else:
            factor=price_factor(horizon_seconds=300)
            bound=request_bound(SYSTEM_PROMPT+format_materials(summary_json)+asset["identifier_value"]+event["event_type"],
                                int(os.environ.get("DEEPSEEK_MAX_TOKENS","8192")),factor)
            key=f'{event["event_id"]}:{asset["identifier_value"]}:pro-v1'
            try:
                reservation=spending("reserve",{"key":key,"bound":bound,"metadata":{
                    "event_id":event["event_id"],"ticker":asset["identifier_value"],
                    "knowledge_cutoff":event.get("knowledge_cutoff"),"prediction_deadline":event.get("prediction_deadline")}}) if spending else {"allowed":True}
            except Exception as exc:
                print(f"[BUDGET] reservation unavailable: {type(exc).__name__}")
                reservation={"allowed":False,"reason":"budget_unavailable"}
            if not reservation["allowed"]:
                value=reservation["cached_prediction"] if "cached_prediction" in reservation else _lexical_prediction(summary_json)
                source="cached" if "cached_prediction" in reservation else "fallback:"+reservation.get("reason","budget")
                _trace_asset(trace,asset,source,audit)
                predictions.append({"identifier_value":asset["identifier_value"],"predicted_percentile":value})
                continue
            started=time.monotonic()
            try:
                value = _ask_llm(summary=summary_json, ticker=asset["identifier_value"],
                                 event_type=event["event_type"], audit=audit,max_retries=0,
                                 timeout_seconds=min(LLM_TIMEOUT_SECONDS, max(.001, model_deadline-time.monotonic())))
                if audit.get("fallback"):
                    value = _lexical_prediction(summary_json)
                    source="fallback:model_output"
            except (OpenAIError, TimeoutError, ValueError) as exc:
                print(f"[PREDICT] {type(exc).__name__}; using lexical-v1")
                audit["error_type"]=type(exc).__name__
                source="fallback:"+type(exc).__name__
                if isinstance(getattr(exc,"status_code",None),int):
                    audit["http_status"]=exc.status_code
                value = _lexical_prediction(summary_json)
            audit["seconds"]=round(time.monotonic()-started,3)
            if spending:
                try:
                    spending("finish",{"key":key,"day":reservation["day"],"prediction":value,
                                       "charged_usd_upper":usd(audit["usage"],factor) if audit.get("usage") else bound,
                                       **{k:audit[k] for k in ("usage","error_type","http_status","fallback") if k in audit}})
                except Exception as exc:
                    print(f"[BUDGET] kept full reservation: {type(exc).__name__}")
        _trace_asset(trace,asset,source,audit)
        predictions.append({"identifier_value": asset["identifier_value"], "predicted_percentile": value})
    return predictions


def _trace_asset(trace,asset,source,audit):
    if trace is not None:
        trace["assets"].append({"identifier_value":asset["identifier_value"],"source":source,
                                "effort":os.environ.get("DEEPSEEK_REASONING_EFFORT","max"),
                                "max_tokens":int(os.environ.get("DEEPSEEK_MAX_TOKENS","8192")),
                                "timeout_seconds":LLM_TIMEOUT_SECONDS,**audit})


@lru_cache(maxsize=1)
def _lexical_model():
    return load_model(Path("assets/lexical-v1.json.gz"))


def _lexical_prediction(bundle):
    return predict_text(_lexical_model(), facts_text(bundle))


# ----------------------------------------------------------------------
# Reading the event's materials.
#
# The document behind `information_url` is a bundle: a list of `items`, each
# with an `id`, a `kind`, and a `content` whose JSON type follows the kind.
# Today an earnings event can carry three:
#
#   earnings-call-facts   kind "facts"  a list of strings     always present
#   earnings-preview      kind "text"   one markdown string   may be absent
#   option-implied-stats  kind "stats"  an OBJECT of numbers  may be absent
#
# Select items by `id`, never by position, and expect kinds you have not seen:
# new ones can be added at any time.
# ----------------------------------------------------------------------

FACTS_ID = "earnings-call-facts"
PREVIEW_ID = "earnings-preview"
OPTION_STATS_ID = "option-implied-stats"

# The preview is by far the largest item (often ~8,000 characters). It has its
# own limit so a long report cannot crowd out the call facts or option stats.
PREVIEW_MAX_CHARS = 8000
OTHER_ITEM_MAX_CHARS = 2000


def _percent(block: object) -> str | None:
    """A `{value, status}` statistic as a percentage, or None if unavailable."""
    if not isinstance(block, dict) or block.get("status") != "ok":
        return None
    value = block.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return f"{value * 100:+.1f}" if value < 0 else f"{value * 100:.1f}"


def _format_option_stats(stats: dict) -> str | None:
    volatility = _percent(stats.get("implied_earnings_volatility"))
    if volatility is None:
        return None
    lines = [
        f"- Implied earnings volatility: {volatility}% (the standard deviation of the "
        "stock's move on this release that option prices imply)",
    ]
    move = _percent(stats.get("implied_absolute_earnings_move"))
    if move is not None:
        lines.append(
            f"- Implied absolute move: {move}% (the size of move options price in; "
            "it says nothing about direction)"
        )
    skew = _percent(stats.get("skew_25_delta"))
    if skew is not None:
        lines.append(
            f"- 25-delta skew: {skew} volatility points (call minus put implied "
            "volatility; negative means downside protection is priced richer)"
        )
    else:
        lines.append("- 25-delta skew: unavailable (options too thinly traded)")
    as_of = stats.get("as_of")
    header = "Option-market expectations, measured before the release"
    if isinstance(as_of, str) and as_of:
        header += f" (as of {as_of})"
    return header + ":\n" + "\n".join(lines)


def format_materials(bundle: object, *, preview_first: bool = False) -> str:
    """Turn the event's bundle into the text the model reads.

    Each item gets its own labelled section. Items are found by `id`, so the
    order they arrive in does not matter. When requested, the pre-release
    preview is placed before the call facts so the model can compare results
    against expectations. Unknown text items are included; other unknown kinds
    are skipped.
    """
    if not isinstance(bundle, dict):
        return ""
    raw_items = bundle.get("items")
    items = [i for i in raw_items if isinstance(i, dict)] if isinstance(raw_items, list) else []
    by_id = {i.get("id"): i for i in items}
    sections: list[str] = []

    facts = (by_id.get(FACTS_ID) or {}).get("content")
    if isinstance(facts, list) and facts:
        sections.append(
            "Facts from the earnings call:\n"
            + "\n".join(f"{n}. {fact}" for n, fact in enumerate(facts, start=1))
        )

    stats = (by_id.get(OPTION_STATS_ID) or {}).get("content")
    if isinstance(stats, dict):
        formatted = _format_option_stats(stats)
        if formatted:
            sections.append(formatted)

    for item in items:
        if item.get("id") in (FACTS_ID, PREVIEW_ID, OPTION_STATS_ID):
            continue
        content = item.get("content")
        if isinstance(content, list) and all(isinstance(c, str) for c in content):
            content = "\n".join(content)
        if isinstance(content, str) and content.strip():
            label = item.get("id") or item.get("kind") or "item"
            sections.append(f"Additional material ({label}):\n{content[:OTHER_ITEM_MAX_CHARS]}")

    preview_section = None
    preview = (by_id.get(PREVIEW_ID) or {}).get("content")
    if isinstance(preview, str) and preview.strip():
        text = preview[:PREVIEW_MAX_CHARS]
        if len(preview) > PREVIEW_MAX_CHARS:
            text += "\n[preview truncated]"
        preview_section = (
            "Research note written BEFORE the release (expectations, not results):\n" + text
        )
    if preview_section:
        if preview_first:
            sections.insert(0, preview_section)
        else:
            sections.append(preview_section)

    return "\n\n".join(sections)


# ----------------------------------------------------------------------
# Default strategy: a single calibrated LLM call per asset.
# Swap this out, or rewrite `predict` entirely, to enter your own model.
# ----------------------------------------------------------------------


class Prediction(BaseModel):
    """Validate the model's JSON prediction before sending it to the competition."""

    predicted_percentile: float = Field(ge=0.0, le=1.0)


SYSTEM_PROMPT = """\
You are a senior equity analyst predicting how a stock will react to an event.

For earnings events, use the pre-release earnings preview as the expectations
baseline. Compare the call facts with the preview's estimates, guidance, key
metrics, and scenarios. Predict the market's reaction to what was new relative
to those expectations, not the absolute quality of the reported results. A
strong result that the preview already anticipated is not automatically a
strong positive surprise.

Option-implied volatility and absolute-move statistics describe expected move
size, not direction. The 25-delta skew describes option-market asymmetry, not a
guaranteed stock direction. Use these as context and treat missing statistics
as unavailable.

Predict a single percentile in [0, 1] for how the focal asset's next-day
abnormal return will rank across all of the quarter's event outcomes:
0 = the quarter's most negative reaction, 0.50 = median, 1 = its most positive.
The relevant return is the *unexpected*, market-adjusted return — a
great-but-fully-priced-in beat is not a top-decile event.

Calibration discipline:
- Long-run base rates: about 25% of events land "up" (>0.75), 50% "neutral"
  (0.25-0.75), 25% "down" (<0.25). Default toward 0.40-0.60 when signals are
  mixed or modest.
- Reserve values above 0.80 or below 0.20 for cases with unambiguous,
  multi-signal evidence. Do not exceed 0.90 or fall below 0.10 without
  overwhelming, lopsided evidence.
- Tone alone (confident vs hedging language) should move you no more than
  ~0.03 absent quantitative confirmation.
"""


def _ask_llm(
    *, summary: dict, ticker: str, event_type: str,
    system_prompt: str | None = None, audit: dict | None = None,
    timeout_seconds: float | None = None, max_retries: int | None = None,
    deepseek_model_name: str | None = None, deepseek_effort: str | None = None,
    deepseek_max_tokens: int | None = None,
) -> float:
    """Use DeepSeek JSON Output or OpenAI structured outputs for a percentile."""
    global _openai, _openai_warned
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if not (deepseek_key or os.environ.get("OPENAI_API_KEY")):
        if not _openai_warned:
            print(
                "[WARN] No model API key set — submitting 0.5 placeholder. "
                "Set the key (or edit src/explaining_markets/predict.py) for real predictions."
            )
            _openai_warned = True
        return 0.5
    if not deepseek_key and _openai is None:
        _openai = OpenAI(
            api_key=deepseek_key or os.environ.get("OPENAI_API_KEY"),
            base_url=(
                os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
                if deepseek_key else None
            ),
            timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES
        )

    materials = format_materials(summary, preview_first=True)
    if not materials:
        # Not a bundle this code recognises. Show the model what arrived rather
        # than nothing.
        materials = json.dumps(summary)[:PREVIEW_MAX_CHARS]

    user_prompt = (
        f"Event type: {event_type}\n"
        f"Ticker: {ticker}\n\n"
        f"Event materials:\n{materials}\n\n"
        "Read the pre-release preview first as the expectation baseline, then compare it with the call facts.\n"
        "Focus on the incremental information that was not already anticipated. Weigh, in roughly this order:\n"
        "  1. Reported revenue, EPS, and segment metrics versus the preview's estimates and scenarios.\n"
        "  2. Guidance and outlook versus what the preview expected.\n"
        "  3. Option-implied move size as uncertainty context; do not treat it as a directional signal.\n"
        "  4. Strategic shifts and material risks.\n"
        "  5. Management tone, with little weight unless quantitative evidence supports it.\n\n"
        f"Predict the next-day unexpected-return percentile for {ticker}."
    )

    messages = [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    client = _openai
    if client is not None and (timeout_seconds is not None or max_retries is not None):
        client = client.with_options(
            timeout=timeout_seconds or LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES if max_retries is None else max_retries,
        )
    started = time.monotonic()
    if deepseek_key:
        messages[1]["content"] += (
            '\nReturn only a JSON object, for example '
            '{"predicted_percentile": 0.5}. The number must be between 0 and 1.'
        )
        resp = asyncio.run(_deepseek_completion(
            messages, timeout_seconds or LLM_TIMEOUT_SECONDS,
            LLM_MAX_RETRIES if max_retries is None else max_retries,
            model_name=deepseek_model_name, effort=deepseek_effort,
            token_budget=deepseek_max_tokens,
        ))
        if audit is not None:
            audit.update(
                seconds=round(time.monotonic() - started, 3),
                served_model=resp.model,
                usage=resp.usage.model_dump() if resp.usage else {},
                finish_reason=resp.choices[0].finish_reason,
                fallback=not bool(resp.choices[0].message.content),
            )
        if resp.choices[0].finish_reason == "length":
            raise ValueError("DeepSeek output was truncated before completion")
        content = resp.choices[0].message.content
        if not content:
            return 0.5
        return Prediction.model_validate_json(content).predicted_percentile

    resp = _openai.chat.completions.parse(
        model=openai_model(),
        messages=messages,
        response_format=Prediction,
    )
    parsed = resp.choices[0].message.parsed
    if parsed is None:
        return 0.5  # model refused; competition expects a number
    return parsed.predicted_percentile


async def _deepseek_completion(messages, seconds, retries, *, model_name=None, effort=None, token_budget=None):
    async with AsyncOpenAI(api_key=os.environ['DEEPSEEK_API_KEY'],
                           base_url=os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'),
                           timeout=seconds, max_retries=retries) as client:
        async def consume():
            stream = await client.chat.completions.create(
                model=model_name or deepseek_model(), messages=messages,
                response_format={'type': 'json_object'},
                reasoning_effort=effort or os.environ.get('DEEPSEEK_REASONING_EFFORT', 'max'),
                extra_body={'thinking': {'type': 'enabled'}},
                max_tokens=token_budget or int(os.environ.get('DEEPSEEK_MAX_TOKENS', '8192')),
                stream=True, stream_options={'include_usage': True})
            content, usage, finish, served = [], None, None, model_name
            async for chunk in stream:
                served = chunk.model or served
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        content.append(choice.delta.content)
                    if choice.finish_reason:
                        finish = choice.finish_reason
            return SimpleNamespace(model=served, usage=usage, choices=[SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=''.join(content)))])
        return await asyncio.wait_for(consume(), timeout=seconds)
