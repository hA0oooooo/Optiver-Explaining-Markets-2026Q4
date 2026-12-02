"""predict() returns the right shape on the no-OpenAI-key fallback path.

With OPENAI_API_KEY unset, predict() must still return one well-formed prediction
per focal asset (the 0.5 baseline) without making any network calls. We stub the
disclosure fetch so the test is fully offline.
"""

from __future__ import annotations

import asyncio
import json

import httpx
from openai import AsyncOpenAI
from pydantic import ValidationError
import pytest

from explaining_markets import predict as predict_module


SAMPLE_EVENT = {
    "id": "evt_test_1",
    "event_id": "11111111-1111-1111-1111-111111111111",
    "event_type": "EARNINGS_RELEASE",
    "timing_category": "SCHEDULED",
    "event_datetime": "2026-01-15T21:00:00Z",
    "focal_assets": [
        {"identifier_type": "TICKER", "identifier_value": "AAPL"},
        {"identifier_type": "TICKER", "identifier_value": "MSFT"},
    ],
    "information_url": "https://example.test/disclosure",
    "prediction_deadline": "2026-01-15T21:05:00Z",
}


PREVIEW = "# Acme (ACME) — Q3 FY2026 Earnings Preview\n\n## Consensus Estimates\nEPS $1.20\n"
STATS = {
    "as_of": "2026-10-05T19:36:12Z",
    "methodology": "v1",
    "implied_earnings_volatility": {"value": 0.0847, "status": "ok"},
    "implied_absolute_earnings_move": {"value": 0.0676, "status": "ok"},
    "skew_25_delta": {"value": -0.0412, "status": "ok"},
}
FACTS_ITEM = {
    "id": "earnings-call-facts",
    "kind": "facts",
    "source": "earnings_call",
    "media_type": "application/json",
    "content": ["Revenue rose 12% year over year.", "Full-year guidance was raised."],
}
PREVIEW_ITEM = {
    "id": "earnings-preview",
    "kind": "text",
    "source": "claude_code_web_research",
    "media_type": "text/markdown",
    "content": PREVIEW,
}
STATS_ITEM = {
    "id": "option-implied-stats",
    "kind": "stats",
    "source": "option_market",
    "media_type": "application/json",
    "content": STATS,
}
# The real shape behind `information_url`.
BUNDLE = {
    "schema_version": "1.0",
    "event_id": "11111111-1111-1111-1111-111111111111",
    "generated_at": "2026-10-05T21:30:00Z",
    "items": [FACTS_ITEM, PREVIEW_ITEM, STATS_ITEM],
}


def _bundle(*items) -> dict:
    return {**BUNDLE, "items": list(items)}


class _FakeResponse:
    def raise_for_status(self) -> None:  # noqa: D401 - stub
        return None

    def json(self) -> dict:
        return BUNDLE


def test_shadow_evidence_keeps_the_same_one_model_call_per_asset(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-key')
    monkeypatch.setattr(predict_module.httpx,'get',lambda *a,**k:_FakeResponse())
    calls=[]
    def ask(**kwargs):
        calls.append(kwargs)
        kwargs['audit'].update(served_model='deepseek-v4-pro',usage={'prompt_tokens':10,'completion_tokens':20})
        return .7
    monkeypatch.setattr(predict_module,'_ask_llm',ask)
    trace={}
    values=predict_module.predict(SAMPLE_EVENT,trace=trace)
    assert len(calls)==len(SAMPLE_EVENT['focal_assets'])
    assert all(p['predicted_percentile']==.7 for p in values)
    assert len(trace['assets'])==2 and all(a['source']=='llm' for a in trace['assets'])
    assert 0<=trace['lexical_shadow']<=1


def test_predict_fallback_shape(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())

    preds = predict_module.predict(SAMPLE_EVENT)

    assert isinstance(preds, list)
    assert len(preds) == len(SAMPLE_EVENT["focal_assets"])
    returned = {p["identifier_value"] for p in preds}
    assert returned == {"AAPL", "MSFT"}
    for p in preds:
        assert set(p) == {"identifier_value", "predicted_percentile"}
        assert 0.0 <= p["predicted_percentile"] <= 1.0
        assert p["predicted_percentile"] == 0.5  # fallback baseline


def test_lexical_mode_does_not_call_a_paid_model(monkeypatch):
    monkeypatch.setenv("EM_PREDICTOR", "lexical")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())
    monkeypatch.setattr(predict_module, "_lexical_prediction", lambda bundle: .63)
    def forbidden(**kwargs):
        pytest.fail("Lexical mode must not call a model API")
    monkeypatch.setattr(predict_module, "_ask_llm", forbidden)
    values=predict_module.predict(SAMPLE_EVENT)
    assert len(values)==2 and all(x["predicted_percentile"]==.63 for x in values)


@pytest.mark.parametrize("failure", [TimeoutError(), ValueError("truncated"), predict_module.OpenAIError("unavailable")])
def test_inference_failure_uses_validated_lexical_fallback(monkeypatch,failure):
    monkeypatch.setenv("EM_PREDICTOR", "llm")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())
    monkeypatch.setattr(predict_module, "_lexical_prediction", lambda bundle: .63)
    def broken(**kwargs):
        raise failure
    monkeypatch.setattr(predict_module, "_ask_llm", broken)
    assert all(x["predicted_percentile"]==.63 for x in predict_module.predict(SAMPLE_EVENT))


def test_llm_output_is_preserved_and_empty_output_uses_lexical(monkeypatch):
    monkeypatch.setenv("EM_PREDICTOR", "llm")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())
    monkeypatch.setattr(predict_module, "_lexical_prediction", lambda bundle: .63)
    def ask(**kwargs):
        kwargs["audit"]["fallback"] = kwargs["ticker"]=="MSFT"
        return .78
    monkeypatch.setattr(predict_module, "_ask_llm", ask)
    assert [x["predicted_percentile"] for x in predict_module.predict(SAMPLE_EVENT)]==[.78,.63]


@pytest.mark.parametrize('unavailable',[False,True])
def test_spending_denial_or_outage_never_calls_model_api(monkeypatch,unavailable):
    monkeypatch.setenv('EM_PREDICTOR','llm')
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-test')
    monkeypatch.setattr(predict_module.httpx,'get',lambda *a,**k:_FakeResponse())
    monkeypatch.setattr(predict_module,'_lexical_prediction',lambda bundle:.63)
    monkeypatch.setattr(predict_module,'_ask_llm',lambda **kwargs:pytest.fail('Budget-denied request reached paid API'))
    def spending(action,payload):
        if unavailable:raise RuntimeError('offline')
        return {'allowed':False,'reason':'daily_budget'}
    trace={}
    assert all(p['predicted_percentile']==.63 for p in predict_module.predict(SAMPLE_EVENT,spending=spending,trace=trace))
    assert trace['lexical_shadow']==.63 and all(a['source'].startswith('fallback:') for a in trace['assets'])


def test_successful_budgeted_prediction_survives_settlement_outage(monkeypatch):
    monkeypatch.setenv('EM_PREDICTOR','llm')
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-test')
    monkeypatch.setattr(predict_module.httpx,'get',lambda *a,**k:_FakeResponse())
    calls=[]
    def ask(**kwargs):
        calls.append(kwargs)
        kwargs['audit']['usage']={'prompt_tokens':100,'completion_tokens':200}
        return .72
    monkeypatch.setattr(predict_module,'_ask_llm',ask)
    def spending(action,payload):
        if action=='reserve':return {'allowed':True,'day':'2026-10-22'}
        raise RuntimeError('settlement unavailable; full bound stays reserved')
    assert all(p['predicted_percentile']==.72 for p in predict_module.predict(SAMPLE_EVENT,spending=spending))
    assert len(calls)==2 and all(c['max_retries']==0 for c in calls)


def test_every_item_reaches_the_prompt_under_its_own_label() -> None:
    text = predict_module.format_materials(BUNDLE)
    assert "1. Revenue rose 12% year over year." in text
    assert "2. Full-year guidance was raised." in text
    assert "Implied earnings volatility: 8.5%" in text
    assert "Implied absolute move: 6.8%" in text
    assert "25-delta skew: -4.1 volatility points" in text
    assert "as of 2026-10-05T19:36:12Z" in text
    assert "## Consensus Estimates" in text
    # The raw envelope is not pasted in.
    for noise in ("schema_version", "media_type", "generated_at", '"kind"'):
        assert noise not in text


def test_items_are_found_by_id_not_by_position() -> None:
    shuffled = predict_module.format_materials(_bundle(STATS_ITEM, PREVIEW_ITEM, FACTS_ITEM))
    assert shuffled == predict_module.format_materials(BUNDLE)


def test_a_long_preview_never_costs_the_facts_or_the_statistics() -> None:
    """The old prompt took the first 8,000 characters of the raw JSON, so a long
    preview pushed every later item out of the model's view."""
    long_preview = {**PREVIEW_ITEM, "content": "# Preview\n" + "x" * 50_000}
    text = predict_module.format_materials(_bundle(FACTS_ITEM, long_preview, STATS_ITEM))
    assert "1. Revenue rose 12% year over year." in text
    assert "Implied earnings volatility: 8.5%" in text
    assert text.endswith("[preview truncated]")
    kept = predict_module.PREVIEW_MAX_CHARS - len("# Preview\n")
    assert "x" * kept in text and "x" * (kept + 1) not in text


def test_optional_items_may_be_absent() -> None:
    facts_only = predict_module.format_materials(_bundle(FACTS_ITEM))
    assert facts_only.startswith("Facts from the earnings call:")
    assert "Option-market" not in facts_only and "Research note" not in facts_only


def test_an_unavailable_skew_is_said_plainly() -> None:
    stats = {**STATS, "skew_25_delta": {"value": None, "status": "illiquid_wings"}}
    text = predict_module.format_materials(_bundle(FACTS_ITEM, {**STATS_ITEM, "content": stats}))
    assert "Implied earnings volatility: 8.5%" in text
    assert "25-delta skew: unavailable" in text


def test_statistics_without_a_usable_volatility_are_left_out() -> None:
    for broken in (
        {**STATS, "implied_earnings_volatility": {"value": None, "status": "illiquid_atm"}},
        {**STATS, "implied_earnings_volatility": {"value": "0.08", "status": "ok"}},
        {},
        {"as_of": "2026-10-05T19:36:12Z"},
    ):
        text = predict_module.format_materials(
            _bundle(FACTS_ITEM, {**STATS_ITEM, "content": broken})
        )
        assert "Option-market" not in text and "Facts from the earnings call" in text


def test_a_kind_this_code_has_never_seen_is_never_an_error() -> None:
    text = predict_module.format_materials(
        _bundle(
            FACTS_ITEM,
            {"id": "analyst-note", "kind": "text", "content": "Street is cautious."},
            {"id": "bullets", "kind": "list", "content": ["one", "two"]},
            {"id": "future-table", "kind": "table", "content": {"rows": [[1, 2]]}},
            {"id": "by-reference", "kind": "document", "url": "https://example.test/x.pdf"},
            "not even an object",
        )
    )
    assert "Additional material (analyst-note):\nStreet is cautious." in text
    assert "Additional material (bullets):\none\ntwo" in text
    assert "future-table" not in text and "by-reference" not in text


def test_anything_that_is_not_a_bundle_formats_to_nothing() -> None:
    for odd in (None, [], "text", {"summary": "legacy shape"}, {"items": "nope"}, {"items": []}):
        assert predict_module.format_materials(odd) == ""


@pytest.fixture
def deepseek_mock(monkeypatch):
    requests = []

    def install(content, finish_reason="stop"):
        def handle(request):
            requests.append(request)
            return httpx.Response(200, headers={"content-type":"text/event-stream"}, content="data: " + json.dumps({
                "id": "offline-completion",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "deepseek-v4-pro",
                "choices": [{
                    "index": 0,
                    "finish_reason": finish_reason,
                    "delta": {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": "Offline reasoning is not the prediction JSON.",
                    },
                }],
            }) + "\n\ndata: [DONE]\n\n")

        monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-deepseek-key")
        monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-key")
        for name in ("DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL", "DEEPSEEK_REASONING_EFFORT", "DEEPSEEK_MAX_TOKENS"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(predict_module, "_openai", None)
        monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())
        monkeypatch.setattr(predict_module, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        ))
        return requests

    return install


def test_deepseek_routes_to_official_endpoint_and_parses_final_json(deepseek_mock):
    requests = deepseek_mock('{"predicted_percentile": 0.73}')
    predictions = predict_module.predict(SAMPLE_EVENT)
    assert [p["predicted_percentile"] for p in predictions] == [0.73, 0.73]
    assert len(requests) == 2
    request = requests[0]
    assert str(request.url) == "https://api.deepseek.com/chat/completions"
    assert request.headers["authorization"] == "Bearer offline-deepseek-key"
    body = json.loads(request.content)
    assert body["model"] == "deepseek-v4-pro"
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "max"
    assert body["max_tokens"] == 8192
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["response_format"] == {"type": "json_object"}
    prompt = body["messages"][1]["content"]
    assert "JSON object" in prompt
    assert prompt.index("Research note written BEFORE") < prompt.index("Facts from the earnings call")


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_deepseek_rejects_out_of_range_predictions(deepseek_mock, value):
    deepseek_mock(json.dumps({"predicted_percentile": value}))
    with pytest.raises(ValidationError):
        predict_module._ask_llm(summary=BUNDLE,ticker="AAPL",event_type="EARNINGS_RELEASE")


def test_deepseek_rejects_truncated_output(deepseek_mock):
    deepseek_mock('{"predicted_percentile":', finish_reason="length")
    with pytest.raises(ValueError, match="truncated"):
        predict_module._ask_llm(summary=BUNDLE,ticker="AAPL",event_type="EARNINGS_RELEASE")


def test_deepseek_empty_content_returns_neutral_prediction(deepseek_mock):
    deepseek_mock("")
    assert predict_module._ask_llm(summary=BUNDLE,ticker="AAPL",event_type="EARNINGS_RELEASE")==.5


def test_deepseek_request_settings_are_isolated_per_call(deepseek_mock, monkeypatch):
    requests = deepseek_mock('{"predicted_percentile": 0.64}')
    monkeypatch.setenv("DEEPSEEK_REASONING_EFFORT", "max")
    predict_module._ask_llm(summary=BUNDLE, ticker="ACME", event_type="EARNINGS_RELEASE",
                            deepseek_model_name="deepseek-v4-pro", deepseek_effort="high",
                            deepseek_max_tokens=4096)
    predict_module._ask_llm(summary=BUNDLE, ticker="ACME", event_type="EARNINGS_RELEASE")
    first, second = [json.loads(r.content) for r in requests]
    assert (first["reasoning_effort"], first["max_tokens"]) == ("high", 4096)
    assert (second["reasoning_effort"], second["max_tokens"]) == ("max", 8192)


def test_deepseek_total_deadline_cancels_a_response_even_without_read_timeout(monkeypatch):
    cancelled = []
    async def slow_response(request):
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.append(True)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-key")
    monkeypatch.setattr(predict_module, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(
        **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(slow_response))
    ))
    with pytest.raises(TimeoutError):
        predict_module._ask_llm(summary=BUNDLE, ticker="ACME", event_type="EARNINGS_RELEASE",
                               timeout_seconds=.01, max_retries=0)
    assert cancelled == [True]


def test_production_stream_accepts_provider_maximum_without_truncating(deepseek_mock, monkeypatch):
    requests = deepseek_mock('{"predicted_percentile": 0.64}')
    monkeypatch.setenv("DEEPSEEK_MAX_TOKENS", "393216")
    trace = {}
    predict_module.predict(SAMPLE_EVENT, trace=trace)
    assert all(json.loads(r.content)["max_tokens"] == 393216 for r in requests)
    assert all(a["max_tokens"] == 393216 and a["timeout_seconds"] == 210 for a in trace["assets"])
