"""Bounded, resumable prompt research against frozen historical cohorts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics
import threading
import time
from uuid import uuid4

from dotenv import load_dotenv
import httpx
from openai import OpenAI

from explaining_markets.scoring import ols_fit, ols_fit2, percentile_ranks
from explaining_markets.research_costs import usd, request_bound
from explaining_markets.predict import SYSTEM_PROMPT, _ask_llm, format_materials

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/research"
DATA = ROOT / "data/archive"
SEED = 20261022
LEDGER_LOCK = threading.RLock()
BOUNDARY = """
Use only the supplied event materials. Do not recall the actual stock reaction
or infer it from later events. Do not browse or use outside information.
Missing estimates are unknown, not zero. Do not invent consensus figures.
Return only JSON with a numeric predicted_percentile in [0, 1].
"""


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_archive(quarter):
    with gzip.open(DATA / f"{quarter}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def permitted_bundle(record):
    """Historical Q3 previews have no cutoff attestation; use call facts only.

    The official event-material exception permits the disseminated call facts.
    Never forward archive envelopes, returns, surprise metrics or baselines.
    """
    return {"items": [
        {"id": "earnings-call-facts", "kind": "facts", "content": item["content"]}
        for item in (record.get("disclosure") or {}).get("items", [])
        if item.get("id") == "earnings-call-facts" and item.get("content")
    ]}


def period_cases(records):
    outcomes = []
    for record in records:
        surprise = (record.get("metrics") or {}).get("earnings_surprise") or {}
        for asset in record.get("focal_assets", []):
            ticker = asset["identifier_value"]
            car = (record.get("event_returns") or {}).get(ticker, {}).get("car1")
            if car is None:
                continue
            outcomes.append({
                "event_id": record["event_id"], "ticker": ticker,
                "event_type": record["event_type"],
                "event_datetime": record["event_datetime"],
                "knowledge_cutoff": record["knowledge_cutoff"],
                "bundle": permitted_bundle(record), "car1": float(car),
                "surprise": surprise.get("surprise") if surprise.get("surprise_status") == "ok" else None,
                "references": {k: v[ticker] for k, v in (record.get("baseline_predictions") or {}).items() if ticker in v},
            })
    ranks = percentile_ranks([x["car1"] for x in outcomes])
    have = [i for i, x in enumerate(outcomes) if x["surprise"] is not None]
    surprise_ranks = percentile_ranks([outcomes[i]["surprise"] for i in have])
    for row, rank in zip(outcomes, ranks):
        row["y"] = rank
    for i, rank in zip(have, surprise_ranks):
        outcomes[i]["surprise_pct"] = rank
    return [x for x in outcomes if "surprise_pct" in x]


def score(cases, values):
    present = [v for v in values if v is not None]
    if not present:
        return {"n": len(cases), "coverage": 0, "delta_r_squared": None}
    mean = statistics.mean(present)
    predictions = [mean if x is None else x for x in values]
    fit = ols_fit2([(p, x["surprise_pct"], x["y"]) for x, p in zip(cases, predictions)])
    base = ols_fit([(x["surprise_pct"], x["y"]) for x in cases])
    return {
        "n": len(cases), "coverage": len(present),
        "r_squared": fit.r_squared if fit else None,
        "r_squared_surprise": base.r_squared if base else None,
        "delta_r_squared": fit.r_squared - base.r_squared if fit and base else None,
        "imputed": len(cases) - len(present),
    }


def prepare(args):
    """Freeze sampling before model calls; Q2 development, Q3 confirmation."""
    if (RUN / "cohort.json").exists():
        raise FileExistsError("Frozen cohort already exists; reuse it")
    cohort = {"seed": SEED, "created_at": datetime.now(timezone.utc).isoformat(),
              "protocol": "facts-only; official period ranks; historical diagnostic, not prospective proof"}
    reference_scores = {}
    for p in sorted(DATA.glob("*.jsonl.gz")):
        quarter = p.name.removesuffix(".jsonl.gz")
        cases = period_cases(read_archive(quarter))
        keys = sorted({key for x in cases for key in x["references"]})
        reference_scores[quarter] = {key: score(cases, [x["references"].get(key) for x in cases]) for key in keys}
    for split, quarter, count in [("dev", "2026Q2", args.dev), ("holdout", "2026Q3", args.holdout)]:
        records = read_archive(quarter)
        all_cases = period_cases(records)
        eligible = [x for x in all_cases if x["bundle"]["items"]]
        chosen = random.Random(SEED).sample(sorted(eligible, key=lambda x: (x["event_id"], x["ticker"])), count)
        cohort[split] = {"quarter": quarter, "events_total": len(records), "scorable_assets": len(all_cases),
                         "with_facts": len(eligible), "n": count, "cases": sorted(chosen, key=lambda x: x["event_datetime"])}
    save(RUN / "cohort.json", cohort)
    save(RUN / "reference-scores.json", reference_scores)
    save(RUN / "strategies/baseline.json", {"name": "baseline", "hypothesis": "Current deployed analyst prompt, with a common historical information boundary", "system_prompt": SYSTEM_PROMPT})
    print(json.dumps({s: {k: v for k, v in cohort[s].items() if k != "cases"} for s in ("dev", "holdout")}))


def cache_key(case, strategy):
    config = strategy_config(strategy)
    payload = {"event_id": case["event_id"], "ticker": case["ticker"], "bundle": case["bundle"],
               "prompt": strategy["system_prompt"] + BOUNDARY, "model": config["model"],
               "effort": config["effort"], "max_tokens": config["max_tokens"], "protocol": config["protocol"]}
    if config["protocol"] >= 2:
        payload.update(timeout_seconds=config.get("timeout_seconds",110), max_retries=0, deadline_mode="total")
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def strategy_config(strategy):
    import os
    config = {"model": strategy.get("model", model_name()),
            "effort": strategy.get("effort", os.environ.get("DEEPSEEK_REASONING_EFFORT", "max")),
            "max_tokens": strategy.get("max_tokens", int(os.environ.get("DEEPSEEK_MAX_TOKENS", "8192"))),
            "protocol": strategy.get("protocol", 1)}
    if config["protocol"] >= 7:
        config["timeout_seconds"] = strategy.get("timeout_seconds",110)
    return config


def model_name():
    import os
    return os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")


def ledger():
    p = RUN / "calls.jsonl"
    with LEDGER_LOCK:
        rows = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    return list({r["request_id"]: r for r in rows}.values())


class Budget:
    def __init__(self, max_calls, max_usd):
        max_calls = float('inf') if max_calls is None else max_calls
        max_usd = float('inf') if max_usd is None else max_usd
        policy_path=RUN/"spending-policy.json"
        if policy_path.exists():
            policy=json.loads(policy_path.read_text())["research"]
            if policy["max_calls_cumulative"] is not None:
                max_calls=min(max_calls,policy["max_calls_cumulative"])
            if policy["max_usd_cumulative"] is not None:
                max_usd=min(max_usd,policy["max_usd_cumulative"])
        self.max_calls, self.max_usd = max_calls, max_usd
        rows = ledger()
        self.calls = len(rows)
        self.spent = sum(r.get("charged_usd_upper", 0) for r in rows)
        self.reserved = 0.0
        self.lock = LEDGER_LOCK

    def reserve(self, row, bound):
        with self.lock:
            if self.calls >= self.max_calls or self.spent + self.reserved + bound > self.max_usd:
                raise RuntimeError("Research budget reached; cached results are preserved")
            self.calls += 1
            self.reserved += bound
            row.update(request_id=str(uuid4()), status="pending", charged_usd_upper=bound)
            with (RUN / "calls.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")

    def finish(self, row, bound):
        with self.lock:
            self.reserved -= bound
            self.spent += row["charged_usd_upper"]
            with (RUN / "calls.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")


def evaluate(split, name, budget, workers, cases=None):
    if cases is None:
        cases = json.loads((RUN / "cohort.json").read_text())[split]["cases"]
    strategy = json.loads((RUN / f"strategies/{name}.json").read_text())
    config = strategy_config(strategy)
    cached = {r["key"]: r for r in ledger() if r.get("status") in ("ok", "error")}

    def call(case):
        key = cache_key(case, strategy)
        if key in cached:
            return cached[key]
        bound = request_bound(strategy["system_prompt"] + BOUNDARY + format_materials(case["bundle"]) + case["ticker"], config["max_tokens"])
        row = {"key": key, "split": split, "strategy": name, "event_id": case["event_id"],
               "ticker": case["ticker"], "created_at": datetime.now(timezone.utc).isoformat(), "config": config}
        budget.reserve(row, bound)
        audit = {}
        start = time.monotonic()
        try:
            value = _ask_llm(summary=case["bundle"], ticker=case["ticker"], event_type=case["event_type"],
                             system_prompt=strategy["system_prompt"] + BOUNDARY, audit=audit,
                             timeout_seconds=config.get("timeout_seconds",110), max_retries=0,
                             deepseek_model_name=config["model"], deepseek_effort=config["effort"],
                             deepseek_max_tokens=config["max_tokens"])
            row.update(status="ok", prediction=value)
        except Exception as exc:
            row.update(status="error", prediction=None, error_type=type(exc).__name__)
            chain = []
            cause = exc
            while cause is not None and len(chain) < 6:
                chain.append(type(cause).__name__)
                if isinstance(getattr(cause, "errno", None), int):
                    row["error_errno"] = cause.errno
                cause = cause.__cause__
            row["error_cause_chain"] = chain
        row.update(audit)
        row["seconds"] = round(time.monotonic() - start, 3)
        row["charged_usd_upper"] = usd(audit["usage"]) if audit.get("usage") else bound
        budget.finish(row, bound)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(call, case) for case in cases]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 12 == 0 or i == len(cases):
                print(f"{name} {split}: {i}/{len(cases)}, cost upper ${budget.spent:.3f}", flush=True)
    result = summarize(split, name, cases)
    save(RUN / f"{name}-{split}.json", result)
    return result


def summarize(split, name, cases=None):
    if cases is None:
        cases = json.loads((RUN / "cohort.json").read_text())[split]["cases"]
    strategy = json.loads((RUN / f"strategies/{name}.json").read_text())
    latest = {r["key"]: r for r in ledger()}
    rows = [latest.get(cache_key(c, strategy), {}) for c in cases]
    values = [r.get("prediction") if r.get("status") == "ok" else None for r in rows]
    latency = sorted(r["seconds"] for r in rows if "seconds" in r)
    tokens = [r["usage"]["completion_tokens"] for r in rows if r.get("usage")]
    error_types = sorted({r["error_type"] for r in rows if r.get("error_type")})
    return {**score(cases, values), "strategy": name, "split": split,
            "errors": sum(r.get("status") != "ok" for r in rows),
            "fallbacks": sum(bool(r.get("fallback")) for r in rows),
            "p95_seconds": latency[min(len(latency)-1, int(len(latency)*0.95))] if latency else None,
            "p50_seconds": statistics.median(latency) if latency else None,
            "mean_output_tokens": statistics.mean(tokens) if tokens else None,
            "error_types": {kind: sum(r.get("error_type") == kind for r in rows) for kind in error_types},
            "values": values}


def effort_study(args):
    """Fresh, paired requests on development data; no holdout access."""
    path = RUN / "effort-study.json"
    dev = json.loads((RUN / "cohort.json").read_text())["dev"]["cases"]
    if not path.exists():
        sample = random.Random(SEED + 1).sample(sorted(dev, key=lambda c: c["event_id"]), 12)
        save(path, {"created_at": datetime.now(timezone.utc).isoformat(), "seed": SEED + 1,
                    "case_ids": [c["event_id"] for c in sample],
                    "hypothesis": "High effort reduces latency and truncation without reducing development explanatory power",
                    "protocol": "same prompt, Pro model, 8192 output tokens, 110-second total deadline, no retries",
                    "selection": "high may enter fresh confirmation only if coverage and delta-R2 are at least max and p95 is lower",
                    "production_change": False})
        for effort in ("max", "high"):
            save(RUN / f"strategies/pro-{effort}-v2.json", {"name": f"pro-{effort}-v2",
                 "system_prompt": SYSTEM_PROMPT, "model": "deepseek-v4-pro", "effort": effort,
                 "max_tokens": 8192, "protocol": 2})
    frozen = json.loads(path.read_text())
    by_id = {c["event_id"]: c for c in dev}
    cases = [by_id[key] for key in frozen["case_ids"]]
    budget = Budget(args.max_calls, args.max_usd)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {effort: pool.submit(evaluate, "dev", f"pro-{effort}-v2", budget,
                                   max(1, args.workers // 2), cases) for effort in ("max", "high")}
        results = {effort: job.result() for effort, job in jobs.items()}
    max_result, high_result = results["max"], results["high"]
    choose_high = (not high_result["errors"] and not high_result["fallbacks"]
                   and high_result["coverage"] >= max_result["coverage"]
                   and high_result["delta_r_squared"] is not None and max_result["delta_r_squared"] is not None
                   and high_result["delta_r_squared"] >= max_result["delta_r_squared"]
                   and high_result["p95_seconds"] < max_result["p95_seconds"])
    report = {"arms": {e: {k:v for k,v in result.items() if k != "values"} for e,result in results.items()},
              "selected_for_fresh_confirmation": "high" if choose_high else "none",
              "production_changed": False, "requests_cumulative": budget.calls,
              "cost_usd_upper_cumulative": budget.spent,
              "limitation": "12 reused development events; stochastic single draws; no independent confirmation or official improvement"}
    common = [i for i in range(len(cases)) if all(result["values"][i] is not None for result in results.values())]
    report["available_pair_diagnostic"] = {
        "n": len(common), "use": "failure analysis only; availability-selected subset, not the primary metric",
        "arms": {effort: score([cases[i] for i in common], [result["values"][i] for i in common])
                 for effort, result in results.items()},
    }
    save(RUN / "effort-study-report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def propose(budget):
    path = RUN / "strategies/candidate.json"
    if path.exists():
        return
    cases = json.loads((RUN / "cohort.json").read_text())["dev"]["cases"]
    result = summarize("dev", "baseline")
    errors = sorted(zip(cases, result["values"]), key=lambda pair: abs(pair[0]["y"] - (pair[1] if pair[1] is not None else .5)), reverse=True)[:6]
    evidence = [{"facts": x["bundle"], "prediction": p, "realized_return_rank": x["y"],
                 "surprise_rank": x["surprise_pct"]} for x, p in errors]
    prompt = json.dumps({"current_prompt": SYSTEM_PROMPT, "development_delta_r_squared": result["delta_r_squared"], "development_errors": evidence})
    bound = request_bound(prompt)
    import os
    start = time.monotonic()
    audit = {"key": "proposal-v1", "strategy": "proposal", "split": "dev", "created_at": datetime.now(timezone.utc).isoformat()}
    budget.reserve(audit, bound)
    try:
        response = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com", max_retries=0, timeout=110).chat.completions.create(
            model=model_name(), reasoning_effort="max", max_tokens=8192,
            extra_body={"thinking": {"type": "enabled"}}, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": "You optimize an earnings-reaction prediction prompt using DEVELOPMENT examples only. The metric is incremental OLS R-squared beyond earnings-surprise rank, so uniform affine scaling cannot help. Propose one generalizable mechanism: forward guidance, cash-flow quality, demand, margins, or contradictory evidence. Do not memorize companies, outcomes or examples. No retrieval, tools, or new data. The same prompt must work both with and without an optional pre-release preview. Return JSON with hypothesis, system_prompt. The prompt must request one predicted_percentile in [0,1]."}, {"role": "user", "content": prompt}])
        audit["usage"] = response.usage.model_dump()
        if response.choices[0].finish_reason != "stop":
            raise ValueError("Proposal did not finish")
        proposed = json.loads(response.choices[0].message.content)
        assert isinstance(proposed["system_prompt"], str) and 100 < len(proposed["system_prompt"]) < 15000
        assert isinstance(proposed["hypothesis"], str)
        save(path, {"name": "candidate", **proposed})
        audit["status"] = "ok"
    except Exception as exc:
        audit.update(status="error", error_type=type(exc).__name__)
        raise
    finally:
        audit["seconds"] = round(time.monotonic() - start, 3)
        audit["charged_usd_upper"] = usd(audit["usage"]) if audit.get("usage") else bound
        budget.finish(audit, bound)


def paired_gain(cases, baseline_values, candidate_values, repeats=1000):
    """Day-cluster bootstrap of paired, mean-imputed score differences."""
    baseline = score(cases, baseline_values)["delta_r_squared"]
    candidate = score(cases, candidate_values)["delta_r_squared"]
    gain = candidate - baseline if baseline is not None and candidate is not None else None
    days = sorted({c["event_datetime"][:10] for c in cases})
    by_day = {d: [i for i, c in enumerate(cases) if c["event_datetime"].startswith(d)] for d in days}
    rng = random.Random(SEED)
    gains = []
    for _ in range(repeats):
        indices = [i for day in rng.choices(days, k=len(days)) for i in by_day[day]]
        subset = [cases[i] for i in indices]
        b = score(subset, [baseline_values[i] for i in indices])["delta_r_squared"]
        c = score(subset, [candidate_values[i] for i in indices])["delta_r_squared"]
        if b is not None and c is not None:
            gains.append(c-b)
    gains.sort()
    interval = [gains[int(len(gains)*.025)], gains[min(len(gains)-1, int(len(gains)*.975))]] if gains else None
    return {"gain": gain, "day_cluster_bootstrap_95ci": interval, "bootstrap_valid_replicates": len(gains)}


def prepare_confirmation():
    path = RUN / "confirmation.json"
    if path.exists():
        raise FileExistsError("Confirmation is already frozen")
    screen = json.loads((RUN / "official-signature-report.json").read_text())
    assert screen["screen_passed"]
    old = json.loads((RUN / "cohort.json").read_text())
    excluded = {c["event_id"] for c in old["holdout"]["cases"]}
    population = period_cases(read_archive("2026Q3"))
    minimum = datetime.fromisoformat("2026-08-14T00:00:00+00:00")
    eligible = [c for c in population if c["event_id"] not in excluded and c["bundle"]["items"]
                and datetime.fromisoformat(c["knowledge_cutoff"].replace("Z", "+00:00")) >= minimum]
    cases = random.Random(SEED+2).sample(sorted(eligible, key=lambda c: c["event_id"]), 100)
    cases.sort(key=lambda c: c["event_datetime"])
    baseline = {"name": "confirm-baseline-v2", "system_prompt": SYSTEM_PROMPT, "model": "deepseek-v4-pro",
                "effort": "max", "max_tokens": 8192, "protocol": 2}
    candidate = {**json.loads((RUN / "strategies/official-signature-v1.json").read_text()), "name": "confirm-official-v1"}
    spec = {"created_at": datetime.now(timezone.utc).isoformat(), "seed": SEED+2,
            "quarter": "2026Q3", "scorable_population": len(population), "eligible_after_cutoff_and_exclusion": len(eligible),
            "excluded_previously_used": len(excluded), "n": len(cases), "minimum_knowledge_cutoff": minimum.isoformat(),
            "cases": cases, "strategies": {"baseline": baseline, "candidate": candidate},
            "gate": {"minimum_n": 100, "minimum_gain": .01, "ci_lower_above": 0,
                     "minimum_coverage": .95, "coverage_not_below_baseline": True,
                     "fallbacks_not_above_baseline": True, "p95_seconds_below": 110},
            "gate_revision_before_confirmation": "Use official mean-imputed score and noninferior coverage, rather than requiring zero API errors; baseline previously missed 1/48",
            "budget": {"max_calls_cumulative": 400, "max_usd_cumulative": 6, "planned_new_requests": 200},
            "limitations": "Historical replay; cutoff after published Pro-0813 release reduces but does not eliminate pretraining-exposure concerns; facts only, no previews"}
    for strategy in (baseline, candidate):
        save(RUN / f'strategies/{strategy["name"]}.json', strategy)
    save(path, spec)
    print(json.dumps({k:v for k,v in spec.items() if k not in ("cases", "strategies")}, indent=2))


def confirmation(args):
    status = RUN / "confirmation-status.json"
    if status.exists() and json.loads(status.read_text())["state"] == "invalidated_transport":
        raise RuntimeError("Confirmation was invalidated by transport failures; diagnose and freeze a replacement protocol before resuming")
    spec = json.loads((RUN / "confirmation.json").read_text())
    for strategy in spec["strategies"].values():
        assert strategy == json.loads((RUN / f'strategies/{strategy["name"]}.json').read_text())
    budget = Budget(args.max_calls, args.max_usd)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {arm: pool.submit(evaluate, "confirmation", strategy["name"], budget,
                                max(1, args.workers//2), spec["cases"]) for arm,strategy in spec["strategies"].items()}
        results = {arm: job.result() for arm,job in jobs.items()}
    b, c = results["baseline"], results["candidate"]
    comparison = paired_gain(spec["cases"], b["values"], c["values"])
    gate = spec["gate"]
    interval = comparison["day_cluster_bootstrap_95ci"]
    eligible = bool(spec["n"] >= gate["minimum_n"] and comparison["gain"] is not None
                    and comparison["gain"] >= gate["minimum_gain"] and interval and interval[0] > gate["ci_lower_above"]
                    and c["coverage"] >= max(b["coverage"], spec["n"]*gate["minimum_coverage"])
                    and c["fallbacks"] <= b["fallbacks"] and c["p95_seconds"] < gate["p95_seconds_below"])
    references = {key: score(spec["cases"], [case["references"].get(key) for case in spec["cases"]])
                  for key in sorted({k for case in spec["cases"] for k in case["references"]})}
    result = {"arms": {arm:{k:v for k,v in r.items() if k!='values'} for arm,r in results.items()},
              "comparison": comparison, "eligible_for_promotion": eligible, "production_changed": False,
              "reference_scores_same_cohort": references, "requests_cumulative": budget.calls,
              "cost_usd_upper_cumulative": budget.spent, "limitations": spec["limitations"]}
    save(RUN / "confirmation-report.json", result)
    print(json.dumps(result, indent=2), flush=True)


def report():
    cohort = json.loads((RUN / "cohort.json").read_text())
    selection = json.loads((RUN / "selection.json").read_text())
    selected = selection["selected_on_dev"] == "candidate"
    results = {"dev": {n: summarize("dev", n) for n in ("baseline", "candidate")},
               "holdout": {"baseline": summarize("holdout", "baseline")}}
    if selected:
        results["holdout"]["candidate"] = summarize("holdout", "candidate")
    base = results["holdout"]["baseline"]
    candidate = results["holdout"].get("candidate")
    cases = cohort["holdout"]["cases"]
    comparison = paired_gain(cases, base["values"], candidate["values"]) if candidate else {}
    interval = comparison.get("day_cluster_bootstrap_95ci")
    gain = comparison.get("gain")
    decision = {"holdout_gain": gain, "day_cluster_bootstrap_95ci": interval,
                "selected_on_dev": selection["selected_on_dev"],
                "promote": bool(selection["selected_on_dev"] == "candidate" and len(cases) >= 100 and interval and interval[0] > 0 and gain > .01
                                and not candidate["errors"] and not candidate["fallbacks"] and candidate["p95_seconds"] < 110),
                "minimum_confirmation_n": 100, "production": "baseline remains deployed; no automatic production mutation",
                "candidate_holdout": "evaluated" if selected else "not run: rejected on development",
                "limitation": "Historical diagnostics can contain model pretraining exposure; Q3 previews were excluded. No official leaderboard improvement is established."}
    rows = ledger()
    compact = {s: {n: {k:v for k,v in r.items() if k != "values"} for n,r in rs.items()} for s,rs in results.items()}
    references = {}
    for split in ("dev", "holdout"):
        sample = cohort[split]["cases"]
        references[split] = {key: score(sample, [c["references"].get(key) for c in sample])
                             for key in sorted({k for c in sample for k in c["references"]})}
    summary = {"results": compact, "decision": decision, "requests": len(rows),
               "cost_usd_upper": sum(r["charged_usd_upper"] for r in rows),
               "reference_scores_same_cohort": references}
    notes = RUN / "execution-notes.json"
    summary["execution_notes"] = json.loads(notes.read_text()) if notes.exists() else {}
    save(RUN / "report.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["download", "prepare", "cycle", "report", "effort-study", "evaluate", "confirm-prepare", "confirm"])
    p.add_argument("--dev", type=int, default=24)
    p.add_argument("--holdout", type=int, default=48)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-calls", type=int, default=145)
    p.add_argument("--max-usd", type=float, default=6)
    p.add_argument("--strategy")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--plan", help="Frozen case-id plan under outputs/research")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    RUN.mkdir(parents=True, exist_ok=True)
    if args.command == "download":
        import os
        with httpx.Client(timeout=120) as client:
            response = client.get("https://api.explainingmarkets.ai/v1/archive", headers={"X-API-Key": os.environ["EM_API_KEY"]})
            response.raise_for_status()
            manifest = response.json()
            DATA.mkdir(parents=True, exist_ok=True)
            for item in manifest["files"]:
                if not item["sealed"]:
                    continue
                path = DATA / f'{item["quarter"]}.jsonl.gz'
                if not path.exists() or path.stat().st_size != item["bytes"]:
                    response = client.get(item["url"])
                    response.raise_for_status()
                    path.write_bytes(response.content)
                print(item["quarter"], item["events"], flush=True)
        save(RUN / "archive-manifest.json", {**manifest, "files": [{k:v for k,v in f.items() if k not in ("url", "url_expires_at")} for f in manifest["files"]]})
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "report":
        report()
    elif args.command == "effort-study":
        effort_study(args)
    elif args.command == "confirm-prepare":
        prepare_confirmation()
    elif args.command == "confirm":
        confirmation(args)
    elif args.command == "evaluate":
        if not args.strategy:
            p.error("evaluate requires --strategy")
        cases = json.loads((RUN / "cohort.json").read_text())[args.split]["cases"]
        if args.plan:
            by_id = {c["event_id"]: c for c in cases}
            case_ids = json.loads((RUN / args.plan).read_text())["case_ids"]
            cases = [by_id[key] for key in case_ids]
        evaluate(args.split, args.strategy, Budget(args.max_calls, args.max_usd), args.workers, cases)
    else:
        import os
        assert os.environ["DEEPSEEK_MODEL"] == "deepseek-v4-pro"
        assert os.environ["DEEPSEEK_REASONING_EFFORT"] == "max"
        assert os.environ["DEEPSEEK_MAX_TOKENS"] == "8192"
        budget = Budget(args.max_calls, args.max_usd)
        evaluate("dev", "baseline", budget, args.workers)
        propose(budget)
        evaluate("dev", "candidate", budget, args.workers)
        # Freeze the development decision before opening confirmation results.
        b, c = summarize("dev", "baseline"), summarize("dev", "candidate")
        save(RUN / "selection.json", {"selected_on_dev": "candidate" if c["delta_r_squared"] is not None and b["delta_r_squared"] is not None and c["delta_r_squared"] > b["delta_r_squared"] else "baseline", "candidate_frozen_before_holdout": True})
        evaluate("holdout", "baseline", budget, args.workers)
        if json.loads((RUN / "selection.json").read_text())["selected_on_dev"] == "candidate":
            evaluate("holdout", "candidate", budget, args.workers)
        report()


if __name__ == "__main__":
    main()
