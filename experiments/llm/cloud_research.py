"""Run the frozen paired confirmation in small, accounted Modal Sandbox batches."""
import argparse
from datetime import datetime, timezone
import json
import math
import os

from dotenv import load_dotenv
import modal

from experiments import research
from explaining_markets.research_costs import price_factor

DIRECTORY = research.RUN / "cloud-confirmation"


def prepare():
    path = DIRECTORY / "spec.json"
    if path.exists():
        raise FileExistsError("Cloud confirmation is already frozen")
    original = json.loads((research.RUN / "confirmation.json").read_text())
    strategies = {}
    for arm, old in original["strategies"].items():
        strategy = {**old, "name": f"cloud-{arm}-v4", "protocol": 4, "transport": "modal-sandbox"}
        strategies[arm] = strategy
        research.save(research.RUN / f'strategies/{strategy["name"]}.json', strategy)
    spec = {**original, "created_at": datetime.now(timezone.utc).isoformat(), "strategies": strategies,
            "replaces": "Invalidated local transport run; all paired cloud predictions are fresh",
            "not_before": "2026-10-22T10:00:00+00:00", "batch_size": 8, "pilot_requests": 4,
            "sandbox_timeout_seconds": 240, "transport_stop": "Three APIConnectionError results in one batch",
            "budget": {"max_calls_cumulative": 500, "max_usd_cumulative": 6},
            "pricing": {"verified_date": "2026-10-22", "source": "https://api-docs.deepseek.com/quick_start/pricing/",
                        "policy": "Existing reservations unchanged; new calls use uncached Pro rates for their quoted UTC window"}}
    research.save(path, spec)
    print(json.dumps({"n": len(spec["cases"]), "same_cases_and_gate": True, "budget": spec["budget"]}))


def model_job(case, strategy, row):
    """Only the model's permitted inputs cross into the inference container."""
    return {"request_id": row["request_id"], "bundle": case["bundle"], "ticker": case["ticker"],
            "event_type": case["event_type"], "system_prompt": strategy["system_prompt"] + research.BOUNDARY,
            "config": research.strategy_config(strategy)}


def coverage_feasible(spec, rows):
    candidate = [rows.get(research.cache_key(c,spec["strategies"]["candidate"]),{}) for c in spec["cases"]]
    baseline = [rows.get(research.cache_key(c,spec["strategies"]["baseline"]),{}) for c in spec["cases"]]
    maximum = len(candidate)-sum(r.get("status")=="error" for r in candidate)
    required = max(math.ceil(len(candidate)*spec["gate"]["minimum_coverage"]),
                   sum(r.get("status")=="ok" for r in baseline))
    return {"feasible": maximum>=required, "candidate_maximum_coverage": maximum,
            "required_coverage": required}


def settle(budget, row, result, recovered=False):
    row = {**row, **result}
    bound = row["reserved_usd_upper"]
    factor = row["price_factor"]
    if not row.get("started", True):
        row["charged_usd_upper"] = 0.0
    else:
        row["charged_usd_upper"] = research.usd(row["usage"], factor) if row.get("usage") else bound
    if recovered:
        with research.LEDGER_LOCK:
            budget.spent += row["charged_usd_upper"] - bound
            with (research.RUN / "calls.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
    else:
        budget.finish(row, bound)
    return row


def collect(runtime, budget, recovered=False):
    sb = modal.Sandbox.from_id(runtime["sandbox_id"])
    rows = {r["request_id"]: r for r in runtime["rows"]}
    known = {r["request_id"]: r for r in research.ledger()}
    results = []
    for line in sb.stdout:
        result = json.loads(line)
        previous = known[result["request_id"]]
        if previous["status"] == "pending":
            previous = settle(budget, rows[result["request_id"]], result, recovered)
            known[result["request_id"]] = previous
        results.append(previous)
    sb.wait()
    code = sb.returncode
    stderr = sb.stderr.read().replace(os.environ["DEEPSEEK_API_KEY"], "[redacted]")
    research.save(DIRECTORY / f'batch-{runtime["batch"]:03d}-result.json',
                  {"sandbox_id": sb.object_id, "returncode": code, "rows": results, "stderr": stderr[:2000]})
    sb.terminate()
    runtime["returncode"] = code
    runtime["state"] = "complete" if code == 0 and len(results) == len(rows) else "worker_failed"
    if any(r.get("http_status") in (401,402,403) for r in results):
        runtime["state"] = "provider_unavailable"
    elif sum(r.get("error_type") in ("APIConnectionError","RateLimitError") for r in results) >= 3:
        runtime["state"] = "transport_failed"
    research.save(DIRECTORY / "runtime.json", runtime)
    if runtime["state"] != "complete":
        raise RuntimeError(f'Cloud batch stopped: {runtime["state"]}; inspect its recorded Sandbox before rerunning')
    print(f'Cloud batch {runtime["batch"]}: {len(results)} receipts, cumulative model cost upper ${budget.spent:.3f}', flush=True)


def run(pilot=False):
    from explaining_markets.modal_app import image
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    if not pilot and datetime.now(timezone.utc) < datetime.fromisoformat(spec["not_before"]):
        raise RuntimeError("Full confirmation starts at 10:00 UTC to stay within the existing model budget")
    for strategy in spec["strategies"].values():
        assert strategy == json.loads((research.RUN / f'strategies/{strategy["name"]}.json').read_text())
    if not pilot:
        checked = json.loads((DIRECTORY / "pilot.json").read_text())
        assert checked["valid"] == spec["pilot_requests"] and checked["transport_errors"] == 0
    budget = research.Budget(spec["budget"]["max_calls_cumulative"],spec["budget"]["max_usd_cumulative"])
    state = DIRECTORY / "runtime.json"
    if state.exists():
        runtime = json.loads(state.read_text())
        if runtime["state"] == "running":
            collect(runtime, budget, recovered=True)
        elif runtime["state"] != "complete":
            raise RuntimeError("Previous cloud batch failed; preserve it and diagnose before restarting")
    requests = [(case, strategy) for case in spec["cases"] for strategy in spec["strategies"].values()]
    if pilot:
        requests = requests[:spec["pilot_requests"]]
    cached = {r["key"]: r for r in research.ledger() if r.get("status") in ("ok", "error")}
    if not coverage_feasible(spec,cached)["feasible"]:
        raise RuntimeError("Frozen coverage gate is already unreachable; preserve this run")
    todo = [(c,s) for c,s in requests if research.cache_key(c,s) not in cached]
    app = modal.App.lookup("explaining-markets-starter")
    secret = modal.Secret.from_dict({k:os.environ[k] for k in ["DEEPSEEK_API_KEY", "DEEPSEEK_MODEL",
                                                             "DEEPSEEK_REASONING_EFFORT", "DEEPSEEK_MAX_TOKENS"]})
    for offset in range(0, len(todo), spec["batch_size"]):
        batch = 1 + len(list(DIRECTORY.glob("batch-*-input.json")))
        factor = price_factor(horizon_seconds=600)
        jobs, rows, prepared = [], [], []
        for case, strategy in todo[offset:offset+spec["batch_size"]]:
            config = research.strategy_config(strategy)
            text = strategy["system_prompt"] + research.BOUNDARY + research.format_materials(case["bundle"]) + case["ticker"]
            bound = research.request_bound(text, config["max_tokens"], factor)
            row = {"key": research.cache_key(case,strategy), "split": "cloud_confirmation", "strategy": strategy["name"],
                   "event_id": case["event_id"], "ticker": case["ticker"], "config": config,
                   "created_at": datetime.now(timezone.utc).isoformat(), "price_factor": factor,
                   "reserved_usd_upper": bound, "transport": "modal-sandbox"}
            prepared.append((case,strategy,row,bound))
        if (budget.calls+len(prepared)>budget.max_calls
                or budget.spent+budget.reserved+sum(item[3] for item in prepared)>budget.max_usd):
            raise RuntimeError("Remaining budget cannot reserve the next complete cloud batch; no requests were sent")
        for case,strategy,row,bound in prepared:
            budget.reserve(row,bound)
            rows.append(row)
            jobs.append(model_job(case, strategy, row))
        path = DIRECTORY / f"batch-{batch:03d}-input.json"
        research.save(path, {"workers": min(8,len(jobs)), "jobs": jobs})
        cloud_image = image.add_local_file(str(path), "/root/research-jobs.json")
        sb = modal.Sandbox.create("python", "-u", "-m", "explaining_markets.research_cloud", "/root/research-jobs.json",
                                  app=app, image=cloud_image, secrets=[secret], timeout=spec["sandbox_timeout_seconds"],
                                  cpu=.5, memory=512)
        runtime = {"state": "running", "sandbox_id": sb.object_id, "batch": batch, "rows": rows,
                   "coordinator_pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}
        research.save(state, runtime)
        print(f'Cloud batch {batch} started: {sb.object_id}, {len(jobs)} requests', flush=True)
        collect(runtime, budget)
        known = {r["key"]:r for r in research.ledger()}
        feasibility = coverage_feasible(spec,known)
        if not feasibility["feasible"]:
            runtime.update(state="ineligible_coverage",coverage_feasibility=feasibility)
            research.save(state,runtime)
            raise RuntimeError("Frozen coverage gate is no longer reachable; no further batch was sent")
    if pilot:
        rows = {r["key"]:r for r in research.ledger()}
        pilot_rows = [rows[research.cache_key(c,s)] for c,s in requests]
        result = {"n": len(pilot_rows), "valid": sum(r["status"]=="ok" and not r.get("fallback") for r in pilot_rows),
                  "transport_errors": sum(r.get("error_type")=="APIConnectionError" for r in pilot_rows),
                  "cost_usd_upper_cumulative": budget.spent, "quality_not_evaluated": True}
        research.save(DIRECTORY / "pilot.json", result)
        print(json.dumps(result), flush=True)
        return
    report(spec, budget)


def report(spec, budget):
    results = {arm:research.summarize("cloud_confirmation",s["name"],spec["cases"]) for arm,s in spec["strategies"].items()}
    b,c = results["baseline"],results["candidate"]
    comparison = research.paired_gain(spec["cases"],b["values"],c["values"])
    gate=spec["gate"];interval=comparison["day_cluster_bootstrap_95ci"]
    passed=bool(len(spec["cases"]) >= gate["minimum_n"] and comparison["gain"] is not None and comparison["gain"] >= gate["minimum_gain"] and interval
                and interval[0] > gate["ci_lower_above"] and c["coverage"] >= max(b["coverage"],len(spec["cases"])*gate["minimum_coverage"])
                and c["fallbacks"] <= b["fallbacks"] and c["p95_seconds"] < gate["p95_seconds_below"])
    result={"arms":{arm:{k:v for k,v in r.items() if k!="values"} for arm,r in results.items()},
            "comparison":comparison,"eligible_for_promotion":passed,"production_changed":False,
            "requests_cumulative":budget.calls,"cost_usd_upper_cumulative":budget.spent,
            "limitations":spec["limitations"]}
    research.save(DIRECTORY/"report.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","pilot","run"])
    args=parser.parse_args()
    load_dotenv(research.ROOT/".env")
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    if args.command=="prepare":prepare()
    else:run(pilot=args.command=="pilot")
