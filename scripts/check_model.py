"""Verify the deployed model on one historical case, without a competition POST."""
import argparse
import json
import os
from pathlib import Path
import time
import sys
from uuid import uuid4

from dotenv import load_dotenv
import httpx
import modal

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from experiments import research
from experiments.llm import cloud_research
load_dotenv(root / ".env")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--event-id")
parser.add_argument("--strategy")
parser.add_argument("--predictor", choices=["deepseek", "lexical", "current", "budget", "evidence"], default="deepseek")
args = parser.parse_args()
if args.event_id:
    cases = json.loads((root / "outputs/research/confirmation.json").read_text())["cases"]
    case = next(c for c in cases if c["event_id"] == args.event_id)
else:
    case = json.loads((root / "outputs/research/cohort.json").read_text())["dev"]["cases"][0]
payload = {"summary": case["bundle"], "ticker": case["ticker"], "event_type": case["event_type"]}
payload["predictor"] = args.predictor
if args.strategy:
    sys.path.insert(0, str(root))
    from experiments.research import BOUNDARY
    strategy = json.loads((root / f"outputs/research/strategies/{args.strategy}.json").read_text())
    payload["system_prompt"] = strategy["system_prompt"] + BOUNDARY
probes = modal.Dict.from_name("em-model-probes", create_if_missing=True)
probe_id = str(uuid4())
suffix = f"-{args.event_id}" if args.event_id else ""
release = {"deepseek":"deepseek-initial","budget":"spending-guard","current":"current-predictor","evidence":"prospective-evidence"}.get(args.predictor,"lexical-v1")
request_path = root / f"outputs/releases/{release}/cloud-probe-request{suffix}.json"
request_path.parent.mkdir(parents=True, exist_ok=True)
paid=args.predictor=="deepseek" or (args.predictor=="current" and os.environ.get("EM_PREDICTOR","llm")=="llm")
recovered=False
if paid:
    policy=json.loads((research.RUN/'spending-policy.json').read_text())['research']
    budget=research.Budget(policy['max_calls_cumulative'],policy['max_usd_cumulative'])
    previous=json.loads(request_path.read_text()) if request_path.exists() else {}
    latest={r['request_id']:r for r in research.ledger()}
    if previous.get('row') and latest[previous['row']['request_id']]['status']=='pending':
        row=previous['row'];probe_id=previous['probe_id'];recovered=True
    else:
        factor=cloud_research.price_factor()
        bound=research.request_bound(payload.get('system_prompt',research.SYSTEM_PROMPT)+research.format_materials(case['bundle']),
                                     int(os.environ.get('DEEPSEEK_MAX_TOKENS','8192')),factor)
        row={'key':'native-probe:'+probe_id,'split':'native_probe','event_id':case['event_id'],'ticker':case['ticker'],
             'price_factor':factor,'reserved_usd_upper':bound}
        budget.reserve(row,bound)
if not recovered:
    request_path.write_text(json.dumps({"probe_id":probe_id,"event_id":case["event_id"],**({'row':row} if paid else {})},indent=2))
    claimed = probes.put("pending", {"probe_id": probe_id, **payload}, skip_if_exists=True)
    if not claimed and paid:
        cloud_research.settle(budget,row,{'status':'not_started','started':False})
    assert claimed, "A model probe is already queued"
    response = httpx.post("https://api.explainingmarkets.ai/v1/webhook/test",
                          headers={"X-API-Key": os.environ["EM_API_KEY"]}, timeout=20)
    response.raise_for_status()
    print("Historical model probe queued through the signed TEST route", flush=True)
deadline = time.monotonic() + 160
while time.monotonic() < deadline:
    result = probes.get(probe_id, None)
    if result:
        if paid:
            cloud_research.settle(budget,row,{**result,'prediction':result.get('predicted_percentile'),'started':True},recovered=recovered)
        destination = root / f"outputs/releases/{release}/cloud-probe{suffix}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        assert result["status"] == "ok", "Cloud model probe failed"
        if args.predictor=="budget":
            assert result.get('budget_rpc_checked') and result.get('api_calls')==0
        if args.predictor=="evidence":
            assert result.get('journal_roundtrip_checked') and result.get('api_calls')==0
        assert 0 <= result["predicted_percentile"] <= 1 and not result["fallback"]
        break
    time.sleep(3)
else:
    raise TimeoutError("Cloud probe has not returned; inspect Modal logs before retrying")
