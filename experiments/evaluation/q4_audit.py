"""One frozen retrospective audit of the deployed model on the early Q4 archive."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import os

from dotenv import load_dotenv
import httpx

from experiments import research
from explaining_markets.lexical import facts_text, load_model, predict_text

DIRECTORY = research.RUN / "q4-first-audit"
CONTEST = research.RUN / "q4-contest-audit"


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("Early-Q4 audit already frozen")
    with httpx.Client(timeout=60) as client:
        response = client.get("https://api.explainingmarkets.ai/v1/archive", headers={"X-API-Key":os.environ["EM_API_KEY"]})
        response.raise_for_status()
        manifest = response.json()
        source = next(f for f in manifest["files"] if f["quarter"]=="2026Q4")
        model = load_model(research.ROOT/"assets/lexical-v1.json.gz")
        model_path = research.RUN/model["metadata"]["name"]/"model.json.gz"
        assert model_path.read_bytes()==(research.ROOT/"assets/lexical-v1.json.gz").read_bytes()
        stamp = datetime.fromisoformat(source["built_at"]).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snapshot = research.ROOT/"data/snapshots"/f"2026Q4-{stamp}.jsonl.gz"
        spec = {
            "created_at":datetime.now(timezone.utc).isoformat(),
            "source":{k:source[k] for k in ("quarter","key","events","bytes","sealed","built_at","event_datetime_min","event_datetime_max")},
            "snapshot":str(snapshot.relative_to(research.ROOT)),
            "model_path":str(model_path.relative_to(research.ROOT)), "model_metadata":model["metadata"],
            "selection":"Currently deployed lexical-v1 only; no rejected alternatives and no parameter search",
            "protocol":"All scorable assets in this immutable early-Q4 snapshot; facts only; surprise and return ranks use the captured realized cohort",
            "limitations":"Past events replayed after outcomes; no prospective prediction or official entry score. Unsealed partial-quarter ranks can change; subsequent tuning cannot call this untouched validation.",
        }
        research.save(DIRECTORY/"spec.json",spec)
        try:
            downloaded = client.get(source["url"])
            assert downloaded.status_code==200,f"Archive download HTTP {downloaded.status_code}"
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Archive download transport: {type(exc).__name__}") from None
        assert len(downloaded.content)==source["bytes"]
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(downloaded.content)
    print(json.dumps({"snapshot":spec["snapshot"],"source":spec["source"],"model":model["metadata"]["name"]}))


def prepare_contest():
    if (CONTEST/"spec.json").exists():
        raise FileExistsError("Contest audit already frozen")
    original=json.loads((DIRECTORY/"spec.json").read_text())
    research.save(CONTEST/"spec.json",{
        **original,"created_at":datetime.now(timezone.utc).isoformat(),"scope":"2026Q4-CONTEST",
        "event_window":{"start":"2026-10-12","end_inclusive":"2026-12-15","field":"event_datetime UTC calendar date"},
        "window_source":"https://explainingmarkets.ai/contest-rules",
        "protocol":"Filter original events to contest dates before computing outcome and surprise percentile ranks; same frozen deployed model, no parameter search",
        "limitations":original["limitations"]+" Full-quarter audit was viewed first; contest subset is an audit, not a new untouched validation.",
    })


def run(directory=DIRECTORY):
    if (directory/"report.json").exists():
        raise FileExistsError("Early-Q4 audit already completed; preserve it")
    spec = json.loads((directory/"spec.json").read_text())
    with gzip.open(research.ROOT/spec["snapshot"],"rt") as f:
        records = [json.loads(line) for line in f]
    assert len(records)==spec["source"]["events"]
    source_n=len(records)
    if "event_window" in spec:
        window=spec["event_window"]
        records=[r for r in records if window["start"]<=r["event_datetime"][:10]<=window["end_inclusive"]]
    cases = research.period_cases(records)
    assert all(c["event_datetime"]<=spec["source"]["built_at"] for c in cases)
    model = load_model(research.ROOT/spec["model_path"])
    assert model["metadata"]==spec["model_metadata"]
    predictions = [predict_text(model,facts_text(c["bundle"])) for c in cases]
    references = {key:research.score(cases,[c["references"].get(key) for c in cases])
                  for key in sorted({key for c in cases for key in c["references"]})}
    report = {"model":model["metadata"]["name"],"source":spec["source"],"source_raw_events":source_n,"raw_events":len(records),
              "scope":spec.get("scope","2026Q4 full-quarter snapshot"),"event_window":spec.get("event_window"),
              "score":research.score(cases,predictions),
              "vs_neutral":research.paired_gain(cases,[.5]*len(cases),predictions),
              "archive_references":references,"zero_facts":sum(not facts_text(c["bundle"]).strip() for c in cases),
              "model_api_calls":0,"official_entry_score":False,"prospective_predictions":0,
              "values":predictions,"cases":[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in cases],
              "limitations":spec["limitations"]}
    research.save(directory/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("values","cases")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run","contest-prepare","contest-run"])
    args=parser.parse_args()
    load_dotenv(research.ROOT/".env")
    if args.action=="prepare":prepare()
    elif args.action=="run":run()
    elif args.action=="contest-prepare":prepare_contest()
    else:run(CONTEST)
