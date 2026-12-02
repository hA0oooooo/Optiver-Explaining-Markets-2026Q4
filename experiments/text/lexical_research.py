"""Time-split, no-API baseline research; freeze Q2 selection before Q3 scoring."""
import argparse
from datetime import datetime, timezone
import gzip
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from explaining_markets.lexical import export_model, facts_text, load_model, predict_text
from explaining_markets.scoring import ols_fit

DIRECTORY = research.RUN / "lexical-v1"
REFRESH = research.RUN / "lexical-q3-refit-v1"


def targets(cases, target):
    y = np.array([c["y"] for c in cases])
    if target == "return_rank":
        return y
    fit = ols_fit([(c["surprise_pct"], c["y"]) for c in cases])
    return y - fit.alpha - fit.beta * np.array([c["surprise_pct"] for c in cases])


def prepare():
    path = DIRECTORY / "spec.json"
    if path.exists():
        raise FileExistsError("Lexical protocol already frozen")
    research.save(path, {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train": ["2025Q4", "2026Q1"], "development": "2026Q2", "validation": "2026Q3",
        "input": "earnings-call-facts only; no ticker, preview, labels or reference predictions",
        "vectorizer": {"ngram_range": [1, 2], "min_df": 3, "max_features": 60000,
                       "sublinear_tf": True},
        "candidates": [{"target": t, "alpha": a} for t in ("return_rank", "surprise_residual")
                       for a in (1., 10., 100.)],
        "selection": "maximum Q2 official delta R2; ties choose first listed; no Q3 tuning",
        "final_fit": "freeze selected config, refit on 2025Q4+2026Q1+2026Q2, validate Q3 once",
        "fallback_gate": {"minimum_n": 100, "minimum_delta_r_squared": .01,
                          "ci_lower_above": 0, "coverage": 1.},
        "limitations": "Historical retrospective archive, not prospective or fully blind; Q3 reference scores and other model subsets were previously viewed. This model is a service-failure fallback, not a claim of improvement over Pro.",
    })


def run():
    if (DIRECTORY / "report.json").exists():
        raise FileExistsError("Validation already completed; do not tune Q3")
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    train_sets = [research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train = [c for cases in train_sets for c in cases]
    development = research.period_cases(research.read_archive(spec["development"]))
    texts = [facts_text(c["bundle"]) for c in train]
    dev_texts = [facts_text(c["bundle"]) for c in development]
    params = {**spec["vectorizer"], "ngram_range": tuple(spec["vectorizer"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(texts)
    dev_features = vectorizer.transform(dev_texts)
    screens = []
    for config in spec["candidates"]:
        target = np.concatenate([targets(cases, config["target"]) for cases in train_sets])
        regressor = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6)
        regressor.fit(features, target)
        offset = .5 if config["target"] == "surprise_residual" else 0.
        values = np.clip(regressor.predict(dev_features) + offset, 0., 1.).tolist()
        values = [v if text.strip() else .5 for v, text in zip(values, dev_texts)]
        screens.append({"config": config, **research.score(development, values)})
    selected = max(screens, key=lambda x: x["delta_r_squared"])["config"]
    selection = {"config": selected, "development_scores": screens,
                 "frozen_at": datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY / "selection.json", selection)

    final_sets = train_sets + [development]
    final_cases = train + development
    final_texts = texts + dev_texts
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(final_texts)
    target = np.concatenate([targets(cases, selected["target"]) for cases in final_sets])
    regressor = Ridge(alpha=selected["alpha"], solver="lsqr", tol=1e-6).fit(features, target)
    offset = .5 if selected["target"] == "surprise_residual" else 0.
    model = export_model(vectorizer, regressor, offset, {
        "name": "lexical-v1", "selected": selected, "train_quarters": spec["train"] + [spec["development"]],
        "train_n": len(final_cases), "created_at": datetime.now(timezone.utc).isoformat(),
        "latest_training_event": max(c["event_datetime"] for c in final_cases),
    })
    with gzip.open(DIRECTORY / "model.json.gz", "wt") as f:
        json.dump(model, f)
    model = load_model(DIRECTORY / "model.json.gz")
    validation = research.period_cases(research.read_archive(spec["validation"]))
    val_texts = [facts_text(c["bundle"]) for c in validation]
    values = [predict_text(model, text) for text in val_texts]
    expected = np.clip(regressor.predict(vectorizer.transform(val_texts)) + offset, 0., 1.)
    error = max(abs(p - e) for p, e, text in zip(values, expected, val_texts) if text.strip())
    assert error < 1e-10, "Exported runtime differs from training implementation"
    scored = research.score(validation, values)
    interval = research.paired_gain(validation, [.5] * len(validation), values)
    gate = spec["fallback_gate"]
    passed = (scored["n"] >= gate["minimum_n"] and scored["coverage"] == len(validation)
              and scored["delta_r_squared"] >= gate["minimum_delta_r_squared"]
              and interval["day_cluster_bootstrap_95ci"][0] > gate["ci_lower_above"])
    report = {"selection": selection, "train_n": len(final_cases), "features": len(model["features"]),
              "validation_quarter": spec["validation"], "score": scored, "vs_neutral": interval,
              "runtime_roundtrip_max_error": error, "fallback_gate_passed": passed,
              "zero_facts": sum(not text.strip() for text in val_texts),
              "clipped": sum(v in (0., 1.) for v in values), "values": values,
              "cases": [{"event_id": c["event_id"], "ticker": c["ticker"]} for c in validation],
              "limitations": spec["limitations"]}
    research.save(DIRECTORY / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("selection", "values", "cases")}))


def refresh_prepare():
    if (REFRESH/"spec.json").exists():
        raise FileExistsError("Q3 refit protocol already frozen")
    original=json.loads((DIRECTORY/"spec.json").read_text())
    selected=json.loads((DIRECTORY/"selection.json").read_text())["config"]
    audit=json.loads((research.RUN/"q4-contest-audit/spec.json").read_text())
    research.save(REFRESH/"spec.json",{
        "created_at":datetime.now(timezone.utc).isoformat(),"train":["2025Q4","2026Q1","2026Q2","2026Q3"],
        "config":selected,"vectorizer":original["vectorizer"],"parameter_search":False,
        "audit_snapshot":audit["snapshot"],"event_window":audit["event_window"],
        "baseline_report":"q4-contest-audit/report.json","shadow_admission_minimum_gain":.005,
        "production_gate":{"minimum_new_prospective_cases":100,"minimum_gain":.01,"ci_lower_above":0,"coverage":1.},
        "limitations":"Early Q4 outcomes and baseline scores were already viewed. The current retrospective sample is a screen only; production promotion requires a new prospective cohort after model freeze, not enlarging these same viewed events to 100.",
    })


def refresh_run():
    if (REFRESH/"report.json").exists():
        raise FileExistsError("Q3 refit already completed")
    spec=json.loads((REFRESH/"spec.json").read_text())
    sets=[research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train=[c for cases in sets for c in cases]
    texts=[facts_text(c["bundle"]) for c in train]
    params={**spec["vectorizer"],"ngram_range":tuple(spec["vectorizer"]["ngram_range"])}
    vectorizer=TfidfVectorizer(**params)
    features=vectorizer.fit_transform(texts)
    config=spec["config"]
    target=np.concatenate([targets(cases,config["target"]) for cases in sets])
    regressor=Ridge(alpha=config["alpha"],solver="lsqr",tol=1e-6).fit(features,target)
    offset=.5 if config["target"]=="surprise_residual" else 0.
    model=export_model(vectorizer,regressor,offset,{
        "name":"lexical-q3-refit-v1","selected":config,"train_quarters":spec["train"],"train_n":len(train),
        "created_at":datetime.now(timezone.utc).isoformat(),"latest_training_event":max(c["event_datetime"] for c in train)})
    with gzip.open(REFRESH/"model.json.gz","wt") as f:json.dump(model,f)
    model=load_model(REFRESH/"model.json.gz")
    with gzip.open(research.ROOT/spec["audit_snapshot"],"rt") as f:records=[json.loads(line) for line in f]
    window=spec["event_window"]
    records=[r for r in records if window["start"]<=r["event_datetime"][:10]<=window["end_inclusive"]]
    cases=research.period_cases(records)
    assert not ({(c["event_id"],c["ticker"]) for c in train}&{(c["event_id"],c["ticker"]) for c in cases})
    audit_texts=[facts_text(c["bundle"]) for c in cases]
    values=[predict_text(model,text) for text in audit_texts]
    expected=np.clip(regressor.predict(vectorizer.transform(audit_texts))+offset,0.,1.)
    error=max(abs(a-b) for a,b,text in zip(values,expected,audit_texts) if text.strip())
    assert error<1e-10
    baseline=json.loads((research.RUN/spec["baseline_report"]).read_text())
    by_id={(c["event_id"],c["ticker"]):p for c,p in zip(baseline["cases"],baseline["values"])}
    assert len(by_id)==len(cases)
    previous=[by_id[(c["event_id"],c["ticker"])] for c in cases]
    paired=research.paired_gain(cases,previous,values)
    admitted=paired["gain"]>=spec["shadow_admission_minimum_gain"]
    report={"state":"shadow_candidate_ready" if admitted else "rejected_retrospective_screen",
            "train_n":len(train),"config":config,"score":research.score(cases,values),
            "baseline_score":research.score(cases,previous),"paired":paired,
            "shadow_admission_passed":admitted,"production_promotion":False,
            "runtime_roundtrip_max_error":error,"values":values,
            "cases":[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in cases],
            "limitations":spec["limitations"]}
    research.save(REFRESH/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("values","cases")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "refresh-prepare", "refresh"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action=="run":
        run()
    elif args.action=="refresh-prepare":
        refresh_prepare()
    else:
        refresh_run()
