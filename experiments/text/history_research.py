"""Test a jointly learned text and prior-quarter earnings-surprise predictor."""
import argparse
from datetime import datetime, timezone
import gzip
import json

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from experiments.text.lexical_research import targets
from explaining_markets.earnings_history import previous_surprise
from explaining_markets.lexical import export_model, facts_text, load_model, predict_text

DIRECTORY = research.RUN / "lexical-history-v1"


def history_index(quarters):
    index = {}
    for quarter in quarters:
        year, number = int(quarter[:4]), int(quarter[-1])
        end = datetime(year+1 if number==4 else year, 1 if number==4 else number*3+1, 1, tzinfo=timezone.utc).isoformat()
        for case in research.period_cases(research.read_archive(quarter)):
            row = {k: case[k] for k in ("event_id", "event_datetime", "surprise_pct")}
            row["quarter_end"] = end
            index.setdefault(case["ticker"], []).append(row)
    return index


def augment(features, cases, index, scale):
    history = np.array([previous_surprise(index,c["ticker"],c["knowledge_cutoff"])[0] for c in cases])
    return hstack([features, csr_matrix((history*scale).reshape(-1,1))],format="csr")


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("History protocol already frozen")
    original = json.loads((research.RUN / "lexical-v1/spec.json").read_text())
    baseline = json.loads((research.RUN / "lexical-v1/selection.json").read_text())
    baseline_dev = next(x["delta_r_squared"] for x in baseline["development_scores"] if x["config"]==baseline["config"])
    research.save(DIRECTORY / "spec.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train": original["train"], "development": original["development"], "validation": original["validation"],
        "vectorizer": original["vectorizer"], "text_config": baseline["config"], "history_scales": [.1, 1., 10.],
        "history_rule": "Same ticker, latest event at least 14 days before cutoff, calendar quarter must have ended before cutoff; missing=0 centered at 0.5",
        "history_sources": original["train"] + [original["development"]],
        "baseline": {"name": "lexical-v1", "development_delta_r_squared": baseline_dev, "validation_report": "lexical-v1/report.json"},
        "development_gate": {"minimum_gain": .005},
        "promotion_gate": {"minimum_n": 100, "minimum_gain": .01, "ci_lower_above": 0, "coverage": 1.},
        "selection": "Best Q2 official delta R2, then freeze scale and refit through Q2; Q3 once without further tuning",
        "limitations": "Retrospective archive, not pristine Q3 holdout; historical first-publication/revision not attested. Production must use an actually available snapshot before cutoff. This is not Pro or official Q4 evidence.",
    })


def run():
    if (DIRECTORY / "report.json").exists():
        raise FileExistsError("History study already completed")
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    index = history_index(spec["history_sources"])
    train_sets = [research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train = [c for cases in train_sets for c in cases]
    dev = research.period_cases(research.read_archive(spec["development"]))
    train_texts = [facts_text(c["bundle"]) for c in train]
    dev_texts = [facts_text(c["bundle"]) for c in dev]
    params = {**spec["vectorizer"], "ngram_range": tuple(spec["vectorizer"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(train_texts)
    dev_features = vectorizer.transform(dev_texts)
    config = spec["text_config"]
    target = np.concatenate([targets(cases,config["target"]) for cases in train_sets])
    offset = .5 if config["target"]=="surprise_residual" else 0.
    screens = []
    for scale in spec["history_scales"]:
        regressor = Ridge(alpha=config["alpha"],solver="lsqr",tol=1e-6).fit(augment(features,train,index,scale),target)
        predictions = np.clip(regressor.predict(augment(dev_features,dev,index,scale))+offset,0.,1.).tolist()
        predictions = [p if text.strip() else .5 for p,text in zip(predictions,dev_texts)]
        screens.append({"history_scale":scale,**research.score(dev,predictions)})
    best = max(screens,key=lambda x:x["delta_r_squared"])
    scale = best["history_scale"]
    passed = best["delta_r_squared"]-spec["baseline"]["development_delta_r_squared"]>=spec["development_gate"]["minimum_gain"]
    selection = {"history_scale":scale,"development_scores":screens,"development_gate_passed":passed,
                 "frozen_at":datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY/"selection.json",selection)
    if not passed:
        research.save(DIRECTORY/"report.json",{"state":"rejected_development","selection":selection,"validation_accessed":False})
        print(json.dumps({"state":"rejected_development","best":best}))
        return

    final_cases = train+dev
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(train_texts+dev_texts)
    target = np.concatenate([targets(cases,config["target"]) for cases in train_sets+[dev]])
    regressor = Ridge(alpha=config["alpha"],solver="lsqr",tol=1e-6).fit(augment(features,final_cases,index,scale),target)
    model = export_model(vectorizer,regressor,offset,{
        "name":"lexical-history-v1","text_config":config,"history_scale":scale,"train_n":len(final_cases),
        "train_quarters":spec["train"]+[spec["development"]],"created_at":datetime.now(timezone.utc).isoformat(),
        "latest_training_event":max(c["event_datetime"] for c in final_cases)})
    model["history_coefficient"] = float(regressor.coef_[-1]*scale)
    with gzip.open(DIRECTORY/"model.json.gz","wt") as f:json.dump(model,f)
    model = load_model(DIRECTORY/"model.json.gz")
    validation = research.period_cases(research.read_archive(spec["validation"]))
    assert not ({(c["event_id"],c["ticker"]) for c in final_cases}&{(c["event_id"],c["ticker"]) for c in validation})
    texts = [facts_text(c["bundle"]) for c in validation]
    history = [previous_surprise(index,c["ticker"],c["knowledge_cutoff"]) for c in validation]
    predictions = [predict_text(model,text,history_value=h[0]) for text,h in zip(texts,history)]
    expected = np.clip(regressor.predict(augment(vectorizer.transform(texts),validation,index,scale))+offset,0.,1.)
    error = max(abs(p-e) for p,e,text in zip(predictions,expected,texts) if text.strip())
    assert error<1e-10
    baseline_report = json.loads((research.RUN/spec["baseline"]["validation_report"]).read_text())
    baseline = {(c["event_id"],c["ticker"]):p for c,p in zip(baseline_report["cases"],baseline_report["values"])}
    baseline_values = [baseline[(c["event_id"],c["ticker"])] for c in validation]
    assert len(baseline)==len(validation)
    scored = research.score(validation,predictions)
    paired = research.paired_gain(validation,baseline_values,predictions)
    gate = spec["promotion_gate"]
    passed = (scored["n"]>=gate["minimum_n"] and scored["coverage"]==len(validation)
              and paired["gain"]>=gate["minimum_gain"] and paired["day_cluster_bootstrap_95ci"][0]>gate["ci_lower_above"])
    report = {"state":"validated","selection":selection,"score":scored,"paired":paired,"promotion_gate_passed":passed,
              "runtime_roundtrip_max_error":error,"history_coverage":sum(h[1] is not None for h in history),
              "history_coefficient":model["history_coefficient"],
              "without_history":research.score(validation,[predict_text(model,text) for text in texts]),
              "values":predictions,"cases":[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in validation],
              "limitations":spec["limitations"]}
    research.save(DIRECTORY/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("selection","values","cases")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run"])
    args=parser.parse_args()
    prepare() if args.action=="prepare" else run()
