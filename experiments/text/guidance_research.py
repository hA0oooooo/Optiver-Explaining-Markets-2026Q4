"""No-API, frozen guidance-direction and numeric-midpoint ablation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from experiments.text.lexical_research import targets
from explaining_markets.guidance import FEATURE_NAMES, guidance_features
from explaining_markets.lexical import facts_text

DIRECTORY = research.RUN / "lexical-guidance-v1"
PARSER = research.ROOT / "src/explaining_markets/guidance.py"


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("Guidance protocol already frozen")
    original = json.loads((research.RUN / "lexical-v1/spec.json").read_text())
    selection = json.loads((research.RUN / "lexical-v1/selection.json").read_text())
    baseline = next(x for x in selection["development_scores"] if x["config"] == selection["config"])
    research.save(DIRECTORY / "spec.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Explicit forward-guidance revisions, especially comparable midpoint changes, add information beyond word features and current earnings surprise",
        "train": original["train"], "development": original["development"], "validation": original["validation"],
        "word_vectorizer": original["vectorizer"], "text_config": selection["config"],
        "feature_names": FEATURE_NAMES, "guidance_scales": [.1, 1., 10.],
        "preprocessing": "Per-feature training-only standard deviation, no centering, zero-variance scale=1; same transform at prediction time",
        "parser": "parser.py copied before model fitting; reject source changes; trained only after parser tests and label-free old-quarter audit",
        "numerical_rule": "Explicit new/old ranges, compatible units, one recognized metric, direction consistent with midpoint change; missing=0 with separate presence flags",
        "input": "Only earnings-call-facts; no ticker, preview, outcomes, surprise or reference predictions in features",
        "baseline_development_score": baseline["delta_r_squared"],
        "selection": "Maximum full-Q2 official delta R2; freeze selected scale before any candidate Q3 scoring",
        "development_gate": {"minimum_gain": .005},
        "temporal_gate": {"minimum_n": 100, "minimum_gain": .01, "ci_lower_above": 0, "coverage": 1.},
        "production_gate": "No automatic deployment; portable model and at least 100 new prospective events after model freeze required",
        "model_api_calls": 0,
        "limitations": "Q2 has been reused for prior exploratory experiments; Q3 baseline/other-model scores were viewed. Historical temporal validation is not an untouched blind test or official Q4 improvement. Conservative regex features miss many revisions and do not infer absent consensus.",
    })
    shutil.copyfile(PARSER, DIRECTORY / "parser.py")


def numeric(cases):
    return np.array([[features[name] for name in FEATURE_NAMES]
                     for features in (guidance_features(case["bundle"]) for case in cases)])


def augment(text_features, numeric_features, std, scale):
    return hstack([text_features, csr_matrix(numeric_features / std * scale)], format="csr")


def predictions(regressor, features, texts):
    values = np.clip(regressor.predict(features) + .5, 0., 1.).tolist()
    return [value if text.strip() else .5 for value, text in zip(values, texts)]


def run():
    if (DIRECTORY / "report.json").exists():
        raise FileExistsError("Guidance experiment already completed")
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    assert PARSER.read_bytes() == (DIRECTORY / "parser.py").read_bytes(), "Preserve the frozen parser"
    assert spec["feature_names"] == FEATURE_NAMES and spec["text_config"]["target"] == "surprise_residual"
    train_sets = [research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train = [case for cases in train_sets for case in cases]
    dev = research.period_cases(research.read_archive(spec["development"]))
    assert not ({(c["event_id"],c["ticker"]) for c in train} & {(c["event_id"],c["ticker"]) for c in dev})
    texts, dev_texts = [[facts_text(c["bundle"]) for c in cases] for cases in (train, dev)]
    params = {**spec["word_vectorizer"], "ngram_range": tuple(spec["word_vectorizer"]["ngram_range"])}
    word = TfidfVectorizer(**params)
    features, dev_features = word.fit_transform(texts), None
    dev_features = word.transform(dev_texts)
    target = np.concatenate([targets(cases, spec["text_config"]["target"]) for cases in train_sets])
    config = spec["text_config"]
    control = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6).fit(features, target)
    control_score = research.score(dev, predictions(control, dev_features, dev_texts))
    assert abs(control_score["delta_r_squared"]-spec["baseline_development_score"])<1e-10
    train_numeric, dev_numeric = numeric(train), numeric(dev)
    std = np.std(train_numeric, axis=0)
    std[std==0] = 1.
    screens = []
    for scale in spec["guidance_scales"]:
        regressor = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6).fit(augment(features, train_numeric, std, scale), target)
        values = predictions(regressor, augment(dev_features, dev_numeric, std, scale), dev_texts)
        screens.append({"scale": scale, **research.score(dev, values),
                        "guidance_coefficients": dict(zip(FEATURE_NAMES, (regressor.coef_[-len(FEATURE_NAMES):]/std*scale).tolist()))})
    best = max(screens, key=lambda row: row["delta_r_squared"])
    gain = best["delta_r_squared"]-control_score["delta_r_squared"]
    selection = {"scale": best["scale"], "development_scores": screens, "control_score": control_score,
                 "gain": gain, "development_gate_passed": gain>=spec["development_gate"]["minimum_gain"],
                 "frozen_at": datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY / "selection.json", selection)
    report = {"state": "rejected_development", "selection": selection, "validation_accessed": False,
              "feature_coverage": {name: {feature: int((array[:,i]!=0).sum()) for i,feature in enumerate(FEATURE_NAMES)}
                                   for name,array in [("train",train_numeric),("development",dev_numeric)]},
              "model_api_calls": 0, "production_changed": False, "limitations": spec["limitations"]}
    if selection["development_gate_passed"]:
        final_sets = train_sets + [dev]
        final, final_texts = train+dev, texts+dev_texts
        word = TfidfVectorizer(**params)
        features = word.fit_transform(final_texts)
        final_numeric = np.vstack([train_numeric, dev_numeric])
        std = np.std(final_numeric, axis=0)
        std[std==0] = 1.
        target = np.concatenate([targets(cases, config["target"]) for cases in final_sets])
        regressor = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6).fit(augment(features, final_numeric, std, best["scale"]), target)
        joblib.dump({"word":word, "regressor":regressor, "std":std, "scale":best["scale"], "feature_names":FEATURE_NAMES,
                     "metadata":{"name":"lexical-guidance-v1", "train_n":len(final),
                                 "latest_training_event":max(c["event_datetime"] for c in final)}},
                    DIRECTORY / "research-model.joblib.gz", compress=3)
        validation = research.period_cases(research.read_archive(spec["validation"]))
        assert not ({(c["event_id"],c["ticker"]) for c in final} & {(c["event_id"],c["ticker"]) for c in validation})
        val_texts = [facts_text(c["bundle"]) for c in validation]
        values = predictions(regressor, augment(word.transform(val_texts), numeric(validation), std, best["scale"]), val_texts)
        baseline = json.loads((research.RUN / "lexical-v1/report.json").read_text())
        by_id = {(c["event_id"],c["ticker"]):p for c,p in zip(baseline["cases"],baseline["values"])}
        assert len(by_id)==len(validation)
        previous = [by_id[(c["event_id"],c["ticker"])] for c in validation]
        paired = research.paired_gain(validation, previous, values)
        scored, gate = research.score(validation,values), spec["temporal_gate"]
        passed = (scored["n"]>=gate["minimum_n"] and scored["coverage"]==len(validation)
                  and paired["gain"]>=gate["minimum_gain"] and paired["day_cluster_bootstrap_95ci"][0]>gate["ci_lower_above"])
        report.update(state="ready_for_prospective" if passed else "rejected_temporal_validation", validation_accessed=True,
                      score=scored, baseline_score=research.score(validation,previous), paired=paired,
                      temporal_gate_passed=passed, train_n=len(final), values=values,
                      cases=[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in validation])
    research.save(DIRECTORY / "report.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("selection","feature_coverage","values","cases")}))
    print(json.dumps({"best_development":{k:v for k,v in best.items() if k!='guidance_coefficients'},"gain":gain}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","run"])
    args = parser.parse_args()
    prepare() if args.action=="prepare" else run()
