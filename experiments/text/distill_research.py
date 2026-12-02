"""Distill published archive predictions into a portable facts-only baseline."""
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

DIRECTORY = research.RUN / "lexical-distill-v1"
TEACHERS = {"gemini": ["gemini/ea-explain-contemp-summary"],
            "openai": ["openai/ea-explain-contemp-summary"],
            "mean": ["gemini/ea-explain-contemp-summary", "openai/ea-explain-contemp-summary"]}


def teacher_targets(cases, config):
    values = []
    for case in cases:
        present = [case["references"][key] for key in TEACHERS[config["teacher"]]
                   if isinstance(case["references"].get(key), (int, float))]
        values.append(float(np.mean(present)) if present else np.nan)
    values = np.array(values)
    if config["target"] == "surprise_residual":
        fit = ols_fit([(c["surprise_pct"], float(v)) for c, v in zip(cases, values) if np.isfinite(v)])
        values -= fit.alpha + fit.beta * np.array([c["surprise_pct"] for c in cases])
    return values


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("Distillation protocol already frozen")
    original = json.loads((research.RUN / "lexical-v1/spec.json").read_text())
    baseline = json.loads((research.RUN / "lexical-v1/selection.json").read_text())
    baseline_dev = next(x["delta_r_squared"] for x in baseline["development_scores"] if x["config"] == baseline["config"])
    research.save(DIRECTORY / "spec.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train": original["train"], "development": original["development"], "validation": original["validation"],
        "vectorizer": original["vectorizer"], "teachers": TEACHERS,
        "candidates": [{"teacher": t, "target": target, "alpha": a}
                       for t in TEACHERS for target in ("teacher_rank", "surprise_residual") for a in (1., 10., 100.)],
        "baseline": {"name": "lexical-v1", "development_delta_r_squared": baseline_dev,
                     "validation_report": "lexical-v1/report.json"},
        "selection": "maximum full-Q2 official delta R2; no Q3 hyperparameter tuning",
        "development_gate": {"minimum_gain": .005},
        "promotion_gate": {"minimum_n": 100, "minimum_gain": .01, "ci_lower_above": 0, "coverage": 1.},
        "training_only": "Teacher predictions and surprise enter training targets only; missing teachers are excluded from labeled fitting, not the evaluation denominator",
        "prediction_input": "earnings-call-facts only; no archived outcomes, surprise, reference predictions or preview",
        "limitations": "Retrospective Q3 is already reused across other experiments, not a new untouched holdout. Teacher exact versions and retrospective provenance are incomplete. No claim about Q4 score or Pro superiority.",
    })


def run():
    if (DIRECTORY / "report.json").exists():
        raise FileExistsError("Distillation is completed; preserve the frozen result")
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    assert spec["teachers"] == TEACHERS
    train_sets = [research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train = [c for cases in train_sets for c in cases]
    dev = research.period_cases(research.read_archive(spec["development"]))
    train_texts = [facts_text(c["bundle"]) for c in train]
    dev_texts = [facts_text(c["bundle"]) for c in dev]
    params = {**spec["vectorizer"], "ngram_range": tuple(spec["vectorizer"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(train_texts)
    dev_features = vectorizer.transform(dev_texts)
    screens = []
    for config in spec["candidates"]:
        target = np.concatenate([teacher_targets(cases, config) for cases in train_sets])
        have = np.isfinite(target)
        regressor = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6).fit(features[have], target[have])
        offset = .5 if config["target"] == "surprise_residual" else 0.
        predictions = np.clip(regressor.predict(dev_features) + offset, 0., 1.).tolist()
        predictions = [v if text.strip() else .5 for v, text in zip(predictions, dev_texts)]
        screens.append({"config": config, "labeled_train_n": int(have.sum()), **research.score(dev, predictions)})
    best = max(screens, key=lambda x: x["delta_r_squared"])
    selected = best["config"]
    passed = best["delta_r_squared"] - spec["baseline"]["development_delta_r_squared"] >= spec["development_gate"]["minimum_gain"]
    selection = {"config": selected, "development_scores": screens, "development_gate_passed": passed,
                 "frozen_at": datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY / "selection.json", selection)
    if not passed:
        research.save(DIRECTORY / "report.json", {"state": "rejected_development", "selection": selection, "validation_accessed": False})
        print(json.dumps({"state": "rejected_development", "best": best}))
        return

    final_sets = train_sets + [dev]
    final_cases = train + dev
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform(train_texts + dev_texts)
    target = np.concatenate([teacher_targets(cases, selected) for cases in final_sets])
    have = np.isfinite(target)
    regressor = Ridge(alpha=selected["alpha"], solver="lsqr", tol=1e-6).fit(features[have], target[have])
    offset = .5 if selected["target"] == "surprise_residual" else 0.
    model = export_model(vectorizer, regressor, offset, {
        "name": "lexical-distill-v1", "selected": selected, "teachers": TEACHERS[selected["teacher"]],
        "train_quarters": spec["train"] + [spec["development"]], "train_n": int(have.sum()),
        "vocabulary_train_n": len(final_cases), "created_at": datetime.now(timezone.utc).isoformat(),
        "latest_training_event": max(c["event_datetime"] for c in final_cases),
    })
    with gzip.open(DIRECTORY / "model.json.gz", "wt") as f:
        json.dump(model, f)
    model = load_model(DIRECTORY / "model.json.gz")
    validation = research.period_cases(research.read_archive(spec["validation"]))
    assert not ({(c["event_id"], c["ticker"]) for c in final_cases} & {(c["event_id"], c["ticker"]) for c in validation})
    texts = [facts_text(c["bundle"]) for c in validation]
    predictions = [predict_text(model, text) for text in texts]
    expected = np.clip(regressor.predict(vectorizer.transform(texts)) + offset, 0., 1.)
    error = max(abs(a-b) for a, b, text in zip(predictions, expected, texts) if text.strip())
    assert error < 1e-10
    baseline_report = json.loads((research.RUN / spec["baseline"]["validation_report"]).read_text())
    baseline = {(c["event_id"], c["ticker"]): value for c, value in zip(baseline_report["cases"], baseline_report["values"])}
    values = [baseline[(c["event_id"], c["ticker"])] for c in validation]
    assert len(baseline) == len(validation)
    scored = research.score(validation, predictions)
    paired = research.paired_gain(validation, values, predictions)
    gate = spec["promotion_gate"]
    passed = (scored["n"] >= gate["minimum_n"] and scored["coverage"] == len(validation)
              and paired["gain"] >= gate["minimum_gain"] and paired["day_cluster_bootstrap_95ci"][0] > gate["ci_lower_above"])
    report = {"state": "validated", "selection": selection, "score": scored,
              "baseline_score": research.score(validation, values), "paired": paired, "promotion_gate_passed": passed,
              "runtime_roundtrip_max_error": error, "train_n": int(have.sum()), "features": len(model["features"]),
              "values": predictions, "cases": [{"event_id": c["event_id"], "ticker": c["ticker"]} for c in validation],
              "limitations": spec["limitations"]}
    research.save(DIRECTORY / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("selection", "values", "cases")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
