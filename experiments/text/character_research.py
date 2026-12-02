"""A frozen, no-API word/character ablation of the local fallback."""
import argparse
from datetime import datetime, timezone
import json

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from experiments.text.lexical_research import targets
from explaining_markets.lexical import facts_text

DIRECTORY = research.RUN / "lexical-character-v1"


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("Character protocol already frozen")
    original = json.loads((research.RUN / "lexical-v1/spec.json").read_text())
    selection = json.loads((research.RUN / "lexical-v1/selection.json").read_text())
    baseline = next(x for x in selection["development_scores"] if x["config"] == selection["config"])
    research.save(DIRECTORY / "spec.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Character fragments retain numeric punctuation and word morphology lost by the word tokenizer",
        "train": original["train"], "development": original["development"], "validation": original["validation"],
        "word_vectorizer": original["vectorizer"],
        "character_vectorizer": {"analyzer": "char_wb", "ngram_range": [3, 5], "min_df": 3,
                                 "max_features": 80000, "sublinear_tf": True},
        "target": selection["config"]["target"],
        "candidates": [{"alpha": alpha} for alpha in (1., 10., 100.)],
        "baseline_config": selection["config"], "baseline_development_score": baseline["delta_r_squared"],
        "input": "earnings-call-facts only; no ticker, preview, surprise or teacher predictions at inference",
        "selection": "Maximum full-Q2 official delta R2; freeze once before any candidate Q3 scoring",
        "development_gate": {"minimum_gain": .005},
        "temporal_validation_gate": {"minimum_gain": .01, "ci_lower_above": 0, "coverage": 1.},
        "production_gate": "No automatic promotion. A frozen deployment-capable model must then pass at least 100 new prospective events",
        "model_api_calls": 0,
        "limitations": "Q2 has been reused in earlier screens; Q3 baseline and other-model scores were previously viewed. This is exploratory temporal validation, not an untouched blind holdout or official Q4 improvement. The character hypothesis is not a faithful numeric parser.",
    })


def vectorizer(params):
    return TfidfVectorizer(**{**params, "ngram_range": tuple(params["ngram_range"])})


def values(regressor, features, texts):
    predictions = np.clip(regressor.predict(features) + .5, 0., 1.).tolist()
    return [prediction if text.strip() else .5 for prediction, text in zip(predictions, texts)]


def run():
    if (DIRECTORY / "report.json").exists():
        raise FileExistsError("Character experiment already completed")
    spec = json.loads((DIRECTORY / "spec.json").read_text())
    assert spec["target"] == "surprise_residual"
    train_sets = [research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train = [case for cases in train_sets for case in cases]
    dev = research.period_cases(research.read_archive(spec["development"]))
    assert not ({(c["event_id"], c["ticker"]) for c in train} & {(c["event_id"], c["ticker"]) for c in dev})
    texts, dev_texts = [[facts_text(c["bundle"]) for c in cases] for cases in (train, dev)]
    word = vectorizer(spec["word_vectorizer"])
    features = word.fit_transform(texts)
    dev_features = word.transform(dev_texts)
    target = np.concatenate([targets(cases, spec["target"]) for cases in train_sets])
    control = Ridge(alpha=spec["baseline_config"]["alpha"], solver="lsqr", tol=1e-6).fit(features, target)
    control_score = research.score(dev, values(control, dev_features, dev_texts))
    assert abs(control_score["delta_r_squared"] - spec["baseline_development_score"]) < 1e-10
    char = vectorizer(spec["character_vectorizer"])
    features = hstack([features, char.fit_transform(texts)], format="csr")
    dev_features = hstack([dev_features, char.transform(dev_texts)], format="csr")
    screens = []
    for config in spec["candidates"]:
        regressor = Ridge(alpha=config["alpha"], solver="lsqr", tol=1e-6).fit(features, target)
        screens.append({"config": config, **research.score(dev, values(regressor, dev_features, dev_texts))})
    best = max(screens, key=lambda row: row["delta_r_squared"])
    gain = best["delta_r_squared"] - control_score["delta_r_squared"]
    selected = {"config": best["config"], "development_scores": screens, "control_score": control_score,
                "gain": gain, "development_gate_passed": gain >= spec["development_gate"]["minimum_gain"],
                "frozen_at": datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY / "selection.json", selected)
    report = {"state": "rejected_development", "selection": selected, "validation_accessed": False,
              "model_api_calls": 0, "production_changed": False, "limitations": spec["limitations"]}
    if selected["development_gate_passed"]:
        final_sets = train_sets + [dev]
        final = train + dev
        final_texts = texts + dev_texts
        word, char = vectorizer(spec["word_vectorizer"]), vectorizer(spec["character_vectorizer"])
        features = hstack([word.fit_transform(final_texts), char.fit_transform(final_texts)], format="csr")
        target = np.concatenate([targets(cases, spec["target"]) for cases in final_sets])
        regressor = Ridge(alpha=best["config"]["alpha"], solver="lsqr", tol=1e-6).fit(features, target)
        joblib.dump({"word": word, "character": char, "regressor": regressor,
                     "metadata": {"name": "lexical-character-v1", "train_n": len(final),
                                  "latest_training_event": max(c["event_datetime"] for c in final)}},
                    DIRECTORY / "research-model.joblib.gz", compress=3)
        validation = research.period_cases(research.read_archive(spec["validation"]))
        assert not ({(c["event_id"], c["ticker"]) for c in final} & {(c["event_id"], c["ticker"]) for c in validation})
        val_texts = [facts_text(c["bundle"]) for c in validation]
        val_features = hstack([word.transform(val_texts), char.transform(val_texts)], format="csr")
        predictions = values(regressor, val_features, val_texts)
        baseline = json.loads((research.RUN / "lexical-v1/report.json").read_text())
        by_id = {(c["event_id"], c["ticker"]): p for c, p in zip(baseline["cases"], baseline["values"])}
        previous = [by_id[(c["event_id"], c["ticker"])] for c in validation]
        assert len(by_id) == len(validation)
        paired = research.paired_gain(validation, previous, predictions)
        gate = spec["temporal_validation_gate"]
        passed = paired["gain"] >= gate["minimum_gain"] and paired["day_cluster_bootstrap_95ci"][0] > gate["ci_lower_above"]
        report.update(state="temporal_validation_complete", validation_accessed=True, score=research.score(validation, predictions),
                      paired=paired, temporal_gate_passed=passed, train_n=len(final),
                      values=predictions, cases=[{"event_id": c["event_id"], "ticker": c["ticker"]} for c in validation])
    research.save(DIRECTORY / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("selection", "values", "cases")}))
    print(json.dumps({"best_development": best, "gain": gain}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
