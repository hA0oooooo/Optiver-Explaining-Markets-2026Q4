"""Small, API-free facts predictor exported from a historical TF-IDF ridge fit."""
from collections import Counter
import gzip
import json
import math
import re


def facts_text(bundle):
    return "\n".join(
        fact
        for item in bundle.get("items", [])
        if item.get("id") == "earnings-call-facts"
        for fact in item.get("content", [])
        if isinstance(fact, str)
    )


def load_model(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def predict_text(model, text, *, history_value=0.):
    if not text.strip():
        return .5
    words = re.findall(r"(?u)\b\w\w+\b", text.lower())
    counts = Counter(words + [a + " " + b for a, b in zip(words, words[1:])])
    terms = [(1 + math.log(n), model["features"][term])
             for term, n in counts.items() if term in model["features"]]
    norm = math.sqrt(math.fsum((tf * feature[0]) ** 2 for tf, feature in terms))
    value = model["intercept"] + model["offset"] + model.get("history_coefficient",0.)*history_value
    if norm:
        value += math.fsum(tf * feature[0] * feature[1] / norm for tf, feature in terms)
    return max(0., min(1., value))


def export_model(vectorizer, regressor, offset, metadata):
    return {
        "format": "tfidf-ridge-v1", "metadata": metadata,
        "intercept": float(regressor.intercept_), "offset": offset,
        "features": {term: [float(vectorizer.idf_[i]), float(regressor.coef_[i])]
                     for term, i in vectorizer.vocabulary_.items()},
    }
