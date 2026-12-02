"""Frozen local BGE features, with no paid inference and no encoder fine-tuning."""
import argparse
from datetime import datetime, timezone
import json
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from experiments.text.lexical_research import targets
from explaining_markets.lexical import facts_text

DIRECTORY = research.RUN / "bge-small-v1"
MODEL_ID = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL = research.ROOT / "outputs/models/bge-small-en-v1.5"


def token_chunks(token_ids, width=254):
    return [token_ids[i:i+width] for i in range(0, len(token_ids), width)] or [[]]


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=REVISION, token=False, local_dir=MODEL,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                                      "special_tokens_map.json", "vocab.txt", "README.md"])
    print("Pinned BGE files downloaded; no model API requests")


def prepare():
    if (DIRECTORY / "spec.json").exists():
        raise FileExistsError("BGE protocol already frozen")
    original = json.loads((research.RUN / "lexical-v1/spec.json").read_text())
    selection = json.loads((research.RUN / "lexical-v1/selection.json").read_text())
    baseline = next(x for x in selection["development_scores"] if x["config"] == selection["config"])
    runtime = json.loads((research.RUN / "embedding-runtime-probe.json").read_text())
    resource = json.loads((research.RUN / "bge-resource-probe.json").read_text())
    assert resource["sha"] == REVISION
    research.save(DIRECTORY / "spec.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "A fixed semantic encoder can represent paraphrases and contextual relationships missed by word counts and sparse hand rules",
        "encoder": {"model": MODEL_ID, "revision": REVISION, "hub_last_modified":resource["lastModified"],
                    "torch":runtime["torch"], "transformers":runtime["transformers"], "fine_tuning":False,
                    "device":"mps" if runtime["mps_available"] else "cpu", "sequence_length":256, "batch_size":32,
                    "pooling":"Normalize chunk CLS vectors; token-count-weighted mean of all non-overlapping 254-token chunks, then L2 normalize document; no retrieval instruction"},
        "train":original["train"], "development":original["development"], "validation":original["validation"],
        "target":selection["config"]["target"], "word_vectorizer":original["vectorizer"],
        "candidates":[{"variant":variant,"alpha":alpha} for variant in ["embedding", "word+embedding"] for alpha in [1.,10.,100.]],
        "baseline_development_score":baseline["delta_r_squared"], "baseline_config":selection["config"],
        "input":"Only supplied earnings-call-facts; no ticker, preview, outcomes, surprise, archived teacher forecasts or cross-event context",
        "selection":"Maximum full-Q2 official delta R2; freeze before encoding or scoring Q3 for this candidate",
        "development_gate":{"minimum_gain":.005},
        "temporal_gate":{"minimum_n":100,"minimum_gain":.01,"ci_lower_above":0,"coverage":1.},
        "production_gate":"No automatic promotion; a portable runtime and at least 100 new prospective events after model freeze are required",
        "model_api_calls":0,
        "limitations":"Q2 is an exploratory development set reused in prior trials; Q3 baseline and other-method scores were viewed. Model metadata predates these events, but does not itself attest its pretraining corpus. Semantic retrieval benchmarks do not establish financial prediction skill. Historical validation is not official Q4 improvement.",
        "source":"https://huggingface.co/BAAI/bge-small-en-v1.5",
    })


def encode(quarters):
    import torch
    from transformers import AutoModel, AutoTokenizer
    spec=json.loads((DIRECTORY/"spec.json").read_text())
    config=spec["encoder"]
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(config["device"]).eval()
    for quarter in quarters:
        destination=DIRECTORY/f"{quarter}-features.npy"
        cases=research.period_cases(research.read_archive(quarter))
        ids=[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in cases]
        if destination.exists():
            assert json.loads((DIRECTORY/f"{quarter}-features.json").read_text())["cases"]==ids
            continue
        started=time.monotonic()
        texts=[facts_text(c["bundle"]) for c in cases]
        tokens=tokenizer(texts,add_special_tokens=False,truncation=False)["input_ids"]
        documents, chunks, weights=[],[],[]
        for index, token_ids in enumerate(tokens):
            for chunk in token_chunks(token_ids, config["sequence_length"]-2):
                documents.append(index)
                chunks.append(tokenizer.prepare_for_model(chunk,add_special_tokens=True,truncation=False))
                weights.append(max(len(chunk),1))
        sums=np.zeros((len(cases),model.config.hidden_size),dtype=np.float64)
        for offset in range(0,len(chunks),config["batch_size"]):
            stop=offset+config["batch_size"]
            batch=tokenizer.pad(chunks[offset:stop],padding=True,return_tensors="pt").to(config["device"])
            with torch.inference_mode():
                vectors=torch.nn.functional.normalize(model(**batch).last_hidden_state[:,0],p=2,dim=1).cpu().numpy()
            np.add.at(sums,documents[offset:stop],vectors*np.array(weights[offset:stop])[:,None])
        sums/=np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-12)
        assert np.isfinite(sums).all()
        research.save(DIRECTORY/f"{quarter}-features.json",{
            "quarter":quarter,"cases":ids,"encoder_revision":REVISION,"n_chunks":len(chunks),
            "n_tokens":sum(map(len,tokens)),"zero_facts":sum(not text.strip() for text in texts),
            "seconds":round(time.monotonic()-started,3),"contains_outcome_labels":False})
        np.save(destination,sums.astype(np.float32),allow_pickle=False)
        print(f"{quarter}: {len(cases)} documents, {len(chunks)} chunks encoded locally",flush=True)


def features(quarter,cases,directory=DIRECTORY):
    record=json.loads((directory/f"{quarter}-features.json").read_text())
    assert record["cases"]==[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in cases]
    assert record["encoder_revision"]==json.loads((directory/'spec.json').read_text())['encoder']['revision']
    return np.load(directory/f"{quarter}-features.npy",allow_pickle=False)


def combine(word,embedding,variant):
    return csr_matrix(embedding) if variant in ("embedding","sentiment") else hstack([word,csr_matrix(embedding)],format="csr")


def predictions(regressor,x,texts):
    return [float(p) if text.strip() else .5 for p,text in zip(np.clip(regressor.predict(x)+.5,0.,1.),texts)]


def run(directory=DIRECTORY,revision=REVISION,validation_encoder=None):
    if (directory/"report.json").exists():
        raise FileExistsError("Feature experiment already completed")
    spec=json.loads((directory/"spec.json").read_text())
    assert spec["encoder"]["revision"]==revision and spec["target"]=="surprise_residual"
    sets=[research.period_cases(research.read_archive(q)) for q in spec["train"]]
    train=[c for cases in sets for c in cases]
    dev=research.period_cases(research.read_archive(spec["development"]))
    assert not ({(c["event_id"],c["ticker"]) for c in train}&{(c["event_id"],c["ticker"]) for c in dev})
    texts,dev_texts=[[facts_text(c["bundle"]) for c in cases] for cases in [train,dev]]
    params={**spec["word_vectorizer"],"ngram_range":tuple(spec["word_vectorizer"]["ngram_range"])}
    word=TfidfVectorizer(**params)
    x=word.fit_transform(texts)
    dx=word.transform(dev_texts)
    embeddings=np.vstack([features(q,cases,directory) for q,cases in zip(spec["train"],sets)])
    de=features(spec["development"],dev,directory)
    target=np.concatenate([targets(cases,spec["target"]) for cases in sets])
    control=Ridge(alpha=spec["baseline_config"]["alpha"],solver="lsqr",tol=1e-6).fit(x,target)
    control_score=research.score(dev,predictions(control,dx,dev_texts))
    assert abs(control_score["delta_r_squared"]-spec["baseline_development_score"])<1e-9
    screens=[]
    for config in spec["candidates"]:
        regressor=Ridge(alpha=config["alpha"],solver="lsqr",tol=1e-6).fit(combine(x,embeddings,config["variant"]),target)
        values=predictions(regressor,combine(dx,de,config["variant"]),dev_texts)
        screens.append({"config":config,**research.score(dev,values)})
    best=max(screens,key=lambda row:row["delta_r_squared"])
    gain=best["delta_r_squared"]-control_score["delta_r_squared"]
    selected={"config":best["config"],"development_scores":screens,"control_score":control_score,"gain":gain,
              "development_gate_passed":gain>=spec["development_gate"]["minimum_gain"],"frozen_at":datetime.now(timezone.utc).isoformat()}
    research.save(directory/"selection.json",selected)
    report={"state":"rejected_development","selection":selected,"validation_accessed":False,
            "model_api_calls":0,"production_changed":False,"limitations":spec["limitations"]}
    if selected["development_gate_passed"]:
        final_sets=sets+[dev]
        final=train+dev
        word=TfidfVectorizer(**params)
        x=word.fit_transform(texts+dev_texts)
        e=np.vstack([embeddings,de])
        target=np.concatenate([targets(cases,spec["target"]) for cases in final_sets])
        config=best["config"]
        regressor=Ridge(alpha=config["alpha"],solver="lsqr",tol=1e-6).fit(combine(x,e,config["variant"]),target)
        joblib.dump({"word":word,"regressor":regressor,"config":config,"encoder_revision":revision},directory/"research-model.joblib.gz",compress=3)
        (validation_encoder or encode)([spec["validation"]])
        validation=research.period_cases(research.read_archive(spec["validation"]))
        assert not ({(c["event_id"],c["ticker"]) for c in final}&{(c["event_id"],c["ticker"]) for c in validation})
        val_texts=[facts_text(c["bundle"]) for c in validation]
        values=predictions(regressor,combine(word.transform(val_texts),features(spec["validation"],validation,directory),config["variant"]),val_texts)
        baseline=json.loads((research.RUN/"lexical-v1/report.json").read_text())
        by_id={(c["event_id"],c["ticker"]):p for c,p in zip(baseline["cases"],baseline["values"])}
        assert len(by_id)==len(validation)
        previous=[by_id[(c["event_id"],c["ticker"])] for c in validation]
        scored,paired=research.score(validation,values),research.paired_gain(validation,previous,values)
        gate=spec["temporal_gate"]
        passed=scored["n"]>=gate["minimum_n"] and scored["coverage"]==len(validation) and paired["gain"]>=gate["minimum_gain"] and paired["day_cluster_bootstrap_95ci"][0]>gate["ci_lower_above"]
        report.update(state="ready_for_prospective" if passed else "rejected_temporal_validation",validation_accessed=True,
                      score=scored,paired=paired,temporal_gate_passed=passed,train_n=len(final),values=values,
                      cases=[{"event_id":c["event_id"],"ticker":c["ticker"]} for c in validation])
    research.save(directory/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ["selection","values","cases"]}),flush=True)
    print(json.dumps({"best_development":best,"gain":gain}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["download","prepare","encode","run"])
    args=parser.parse_args()
    if args.action=="download":download()
    elif args.action=="prepare":prepare()
    elif args.action=="encode":
        spec=json.loads((DIRECTORY/"spec.json").read_text())
        encode(spec["train"]+[spec["development"]])
    else:run()
