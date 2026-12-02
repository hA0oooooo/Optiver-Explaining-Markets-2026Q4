"""Export and profile the frozen candidate locally, without changing production."""
import argparse
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=ROOT/'outputs/research/twitter-runtime-v1'
SOURCE=ROOT/'outputs/research/twitter-sentiment-v1'
MODEL=ROOT/'outputs/models/twitter-roberta-sentiment-2022'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def prepare():
    import joblib
    import numpy as np
    from experiments import research
    from transformers import AutoTokenizer
    from explaining_markets.lexical import facts_text
    from explaining_markets.sentiment import predict_features
    from experiments.text.embedding_research import combine,predictions
    from experiments.text.sentiment_inference import encode_bundles
    from experiments.text.twitter_sentiment_research import preprocess
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('CPU runtime probe already frozen')
    spec=json.loads((SOURCE/'spec.json').read_text());report=json.loads((SOURCE/'report.json').read_text())
    assert report['temporal_gate_passed']
    model=joblib.load(SOURCE/'research-model.joblib.gz');word=model['word'];regressor=model['regressor']
    n=len(word.vocabulary_)
    assert len(regressor.coef_)==n+9 and model['config']=={'variant':'word+sentiment','alpha':10.}
    portable={'format':'tfidf-sentiment-ridge-v1','intercept':float(regressor.intercept_),'offset':.5,
        'word_features':{term:[float(word.idf_[i]),float(regressor.coef_[i])] for term,i in word.vocabulary_.items()},
        'sentiment_coefficients':[float(value) for value in regressor.coef_[n:]],
        'feature_names':spec['feature_names'],'encoder':spec['encoder'],
        'source_model':spec['encoder']['model'],'source_revision':spec['encoder']['revision'],
        'license':spec['license'],'attribution':spec['attribution'],'training_quarters':['2025Q4','2026Q1','2026Q2']}
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    (DIRECTORY/'regression.json.gz').write_bytes(gzip.compress(json.dumps(portable,separators=(',',':')).encode(),mtime=0))
    cases=research.period_cases(research.read_archive('2026Q3'))
    assert report['cases']==[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
    matrix=np.load(SOURCE/'2026Q3-features.npy',allow_pickle=False)
    values=[predict_features(portable,facts_text(c['bundle']),f) for c,f in zip(cases,matrix)]
    error=float(np.max(np.abs(np.array(values)-report['values'])));assert error<1e-10
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    counts=[sum(len(tokenizer.encode(preprocess(f),add_special_tokens=False)) for item in c['bundle']['items'] for f in item['content']) for c in cases]
    chosen=sorted(range(len(cases)),key=lambda i:(-counts[i],cases[i]['event_id'],cases[i]['ticker']))[:12]
    fixtures=[{'id':cases[i]['event_id']+':'+cases[i]['ticker'],'group':'historical_largest_token_count',
               'tokens':counts[i],'bundle':cases[i]['bundle']} for i in chosen]
    fixtures += [
        {'id':'extra-preview','group':'synthetic_contract','bundle':{'items':cases[chosen[0]]['bundle']['items']+[{'id':'earnings-preview','content':'This preview must not enter either feature block'}]}},
        {'id':'empty','group':'synthetic_contract','bundle':{'items':[]}},
        {'id':'whitespace','group':'synthetic_contract','bundle':{'items':[{'id':'earnings-call-facts','content':['  ']}]}},
        {'id':'long-fact','group':'synthetic_contract','bundle':{'items':[{'id':'earnings-call-facts','content':['Revenue rose by 5% but costs increased by 7%. '*64]}]}}]
    bundles=[f['bundle'] for f in fixtures];encoded=encode_bundles(bundles,MODEL,spec['encoder'],preprocess)
    expected=predictions(regressor,combine(word.transform([facts_text(b) for b in bundles]),encoded,model['config']['variant']),[facts_text(b) for b in bundles])
    for row,features,value in zip(fixtures,encoded,expected):row.update(features=features.tolist(),prediction=value)
    save(DIRECTORY/'fixtures.json',fixtures)
    paths=['experiments/runtime/runtime_research.py','src/explaining_markets/sentiment.py','src/explaining_markets/lexical.py',
        'outputs/research/twitter-runtime-v1/regression.json.gz','outputs/research/twitter-runtime-v1/fixtures.json',
        'outputs/research/twitter-sentiment-v1/research-model.joblib.gz','uv.lock']
    frozen=json.loads((ROOT/'outputs/research/twitter-forward-v1/spec.json').read_text())['frozen_files']
    assert all(digest(ROOT/name)==value for name,value in frozen.items())
    save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),'purpose':'Operational port only; no retraining or new accuracy experiment',
        'source_future_protocol':'outputs/research/twitter-forward-v1/spec.json','device':'cpu','threads':2,
        'sampling':'12 largest Q3 inputs by tokenizer token count, tie by event id/ticker; four separate synthetic contract cases; no choice by outcome or model success',
        'gates':{'maximum_prediction_abs_difference':1e-6,'maximum_feature_abs_difference':1e-5,
                 'maximum_cold_load_seconds':30.,'maximum_warm_case_seconds':15.,'maximum_process_peak_rss_mib':2048.},
        'historical_export_n':len(cases),'historical_export_max_abs_difference':error,
        'model_api_calls':0,'production_changed':False,
        'limitations':'Mac CPU process timings and RSS are local operational evidence, not Linux container measurements, official event latency, new model quality, or deployment approval. Deliberately large inputs are stress cases, not a random population benchmark.',
        'frozen_files':{**frozen,**{name:digest(ROOT/name) for name in paths}}})
    print(json.dumps({'state':'prepared','historical_export_n':len(cases),'max_export_difference':error,'fixtures':len(fixtures),'model_api_calls':0}))


def profile():
    from explaining_markets.sentiment import SentimentPredictor,predict_features
    from explaining_markets.lexical import facts_text
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    drift=[name for name,value in spec['frozen_files'].items() if digest(ROOT/name)!=value]
    if drift:raise ValueError('Frozen runtime input changed: '+', '.join(drift))
    fixtures=json.loads((DIRECTORY/'fixtures.json').read_text());start=time.monotonic()
    predictor=SentimentPredictor(MODEL,DIRECTORY/'regression.json.gz',device=spec['device'],threads=spec['threads'])
    cold=time.monotonic()-start;rows=[]
    for fixture in fixtures:
        start=time.monotonic();features=predictor.features([fixture['bundle']])[0]
        value=predict_features(predictor.regression,facts_text(fixture['bundle']),features)
        rows.append({'id':fixture['id'],'group':fixture['group'],'seconds':time.monotonic()-start,
            'feature_max_abs_difference':max(abs(float(a)-b) for a,b in zip(features,fixture['features'])),
            'prediction_abs_difference':abs(value-fixture['prediction']),'prediction':value})
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    observed={'maximum_prediction_abs_difference':max(r['prediction_abs_difference'] for r in rows),
        'maximum_feature_abs_difference':max(r['feature_max_abs_difference'] for r in rows),
        'maximum_cold_load_seconds':cold,'maximum_warm_case_seconds':max(r['seconds'] for r in rows),
        'maximum_process_peak_rss_mib':rss}
    gates={key:value<=spec['gates'][key] for key,value in observed.items()}
    lean=not any(name=='sklearn' or name.startswith('sklearn.') or name=='experiments.research' for name in sys.modules)
    report={'checked_at':datetime.now(timezone.utc).isoformat(),'state':'local_runtime_passed' if all(gates.values()) and lean else 'local_runtime_gate_failed',
        'platform':platform.platform(),'python':platform.python_version(),'device':spec['device'],'threads':spec['threads'],
        'observed':observed,'gates':gates,'no_training_library_or_research_imports':lean,'cases':rows,
        'regression_bytes':(DIRECTORY/'regression.json.gz').stat().st_size,
        'model_safetensors_bytes':(MODEL/'model.safetensors').stat().st_size,
        'model_api_calls':0,'production_changed':False,'official_score_or_rank_proven':False,'limitations':spec['limitations']}
    save(DIRECTORY/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['cases','limitations']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','profile'])
    prepare() if parser.parse_args().action=='prepare' else profile()
