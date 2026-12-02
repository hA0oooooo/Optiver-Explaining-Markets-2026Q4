"""One frozen early-Q4 diagnostic of the existing candidate; no fitting or promotion."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import gzip
import json

import joblib
import numpy as np

from experiments import research
from experiments.text import twitter_sentiment_research as candidate
from experiments.text.embedding_research import combine,predictions
from explaining_markets.lexical import facts_text,load_model,predict_text
from experiments.evaluation.finbert_forward import digest
from experiments.text.sentiment_inference import encode_bundles

DIRECTORY=research.RUN/'twitter-early-q4-v1'


def captured_cases(metadata,window):
    with gzip.open(research.ROOT/metadata['snapshot'],'rt') as stream:all_rows=[json.loads(line) for line in stream]
    assert len(all_rows)==metadata['source']['events']
    rows=[r for r in all_rows if window[0]<=r['event_datetime'][:10]<=window[1]]
    keys=[(r['event_id'],a['identifier_value']) for r in rows for a in r['focal_assets']]
    assert len(keys)==len(set(keys)),'Duplicate archive asset records'
    return rows,research.period_cases(rows)


def identities(cases):
    return [{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Target-quarter diagnostic already frozen')
    metadata=json.loads((research.RUN/'prospective-v1/archive.json').read_text())
    original=json.loads((research.RUN/'prospective-v1/spec.json').read_text())
    rows,cases=captured_cases(metadata,original['contest_event_window'])
    chosen=json.loads((candidate.DIRECTORY/'report.json').read_text())
    assert chosen['temporal_gate_passed']
    assert all(datetime.fromisoformat(c['event_datetime'])<datetime.now(timezone.utc) for c in cases)
    prior=research.RUN/'q4-contest-audit/report.json';control=json.loads(prior.read_text())
    assert control['source']==metadata['source'] and control['cases']==identities(cases)
    frozen=json.loads((research.RUN/'twitter-forward-v1/spec.json').read_text())['frozen_files']
    assert all(digest(research.ROOT/name)==value for name,value in frozen.items())
    extra=['experiments/evaluation/target_quarter_audit.py',metadata['snapshot'],'outputs/research/q4-contest-audit/report.json']
    research.save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),'scope':'2026Q4-CONTEST early retrospective diagnostic',
        'archive':metadata,'contest_event_window':original['contest_event_window'],
        'raw_events':len(rows),'scorable_assets':len(cases),'cases':identities(cases),
        'candidate_config':chosen['selection']['config'],'training_quarters':['2025Q4','2026Q1','2026Q2'],
        'selection':'Existing frozen CardiffNLP candidate only; all scorable assets in the captured Contest window; no alternate checkpoints, refit or parameter selection',
        'input':'Official supplied call facts only; no preview, outcomes, surprise, teacher forecasts or cross-event context enters the predictor',
        'analysis':'Filter complete snapshot to Contest dates before computing full snapshot return/surprise ranks; retain raw missing/cancelled denominator. Compare the fixed candidate with the original lexical-v1, including paired event-day bootstrap as descriptive uncertainty',
        'minimum_assets_for_promotion':100,'eligible_for_promotion':False,'model_api_calls':0,
        'limitations':'Historical replay after outcomes, fewer than 100 scorable assets; partial unsealed quarter ranks can change. Lexical scores and outcomes were already available. No prospective proof, official entry score, current deployed Pro-policy comparison, or promotion decision. The separate future-event protocol remains unchanged.',
        'frozen_files':{**frozen,**{name:digest(research.ROOT/name) for name in extra}}})
    print(json.dumps({'state':'prepared','raw_events':len(rows),'scorable_assets':len(cases),'model_api_calls':0}))


def run():
    if (DIRECTORY/'report.json').exists():raise FileExistsError('Preserve completed Q4 diagnostic')
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    assert all(digest(research.ROOT/name)==value for name,value in spec['frozen_files'].items())
    rows,cases=captured_cases(spec['archive'],spec['contest_event_window']);assert identities(cases)==spec['cases']
    dispositions=[]
    for row in rows:
        surprise=(row.get('metrics') or {}).get('earnings_surprise') or {}
        have_s=surprise.get('surprise_status')=='ok' and surprise.get('surprise') is not None
        for asset in row['focal_assets']:
            ticker=asset['identifier_value'];have_r=(row.get('event_returns') or {}).get(ticker,{}).get('car1') is not None
            kind='scorable' if have_r and have_s else 'missing_return_and_surprise' if not have_r and not have_s else 'missing_return' if not have_r else 'missing_surprise'
            dispositions.append({'event_id':row['event_id'],'ticker':ticker,'disposition':kind,'raw_status':row.get('status','unspecified')})
    config=json.loads((candidate.DIRECTORY/'spec.json').read_text())['encoder'];bundles=[c['bundle'] for c in cases]
    features=encode_bundles(bundles,candidate.MODEL,config,candidate.preprocess)
    assert features.shape==(len(cases),9) and np.isfinite(features).all()
    model=joblib.load(candidate.DIRECTORY/'research-model.joblib.gz');texts=[facts_text(b) for b in bundles]
    values=predictions(model['regressor'],combine(model['word'].transform(texts),features,model['config']['variant']),texts)
    baseline=load_model(research.ROOT/'assets/lexical-v1.json.gz');control=[predict_text(baseline,text) for text in texts]
    old=json.loads((research.RUN/'q4-contest-audit/report.json').read_text())
    assert max(abs(a-b) for a,b in zip(old['values'],control))<1e-10
    score=research.score(cases,values);control_score=research.score(cases,control)
    assert control_score==old['score']
    days=len({c['event_datetime'][:10] for c in cases})
    report={'checked_at':datetime.now(timezone.utc).isoformat(),'state':'retrospective_diagnostic_only',
        'source':spec['archive'],'scope':spec['scope'],'raw_events':len(rows),'scorable_assets':len(cases),
        'raw_asset_dispositions':dispositions,'raw_disposition_counts':dict(Counter(r['disposition'] for r in dispositions)),
        'candidate_score':score,'control_score':control_score,'paired':research.paired_gain(cases,control,values) if days>=2 else None,
        'day_clusters':days,'zero_facts':sum(not text.strip() for text in texts),
        'minimum_assets_for_promotion':spec['minimum_assets_for_promotion'],'eligible_for_promotion':False,
        'official_score_or_rank_proven':False,'prospective_predictions':0,'model_api_calls':0,'production_changed':False,
        'cases':identities(cases),'values':{'candidate':values,'lexical':control},'limitations':spec['limitations']}
    np.save(DIRECTORY/'features.npy',features,allow_pickle=False);research.save(DIRECTORY/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['cases','values','raw_asset_dispositions','limitations']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run'])
    prepare() if parser.parse_args().action=='prepare' else run()
