"""Preregistered local FinBERT replay on future materials; never submits forecasts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json

import joblib
import numpy as np

from experiments import research
from experiments.text import embedding_research
from experiments.text import finbert_research as fb
from explaining_markets.lexical import facts_text, load_model, predict_text
from experiments.evaluation.prospective_eval import timestamp, comparison

DIRECTORY=research.RUN/'finbert-forward-v1'


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Forward replay already frozen')
    report=json.loads((fb.DIRECTORY/'report.json').read_text())
    original=json.loads((research.RUN/'prospective-v1/spec.json').read_text())
    assert report['temporal_gate_passed'] and report['production_license_reviewed'] is False
    assert datetime.now(timezone.utc)<timestamp(original['event_datetime_start_inclusive'])
    paths=['experiments/evaluation/finbert_forward.py','experiments/text/finbert_research.py','experiments/text/embedding_research.py','experiments/evaluation/prospective_eval.py','uv.lock',
           'experiments/research.py','src/explaining_markets/scoring.py','src/explaining_markets/lexical.py',
           'assets/lexical-v1.json.gz','outputs/research/finbert-sentiment-v1/spec.json',
           'outputs/research/finbert-sentiment-v1/selection.json',
           'outputs/research/finbert-sentiment-v1/research-model.joblib.gz',
           'outputs/models/finbert-2020/config.json','outputs/models/finbert-2020/vocab.txt',
           'outputs/models/finbert-2020/model.safetensors']
    research.save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'The unchanged Q2-selected financial sentiment model improves on lexical-v1 in subsequently occurring events',
        'event_datetime_start_inclusive':original['event_datetime_start_inclusive'],
        'contest_event_window':original['contest_event_window'],
        'minimum_scorable_assets':100,'analysis':original['analysis'],
        'candidate':report['selection']['config'],'encoder_revision':fb.REVISION,
        'model_training_quarters':['2025Q4','2026Q1','2026Q2'],
        'input':'Only earnings-call-facts from the earliest immutable production evidence attempt for each event; missing or late materials remain missing in both arms',
        'cohort':'First 100 scorable assets sorted by event time, event id, ticker, ranked in full Contest archive; no selection by delivery or model success',
        'analysis_plan':'No scores before 100; missing predictions use scorer mean imputation; paired delta R2 and event-day bootstrap; retain raw unscorable/cancelled denominator and freeze membership at 100',
        'model_api_calls':0,'research_only':True,'production_license_reviewed':False,
        'limitations':'Preregistered future-event replay of a fixed model, computed locally after materials collection. It does not measure live candidate latency or prove timely official candidate submissions, eligibility, score or rank. Current weights are CC-BY-NC-SA-4.0; no competition deployment.',
        'frozen_files':{name:digest(research.ROOT/name) for name in paths}})
    print('Future-event replay frozen before its first event; no model API calls')


def encode_bundles(bundles):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    config=json.loads((fb.DIRECTORY/'spec.json').read_text())['encoder']
    facts=[];offsets=[0]
    for bundle in bundles:
        facts.extend(fact for item in bundle.get('items',[]) if item.get('id')=='earnings-call-facts'
                     for fact in item.get('content',[]) if fact.strip())
        offsets.append(len(facts))
    if not facts:return fb.aggregate(np.empty((0,3)),offsets)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(fb.MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(fb.MODEL,local_files_only=True,
        trust_remote_code=False,use_safetensors=True).to(config['device']).eval()
    order=[config['label_order'].index(label) for label in fb.LABELS]
    tokens=tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
    chunks=[];owners=[];weights=[]
    for i,ids in enumerate(tokens):
        for part in embedding_research.token_chunks(ids,config['sequence_length']-2):
            chunks.append(tokenizer.prepare_for_model(part,add_special_tokens=True,truncation=False))
            owners.append(i);weights.append(max(1,len(part)))
    permutation=sorted(range(len(chunks)),key=lambda i:len(chunks[i]['input_ids']))
    sums=np.zeros((len(facts),3));totals=np.zeros(len(facts))
    for offset in range(0,len(chunks),config['batch_size']):
        selected=permutation[offset:offset+config['batch_size']]
        batch=tokenizer.pad([chunks[i] for i in selected],padding=True,return_tensors='pt').to(config['device'])
        with torch.inference_mode():probabilities=model(**batch).logits.softmax(dim=-1).cpu().numpy()[:,order]
        indices=[owners[i] for i in selected];w=np.array([weights[i] for i in selected])
        np.add.at(sums,indices,probabilities*w[:,None]);np.add.at(totals,indices,w)
    return fb.aggregate(sums/totals[:,None],offsets).astype(np.float32)


def cohort(spec,records):
    lo,hi=spec['contest_event_window'];start=timestamp(spec['event_datetime_start_inclusive'])
    records=[r for r in records if lo<=timestamp(r['event_datetime']).date().isoformat()<=hi]
    keys=[(r['event_id'],a['identifier_value']) for r in records for a in r['focal_assets']]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate archive asset records')
    full=research.period_cases(records)
    post=sorted([c for c in full if timestamp(c['event_datetime'])>=start],
                key=lambda c:(timestamp(c['event_datetime']),c['event_id'],c['ticker']))
    cases=post[:spec['minimum_scorable_assets']]
    limit=(timestamp(cases[-1]['event_datetime']),cases[-1]['event_id'],cases[-1]['ticker']) if len(cases)==spec['minimum_scorable_assets'] else None
    dispositions=[]
    for row in records:
        t=timestamp(row['event_datetime'])
        if t<start:continue
        surprise=(row.get('metrics') or {}).get('earnings_surprise') or {}
        have_s=surprise.get('surprise_status')=='ok' and surprise.get('surprise') is not None
        for asset in row['focal_assets']:
            ticker=asset['identifier_value']
            if limit and (t,row['event_id'],ticker)>limit:continue
            have_r=(row.get('event_returns') or {}).get(ticker,{}).get('car1') is not None
            kind='scorable' if have_r and have_s else 'missing_return_and_surprise' if not have_r and not have_s else 'missing_return' if not have_r else 'missing_surprise'
            dispositions.append({'event_id':row['event_id'],'ticker':ticker,'disposition':kind,'raw_status':row.get('status','unspecified')})
    return cases,{'rank_universe_raw_events':len(records),'rank_universe_scorable_assets':len(full),
                  'available_post_start_assets':len(post),'raw_asset_dispositions':dispositions,
                  'raw_disposition_counts':dict(Counter(r['disposition'] for r in dispositions))}


def material_pair(case,attempts):
    if not attempts:return None,'missing_evidence',None
    row=min(attempts,key=lambda r:(timestamp(r['recorded_at']),r['record_key']))
    event=row['event'];key=row['record_key']
    if any(timestamp(event.get(field))!=timestamp(case[field]) for field in ['event_datetime','knowledge_cutoff']):
        return None,'event_metadata_mismatch',key
    recorded=timestamp(row['recorded_at']);deadline=timestamp(event.get('prediction_deadline'))
    if not deadline or not recorded or not timestamp(case['event_datetime'])<=recorded<deadline:
        return None,'materials_time_unverified',key
    if not isinstance(row.get('materials'),dict):return None,'missing_materials',key
    return row['materials'],'paired',key


def run():
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    drift=[name for name,value in spec['frozen_files'].items() if digest(research.ROOT/name)!=value]
    if drift:raise ValueError('Frozen replay inputs changed: '+', '.join(drift))
    source=research.RUN/'prospective-v1'
    metadata=json.loads((source/'archive.json').read_text())
    with gzip.open(research.ROOT/metadata['snapshot'],'rt') as stream:records=[json.loads(line) for line in stream]
    assert len(records)==metadata['source']['events']
    cases,denominator=cohort(spec,records)
    identities=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
    report={'state':'pending_samples','selected_assets':len(cases),'minimum_scorable_assets':spec['minimum_scorable_assets'],
            **denominator,'cases':identities,'model_api_calls':0,'eligible_for_promotion':False,
            'official_score_or_rank_proven':False,'research_only':True,'limitations':spec['limitations']}
    frozen=DIRECTORY/'cohort.json'
    if frozen.exists() and json.loads(frozen.read_text())['cases']!=identities:report['state']='cohort_membership_drift'
    elif len(cases)==spec['minimum_scorable_assets']:
        if not frozen.exists():research.save(frozen,{'cases':identities,'archive':metadata})
        attempts=defaultdict(list)
        for line in (source/'submission-evidence.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['event']['event_type']!='TEST':attempts[row['event']['event_id']].append(row)
        pairs=[material_pair(c,attempts[c['event_id']]) for c in cases]
        material_identity=[{'key':p[2],'reason':p[1],'bundle':p[0]} for p in pairs]
        material_freeze=DIRECTORY/'materials.json'
        if material_freeze.exists():
            assert json.loads(material_freeze.read_text())==material_identity,'Previously evaluated materials changed'
        else:research.save(material_freeze,material_identity)
        present=[i for i,p in enumerate(pairs) if p[0] is not None]
        primary=[None]*len(cases);shadow=[None]*len(cases)
        if present:
            bundles=[pairs[i][0] for i in present];features=encode_bundles(bundles)
            model=joblib.load(fb.DIRECTORY/'research-model.joblib.gz');texts=[facts_text(b) for b in bundles]
            values=embedding_research.predictions(model['regressor'],embedding_research.combine(model['word'].transform(texts),features,model['config']['variant']),texts)
            baseline=load_model(research.ROOT/'assets/lexical-v1.json.gz')
            for i,value,text in zip(present,values,texts):primary[i]=value;shadow[i]=predict_text(baseline,text)
        result=comparison(cases,primary,shadow,spec['analysis'])
        report.update(state='research_gate_passed' if result['statistical_gate_passed'] else 'research_gate_not_passed',
                      comparison=result,reason_counts=dict(Counter(p[1] for p in pairs)),
                      evidence_keys=[p[2] for p in pairs],values={'candidate':primary,'lexical':shadow})
    report.update(checked_at=datetime.now(timezone.utc).isoformat(),archive=metadata)
    research.save(DIRECTORY/'report.json',report)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    research.save(DIRECTORY/'reports'/f'{stamp}.json',report)
    print(json.dumps({key:report[key] for key in ['state','selected_assets','model_api_calls','eligible_for_promotion']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run'])
    prepare() if parser.parse_args().action=='prepare' else run()
