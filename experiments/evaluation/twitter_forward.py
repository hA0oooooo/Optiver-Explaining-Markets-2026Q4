"""Frozen future-event replay for the CardiffNLP candidate; no official submissions."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import json

import joblib

from experiments import research
from experiments.text import twitter_sentiment_research as candidate
from experiments.text.embedding_research import combine,predictions
from explaining_markets.lexical import facts_text,load_model,predict_text
from experiments.evaluation.finbert_forward import digest,cohort,material_pair
from experiments.evaluation.prospective_eval import timestamp,comparison
from experiments.text.sentiment_inference import encode_bundles

DIRECTORY=research.RUN/'twitter-forward-v1'


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Forward candidate already frozen')
    result=json.loads((candidate.DIRECTORY/'report.json').read_text())
    original=json.loads((research.RUN/'prospective-v1/spec.json').read_text())
    assert result['temporal_gate_passed']
    assert datetime.now(timezone.utc)<timestamp(original['event_datetime_start_inclusive'])
    paths=['experiments/evaluation/twitter_forward.py','experiments/text/sentiment_inference.py','experiments/text/twitter_sentiment_research.py','experiments/evaluation/finbert_forward.py',
        'experiments/text/finbert_research.py','experiments/text/embedding_research.py','experiments/evaluation/prospective_eval.py','experiments/research.py','uv.lock',
        'src/explaining_markets/scoring.py','src/explaining_markets/lexical.py','assets/lexical-v1.json.gz']
    paths += [str((candidate.DIRECTORY/name).relative_to(research.ROOT)) for name in ['spec.json','selection.json','research-model.joblib.gz']]
    paths += [str((candidate.MODEL/name).relative_to(research.ROOT)) for name in
              ['config.json','vocab.json','merges.txt','special_tokens_map.json','model.safetensors','README.md','ATTRIBUTION.md']]
    research.save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'The unchanged Q2-selected CardiffNLP sentiment plus word model improves on lexical-v1 in subsequently occurring events',
        **{key:original[key] for key in ['event_datetime_start_inclusive','contest_event_window','analysis']},
        'minimum_scorable_assets':100,'candidate_config':result['selection']['config'],
        'encoder_model':candidate.MODEL_ID,'encoder_revision':candidate.REVISION,'license':'cc-by-4.0',
        'training_quarters':['2025Q4','2026Q1','2026Q2'],
        'input':'Only call facts from the earliest immutable production evidence attempt per event; neither model nor API success selects cases. Missing, late or cutoff-mismatched materials remain missing in both arms',
        'cohort':'First 100 scorable assets sorted by event time, event id, ticker, using full Contest ranks; retain raw cancelled and unscorable denominator. Freeze membership and actual materials on first full evaluation',
        'analysis_plan':'No scores before 100; scorer mean imputation, minimum 95% paired coverage, gain at least .01 and event-day bootstrap 95% CI lower above zero. No extra configurations or candidate changes after this freeze',
        'model_api_calls':0,'production_changed':False,'eligible_for_promotion':False,
        'limitations':'Preregistered local replay on subsequently occurring events, computed after materials collection. It does not measure live candidate latency or prove timely official candidate submissions, eligibility, score or rank. Production runtime and official-path evidence remain separate gates. This candidate is selected for its independently stated license, not by choosing the winner of future FinBERT and Pro results.',
        'frozen_files':{name:digest(research.ROOT/name) for name in paths}})
    print('CardiffNLP future replay frozen before first target event; no model API calls')


def run():
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    drift=[name for name,value in spec['frozen_files'].items() if digest(research.ROOT/name)!=value]
    if drift:raise ValueError('Frozen inputs changed: '+', '.join(drift))
    source=research.RUN/'prospective-v1';metadata=json.loads((source/'archive.json').read_text())
    with gzip.open(research.ROOT/metadata['snapshot'],'rt') as stream:records=[json.loads(line) for line in stream]
    assert len(records)==metadata['source']['events']
    cases,denominator=cohort(spec,records);identities=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
    report={'state':'pending_samples','selected_assets':len(cases),'minimum_scorable_assets':spec['minimum_scorable_assets'],
        **denominator,'cases':identities,'model_api_calls':0,'eligible_for_promotion':False,
        'official_score_or_rank_proven':False,'limitations':spec['limitations']}
    frozen=DIRECTORY/'cohort.json'
    if frozen.exists() and json.loads(frozen.read_text())['cases']!=identities:report['state']='cohort_membership_drift'
    elif len(cases)==spec['minimum_scorable_assets']:
        if not frozen.exists():research.save(frozen,{'cases':identities,'archive':metadata})
        attempts=defaultdict(list)
        for line in (source/'submission-evidence.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['event']['event_type']!='TEST':attempts[row['event']['event_id']].append(row)
        pairs=[material_pair(c,attempts[c['event_id']]) for c in cases]
        materials=[{'key':p[2],'reason':p[1],'bundle':p[0]} for p in pairs];material_freeze=DIRECTORY/'materials.json'
        if material_freeze.exists():assert json.loads(material_freeze.read_text())==materials,'Previously evaluated materials changed'
        else:research.save(material_freeze,materials)
        present=[i for i,p in enumerate(pairs) if p[0] is not None];primary=[None]*len(cases);shadow=[None]*len(cases)
        if present:
            bundles=[pairs[i][0] for i in present];config=json.loads((candidate.DIRECTORY/'spec.json').read_text())['encoder']
            features=encode_bundles(bundles,candidate.MODEL,config,candidate.preprocess)
            model=joblib.load(candidate.DIRECTORY/'research-model.joblib.gz');texts=[facts_text(b) for b in bundles]
            values=predictions(model['regressor'],combine(model['word'].transform(texts),features,model['config']['variant']),texts)
            baseline=load_model(research.ROOT/'assets/lexical-v1.json.gz')
            for i,value,text in zip(present,values,texts):primary[i]=value;shadow[i]=predict_text(baseline,text)
        analysis=comparison(cases,primary,shadow,spec['analysis'])
        report.update(state='research_gate_passed' if analysis['statistical_gate_passed'] else 'research_gate_not_passed',
            comparison=analysis,reason_counts=dict(Counter(p[1] for p in pairs)),
            evidence_keys=[p[2] for p in pairs],values={'candidate':primary,'lexical':shadow})
    report.update(checked_at=datetime.now(timezone.utc).isoformat(),archive=metadata)
    research.save(DIRECTORY/'report.json',report)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');research.save(DIRECTORY/'reports'/f'{stamp}.json',report)
    print(json.dumps({key:report[key] for key in ['state','selected_assets','model_api_calls','eligible_for_promotion']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run'])
    prepare() if parser.parse_args().action=='prepare' else run()
