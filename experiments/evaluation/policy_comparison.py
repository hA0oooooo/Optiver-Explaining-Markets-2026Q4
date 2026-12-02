"""Compare the fixed candidate with the observed live policy on matched materials."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import json

from experiments import research
from explaining_markets.lexical import load_model
from experiments.evaluation.finbert_forward import cohort,material_pair,digest
from experiments.evaluation.prospective_eval import timestamp,observation,prediction,comparison,reported_first

DIRECTORY=research.RUN/'policy-comparison-v1'
CANDIDATE=research.RUN/'twitter-forward-v1'
LIVE=research.RUN/'prospective-v1'


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Policy comparison already frozen')
    primary=json.loads((LIVE/'spec.json').read_text());candidate=json.loads((CANDIDATE/'spec.json').read_text())
    assert datetime.now(timezone.utc)<timestamp(primary['event_datetime_start_inclusive'])
    assert all(candidate[k]==primary[k] for k in ['event_datetime_start_inclusive','contest_event_window','minimum_scorable_assets','analysis'])
    for name,path in [('predict.py',research.ROOT/'src/explaining_markets/predict.py'),('lexical.py',research.ROOT/'src/explaining_markets/lexical.py'),('lexical-v1.json.gz',research.ROOT/'assets/lexical-v1.json.gz')]:
        assert (LIVE/name).read_bytes()==path.read_bytes()
    files=['experiments/evaluation/policy_comparison.py','src/explaining_markets/predict.py','src/explaining_markets/modal_app.py','src/explaining_markets/spending.py',
        'src/explaining_markets/research_costs.py','outputs/research/spending-policy.json',
        'outputs/research/prospective-v1/spec.json','outputs/research/twitter-forward-v1/spec.json']
    assert all(digest(research.ROOT/name)==value for name,value in candidate['frozen_files'].items())
    research.save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),
        **{key:primary[key] for key in ['event_datetime_start_inclusive','contest_event_window','minimum_scorable_assets','analysis','primary_policy']},
        'candidate':'Only the preselected CardiffNLP word-plus-sentiment alpha=10 model in twitter-forward-v1; no future winner selection',
        'comparison':'Candidate versus recorded Pro policy including its original budget/error lexical fallback, on the earliest common material attempt for each event',
        'matching':'Candidate material cache/key must exactly match earliest evidence. Missing, unacknowledged, flagged or mismatched live observations are missing in both arms; keep all selected assets and mean-impute, never use complete-case score denominators',
        'freeze':'Freeze cohort and paired observations at the first complete analysis; changed archive membership or observations are drift, not silent replacement',
        'model_api_calls':0,'promotion':'No automatic deployment or official score claim; local research comparison, production path and official eligibility/score remain separate',
        'limitations':'Matched first-materials diagnostic of the observed policy, not an uncapped Pro counterfactual or proof of official candidate submissions. Opaque served-model aliases may drift. Partial Contest rank universes can change. A gain against the old lexical control alone is insufficient to infer superiority over the live policy.',
        'frozen_files':{**candidate['frozen_files'],**{name:digest(research.ROOT/name) for name in files}}})
    print('Candidate-versus-live-policy comparison frozen before first target event')


def evaluate(spec,records,evidence,candidate_report,material_cache,model,frozen_cases=None,frozen_pairs=None):
    cases,denominator=cohort(spec,records);ids=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
    base={'state':'pending_samples','selected_assets':len(cases),'minimum_scorable_assets':spec['minimum_scorable_assets'],
        **denominator,'cases':ids,'eligible_for_promotion':False,'official_score_or_rank_proven':False,'model_api_calls':0}
    if frozen_cases is not None and frozen_cases!=ids:return {**base,'state':'cohort_membership_drift'}
    if len(cases)<spec['minimum_scorable_assets']:return base
    if candidate_report.get('cases')!=ids or 'values' not in candidate_report:return {**base,'state':'pending_matching_candidate_replay'}
    by_event=defaultdict(list)
    for row in evidence:
        if row['event']['event_type']!='TEST':by_event[row['event']['event_id']].append(row)
    pairs=[];corrupt=False
    for i,case in enumerate(cases):
        attempts=by_event[case['event_id']];bundle,reason,key=material_pair(case,attempts)
        identity={'key':key,'reason':reason,'bundle':bundle}
        if i>=len(material_cache) or identity!=material_cache[i] or candidate_report['evidence_keys'][i]!=key:
            corrupt=True;pairs.append({'candidate':None,'live_policy':None,'key':key,'reason':'candidate_material_mismatch','receipt_qualified':False,'live_source':None});continue
        value=candidate_report['values']['candidate'][i]
        if bundle is None:
            pairs.append({'candidate':None,'live_policy':None,'key':key,'reason':reason,'receipt_qualified':False,'live_source':None});continue
        first=min(attempts,key=lambda r:(timestamp(r['recorded_at']),r['record_key']))
        if not reported_first(first) or type(first['api_receipt'].get('submission_index')) is not int:
            pairs.append({'candidate':None,'live_policy':None,'key':key,'reason':'nonfirst_or_unverified_receipt','receipt_qualified':False,'live_source':None});continue
        primary,_,status,verified,source=observation(case,[first],model,spec['primary_policy'])
        if primary is not None and not prediction(value):
            corrupt=True;status='invalid_candidate_value';primary=None
        pairs.append({'candidate':value if primary is not None else None,'live_policy':primary,'key':key,
                      'reason':status,'receipt_qualified':bool(verified and primary is not None),'live_source':source})
    base.update(paired_observations=pairs,reason_counts=dict(Counter(p['reason'] for p in pairs)))
    if corrupt:return {**base,'state':'invalid_candidate_evidence'}
    if frozen_pairs is not None and frozen_pairs!=pairs:return {**base,'state':'paired_observation_drift'}
    main=[p['candidate'] for p in pairs];control=[p['live_policy'] for p in pairs]
    result=comparison(cases,main,control,spec['analysis'])
    qualified=sum(p['receipt_qualified'] for p in pairs)
    state='research_gate_not_passed'
    if result['statistical_gate_passed']:
        state='research_gate_passed_official_status_pending' if qualified<len(cases) else 'research_gate_passed_official_score_pending'
    base.update(state=state,comparison=result,explicit_receipt_qualified_assets=qualified,
        live_source_counts=dict(Counter(p['live_source'] for p in pairs if p['live_source'])),limitations=spec['limitations'])
    return base


def run():
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    assert all(digest(research.ROOT/name)==value for name,value in spec['frozen_files'].items()),'Frozen comparison inputs changed'
    metadata=json.loads((LIVE/'archive.json').read_text())
    with gzip.open(research.ROOT/metadata['snapshot'],'rt') as stream:records=[json.loads(line) for line in stream]
    assert len(records)==metadata['source']['events']
    evidence=[json.loads(line) for line in (LIVE/'submission-evidence.jsonl').read_text().splitlines()]
    cached=json.loads((CANDIDATE/'report.json').read_text())
    assert cached['archive']==metadata,'Candidate replay must use the same archive version'
    materials=CANDIDATE/'materials.json';material_cache=json.loads(materials.read_text()) if materials.exists() else []
    cohort_file=DIRECTORY/'cohort.json';pairs_file=DIRECTORY/'paired-observations.json'
    frozen=json.loads(cohort_file.read_text())['cases'] if cohort_file.exists() else None
    pairs=json.loads(pairs_file.read_text()) if pairs_file.exists() else None
    report=evaluate(spec,records,evidence,cached,material_cache,load_model(LIVE/'lexical-v1.json.gz'),frozen,pairs)
    report.update(checked_at=datetime.now(timezone.utc).isoformat(),archive=metadata)
    if 'comparison' in report:
        if not cohort_file.exists():research.save(cohort_file,{'cases':report['cases'],'archive':metadata})
        if not pairs_file.exists():research.save(pairs_file,report['paired_observations'])
    research.save(DIRECTORY/'report.json',report)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');research.save(DIRECTORY/'reports'/f'{stamp}.json',report)
    print(json.dumps({key:report[key] for key in ['state','selected_assets','model_api_calls','eligible_for_promotion','official_score_or_rank_proven']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run'])
    prepare() if parser.parse_args().action=='prepare' else run()
