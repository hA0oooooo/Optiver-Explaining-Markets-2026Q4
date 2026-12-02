"""Evaluate the frozen forward cohort; acknowledgements never prove eligibility."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
import os

from dotenv import load_dotenv
import httpx

from experiments import research
from explaining_markets.lexical import facts_text, load_model, predict_text

DIRECTORY=research.RUN/'prospective-v1'


def timestamp(value):
    if not isinstance(value,str):return None
    try:return datetime.fromisoformat(value.replace('Z','+00:00')).astimezone(timezone.utc)
    except ValueError:return None


def prediction(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1


def flag(receipt,name):
    values=[receipt[key] for key in [name,'is_'+name] if isinstance(receipt.get(key),bool)]
    return any(values) if values else None


def reported_first(row):
    receipt=row['api_receipt']
    return receipt.get('accepted') is True and receipt.get('status')=='accepted_first' and receipt.get('submission_index')==1


def observation(case, attempts, model, policy):
    """Return a local pair separately from the stronger explicit eligibility proof."""
    ticker=case['ticker']
    successes=[r for r in attempts if r['api_request_succeeded']
               and any(p['identifier_value']==ticker for p in r['predictions'])]
    successes.sort(key=lambda r:(timestamp(r['api_receipt'].get('received_at')) or timestamp(r['recorded_at']),r.get('record_key','')))
    if not successes:return None,None,'no_acknowledged_prediction',False,None
    first_tags=[row for row in successes if reported_first(row)]
    if len(first_tags)>1:return None,None,'ambiguous_first_submission',False,None
    row=first_tags[0] if first_tags else successes[0]
    receipt=row['api_receipt']
    flags={name:flag(receipt,name) for name in ['late','duplicate','pre_broadcast','invalid_event']}
    if receipt.get('accepted') is False or any(value is True for value in flags.values()):
        return None,None,'first_submission_rejected_or_flagged',False,None
    main=next(p['predicted_percentile'] for p in row['predictions'] if p['identifier_value']==ticker)
    shadow=row.get('lexical_shadow')
    if not prediction(main) or not prediction(shadow):return None,None,'invalid_or_missing_value',False,None
    # Unknown first-submission status cannot be repaired by choosing a later better forecast.
    if not first_tags and any(value is None for value in flags.values()) and len(successes)>1:
        pairs={(next(p['predicted_percentile'] for p in r['predictions'] if p['identifier_value']==ticker),r.get('lexical_shadow')) for r in successes}
        if len(pairs)>1:return None,None,'ambiguous_first_submission',False,None
    event=row['event']
    if timestamp(event.get('event_datetime'))!=timestamp(case['event_datetime']):
        return None,None,'event_metadata_mismatch',False,None
    deadlines=[timestamp(value) for value in [event.get('prediction_deadline'),receipt.get('prediction_deadline')] if timestamp(value)]
    received=timestamp(receipt.get('received_at')) or timestamp(row.get('recorded_at'))
    if not deadlines or not received or received>=min(deadlines):return None,None,'submission_time_unverified',False,None
    if row.get('lexical_model')!='lexical-v1' or abs(predict_text(model,facts_text(row['materials']))-shadow)>1e-10:
        return None,None,'shadow_replay_mismatch',False,None
    asset=next((a for a in row['assets'] if a['identifier_value']==ticker),{})
    if any(asset.get(key)!=policy[key] for key in ['effort','max_tokens']):
        return None,None,'policy_mismatch',False,None
    if asset.get('timeout_seconds')!=policy['total_deadline_seconds'] or asset.get('source')=='lexical':
        return None,None,'policy_mismatch',False,None
    source=asset.get('source','unknown')
    if source not in ('llm','cached') and not source.startswith('fallback:'):
        return None,None,'policy_mismatch',False,source
    if source=='llm' and asset.get('served_model')!=policy['model']:
        return None,None,'policy_mismatch',False,source
    if source.startswith('fallback:') and abs(main-shadow)>1e-10:
        return None,None,'fallback_value_mismatch',False,source
    cutoff_matches=timestamp(event.get('knowledge_cutoff'))==timestamp(case['knowledge_cutoff'])
    verified=all(value is False for value in flags.values()) and cutoff_matches
    return main,shadow,'explicit_eligibility' if verified else 'eligibility_unverified',verified,source


def comparison(cases,primary,shadow,gate):
    p,s=research.score(cases,primary),research.score(cases,shadow)
    days=len({c['event_datetime'][:10] for c in cases})
    paired=None
    if days>=2 and p['coverage']>=2 and s['coverage']>=2:
        paired=research.paired_gain(cases,shadow,primary)
    interval=paired and paired['day_cluster_bootstrap_95ci']
    passed=bool(paired and paired['gain'] is not None and interval
                and min(p['coverage'],s['coverage'])>=len(cases)*gate['minimum_coverage']
                and paired['gain']>=gate['paired_delta_r_squared_minimum_gain']
                and interval[0]>gate['day_cluster_bootstrap_95ci_lower_above'])
    return {'primary':p,'shadow':s,'paired':paired,'day_clusters':days,'statistical_gate_passed':passed}


def evaluate(spec, records, evidence, model, frozen_cases=None):
    start=timestamp(spec['event_datetime_start_inclusive'])
    lo,hi=spec['contest_event_window']
    records=[r for r in records if lo<=timestamp(r['event_datetime']).date().isoformat()<=hi]
    raw_keys=[(r['event_id'],a['identifier_value']) for r in records for a in r['focal_assets']]
    base={'state':'pending_samples','official_eligibility_proven':False,'official_score_or_rank_proven':False,
          'eligible_for_promotion':False,'minimum_scorable_assets':spec['minimum_scorable_assets'],
          'rank_universe_raw_events':len(records),'model_api_calls':0,'selected_assets':0,
          'available_post_start_assets':None,'cases':[]}
    if len(set(raw_keys))!=len(raw_keys):return {**base,'state':'invalid_archive_duplicates'}
    full=research.period_cases(records)
    cases=sorted([c for c in full if timestamp(c['event_datetime'])>=start],
                 key=lambda c:(timestamp(c['event_datetime']),c['event_id'],c['ticker']))[:spec['minimum_scorable_assets']]
    base.update(available_post_start_assets=sum(timestamp(c['event_datetime'])>=start for c in full),
                rank_universe_scorable_assets=len(full),selected_assets=len(cases),
                cases=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases])
    limit=(timestamp(cases[-1]['event_datetime']),cases[-1]['event_id'],cases[-1]['ticker']) if len(cases)==spec['minimum_scorable_assets'] else None
    dispositions=[]
    raw_events=[]
    for r in records:
        t=timestamp(r['event_datetime'])
        if t<start or (limit and (t,r['event_id'])>limit[:2]):continue
        raw_events.append(r)
        surprise=(r.get('metrics') or {}).get('earnings_surprise') or {}
        have_surprise=surprise.get('surprise_status')=='ok' and surprise.get('surprise') is not None
        for a in r['focal_assets']:
            ticker=a['identifier_value']
            if limit and (t,r['event_id'],ticker)>limit:continue
            have_return=(r.get('event_returns') or {}).get(ticker,{}).get('car1') is not None
            kind='scorable' if have_return and have_surprise else 'missing_return_and_surprise' if not have_return and not have_surprise else 'missing_return' if not have_return else 'missing_surprise'
            dispositions.append({'event_id':r['event_id'],'ticker':ticker,'disposition':kind,'raw_status':r.get('status','unspecified')})
    base.update(raw_post_start_events=len(raw_events),raw_asset_dispositions=dispositions,
                raw_disposition_counts=dict(Counter(r['disposition'] for r in dispositions)))
    if frozen_cases is not None and frozen_cases!=base['cases']:
        return {**base,'state':'cohort_membership_drift'}
    if len(cases)<spec['minimum_scorable_assets']:
        return base
    by_event=defaultdict(list)
    for row in evidence:
        if row['event'].get('event_type')!='TEST':by_event[row['event']['event_id']].append(row)
    base['cohort_evidence_keys']=sorted({row.get('record_key','unkeyed') for c in cases for row in by_event[c['event_id']]})
    observations=[observation(c,by_event[c['event_id']],model,spec['primary_policy']) for c in cases]
    primary=[r[0] for r in observations];shadow=[r[1] for r in observations]
    verified_primary=[r[0] if r[3] else None for r in observations]
    verified_shadow=[r[1] if r[3] else None for r in observations]
    diagnostic=comparison(cases,primary,shadow,spec['analysis'])
    verified=comparison(cases,verified_primary,verified_shadow,spec['analysis'])
    counts=Counter(r[2] for r in observations)
    uncertain={'eligibility_unverified','ambiguous_first_submission','submission_time_unverified'}
    corrupted={'event_metadata_mismatch','shadow_replay_mismatch','fallback_value_mismatch','invalid_or_missing_value'}
    state='pending_official_eligibility' if any(counts[key] for key in uncertain) else 'analysis_passed_official_score_pending' if verified['statistical_gate_passed'] else 'analysis_gate_not_passed'
    if diagnostic['day_clusters']<2:state='insufficient_date_clusters'
    if any(counts[key] for key in corrupted):state='invalid_evidence'
    if counts['policy_mismatch']:state='policy_drift'
    base.update(state=state,reason_counts=dict(counts),source_counts=dict(Counter(r[4] for r in observations if r[4])),
                acknowledged_diagnostic=diagnostic,explicitly_qualified_analysis=verified,
                explicit_receipt_qualified_assets=sum(r[3] for r in observations),
                outcomes=[{'return_percentile':c['y'],'surprise_percentile':c['surprise_pct']} for c in cases],
                values={'primary':primary,'shadow':shadow},limitations=spec['limitations'])
    return base


def snapshot():
    load_dotenv(research.ROOT/'.env')
    with httpx.Client(timeout=60) as client:
        response=client.get('https://api.explainingmarkets.ai/v1/archive',headers={'X-API-Key':os.environ['EM_API_KEY']})
        response.raise_for_status()
        source=next(f for f in response.json()['files'] if f['quarter']=='2026Q4')
        stamp=timestamp(source['built_at']).strftime('%Y%m%dT%H%M%SZ')
        path=research.ROOT/'data/snapshots'/f'2026Q4-{stamp}.jsonl.gz'
        if not path.exists():
            try:
                downloaded=client.get(source['url']);downloaded.raise_for_status()
            except httpx.HTTPError as exc:raise RuntimeError(f'Archive download failed: {type(exc).__name__}') from None
            assert len(downloaded.content)==source['bytes']
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(downloaded.content)
        assert path.stat().st_size==source['bytes']
    metadata={'snapshot':str(path.relative_to(research.ROOT)),
              'source':{key:source[key] for key in ['quarter','key','events','bytes','sealed','built_at','event_datetime_min','event_datetime_max']}}
    research.save(DIRECTORY/'archive.json',metadata)
    print(json.dumps(metadata))


def run():
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    metadata=json.loads((DIRECTORY/'archive.json').read_text())
    with gzip.open(research.ROOT/metadata['snapshot'],'rt') as stream:records=[json.loads(line) for line in stream]
    assert len(records)==metadata['source']['events']
    evidence=[json.loads(line) for line in (DIRECTORY/'submission-evidence.jsonl').read_text().splitlines()]
    model=load_model(DIRECTORY/'lexical-v1.json.gz')
    cohort=DIRECTORY/'cohort.json'
    frozen=json.loads(cohort.read_text())['cases'] if cohort.exists() else None
    sources={'predict.py':research.ROOT/'src/explaining_markets/predict.py','lexical.py':research.ROOT/'src/explaining_markets/lexical.py',
             'lexical-v1.json.gz':research.ROOT/'assets/lexical-v1.json.gz'}
    drift=[name for name,path in sources.items() if path.read_bytes()!=(DIRECTORY/name).read_bytes()]
    if drift:
        report={'state':'frozen_runtime_drift','changed_files':drift,'selected_assets':0,
                'minimum_scorable_assets':spec['minimum_scorable_assets'],'available_post_start_assets':None,
                'eligible_for_promotion':False,'official_score_or_rank_proven':False,'model_api_calls':0}
    else:report=evaluate(spec,records,evidence,model,frozen)
    report.update(checked_at=datetime.now(timezone.utc).isoformat(),archive=metadata)
    if report['selected_assets']==spec['minimum_scorable_assets'] and 'cases' in report and not cohort.exists():
        research.save(cohort,{'cases':report['cases'],'archive':metadata})
    research.save(DIRECTORY/'report.json',report)
    stamp=timestamp(metadata['source']['built_at']).strftime('%Y%m%dT%H%M%SZ')
    checked=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    research.save(DIRECTORY/'reports'/stamp/f'{checked}.json',report)
    print(json.dumps({key:report.get(key) for key in ['state','selected_assets','minimum_scorable_assets','available_post_start_assets','reason_counts','eligible_for_promotion','official_score_or_rank_proven']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['snapshot','run'])
    args=parser.parse_args()
    snapshot() if args.action=='snapshot' else run()
