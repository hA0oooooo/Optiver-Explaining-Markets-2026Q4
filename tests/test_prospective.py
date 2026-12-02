from copy import deepcopy
from datetime import datetime,timedelta,timezone

import pytest

from experiments.evaluation.prospective_eval import evaluate

START=datetime(2026,10,22,20,tzinfo=timezone.utc)
MODEL={'intercept':.5,'offset':0.,'features':{}}
SPEC={'event_datetime_start_inclusive':START.isoformat(),'contest_event_window':['2026-10-12','2026-12-15'],
      'minimum_scorable_assets':100,'primary_policy':{'model':'deepseek-v4-pro','effort':'max','max_tokens':8192,'total_deadline_seconds':120},
      'analysis':{'minimum_coverage':.95,'paired_delta_r_squared_minimum_gain':.01,'day_cluster_bootstrap_95ci_lower_above':0},
      'limitations':'Synthetic unit fixtures only; never sent to the competition'}


def fixture(n=100,qualified=True):
    records,evidence=[],[]
    for i in range(n):
        t=START+timedelta(days=i//40,seconds=i%40)
        event={'event_id':f'e{i:03d}','event_type':'EARNINGS_RELEASE','event_datetime':t.isoformat(),
               'knowledge_cutoff':(t-timedelta(hours=1)).isoformat(),'prediction_deadline':(t+timedelta(minutes=5)).isoformat(),
               'focal_assets':[{'identifier_value':f'T{i:03d}'}]}
        records.append({**event,'status':'scored','event_returns':{f'T{i:03d}':{'car1':float(i)}},
                        'metrics':{'earnings_surprise':{'surprise_status':'ok','surprise':(i*17)%31}},'disclosure':{'items':[]}})
        receipt={'accepted':True,'submission_index':0,'status':'accepted'}
        if qualified:receipt.update(late=False,duplicate=False,pre_broadcast=False,invalid_event=False)
        evidence.append({'record_key':f'r{i}','event':event,'recorded_at':(t+timedelta(seconds=30)).isoformat(),
                         'api_request_succeeded':True,'api_receipt':receipt,
                         'predictions':[{'identifier_value':f'T{i:03d}','predicted_percentile':i/max(n-1,1)}],
                         'lexical_shadow':.5,'lexical_model':'lexical-v1',
                         'materials':{'items':[{'id':'earnings-call-facts','content':['guidance stable']}]},
                         'assets':[{'identifier_value':f'T{i:03d}','source':'llm','served_model':'deepseek-v4-pro',
                                    'effort':'max','max_tokens':8192,'timeout_seconds':120}]})
    return records,evidence


def test_ninety_nine_cases_do_not_produce_a_validation_score():
    rows,evidence=fixture(99)
    r=evaluate(SPEC,rows,evidence,MODEL)
    assert r['state']=='pending_samples' and r['selected_assets']==99
    assert 'acknowledged_diagnostic' not in r and not r['eligible_for_promotion']


def test_hundred_strong_acknowledgements_cannot_become_official_qualification():
    rows,evidence=fixture(qualified=False)
    r=evaluate(SPEC,rows,evidence,MODEL)
    assert r['acknowledged_diagnostic']['statistical_gate_passed']
    assert r['explicit_receipt_qualified_assets']==0 and r['state']=='pending_official_eligibility'
    assert not r['official_score_or_rank_proven'] and not r['eligible_for_promotion']


def test_explicit_flags_still_do_not_establish_an_official_score_or_rank():
    rows,evidence=fixture()
    r=evaluate(SPEC,rows,evidence,MODEL)
    assert r['explicitly_qualified_analysis']['statistical_gate_passed']
    assert r['state']=='analysis_passed_official_score_pending'
    assert not r['official_score_or_rank_proven'] and not r['eligible_for_promotion']


def test_five_missing_submissions_stay_in_denominator_and_use_mean_imputation():
    rows,evidence=fixture()
    r=evaluate(SPEC,rows,evidence[5:],MODEL)
    scored=r['explicitly_qualified_analysis']['primary']
    assert scored['n']==100 and scored['coverage']==95 and scored['imputed']==5
    assert r['values']['primary'][:5]==[None]*5
    assert r['reason_counts']['no_acknowledged_prediction']==5


def test_rank_universe_and_raw_missing_outcomes_are_not_filtered_to_the_scored_cohort():
    rows,evidence=fixture()
    old=deepcopy(rows[0]);old.update(event_id='old',event_datetime=(START-timedelta(days=1)).isoformat())
    old['event_returns']['T000']['car1']=-100
    outside=deepcopy(old);outside.update(event_id='outside',event_datetime='2026-10-01T20:00:00Z')
    outside['event_returns']['T000']['car1']=-200
    missing_s=deepcopy(rows[0]);missing_s['event_id']='a-missing-surprise'
    missing_s['metrics']['earnings_surprise']={'surprise_status':'unavailable','surprise':None}
    missing_s['event_returns']['T000']['car1']=-50
    missing_y=deepcopy(rows[0]);missing_y.update(event_id='b-missing-return',status='cancelled')
    missing_y['event_returns']['T000']['car1']=None
    r=evaluate(SPEC,rows+[old,outside,missing_s,missing_y],evidence,MODEL)
    assert r['rank_universe_raw_events']==103 and r['rank_universe_scorable_assets']==101
    assert r['outcomes'][0]['return_percentile']==pytest.approx(2/101)
    assert r['raw_post_start_events']==102
    assert r['raw_disposition_counts']=={'scorable':100,'missing_return':1,'missing_surprise':1}
    assert any(d['raw_status']=='cancelled' for d in r['raw_asset_dispositions'])


def test_duplicate_archive_rows_cannot_inflate_the_sample_size():
    rows,evidence=fixture(50)
    r=evaluate(SPEC,rows+deepcopy(rows),evidence,MODEL)
    assert r['state']=='invalid_archive_duplicates' and 'acknowledged_diagnostic' not in r


@pytest.mark.parametrize('kind',['late','not_accepted'])
def test_later_success_cannot_replace_an_earlier_flagged_submission(kind):
    rows,evidence=fixture()
    if kind=='late':evidence[0]['api_receipt']['late']=True
    else:evidence[0]['api_receipt']['accepted']=False
    later=deepcopy(evidence[0]);later['record_key']='later'
    later['recorded_at']=(START+timedelta(seconds=40)).isoformat()
    later['api_receipt']['late']=False
    later['api_receipt']['accepted']=True
    r=evaluate(SPEC,rows,evidence+[later],MODEL)
    assert r['values']['primary'][0] is None and r['values']['shadow'][0] is None
    assert r['reason_counts']['first_submission_rejected_or_flagged']==1


def test_a_single_event_date_cannot_supply_a_bootstrap_confidence_interval():
    rows,evidence=fixture()
    for i,(record,row) in enumerate(zip(rows,evidence)):
        t=START+timedelta(seconds=i)
        record['event_datetime']=t.isoformat()
        row['event']['event_datetime']=t.isoformat()
        row['event']['prediction_deadline']=(t+timedelta(minutes=5)).isoformat()
        row['recorded_at']=(t+timedelta(seconds=30)).isoformat()
    r=evaluate(SPEC,rows,evidence,MODEL)
    assert r['state']=='insufficient_date_clusters'
    assert r['acknowledged_diagnostic']['paired'] is None and not r['eligible_for_promotion']


def test_different_forecasts_without_first_submission_proof_are_ambiguous():
    rows,evidence=fixture(qualified=False)
    later=deepcopy(evidence[0]);later['record_key']='later'
    later['recorded_at']=(START+timedelta(seconds=40)).isoformat()
    later['predictions'][0]['predicted_percentile']=.9
    r=evaluate(SPEC,rows,evidence+[later],MODEL)
    assert r['values']['primary'][0] is None and r['reason_counts']['ambiguous_first_submission']==1


def test_server_first_tag_selects_the_reported_first_forecast_but_not_eligibility():
    rows,evidence=fixture(qualified=False)
    evidence[0]['api_receipt'].update(status='accepted_first',submission_index=1)
    later=deepcopy(evidence[0]);later['record_key']='later'
    later['api_receipt'].update(status='accepted_duplicate',submission_index=2)
    later['predictions'][0]['predicted_percentile']=.9
    # A later response may arrive first locally; the reported first tag is retained.
    later['recorded_at']=(START+timedelta(seconds=20)).isoformat()
    r=evaluate(SPEC,rows,[later]+evidence,MODEL)
    assert r['values']['primary'][0]==0
    assert r['state']=='pending_official_eligibility' and r['explicit_receipt_qualified_assets']==0


@pytest.mark.parametrize('change,reason',[('policy','policy_mismatch'),('shadow','shadow_replay_mismatch'),('fallback','fallback_value_mismatch')])
def test_policy_and_shadow_evidence_failures_cannot_be_hidden_by_high_coverage(change,reason):
    rows,evidence=fixture()
    if change=='policy':evidence[0]['assets'][0]['max_tokens']=4096
    elif change=='shadow':evidence[0]['lexical_shadow']=.9
    else:evidence[0]['assets'][0]['source']='fallback:daily_budget'
    r=evaluate(SPEC,rows,evidence,MODEL)
    assert r['reason_counts'][reason]==1
    assert r['state'] in ['policy_drift','invalid_evidence'] and not r['eligible_for_promotion']


def test_budget_fallback_is_retained_and_test_messages_are_ignored():
    rows,evidence=fixture()
    evidence[0]['assets'][0]['source']='fallback:daily_budget'
    evidence[0]['predictions'][0]['predicted_percentile']=.5
    test=deepcopy(evidence[0]);test['event']['event_type']='TEST';test['predictions'][0]['predicted_percentile']=.99
    r=evaluate(SPEC,rows,[test]+evidence,MODEL)
    assert r['values']['primary'][0]==.5 and r['source_counts']['fallback:daily_budget']==1
    assert r['explicitly_qualified_analysis']['primary']['n']==100


def test_late_archive_label_cannot_silently_change_the_frozen_membership():
    rows,evidence=fixture()
    original=evaluate(SPEC,rows,evidence,MODEL)
    early=deepcopy(rows[0]);early['event_id']='a-newly-scorable'
    r=evaluate(SPEC,rows+[early],evidence,MODEL,original['cases'])
    assert r['state']=='cohort_membership_drift' and 'acknowledged_diagnostic' not in r


def test_removing_a_previously_available_label_is_also_membership_drift():
    rows,evidence=fixture()
    original=evaluate(SPEC,rows,evidence,MODEL)
    rows[0]['event_returns']['T000']['car1']=None
    r=evaluate(SPEC,rows,evidence,MODEL,original['cases'])
    assert r['selected_assets']==99 and r['state']=='cohort_membership_drift'
    assert 'acknowledged_diagnostic' not in r
