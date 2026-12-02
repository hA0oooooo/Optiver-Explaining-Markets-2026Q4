from copy import deepcopy

from experiments.evaluation.policy_comparison import evaluate
from test_prospective import fixture,SPEC,MODEL,START
from datetime import timedelta


def data(n=100):
    rows,evidence=fixture(n,qualified=False)
    for row in evidence:
        row['predictions'][0]['predicted_percentile']=.5
        row['assets'][0]['source']='fallback:daily_budget'
        row['api_receipt'].update(status='accepted_first',submission_index=1)
    cases=[{'event_id':r['event_id'],'ticker':r['focal_assets'][0]['identifier_value']} for r in rows]
    cached={'cases':cases,'values':{'candidate':[i/max(n-1,1) for i in range(n)]},'evidence_keys':[r['record_key'] for r in evidence]}
    materials=[{'key':r['record_key'],'reason':'paired','bundle':deepcopy(r['materials'])} for r in evidence]
    return rows,evidence,cached,materials


def test_fewer_than_hundred_does_not_compare_the_candidate_with_live_policy():
    rows,evidence,cache,materials=data(99)
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    assert result['state']=='pending_samples' and 'comparison' not in result


def test_gain_over_the_budgeted_live_policy_is_still_not_an_official_score():
    rows,evidence,cache,materials=data()
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    assert result['comparison']['statistical_gate_passed']
    assert result['live_source_counts']=={'fallback:daily_budget':100}
    assert result['state']=='research_gate_passed_official_status_pending'
    assert not result['eligible_for_promotion'] and not result['official_score_or_rank_proven']


def test_failed_live_delivery_is_missing_for_both_algorithms_without_dropping_cases():
    rows,evidence,cache,materials=data()
    for row in evidence[:5]:row['api_request_succeeded']=False
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    for name in ['primary','shadow']:
        score=result['comparison'][name]
        assert score['n']==100 and score['coverage']==95 and score['imputed']==5
    assert all(p['candidate'] is None and p['live_policy'] is None for p in result['paired_observations'][:5])


def test_later_acknowledgement_cannot_repair_the_first_material_attempt():
    rows,evidence,cache,materials=data()
    evidence[0]['api_request_succeeded']=False
    later=deepcopy(evidence[0]);later.update(api_request_succeeded=True,record_key='later',recorded_at=(START+timedelta(seconds=40)).isoformat())
    result=evaluate(SPEC,rows,evidence+[later],cache,materials,MODEL)
    assert result['paired_observations'][0]['candidate'] is None
    assert result['paired_observations'][0]['key']=='r0'


def test_changed_materials_under_same_record_key_are_corruption_not_a_small_missing_case():
    rows,evidence,cache,materials=data()
    evidence[0]['materials']['items'][0]['content']=['Different facts under the same key']
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    assert result['state']=='invalid_candidate_evidence' and 'comparison' not in result


def test_changed_past_policy_values_cannot_silently_rewrite_the_comparison():
    rows,evidence,cache,materials=data()
    original=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    evidence[0]['assets'][0]['source']='llm';evidence[0]['predictions'][0]['predicted_percentile']=.7
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL,frozen_pairs=original['paired_observations'])
    assert result['state']=='paired_observation_drift' and 'comparison' not in result


def test_acknowledgements_without_the_first_receipt_tag_are_missing_in_both_arms():
    rows,evidence,cache,materials=data()
    for row in evidence:row['api_receipt'].update(status='accepted',submission_index=0)
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    assert result['comparison']['primary']['coverage']==0 and result['comparison']['shadow']['coverage']==0
    assert not result['comparison']['statistical_gate_passed']


def test_duplicate_or_boolean_index_cannot_masquerade_as_first_submission():
    rows,evidence,cache,materials=data()
    evidence[0]['api_receipt'].update(status='accepted_duplicate',submission_index=2)
    evidence[1]['api_receipt']['submission_index']=True
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    assert all(r['candidate'] is None and r['live_policy'] is None for r in result['paired_observations'][:2])


def test_withdrawn_label_cannot_replace_the_already_observed_policy_cohort():
    rows,evidence,cache,materials=data()
    original=evaluate(SPEC,rows,evidence,cache,materials,MODEL)
    rows[0]['event_returns']['T000']['car1']=None
    result=evaluate(SPEC,rows,evidence,cache,materials,MODEL,frozen_cases=original['cases'])
    assert result['state']=='cohort_membership_drift' and result['selected_assets']==99
    assert 'comparison' not in result
