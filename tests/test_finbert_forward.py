from copy import deepcopy
from datetime import timedelta
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.evaluation import finbert_forward as ff
from test_prospective import fixture, SPEC, START, MODEL


def workspace(tmp_path,monkeypatch,n):
    root=tmp_path/'research';source=root/'prospective-v1';source.mkdir(parents=True)
    target=root/'finbert-forward-v1';target.mkdir()
    rows,evidence=fixture(n)
    archive=tmp_path/'archive.gz'
    with gzip.open(archive,'wt') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    (source/'archive.json').write_text(json.dumps({'snapshot':str(archive),'source':{'events':n}}))
    (source/'submission-evidence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in evidence))
    (target/'spec.json').write_text(json.dumps({**SPEC,'frozen_files':{},'limitations':'Synthetic test'}))
    monkeypatch.setattr(ff,'DIRECTORY',target);monkeypatch.setattr(ff.research,'RUN',root)
    return target,source,rows,evidence


def test_forward_replay_does_not_encode_or_score_ninety_nine_assets(tmp_path,monkeypatch):
    target,_,_,_=workspace(tmp_path,monkeypatch,99)
    monkeypatch.setattr(ff,'encode_bundles',lambda _:pytest.fail('Encoded before minimum cohort'))
    ff.run()
    report=json.loads((target/'report.json').read_text())
    assert report['state']=='pending_samples' and report['selected_assets']==99
    assert 'comparison' not in report and not (target/'cohort.json').exists()


def test_material_selection_ignores_api_success_but_never_repairs_earliest_attempt():
    rows,evidence=fixture(1);cases,_=ff.cohort(SPEC,rows)
    first=evidence[0];first['api_request_succeeded']=False
    bundle,reason,_=ff.material_pair(cases[0],[first])
    assert bundle==first['materials'] and reason=='paired'
    later=deepcopy(first);later['record_key']='later';later['recorded_at']=(START+timedelta(seconds=40)).isoformat()
    first.pop('materials')
    assert ff.material_pair(cases[0],[later,first])==(None,'missing_materials','r0')


@pytest.mark.parametrize('change,reason',[('late','materials_time_unverified'),('cutoff','event_metadata_mismatch')])
def test_late_materials_and_cutoff_changes_are_not_treated_as_paired(change,reason):
    rows,evidence=fixture(1);cases,_=ff.cohort(SPEC,rows)
    if change=='late':evidence[0]['recorded_at']=evidence[0]['event']['prediction_deadline']
    else:evidence[0]['event']['knowledge_cutoff']='2026-10-01T00:00:00Z'
    assert ff.material_pair(cases[0],evidence)[1]==reason


def test_archive_missing_labels_are_retained_and_duplicate_rows_rejected():
    rows,_=fixture();missing=deepcopy(rows[0]);missing['event_id']='a-cancelled'
    missing['status']='cancelled';missing['event_returns']['T000']['car1']=None
    cases,counts=ff.cohort(SPEC,rows+[missing])
    assert len(cases)==100 and counts['raw_disposition_counts']=={'scorable':100,'missing_return':1}
    assert any(row['raw_status']=='cancelled' for row in counts['raw_asset_dispositions'])
    with pytest.raises(ValueError,match='Duplicate'):ff.cohort(SPEC,rows+deepcopy(rows))


def test_replay_statistical_success_cannot_prove_official_score_or_deploy(tmp_path,monkeypatch):
    target,source,_,evidence=workspace(tmp_path,monkeypatch,100)
    monkeypatch.setattr(ff,'encode_bundles',lambda bundles:np.column_stack([np.linspace(0,1,len(bundles)),np.zeros((len(bundles),8))]))
    fitted=SimpleNamespace(transform=lambda _:None)
    monkeypatch.setattr(ff.joblib,'load',lambda _:{'word':fitted,'regressor':None,'config':{'variant':'sentiment'}})
    monkeypatch.setattr(ff.embedding_research,'predictions',lambda reg,x,texts:x[:,0].toarray().ravel().tolist())
    monkeypatch.setattr(ff,'load_model',lambda _:MODEL)
    ff.run();report=json.loads((target/'report.json').read_text())
    assert report['state']=='research_gate_passed' and report['comparison']['primary']['n']==100
    assert report['comparison']['primary']['coverage']==100
    assert report['research_only'] and not report['eligible_for_promotion'] and not report['official_score_or_rank_proven']
    assert (target/'materials.json').exists()
    evidence[0]['materials']['items'][0]['content']=['Changed after viewing scores']
    (source/'submission-evidence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in evidence))
    with pytest.raises(AssertionError,match='Previously evaluated materials changed'):ff.run()


def test_frozen_source_drift_stops_before_outcomes_are_scored(tmp_path,monkeypatch):
    target,_,_,_=workspace(tmp_path,monkeypatch,100)
    source=tmp_path/'source.py';source.write_text('changed')
    spec=json.loads((target/'spec.json').read_text());spec['frozen_files']={str(source):'old'}
    (target/'spec.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='Frozen replay inputs changed'):ff.run()


def test_previously_viewed_cohort_cannot_change_after_label_withdrawal(tmp_path,monkeypatch):
    target,_,rows,_=workspace(tmp_path,monkeypatch,99)
    (target/'cohort.json').write_text(json.dumps({'cases':[{'event_id':'withdrawn','ticker':'X'}]}))
    ff.run();report=json.loads((target/'report.json').read_text())
    assert report['state']=='cohort_membership_drift' and 'comparison' not in report
