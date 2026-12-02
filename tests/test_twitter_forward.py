import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.evaluation import twitter_forward as tf
from test_finbert_forward import workspace
from test_prospective import MODEL


def setup(tmp_path,monkeypatch,n):
    target,source,rows,evidence=workspace(tmp_path,monkeypatch,n)
    monkeypatch.setattr(tf,'DIRECTORY',target)
    model=tmp_path/'candidate';model.mkdir();(model/'spec.json').write_text(json.dumps({'encoder':{}}))
    monkeypatch.setattr(tf.candidate,'DIRECTORY',model)
    return target,source,rows,evidence


def test_no_scoring_or_encoder_loading_before_one_hundred_future_assets(tmp_path,monkeypatch):
    target,_,_,_=setup(tmp_path,monkeypatch,99)
    monkeypatch.setattr(tf,'encode_bundles',lambda *args:pytest.fail('Too few future assets'))
    tf.run();report=json.loads((target/'report.json').read_text())
    assert report['state']=='pending_samples' and report['selected_assets']==99
    assert 'comparison' not in report and not (target/'cohort.json').exists()


def test_missing_future_materials_remain_in_denominator_and_success_is_not_official(tmp_path,monkeypatch):
    target,source,_,evidence=setup(tmp_path,monkeypatch,100)
    (source/'submission-evidence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in evidence[5:]))
    monkeypatch.setattr(tf,'encode_bundles',lambda bundles,*args:np.column_stack([np.linspace(0,1,len(bundles)),np.zeros((len(bundles),8))]))
    monkeypatch.setattr(tf.joblib,'load',lambda _:{'word':SimpleNamespace(transform=lambda _:None),'regressor':None,'config':{'variant':'sentiment'}})
    monkeypatch.setattr(tf,'predictions',lambda reg,x,texts:x[:,0].toarray().ravel().tolist())
    monkeypatch.setattr(tf,'load_model',lambda _:MODEL)
    tf.run();report=json.loads((target/'report.json').read_text())
    assert report['state']=='research_gate_passed'
    assert report['comparison']['primary']['n']==100 and report['comparison']['primary']['coverage']==95
    assert report['comparison']['primary']['imputed']==5 and report['values']['candidate'][:5]==[None]*5
    assert report['reason_counts']['missing_evidence']==5
    assert not report['eligible_for_promotion'] and not report['official_score_or_rank_proven']
    evidence[5]['materials']['items'][0]['content']=['Replaced after scoring']
    (source/'submission-evidence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in evidence[5:]))
    with pytest.raises(AssertionError,match='Previously evaluated materials changed'):tf.run()


def test_new_checkpoint_cannot_reuse_the_frozen_future_validation(tmp_path,monkeypatch):
    target,_,_,_=setup(tmp_path,monkeypatch,100)
    path=tmp_path/'weights';path.write_bytes(b'changed')
    spec=json.loads((target/'spec.json').read_text());spec['frozen_files']={str(path):'previous'}
    (target/'spec.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='Frozen inputs changed'):tf.run()


def test_future_membership_cannot_change_after_a_label_is_withdrawn(tmp_path,monkeypatch):
    target,_,_,_=setup(tmp_path,monkeypatch,99)
    (target/'cohort.json').write_text(json.dumps({'cases':[{'event_id':'withdrawn','ticker':'X'}]}))
    tf.run();report=json.loads((target/'report.json').read_text())
    assert report['state']=='cohort_membership_drift' and 'comparison' not in report
