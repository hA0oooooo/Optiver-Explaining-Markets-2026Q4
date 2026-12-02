from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import runpy

import pytest
import explaining_markets.sentiment as sentiment


def workspace(tmp_path,monkeypatch,rows):
    source=Path(__file__).resolve().parents[1]/'scripts/capture_candidate_shadow.py'
    script=tmp_path/'scripts/capture_candidate_shadow.py';script.parent.mkdir();script.write_bytes(source.read_bytes())
    data=tmp_path/'outputs/research';(data/'prospective-v1').mkdir(parents=True)
    (data/'twitter-forward-v1').mkdir();(data/'twitter-runtime-v1').mkdir()
    now=datetime.now(timezone.utc)
    (data/'twitter-forward-v1/spec.json').write_text(json.dumps({'event_datetime_start_inclusive':(now-timedelta(hours=1)).isoformat(),'created_at':(now-timedelta(hours=2)).isoformat()}))
    (data/'twitter-runtime-v1/spec.json').write_text(json.dumps({'frozen_files':{}}))
    path=data/'prospective-v1/submission-evidence.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    class LocalPredictor:
        regression={'source_revision':'fixed-test-checkpoint'}
        def __init__(self,*args,**kwargs):pass
        def predict(self,bundle):return .2 if bundle['items'][0]['content']==['early'] else .8
    monkeypatch.setattr(sentiment,'SentimentPredictor',LocalPredictor)
    return script,path,data/'live-candidate-shadow-v1/predictions.jsonl'


def row(event_id,event_hours_ago,record_minutes_ago,content='early',deadline_hours=1):
    now=datetime.now(timezone.utc)
    return {'record_key':event_id+content,'recorded_at':(now-timedelta(minutes=record_minutes_ago)).isoformat(),
        'event':{'event_id':event_id,'event_type':'EARNINGS_RELEASE','event_datetime':(now-timedelta(hours=event_hours_ago)).isoformat(),
                 'prediction_deadline':(now+timedelta(hours=deadline_hours)).isoformat(),'focal_assets':[{'identifier_value':'TEST'}]},
        'api_receipt':{},'api_request_succeeded':False,
        'materials':{'items':[{'id':'earnings-call-facts','content':[content]}]}}


def test_recently_delivered_old_events_do_not_enter_the_new_event_cohort(tmp_path,monkeypatch):
    script,_,output=workspace(tmp_path,monkeypatch,[row('old-event',2,0)])
    def forbidden(*args,**kwargs):pytest.fail('Loaded the candidate for a pre-start event')
    monkeypatch.setattr(sentiment,'SentimentPredictor',forbidden)
    with pytest.raises(SystemExit):runpy.run_path(str(script),run_name='__main__')
    assert not output.exists()


def test_first_materials_and_late_unsubmitted_shadows_are_both_preserved(tmp_path,monkeypatch):
    early=row('e1',.5,3);later=row('e1',.5,1,'later');late=row('e2',.5,2,deadline_hours=-1)
    script,_,output=workspace(tmp_path,monkeypatch,[later,late,early])
    runpy.run_path(str(script),run_name='__main__')
    rows=[json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows)==2 and rows[0]['source_record_key']=='e1early'
    assert rows[0]['predictions'][0]['predicted_percentile']==.2
    assert rows[0]['within_recorded_prediction_deadline'] and not rows[1]['within_recorded_prediction_deadline']
    assert all(not r['official_submission'] and not r['official_score_or_rank_proven'] and r['model_api_calls']==0 for r in rows)
    unchanged=output.read_bytes()
    with pytest.raises(SystemExit):runpy.run_path(str(script),run_name='__main__')
    assert output.read_bytes()==unchanged


def test_later_discovery_of_earlier_materials_cannot_overwrite_a_saved_forecast(tmp_path,monkeypatch):
    later=row('e1',.5,1,'later');script,path,output=workspace(tmp_path,monkeypatch,[later])
    runpy.run_path(str(script),run_name='__main__');unchanged=output.read_bytes()
    earlier=row('e1',.5,3)
    path.write_text(json.dumps(earlier)+'\n'+json.dumps(later)+'\n')
    with pytest.raises(AssertionError,match='Earlier material record appeared'):runpy.run_path(str(script),run_name='__main__')
    assert output.read_bytes()==unchanged
