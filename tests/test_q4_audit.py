import gzip
import json

import pytest

from experiments.evaluation import q4_audit
from experiments import research


def test_contest_window_is_applied_before_official_percentile_ranks(tmp_path,monkeypatch):
    monkeypatch.setattr(research,'ROOT',tmp_path)
    records=[]
    for i,(day,car) in enumerate([('01',100.),('10',-100.),('13',.01),('14',.02),('15',.03),('16',.04)]):
        records.append({'event_id':f'e{i}','event_type':'EARNINGS_RELEASE','event_datetime':f'2026-10-{day}T20:00:00+00:00',
                        'knowledge_cutoff':'2026-09-30T20:00:00+00:00','focal_assets':[{'identifier_value':'ACME'}],
                        'event_returns':{'ACME':{'car1':car}},'metrics':{'earnings_surprise':{'surprise_status':'ok','surprise':i}},
                        'disclosure':{'items':[{'id':'earnings-call-facts','content':['beat' if i%2 else 'miss']}]}})
    with gzip.open(tmp_path/'snapshot.gz','wt') as f:
        f.write('\n'.join(json.dumps(r) for r in records))
    model={'metadata':{'name':'test'},'intercept':.5,'offset':0,'features':{'beat':[1,.02],'miss':[1,-.02]}}
    with gzip.open(tmp_path/'model.gz','wt') as f:json.dump(model,f)
    spec={'snapshot':'snapshot.gz','model_path':'model.gz','model_metadata':model['metadata'],
          'source':{'events':6,'built_at':'2026-10-21T23:30:11+00:00'},'limitations':'fixture',
          'event_window':{'start':'2026-10-12','end_inclusive':'2026-12-15'}}
    (tmp_path/'spec.json').write_text(json.dumps(spec))
    original=research.period_cases
    observed={}
    def capture(rows):
        cases=original(rows)
        observed['n']=len(rows);observed['ranks']=[c['y'] for c in cases]
        return cases
    monkeypatch.setattr(research,'period_cases',capture)
    q4_audit.run(tmp_path)
    assert observed['n']==4
    assert observed['ranks']==pytest.approx([0,1/3,2/3,1])
    report=json.loads((tmp_path/'report.json').read_text())
    assert report['source_raw_events']==6 and report['raw_events']==4
    assert report['official_entry_score'] is False and report['model_api_calls']==0
