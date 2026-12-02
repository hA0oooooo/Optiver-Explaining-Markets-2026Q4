from datetime import datetime, timezone
from io import StringIO
import json
import pytest

from experiments.llm import cloud_research
from experiments import research
from explaining_markets import research_cloud
from explaining_markets.research_costs import price_factor, usd


def test_price_quote_covers_peak_boundaries_and_utc_conversion():
    assert price_factor(datetime.fromisoformat('2026-10-22T09:59:00+00:00')) == 1
    assert price_factor(datetime.fromisoformat('2026-10-22T10:00:00+00:00')) == .5
    assert price_factor(datetime.fromisoformat('2026-10-23T00:59:00+00:00')) == 1
    assert price_factor(datetime.fromisoformat('2026-10-22T18:30:00+08:00')) == .5
    assert price_factor(datetime.fromisoformat('2026-10-24T09:00:00+00:00')) == .5
    assert usd({'prompt_tokens':100,'completion_tokens':200},.5) == usd({'prompt_tokens':100,'completion_tokens':200})/2


def test_cloud_payload_does_not_send_outcomes_or_reference_predictions():
    case={'bundle':{'items':[{'id':'earnings-call-facts','content':['facts']}]},'ticker':'ACME',
          'event_type':'EARNINGS_RELEASE','y':'DO_NOT_SEND','car1':'DO_NOT_SEND',
          'surprise_pct':'DO_NOT_SEND','references':{'model':'DO_NOT_SEND'}}
    strategy={'system_prompt':'frozen','model':'deepseek-v4-pro','effort':'max','protocol':4}
    job=cloud_research.model_job(case,strategy,{'request_id':'r1'})
    assert set(job)=={'request_id','bundle','ticker','event_type','system_prompt','config'}
    assert 'DO_NOT_SEND' not in json.dumps(job)


@pytest.mark.parametrize("kind", ["APIConnectionError", "RateLimitError"])
def test_worker_stops_starting_requests_after_three_transport_failures(monkeypatch,capsys,kind):
    called=[]
    def broken(job):
        called.append(job['request_id'])
        return {'request_id':job['request_id'],'status':'error','started':True,'error_type':kind}
    monkeypatch.setattr(research_cloud,'execute',broken)
    research_cloud.run({'workers':1,'jobs':[{'request_id':str(i)} for i in range(8)]})
    results=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(called)==3
    assert sum(r['status']=='not_started' for r in results)==5


@pytest.mark.parametrize("status", [401, 402, 403])
def test_worker_stops_immediately_when_provider_is_unavailable(monkeypatch,capsys,status):
    def unavailable(job):
        return {'request_id':job['request_id'],'status':'error','started':True,'http_status':status}
    monkeypatch.setattr(research_cloud,'execute',unavailable)
    research_cloud.run({'workers':1,'jobs':[{'request_id':str(i)} for i in range(8)]})
    results=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sum(r['status']=='error' for r in results)==1
    assert sum(r['status']=='not_started' for r in results)==7


def test_worker_records_provider_status_without_response_body(monkeypatch):
    class Unavailable(Exception):
        status_code=402
        code='insufficient_balance'
    def fail(**kwargs):
        raise Unavailable('secret-bearing body must not be recorded')
    monkeypatch.setattr(research_cloud,'_ask_llm',fail)
    result=research_cloud.execute({'request_id':'r1','bundle':{},'ticker':'ACME','event_type':'EARNINGS_RELEASE',
                                   'system_prompt':'frozen','config':{'model':'deepseek-v4-pro','effort':'max','max_tokens':8192}})
    assert result['http_status']==402 and result['provider_code']=='insufficient_balance'
    assert 'secret-bearing' not in json.dumps(result)


@pytest.mark.parametrize('seconds,expected',[(.1,'error'),(1.,'ok')])
def test_configured_worker_deadline_controls_the_actual_async_request(monkeypatch,seconds,expected):
    import asyncio
    import httpx
    from openai import AsyncOpenAI
    from explaining_markets import predict as predictor
    started=[];cancelled=[]
    async def response(request):
        started.append(True)
        try:
            await asyncio.sleep(.3)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return httpx.Response(200,headers={'content-type':'text/event-stream'},content='data: '+json.dumps({'id':'offline','object':'chat.completion.chunk','created':0,'model':'deepseek-v4-pro',
            'choices':[{'index':0,'delta':{'role':'assistant','content':'{"predicted_percentile":0.6}'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}})+'\n\ndata: [DONE]\n\n')
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-key')
    monkeypatch.setattr(predictor,'AsyncOpenAI',lambda **kwargs:AsyncOpenAI(
        **kwargs,http_client=httpx.AsyncClient(transport=httpx.MockTransport(response))))
    result=research_cloud.execute({'request_id':'deadline','bundle':{'items':[]},'ticker':'ACME','event_type':'EARNINGS_RELEASE',
        'system_prompt':'frozen JSON','config':{'model':'deepseek-v4-pro','effort':'max','max_tokens':8192,'timeout_seconds':seconds}})
    assert result['status']==expected
    if expected=='error':
        assert result['error_type']=='TimeoutError' and len(started)<=1 and cancelled==started
    else:
        assert result['prediction']==.6 and started==[True] and not cancelled


def test_recovering_a_cloud_receipt_reconciles_a_reservation_once(tmp_path,monkeypatch):
    monkeypatch.setattr(research,'RUN',tmp_path)
    directory=tmp_path/'cloud';directory.mkdir()
    monkeypatch.setattr(cloud_research,'DIRECTORY',directory)
    monkeypatch.setenv('DEEPSEEK_API_KEY','offline-key')
    original=research.Budget(10,1)
    row={'key':'k1','price_factor':.5,'reserved_usd_upper':.05}
    original.reserve(row,.05)
    receipt={'request_id':row['request_id'],'status':'ok','prediction':.7,'started':True,
             'usage':{'prompt_tokens':100,'completion_tokens':200}}
    class Sandbox:
        object_id='sb-test'
        returncode=0
        def __init__(self):
            self.stdout=StringIO(json.dumps(receipt)+'\n')
            self.stderr=StringIO('')
        def wait(self):pass
        def terminate(self):pass
    monkeypatch.setattr(cloud_research.modal.Sandbox,'from_id',lambda key:Sandbox())
    restarted=research.Budget(10,1)
    runtime={'sandbox_id':'sb-test','rows':[row],'batch':1,'state':'running'}
    cloud_research.collect(runtime,restarted,recovered=True)
    expected=usd(receipt['usage'],.5)
    assert abs(restarted.spent-expected)<1e-12
    cloud_research.collect(runtime,restarted,recovered=True)
    assert abs(restarted.spent-expected)<1e-12
    assert len((tmp_path/'calls.jsonl').read_text().splitlines())==2


def test_cloud_protocol_preserves_frozen_cases_and_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(research,'RUN',tmp_path)
    monkeypatch.setattr(cloud_research,'DIRECTORY',tmp_path/'cloud')
    original={'cases':[{'event_id':'frozen'}],'gate':{'minimum_n':100},
              'strategies':{'baseline':{'system_prompt':'old baseline'},'candidate':{'system_prompt':'old candidate'}}}
    research.save(tmp_path/'confirmation.json',original)
    cloud_research.prepare()
    frozen=json.loads((tmp_path/'cloud/spec.json').read_text())
    assert frozen['cases']==original['cases'] and frozen['gate']==original['gate']
    assert frozen['strategies']['candidate']['system_prompt']=='old candidate'
    assert frozen['strategies']['baseline']['protocol']==4


def test_cloud_stops_when_full_sample_coverage_gate_becomes_unreachable(monkeypatch):
    monkeypatch.setattr(research,'cache_key',lambda case,strategy:f'{strategy["name"]}:{case["event_id"]}')
    spec={'cases':[{'event_id':str(i)} for i in range(100)],'gate':{'minimum_coverage':.95},
          'strategies':{'candidate':{'name':'c'},'baseline':{'name':'b'}}}
    rows={f'c:{i}':{'status':'error'} for i in range(5)}
    assert cloud_research.coverage_feasible(spec,rows)['feasible']
    rows['c:5']={'status':'error'}
    assert not cloud_research.coverage_feasible(spec,rows)['feasible']
    del rows['c:5']
    rows.update({f'b:{i}':{'status':'ok'} for i in range(96)})
    assert not cloud_research.coverage_feasible(spec,rows)['feasible']
