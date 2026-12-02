"""Run one frozen retrospective experiment at the provider output limit."""
import argparse
from datetime import datetime,timezone
import json
import os

from dotenv import load_dotenv
import modal

from experiments.llm import cloud_research
from experiments.llm import full_round_research as full
from experiments import research
from explaining_markets.research_costs import price_factor
from explaining_markets.research_unlimited import PROVIDER_MAX_OUTPUT
from explaining_markets.predict import SYSTEM_PROMPT,format_materials

DIRECTORY=research.RUN/'q4-pro-unlimited-v1'


def prepare():
    assert not (DIRECTORY/'spec.json').exists(),'The one-round specification is already frozen'
    original=json.loads((research.RUN/'q4-full-pro-v1/spec.json').read_text())
    names=['experiments/llm/full_unlimited_research.py','experiments/llm/full_round_research.py','src/explaining_markets/predict.py','experiments/research.py','experiments/llm/cloud_research.py',
           'src/explaining_markets/research_unlimited.py','src/explaining_markets/research_stream.py',
           'src/explaining_markets/research_cloud.py','src/explaining_markets/scoring.py',
           'src/explaining_markets/lexical.py','src/explaining_markets/research_costs.py',
           'assets/lexical-v1.json.gz',original['archive']['snapshot']]
    spec={**original,'created_at':datetime.now(timezone.utc).isoformat(),
          'authorization':'Explicit authorization is required for a new paid retrospective round.',
          'strategy':{'name':'q4-pro-unlimited-v1','model':'deepseek-v4-pro','effort':'max',
                      'max_tokens':PROVIDER_MAX_OUTPUT,'timeout_seconds':None,'max_retries':0,'system_prompt':SYSTEM_PROMPT},
          'maximum_new_requests':len(original['cases']),'model_fee_ceiling':None,
          'output_policy':'No user-imposed token cap; explicitly request the official 384K (393216) hard maximum. Omitting max_tokens would instead default to 128K for max effort.',
          'transport':'Streaming SSE; no SDK or client total deadline; final answer and token usage only, hidden reasoning is discarded',
          'sandbox_timeout_seconds':86400,
          'sandbox_clock':'Modal platform maximum of 24 hours; not a per-model generation deadline',
          'failure_policy':'One request per asset. Preserve all errors and mean-impute raw LLM output; also report the lexical failure fallback. Never stop remaining cases just because several transport requests failed. Fatal authentication/balance failures stop unstarted calls.',
          'prior_partial_runs':'Superseded 8192-token executions and their charges remain archived; no old predictions are mixed into this uniform round',
          'pricing_sources':['https://api-docs.deepseek.com/quick_start/pricing/','https://api-docs.deepseek.com/api/create-chat-completion/'],
          'frozen_files':{name:full.digest(research.ROOT/name) for name in names}}
    spec['worst_case_model_fee_upper']=sum(research.request_bound(SYSTEM_PROMPT+format_materials(c['bundle'])+c['ticker'],PROVIDER_MAX_OUTPUT) for c in spec['cases'])
    research.save(DIRECTORY/'spec.json',spec)
    print(json.dumps({'raw_events':spec['raw_events'],'scorable_assets':len(spec['scoring_cases']),
                      'requests':spec['maximum_new_requests'],'provider_output_maximum':PROVIDER_MAX_OUTPUT,
                      'client_deadline':None,'model_fee_ceiling':None}),flush=True)


def run():
    load_dotenv(research.ROOT/'.env')
    full.DIRECTORY=DIRECTORY
    spec=full.frozen_spec()
    budget=research.Budget(None,None)
    cloud_research.DIRECTORY=DIRECTORY
    state=DIRECTORY/'runtime.json'
    if state.exists():
        runtime=json.loads(state.read_text())
        if runtime['state']=='running':cloud_research.collect(runtime,budget,recovered=True)
        else:assert runtime['state']=='complete','Inspect the existing terminal job; this round cannot be restarted'
    else:
        from explaining_markets.modal_app import image
        config={k:spec['strategy'][k] for k in ['model','effort','max_tokens','timeout_seconds']}
        factor=price_factor(horizon_seconds=spec['sandbox_timeout_seconds'])
        jobs,rows=[],[]
        for case in spec['cases']:
            identity={'event_id':case['event_id'],'ticker':case['ticker'],'bundle':case['bundle'],'config':config,'system_prompt':SYSTEM_PROMPT,'round':'q4-pro-unlimited-v1'}
            import hashlib
            bound=research.request_bound(SYSTEM_PROMPT+format_materials(case['bundle'])+case['ticker'],PROVIDER_MAX_OUTPUT,factor)
            row={'key':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
                 'strategy':'q4-pro-unlimited-v1','split':'q4_full_retrospective','event_id':case['event_id'],'ticker':case['ticker'],
                 'config':config,'price_factor':factor,'reserved_usd_upper':bound,'created_at':datetime.now(timezone.utc).isoformat()}
            budget.reserve(row,bound);rows.append(row)
            jobs.append({'request_id':row['request_id'],'bundle':case['bundle'],'ticker':case['ticker'],'event_type':case['event_type'],'system_prompt':SYSTEM_PROMPT,'config':config})
        assert len(jobs)==spec['maximum_new_requests']
        path=DIRECTORY/'batch-001-input.json';research.save(path,{'workers':spec['workers'],'jobs':jobs})
        secret=modal.Secret.from_dict({'DEEPSEEK_API_KEY':os.environ['DEEPSEEK_API_KEY']})
        sandbox=modal.Sandbox.create('python','-u','-m','explaining_markets.research_unlimited','/root/research-jobs.json',
            app=modal.App.lookup('explaining-markets-starter'),image=image.add_local_file(str(path),'/root/research-jobs.json'),
            secrets=[secret],timeout=spec['sandbox_timeout_seconds'],cpu=1,memory=768)
        runtime={'state':'running','sandbox_id':sandbox.object_id,'batch':1,'rows':rows,'coordinator_pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat()}
        research.save(state,runtime)
        print(json.dumps({'sandbox_id':sandbox.object_id,'requests':len(rows),'provider_output_maximum':PROVIDER_MAX_OUTPUT,'client_deadline':None}),flush=True)
        cloud_research.collect(runtime,budget)
    full.report()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','report'])
    action=parser.parse_args().action
    if action=='report':
        full.DIRECTORY=DIRECTORY
        full.report()
    else:globals()[action]()
