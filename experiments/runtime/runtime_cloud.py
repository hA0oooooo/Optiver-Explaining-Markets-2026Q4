"""One ephemeral Linux CPU probe; no provider secrets or competition submission."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

import modal

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=ROOT/'outputs/research/twitter-cloud-runtime-v1'
LOCAL=ROOT/'outputs/research/twitter-runtime-v1'
MODEL=ROOT/'outputs/models/twitter-roberta-sentiment-2022'
MODEL_FILES=['config.json','vocab.json','merges.txt','special_tokens_map.json','model.safetensors','README.md','ATTRIBUTION.md']
PACKAGES=['transformers==4.57.1','numpy==2.5.4','tokenizers==0.22.2','safetensors==0.8.0','huggingface-hub==0.36.2']

app=modal.App('em-sentiment-runtime-check')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.9.0',index_url='https://download.pytorch.org/whl/cpu')
       .pip_install(*PACKAGES)
       .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
             'TRANSFORMERS_VERBOSITY':'error','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
       .add_local_python_source('explaining_markets')
       .add_local_file(LOCAL/'regression.json.gz','/root/regression.json.gz'))
for filename in MODEL_FILES:image=image.add_local_file(MODEL/filename,'/root/model/'+filename)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def assess(result,gates):
    checks={name:result['observed'][name]<=limit for name,limit in gates.items()}
    checks.update(linux=result['system']=='Linux',no_training_imports=result['no_training_library_or_research_imports'],
                  no_provider_or_competition_keys=not result['provider_or_competition_keys_present'],
                  cpu_only=result['cuda_build'] is None,case_count=result['case_count']==16,
                  artifact_identity=all(result['artifact_identity'].values()))
    return checks


@app.function(image=image,cpu=(2.,2.),memory=(2048,2048),max_containers=1,min_containers=0,
              timeout=120,startup_timeout=120,retries=0,single_use_containers=True,
              block_network=True,restrict_modal_access=True)
def probe(fixtures,expected_files):
    import importlib.metadata as metadata
    import os
    import platform
    import resource
    import sys
    from explaining_markets.sentiment import SentimentPredictor,predict_features
    from explaining_markets.lexical import facts_text
    identity={path:digest(Path(path))==value for path,value in expected_files.items()}
    assert all(identity.values()),'Cloud artifacts differ from frozen local runtime'
    provider_keys=any(os.environ.get(name) for name in ['DEEPSEEK_API_KEY','OPENAI_API_KEY','EM_API_KEY','EM_WEBHOOK_SECRET'])
    assert not provider_keys
    start=time.monotonic();predictor=SentimentPredictor('/root/model','/root/regression.json.gz',device='cpu',threads=2)
    cold=time.monotonic()-start;rows=[]
    for fixture in fixtures:
        start=time.monotonic();features=predictor.features([fixture['bundle']])[0]
        value=predict_features(predictor.regression,facts_text(fixture['bundle']),features)
        rows.append({'id':fixture['id'],'group':fixture['group'],'seconds':time.monotonic()-start,
            'feature_max_abs_difference':max(abs(float(a)-b) for a,b in zip(features,fixture['features'])),
            'prediction_abs_difference':abs(value-fixture['prediction']),'prediction':value})
    observed={'maximum_prediction_abs_difference':max(r['prediction_abs_difference'] for r in rows),
        'maximum_feature_abs_difference':max(r['feature_max_abs_difference'] for r in rows),
        'maximum_cold_load_seconds':cold,'maximum_warm_case_seconds':max(r['seconds'] for r in rows),
        'maximum_process_peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    return {'checked_at':datetime.now(timezone.utc).isoformat(),'system':platform.system(),'platform':platform.platform(),
        'python':platform.python_version(),'versions':{name:metadata.version(name) for name in ['torch','transformers','numpy','tokenizers','safetensors','huggingface-hub']},
        'cuda_build':predictor.torch.version.cuda,'observed':observed,'cases':rows,'case_count':len(rows),
        'artifact_identity':identity,'provider_or_competition_keys_present':provider_keys,
        'no_training_library_or_research_imports':not any(name=='sklearn' or name.startswith('sklearn.') or name=='experiments.research' for name in sys.modules),
        'model_api_calls':0,'official_submissions':0,'production_changed':False}


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Cloud runtime protocol already frozen')
    local=json.loads((LOCAL/'spec.json').read_text());report=json.loads((LOCAL/'report.json').read_text())
    assert report['state']=='local_runtime_passed'
    assert all(digest(ROOT/name)==value for name,value in local['frozen_files'].items())
    paths=['experiments/runtime/runtime_cloud.py']
    spec={'created_at':datetime.now(timezone.utc).isoformat(),'purpose':'Single ephemeral Linux CPU operational probe, not a production deployment or new model-quality experiment',
        'application':'em-sentiment-runtime-check','maximum_function_calls':1,'cpu_request_and_limit':2.,
        'memory_request_and_limit_mib':2048,'timeout_seconds':120,'startup_timeout_seconds':120,'retries':0,
        'secrets':[],'network_blocked':True,'single_use_containers':True,'gates':local['gates'],
        'packages':['torch==2.9.0 (official CPU index)']+PACKAGES,
        'fixtures':'outputs/research/twitter-runtime-v1/fixtures.json','model_api_calls':0,'production_changed':False,
        'pricing_reference':{'checked_date':'2026-10-23 Asia/Shanghai','url':'https://modal.com/pricing',
            'cpu_usd_per_core_second':.0000131,'memory_usd_per_gib_second':.00000222,
            'execution_window_list_price_estimate_usd':120*(2*.0000131+2*.00000222),
            'scope':'Execution-window arithmetic only; startup, image build, idle/transfer and plan credits are separate. Not a bill or total cost cap.'},
        'limitations':'Same fixed purposive stress fixtures as Mac probe. Hash checks may warm file cache. Remote-call wall time includes scheduling/transport after image initialization; it excludes image build/upload and is not a contest end-to-end test.',
        'frozen_files':{**local['frozen_files'],**{name:digest(ROOT/name) for name in paths}},
        'remote_files':{'/root/regression.json.gz':digest(LOCAL/'regression.json.gz'),
                        **{'/root/model/'+name:digest(MODEL/name) for name in MODEL_FILES}}}
    save(DIRECTORY/'spec.json',spec)
    print('Single CPU-only cloud probe frozen; no model API calls or official submissions')


def finish(result,execution,spec):
    checks=assess(result,spec['gates'])
    report={**result,'state':'linux_runtime_passed' if all(checks.values()) else 'linux_runtime_gate_failed',
            'gates':checks,'execution':execution,'official_score_or_rank_proven':False,'limitations':spec['limitations']}
    save(DIRECTORY/'report.json',report)
    save(DIRECTORY/'execution.json',{**execution,'state':'completed','result_state':report['state']})
    print(json.dumps({k:report[k] for k in ['state','system','versions','observed','gates','model_api_calls','official_submissions']}))


@app.local_entrypoint()
def run():
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    assert all(digest(ROOT/name)==value for name,value in spec['frozen_files'].items())
    path=DIRECTORY/'execution.json'
    if path.exists():raise FileExistsError('Cloud probe already started; collect the saved call instead of restarting')
    fixtures=json.loads((ROOT/spec['fixtures']).read_text())
    execution={'state':'dispatching','created_at':datetime.now(timezone.utc).isoformat(),'app_id':app.app_id,'function_id':probe.object_id}
    save(path,execution);started=time.monotonic()
    call=probe.spawn(fixtures,spec['remote_files'])
    execution.update(state='running',call_id=call.object_id);save(path,execution)
    result=call.get();execution['remote_call_seconds']=time.monotonic()-started
    finish(result,execution,spec)


def collect():
    spec=json.loads((DIRECTORY/'spec.json').read_text());execution=json.loads((DIRECTORY/'execution.json').read_text())
    if execution['state']=='completed':print('Cloud probe already collected');return
    result=modal.FunctionCall.from_id(execution['call_id']).get(timeout=30)
    finish(result,execution,spec)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','collect'])
    prepare() if parser.parse_args().action=='prepare' else collect()
