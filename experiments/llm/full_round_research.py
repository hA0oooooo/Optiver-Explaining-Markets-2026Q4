"""One frozen full-archive DeepSeek round; no competition predictions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics

from dotenv import load_dotenv
import modal

from experiments.llm import cloud_research
from experiments import research
from explaining_markets.lexical import facts_text, load_model, predict_text
from explaining_markets.research_costs import price_factor
from explaining_markets.predict import SYSTEM_PROMPT, format_materials

DIRECTORY = research.RUN / "q4-full-pro-v1"


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare():
    assert not (DIRECTORY / 'spec.json').exists(), 'Full-round protocol already frozen'
    metadata = json.loads((research.RUN / 'prospective-v1/archive.json').read_text())
    with gzip.open(research.ROOT / metadata['snapshot'], 'rt') as stream:
        records = [json.loads(line) for line in stream]
    records = [r for r in records if '2026-10-12' <= r['event_datetime'][:10] <= '2026-12-15']
    cases = []
    allowed = {'earnings-call-facts', 'earnings-preview', 'option-implied-stats'}
    for record in sorted(records, key=lambda r: (r['event_datetime'], r['event_id'])):
        bundle = {'items': [{k: item[k] for k in ('id', 'kind', 'content') if k in item}
                            for item in (record.get('disclosure') or {}).get('items', []) if item.get('id') in allowed]}
        for asset in sorted(record['focal_assets'], key=lambda a: a['identifier_value']):
            cases.append({'event_id': record['event_id'], 'ticker': asset['identifier_value'],
                          'event_type': record['event_type'], 'event_datetime': record['event_datetime'],
                          'knowledge_cutoff': record['knowledge_cutoff'], 'bundle': bundle})
    assert len({(c['event_id'], c['ticker']) for c in cases}) == len(cases)
    scoring = research.period_cases(records)
    strategy = {'name': 'q4-full-pro-v1', 'model': 'deepseek-v4-pro', 'effort': 'max',
                'max_tokens': 8192, 'timeout_seconds': 120, 'max_retries': 0,
                'system_prompt': SYSTEM_PROMPT}
    files = ['experiments/llm/full_round_research.py', 'src/explaining_markets/predict.py', 'experiments/research.py', 'experiments/llm/cloud_research.py',
             'src/explaining_markets/research_cloud.py', 'src/explaining_markets/scoring.py',
             'src/explaining_markets/lexical.py', 'src/explaining_markets/sentiment.py',
             'src/explaining_markets/research_costs.py', 'assets/lexical-v1.json.gz',
             'outputs/research/twitter-runtime-v1/regression.json.gz',
             'outputs/models/twitter-roberta-sentiment-2022/model.safetensors',
             'outputs/models/twitter-roberta-sentiment-2022/config.json',
             'outputs/models/twitter-roberta-sentiment-2022/vocab.json',
             'outputs/models/twitter-roberta-sentiment-2022/merges.txt', metadata['snapshot']]
    spec = {'created_at': datetime.now(timezone.utc).isoformat(), 'archive': metadata,
            'scope': 'Every asset in every currently archived Q4 Contest event; no case or success selection',
            'raw_events': len(records), 'cases': cases, 'scoring_cases': scoring,
            'unscorable_assets': [{'event_id': c['event_id'], 'ticker': c['ticker'], 'reason': 'missing official return or surprise'}
                                  for c in cases if (c['event_id'], c['ticker']) not in {(x['event_id'], x['ticker']) for x in scoring}],
            'strategy': strategy, 'workers': 8, 'sandbox_timeout_seconds': 2400,
            'maximum_new_requests': len(cases), 'model_fee_ceiling': None,
            'worst_case_model_fee_upper': sum(research.request_bound(SYSTEM_PROMPT + format_materials(c['bundle']) + c['ticker'], 8192) for c in cases),
            'input_boundary': 'Only official bundle items, ticker, event type, fixed prompt and model config enter the prediction container; no outcomes, surprise, archive references or previous forecasts',
            'failure_policy': 'Keep every failure. Score raw valid LLM output with official mean imputation and separately score the unchanged lexical fallback policy. No retries or later replacement of failed calls.',
            'limitations': 'Retrospective diagnostic, after labels and previous Q4 results were available. Archive material timing and opaque model pretraining are not independently attested. Partial quarter ranks may change. This is not a new official submission or a prospective improvement proof.',
            'frozen_files': {name: digest(research.ROOT / name) for name in files}}
    research.save(DIRECTORY / 'spec.json', spec)
    print(json.dumps({k: spec[k] for k in ['raw_events', 'maximum_new_requests', 'worst_case_model_fee_upper']}), flush=True)
    print(json.dumps({'scorable_assets': len(scoring), 'unscorable_assets': len(spec['unscorable_assets'])}), flush=True)


def frozen_spec():
    spec = json.loads((DIRECTORY / 'spec.json').read_text())
    for name, value in spec['frozen_files'].items():
        assert digest(research.ROOT / name) == value, f'Frozen file changed: {name}'
    return spec


def run():
    load_dotenv(research.ROOT / '.env')
    spec = frozen_spec()
    budget = research.Budget(None, None)
    cloud_research.DIRECTORY = DIRECTORY
    state = DIRECTORY / 'runtime.json'
    if state.exists():
        runtime = json.loads(state.read_text())
        if runtime['state'] == 'running':
            cloud_research.collect(runtime, budget, recovered=True)
        else:
            assert runtime['state'] == 'complete', 'Inspect the existing terminal Sandbox; never restart this round automatically'
    else:
        from explaining_markets.modal_app import image
        config = {k: spec['strategy'][k] for k in ['model', 'effort', 'max_tokens', 'timeout_seconds']}
        factor = price_factor(horizon_seconds=spec['sandbox_timeout_seconds'])
        rows, jobs = [], []
        for case in spec['cases']:
            identity = {'event_id': case['event_id'], 'ticker': case['ticker'], 'bundle': case['bundle'],
                        'system_prompt': SYSTEM_PROMPT, 'config': config, 'round': 'q4-full-pro-v1'}
            bound = research.request_bound(SYSTEM_PROMPT + format_materials(case['bundle']) + case['ticker'], config['max_tokens'], factor)
            row = {'key': hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                   'strategy': 'q4-full-pro-v1', 'split': 'q4_full_retrospective',
                   'event_id': case['event_id'], 'ticker': case['ticker'], 'config': config,
                   'price_factor': factor, 'reserved_usd_upper': bound,
                   'created_at': datetime.now(timezone.utc).isoformat()}
            budget.reserve(row, bound)
            rows.append(row)
            jobs.append({'request_id': row['request_id'], 'bundle': case['bundle'], 'ticker': case['ticker'],
                         'event_type': case['event_type'], 'system_prompt': SYSTEM_PROMPT, 'config': config})
        assert len(jobs) == spec['maximum_new_requests']
        path = DIRECTORY / 'batch-001-input.json'
        research.save(path, {'workers': spec['workers'], 'jobs': jobs})
        secret = modal.Secret.from_dict({'DEEPSEEK_API_KEY': os.environ['DEEPSEEK_API_KEY']})
        sandbox = modal.Sandbox.create('python', '-u', '-m', 'explaining_markets.research_cloud', '/root/research-jobs.json',
                      app=modal.App.lookup('explaining-markets-starter'),
                      image=image.add_local_file(str(path), '/root/research-jobs.json'), secrets=[secret],
                      timeout=spec['sandbox_timeout_seconds'], cpu=1, memory=768)
        runtime = {'state': 'running', 'sandbox_id': sandbox.object_id, 'batch': 1, 'rows': rows,
                   'coordinator_pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat()}
        research.save(state, runtime)
        print(json.dumps({'sandbox_id': sandbox.object_id, 'requests': len(jobs), 'workers': spec['workers']}), flush=True)
        cloud_research.collect(runtime, budget)
    report()


def candidate():
    from explaining_markets.sentiment import SentimentPredictor
    spec = frozen_spec()
    path = DIRECTORY / 'candidate.json'
    assert not path.exists(), 'Candidate predictions already recorded'
    predictor = SentimentPredictor(research.ROOT / 'outputs/models/twitter-roberta-sentiment-2022',
                                  research.RUN / 'twitter-runtime-v1/regression.json.gz', device='cpu', threads=2)
    values = [{'event_id': c['event_id'], 'ticker': c['ticker'], 'prediction': predictor.predict(c['bundle'])} for c in spec['cases']]
    research.save(path, {'created_at': datetime.now(timezone.utc).isoformat(), 'values': values, 'model_api_calls': 0})
    print(json.dumps({'fixed_candidate_assets': len(values), 'model_api_calls': 0}), flush=True)


def report():
    spec = frozen_spec()
    runtime = json.loads((DIRECTORY / 'runtime.json').read_text())
    assert runtime['state'] == 'complete', 'Wait for the original Sandbox to finish'
    ledger = {r['request_id']: r for r in research.ledger()}
    rows = [ledger[r['request_id']] for r in runtime['rows']]
    keyed = {(r['event_id'], r['ticker']): r for r in rows}
    cases = spec['scoring_cases']
    inputs = {(c['event_id'], c['ticker']): c for c in spec['cases']}
    model = load_model(research.ROOT / 'assets/lexical-v1.json.gz')
    lexical = [predict_text(model, facts_text(inputs[c['event_id'], c['ticker']]['bundle'])) for c in cases]
    valid = lambda row: row['status'] == 'ok' and not row.get('fallback')
    raw = [keyed[c['event_id'], c['ticker']].get('prediction') if valid(keyed[c['event_id'], c['ticker']]) else None for c in cases]
    policy = [v if v is not None else fallback for v, fallback in zip(raw, lexical)]
    candidate_path = DIRECTORY / 'candidate.json'
    neural = None
    if candidate_path.exists():
        predictions = {(r['event_id'], r['ticker']): r['prediction'] for r in json.loads(candidate_path.read_text())['values']}
        neural = [predictions[c['event_id'], c['ticker']] for c in cases]
    seconds = sorted(r['seconds'] for r in rows if r.get('seconds') is not None)
    result = {'checked_at': datetime.now(timezone.utc).isoformat(), 'state': 'complete',
              'raw_events': spec['raw_events'], 'attempted_assets': len(rows), 'scorable_assets': len(cases),
              'unscorable_assets': spec['unscorable_assets'], 'valid_llm_assets_all': sum(valid(r) for r in rows),
              'errors': dict(Counter(r.get('error_type', 'empty_output') for r in rows if not valid(r))),
              'raw_llm': research.score(cases, raw), 'llm_with_lexical_failure_fallback': research.score(cases, policy),
              'lexical_control': research.score(cases, lexical),
              'fixed_cardiff_candidate': research.score(cases, neural) if neural is not None else None,
              'policy_vs_lexical': research.paired_gain(cases, lexical, policy),
              'policy_vs_cardiff': research.paired_gain(cases, neural, policy) if neural is not None else None,
              'model_api_requests': sum(r.get('started', True) for r in rows),
              'model_fee_usd_upper': sum(r['charged_usd_upper'] for r in rows),
              'usage_missing_requests': sum(not r.get('usage') and r.get('started', True) for r in rows),
              'seconds_median': statistics.median(seconds), 'seconds_p95': seconds[max(0, int(.95 * len(seconds)) - 1)],
              'official_submissions': 0, 'official_improvement_proven': False, 'limitations': spec['limitations']}
    research.save(DIRECTORY / 'report.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'candidate', 'report'])
    action = parser.parse_args().action
    globals()[action]()
