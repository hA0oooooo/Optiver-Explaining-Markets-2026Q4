"""One-pass research at the provider's output maximum, without a client deadline."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from threading import Event

from explaining_markets import predict
from explaining_markets.research_cloud import execute
from explaining_markets.research_stream import stream_completion

PROVIDER_MAX_OUTPUT = 393216


async def unlimited_completion(messages, seconds, retries, *, model_name=None, effort=None, token_budget=None):
    return await stream_completion(messages, None, 0, model_name=model_name,
                                   effort=effort, token_budget=PROVIDER_MAX_OUTPUT)


def run(payload):
    stopped = Event()
    def call(job):
        if stopped.is_set():
            return {'request_id': job['request_id'], 'status': 'not_started', 'started': False}
        result = execute(job)
        if result.get('http_status') in (401, 402, 403):
            stopped.set()
        return result
    with ThreadPoolExecutor(max_workers=payload['workers']) as pool:
        futures = [pool.submit(call, job) for job in payload['jobs']]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == '__main__':
    predict._deepseek_completion = unlimited_completion
    with open(sys.argv[1]) as stream:
        run(json.load(stream))
