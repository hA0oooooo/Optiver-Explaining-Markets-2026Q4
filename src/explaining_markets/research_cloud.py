"""Run a bounded batch of label-free prediction requests inside the production image."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock

from explaining_markets.predict import _ask_llm


def execute(job):
    audit = {}
    started = time.monotonic()
    result = {"request_id": job["request_id"], "started": True}
    config = job["config"]
    try:
        value = _ask_llm(summary=job["bundle"], ticker=job["ticker"], event_type=job["event_type"],
                         system_prompt=job["system_prompt"], audit=audit, timeout_seconds=config.get("timeout_seconds",110), max_retries=0,
                         deepseek_model_name=config["model"], deepseek_effort=config["effort"],
                         deepseek_max_tokens=config["max_tokens"])
        result.update(status="ok", prediction=value)
    except Exception as exc:
        chain = []
        cause = exc
        while cause is not None and len(chain) < 6:
            chain.append(type(cause).__name__)
            cause = cause.__cause__
        result.update(status="error", prediction=None, error_type=type(exc).__name__, error_cause_chain=chain)
        if isinstance(getattr(exc,"status_code",None),int):
            result["http_status"] = exc.status_code
        if isinstance(getattr(exc,"code",None),str):
            result["provider_code"] = exc.code
    result.update(audit)
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def run(payload):
    stopped = Event()
    lock = Lock()
    failures = 0
    def call(job):
        nonlocal failures
        if stopped.is_set():
            return {"request_id": job["request_id"], "status": "not_started", "started": False}
        result = execute(job)
        with lock:
            if result.get("http_status") in (401,402,403):
                stopped.set()
            if result.get("error_type") in ("APIConnectionError","RateLimitError"):
                failures += 1
                if failures >= 3:
                    stopped.set()
        return result

    with ThreadPoolExecutor(max_workers=payload["workers"]) as pool:
        futures = [pool.submit(call, job) for job in payload["jobs"]]
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        run(json.load(f))
