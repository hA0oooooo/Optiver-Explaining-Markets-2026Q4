"""Modal deployment for the Explaining Markets starter.

This is plumbing — you shouldn't need to edit it. It defines a small FastAPI app
and deploys it as a persistent, public web endpoint:

    GET  /    health check
    POST /    receive a signed event, verify, ACK, then predict and submit
              (POST /competition/webhook is kept as an alias of the same handler)

The webhook is served at the root path on purpose: the URL Modal prints on deploy
*is* your webhook URL — paste it into the portal as-is, nothing to append.

Deploy:    uv run modal deploy -m explaining_markets.modal_app
Dev/local: uv run modal serve -m explaining_markets.modal_app

The webhook handler ACKs first, then predicts. It verifies the signature, returns
200, and spawns `predict_and_submit` — a separate Modal function with its own
container — to run your `predict()` from src/explaining_markets/predict.py and POST the result. Two
clocks:

  * 20 seconds to ACK the delivery. Miss it and the platform retries; repeated
    failures disable your webhook.
  * 5 minutes from that ACK to submit your prediction.

Predicting before the ACK spends the 5-minute budget inside the 20-second one.
Spawning rather than using a background task also means the work doesn't depend
on the web container staying alive.

Deliveries are deduped on the `Webhook-Id` header (the server retries on
4xx/5xx/timeout, so the same event can arrive more than once).

Note: we deliberately do NOT use `from __future__ import annotations` here. The
route handlers are defined inside `web()`, and FastAPI must see the real `Request`
/ `Response` classes (not stringized annotations it can't resolve from this nested
scope) to inject them correctly — otherwise it treats `request` as a query
parameter and rejects every delivery with 422.
"""

import modal
from pathlib import Path

app = modal.App("explaining-markets-starter")

image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]", "httpx", "openai", "pydantic")
    .workdir("/root")
    .add_local_python_source("explaining_markets")
    .add_local_file("assets/lexical-v1.json.gz", "/root/assets/lexical-v1.json.gz")
)

# Distributed key-value store for idempotency, keyed on the Webhook-Id header.
# Three states:
#
#   "in_flight"   a job is running right now — skip duplicates so you never pay
#                 for the same model call twice
#   "done"        the API accepted a prediction — skip forever
#   absent        never seen, or the last attempt raised — (re)run it
#
# Marking an event done up front would be the bug: a failed prediction would
# look handled. This Dict persists across redeploys, so "done" is durable.
seen_webhooks = modal.Dict.from_name("em-webhook-dedupe", create_if_missing=True)

# Load the repository .env only when deploying.
secrets = [modal.Secret.from_dotenv(Path(__file__).resolve().parents[2])]


model_probes = modal.Dict.from_name("em-model-probes", create_if_missing=True)
model_spend = modal.Dict.from_name("em-model-spending", create_if_missing=True)
submission_evidence = modal.Dict.from_name("em-submission-evidence", create_if_missing=True)


@app.function(image=image,secrets=secrets,max_containers=1,timeout=30,retries=0)
def production_spending(action: str, payload: dict):
    """Default one input per container plus one container serializes reservations."""
    import os
    from datetime import datetime,timedelta,timezone
    from explaining_markets.spending import configured_limit,transact

    day=payload.get("day") or datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    state=model_spend.get(day,{"requests":{}})
    result=transact(state,action,payload,configured_limit(os.environ.get("EM_DAILY_MODEL_BUDGET_USD","0.50")))
    if action!="status":
        model_spend[day]=state
    return {**result,"day":day}


def _run_model_probe(summary: dict, ticker: str, event_type: str, system_prompt: str | None = None,
                     predictor: str = "deepseek"):
    """Exercise this container's inference without a competition prediction."""
    import os
    import time
    from explaining_markets.predict import LLM_TIMEOUT_SECONDS, _ask_llm, _lexical_prediction
    from explaining_markets.spending import configured_limit

    if predictor == "current":
        predictor = os.environ.get("EM_PREDICTOR", "llm")
    if predictor == "evidence":
        from uuid import uuid4
        from explaining_markets.evidence import submission_record
        event={"event_id":"evidence-probe","event_type":"TEST","focal_assets":[{"identifier_value":"TEST"}]}
        key="probe:"+str(uuid4())
        submission_evidence[key]=submission_record(event,[{"identifier_value":"TEST","predicted_percentile":.5}],{},None,False)
        observed=submission_evidence.pop(key)
        assert observed["event"]["event_type"]=="TEST" and not observed["api_request_succeeded"]
        return {"predicted_percentile":.5,"fallback":False,"api_calls":0,
                "journal_roundtrip_checked":True,"evidence_schema":observed["schema"]}
    if predictor == "budget":
        from uuid import uuid4
        key=f"budget-probe:{uuid4()}"
        reservation=production_spending.remote("reserve",{"key":key,"bound":0.})
        assert reservation["allowed"],"Production budget is stopped"
        settled=production_spending.remote("finish",{"key":key,"day":reservation["day"],
                                                      "charged_usd_upper":0.,"prediction":.5})
        return {"predicted_percentile":.5,"fallback":False,"api_calls":0,
                "budget_rpc_checked":True,"configured_predictor":os.environ.get("EM_PREDICTOR","llm"),
                "daily_model_cap_usd":configured_limit(os.environ.get("EM_DAILY_MODEL_BUDGET_USD","0.50")),
                "day":reservation["day"],"model":os.environ.get("DEEPSEEK_MODEL"),
                "effort":os.environ.get("DEEPSEEK_REASONING_EFFORT"),
                "max_tokens":int(os.environ.get("DEEPSEEK_MAX_TOKENS","8192")),
                "llm_timeout_seconds":LLM_TIMEOUT_SECONDS,**settled}
    if predictor == "lexical":
        start = time.monotonic()
        value = _lexical_prediction(summary)
        return {"predicted_percentile": value, "predictor": "lexical-v1", "fallback": False,
                "seconds": round(time.monotonic()-start, 3), "api_calls": 0}

    audit = {}
    value = _ask_llm(summary=summary, ticker=ticker, event_type=event_type,
                     system_prompt=system_prompt, audit=audit, timeout_seconds=110, max_retries=0)
    return {"predicted_percentile": value, **audit}


def _claim(webhook_id):
    """Reserve this webhook_id. False means it's already in flight or done.

    `skip_if_exists` makes this an atomic claim, so two containers handling a
    duplicate delivery at the same moment can't both win.
    """
    if not webhook_id:
        return True
    return seen_webhooks.put(webhook_id, "in_flight", skip_if_exists=True)


async def _claim_aio(webhook_id):
    """`_claim` for the async route.

    Modal's blocking interfaces run their own event loop under the hood, so
    calling them from inside an `async def` stalls the loop — the exact problem
    ACKing first is meant to solve. The `.aio` variants are the async-native
    ones; the request path must use these, and only these.
    """
    if not webhook_id:
        return True
    return await seen_webhooks.put.aio(webhook_id, "in_flight", skip_if_exists=True)


def _release(webhook_id, submitted):
    """Mark the claim done on success, or drop it so a redelivery can retry."""
    if not webhook_id:
        return
    if submitted:
        seen_webhooks[webhook_id] = "done"
    else:
        seen_webhooks.pop(webhook_id, None)


@app.function(image=image, secrets=secrets, timeout=600, retries=0)
def predict_and_submit(event: dict, webhook_id: str | None = None):
    """Run the model and submit the prediction, off the request path.

    Runs independently of the web container. Model requests have zero retries;
    inference failures use the packaged local predictor.
    """
    from explaining_markets.client import submit_predictions
    from explaining_markets.config import Config
    from explaining_markets.event_utils import is_test, neutral_predictions
    from explaining_markets.predict import predict
    from datetime import datetime,timezone
    import time
    from explaining_markets.evidence import submission_record

    submitted = False
    predictions,receipt,trace=[],{}, {"worker_started_at":datetime.now(timezone.utc).isoformat()}
    error_type=None
    try:
        predictions = neutral_predictions(event) if is_test(event) else predict(event,spending=production_spending.remote,trace=trace)
        receipt=submit_predictions(
            event_id=event["event_id"],
            predictions=predictions,
            config=Config.from_env(),
        )
        submitted = True
        if is_test(event):
            probe = model_probes.pop("pending", None)
            if probe:
                probe_id = probe.pop("probe_id")
                try:
                    result = _run_model_probe(**probe)
                    if probe.get("predictor")=="evidence":
                        from explaining_markets.evidence import response_schema
                        result["submission_response_schema"]=response_schema(receipt)
                        result["submission_receipt"]=submission_record(event,predictions,{},receipt,True)["api_receipt"]
                    model_probes[probe_id] = {"status": "ok", **result}
                except Exception as exc:
                    model_probes[probe_id] = {"status": "error", "error_type": type(exc).__name__}
    except Exception as exc:
        # Log loudly — `modal app logs explaining-markets-starter` finds it.
        print(f"[ERROR] prediction failed for event {event.get('event_id')}: {type(exc).__name__}")
        error_type=type(exc).__name__
    finally:
        if not is_test(event):
            try:
                submission_evidence[f'{event["event_id"]}:{time.time_ns()}']=submission_record(event,predictions,trace,receipt,submitted,error_type)
            except Exception as exc:
                print(f"[EVIDENCE] write unavailable: {type(exc).__name__}")
        _release(webhook_id, submitted)


@app.function(image=image, secrets=secrets)
@modal.asgi_app(label="explaining-markets")
def web():
    from fastapi import FastAPI, Request, Response

    from explaining_markets import WebhookVerificationError, verify_webhook
    from explaining_markets.config import Config
    from explaining_markets.event_utils import log_deadline

    api = FastAPI(title="Explaining Markets starter")

    @api.get("/")
    def health() -> dict:
        return {"ok": True, "service": "explaining-markets-starter"}

    @api.post("/")
    @api.post("/competition/webhook")  # alias, so an explicit-path URL also works
    async def competition_webhook(request: Request) -> Response:
        config = Config.from_env()

        raw_body = await request.body()  # raw bytes — never request.json()
        try:
            event = verify_webhook(
                raw_body=raw_body,
                headers=request.headers,
                secret=config.webhook_secret,
            )
        except WebhookVerificationError as exc:
            return Response(content=str(exc), status_code=401)

        webhook_id = event.get("id")
        if not await _claim_aio(webhook_id):
            return Response(status_code=200)

        log_deadline(event)
        # Everything slow happens after this 200 goes out. The portal's "Test
        # Webhook" button sends a synthetic TEST event; it takes the same path
        # and submits a neutral prediction (accepted by the API, never scored)
        # so the test exercises your full receive -> submit loop.
        await predict_and_submit.spawn.aio(event, webhook_id)
        return Response(status_code=200)

    return api
