"""Model-fee reservations; callers must serialize updates to the shared state."""


def committed(state):
    return sum(r.get("charged_usd_upper",r["bound"]) for r in state.get("requests",{}).values())


def configured_limit(value):
    return None if value == "unlimited" else float(value)


def transact(state, action, payload, limit):
    requests=state.setdefault("requests",{})
    if action=="status":
        return {"committed_usd_upper":committed(state),"limit_usd":limit,
                "requests":len(requests),"stopped":state.get("stopped",False)}
    key=payload["key"]
    if action=="reserve":
        if key in requests:
            previous=requests[key]
            return {"allowed":False,"reason":"existing_request",**({"cached_prediction":previous["prediction"]} if "prediction" in previous else {})}
        if state.get("stopped"):
            return {"allowed":False,"reason":"provider_stopped"}
        bound=payload["bound"]
        if limit is not None and committed(state)+bound>limit+1e-12:
            return {"allowed":False,"reason":"daily_budget"}
        requests[key]={"status":"reserved","bound":bound,"metadata":payload.get("metadata",{})}
        return {"allowed":True}
    if action=="finish":
        previous=requests[key]
        if previous["status"]=="reserved":
            previous.update({k:v for k,v in payload.items() if k!="key"})
            previous["status"]="complete"
            if payload.get("http_status") in (401,402,403,429):
                state["stopped"]=True
        return {"committed_usd_upper":committed(state)}
    raise ValueError("Unknown spending operation")
