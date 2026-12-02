"""Private event-level evidence for prospective evaluation, without credentials."""
from datetime import datetime, timezone


def response_schema(value):
    if isinstance(value,dict):
        return {key:response_schema(item) for key,item in value.items()}
    if isinstance(value,list):
        return [response_schema(value[0])] if value else []
    return type(value).__name__


def safe_usage(usage):
    keys=("prompt_tokens","completion_tokens","total_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens")
    result={key:usage[key] for key in keys if isinstance(usage.get(key),(int,float))}
    reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if isinstance(reasoning,(int,float)):
        result["reasoning_tokens"]=reasoning
    return result


def submission_record(event, predictions, trace, receipt, submitted, error_type=None):
    assets=[]
    for asset in trace.get("assets",[]):
        row={key:asset[key] for key in ("identifier_value","source","seconds","served_model","effort","max_tokens",
                                       "timeout_seconds","finish_reason","fallback","error_type","http_status") if key in asset}
        row["usage"]=safe_usage(asset.get("usage",{}))
        assets.append(row)
    received=receipt if isinstance(receipt,dict) else {}
    allowed=("id","event_id","submission_id","prediction_id","accepted","submission_index","status","prediction_deadline","created_at","received_at",
             "late","duplicate","pre_broadcast","invalid_event","is_late","is_duplicate","is_pre_broadcast","is_invalid_event")
    materials={"items":[{key:item[key] for key in ("id","kind","content") if key in item}
                        for item in trace.get("materials",{}).get("items",[])
                        if item.get("id") in ("earnings-call-facts","earnings-preview","option-implied-stats")]}
    event_metadata={key:event[key] for key in ("event_id","event_type","event_datetime","knowledge_cutoff","prediction_deadline") if key in event}
    event_metadata["focal_assets"]=[{key:asset[key] for key in ("identifier_type","identifier_value") if key in asset}
                                    for asset in event.get("focal_assets",[])]
    return {"schema":"em-prospective-evidence-v1","recorded_at":datetime.now(timezone.utc).isoformat(),
            "event":event_metadata,
            "worker_started_at":trace.get("worker_started_at"),"api_request_succeeded":submitted,
            "api_receipt":{key:received[key] for key in allowed if key in received and isinstance(received[key],(str,int,float,bool,type(None)))},"error_type":error_type,
            "predictions":[{key:p[key] for key in ("identifier_value","predicted_percentile")} for p in predictions],
            "materials":materials,"lexical_shadow":trace.get("lexical_shadow"),"lexical_model":"lexical-v1",
            "assets":assets}
