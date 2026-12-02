import json

from explaining_markets.evidence import submission_record, response_schema


def test_evidence_keeps_prediction_and_numeric_usage_but_excludes_credentials_urls_and_reasoning():
    secret="DO_NOT_SAVE"
    event={"event_id":"e1","event_type":"EARNINGS_RELEASE","information_url":secret,
           "focal_assets":[{"identifier_type":"TICKER","identifier_value":"ACME","signed_url":secret}],"api_key":secret}
    trace={"lexical_shadow":.4,"api_key":secret,"materials":{"items":[
        {"id":"earnings-call-facts","kind":"facts","content":["guidance raised"],"url":secret},
        {"id":"unrecognized-private-envelope","content":secret}]},
        "assets":[{"identifier_value":"ACME","source":"llm","reasoning_content":secret,
                   "usage":{"prompt_tokens":10,"completion_tokens":20,"text":secret,
                            "completion_tokens_details":{"reasoning_tokens":15,"reasoning_content":secret}}}]}
    r=submission_record(event,[{"identifier_value":"ACME","predicted_percentile":.7}],trace,
                        {"accepted":True,"submission_index":0,"status":"accepted","message":secret,"late":False,"id":{"token":secret}},True)
    assert secret not in json.dumps(r)
    assert r['api_request_succeeded'] and r['api_receipt']=={'accepted':True,'submission_index':0,'status':'accepted','late':False}
    assert r['lexical_shadow']==.4
    assert r['assets'][0]['usage']=={'prompt_tokens':10,'completion_tokens':20,'reasoning_tokens':15}


def test_failed_attempt_remains_an_explicit_observation():
    r=submission_record({'event_id':'failed'},[],{},None,False,'TimeoutError')
    assert r['event']['event_id']=='failed' and not r['api_request_succeeded']
    assert r['error_type']=='TimeoutError' and r['lexical_shadow'] is None


def test_response_schema_reports_structure_without_any_response_values():
    value={'id':'DO_NOT_SAVE','rows':[{'token':'DO_NOT_SAVE','eligible':False}],'empty':[]}
    assert response_schema(value)=={'id':'str','rows':[{'token':'str','eligible':'bool'}],'empty':[]}
    assert 'DO_NOT_SAVE' not in json.dumps(response_schema(value))
