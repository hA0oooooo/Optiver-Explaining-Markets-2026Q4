"""Record fixed local forecasts from collected live materials; never submit them."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from explaining_markets.sentiment import SentimentPredictor

root=Path(__file__).resolve().parents[1]
directory=root/'outputs/research/live-candidate-shadow-v1'
directory.mkdir(parents=True,exist_ok=True)
parse=lambda value:datetime.fromisoformat(value.replace('Z','+00:00'))
protocol=json.loads((root/'outputs/research/twitter-forward-v1/spec.json').read_text())
start=parse(protocol['event_datetime_start_inclusive'])
rows=[json.loads(line) for line in (root/'outputs/research/prospective-v1/submission-evidence.jsonl').read_text().splitlines()]
first={}
for row in sorted(rows,key=lambda r:(parse(r['recorded_at']),r['record_key'])):
    if row['event']['event_type']!='TEST' and parse(row['event']['event_datetime'])>=start:
        first.setdefault(row['event']['event_id'],row)
path=directory/'predictions.jsonl'
old=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
done={r['event']['event_id']:r for r in old}
for event_id,row in done.items():
    if event_id in first:assert row['source_record_key']==first[event_id]['record_key'],'Earlier material record appeared; preserve the existing forecast'
pending=[row for event_id,row in first.items() if event_id not in done]
if not pending:
    print(json.dumps({'state':'no_new_completed_evidence','post_start_events':len(first),'recorded_shadows':len(old),'model_api_calls':0}))
    raise SystemExit
runtime=root/'outputs/research/twitter-runtime-v1'
frozen=json.loads((runtime/'spec.json').read_text())['frozen_files']
for name,value in frozen.items():
    with (root/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==value
config=directory/'capture-config.json'
with Path(__file__).open('rb') as stream:source_digest=hashlib.file_digest(stream,'sha256').hexdigest()
if config.exists():assert json.loads(config.read_text())['capture_source_sha256']==source_digest
else:config.write_text(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),'capture_source_sha256':source_digest,
    'model_protocol':'outputs/research/twitter-forward-v1/spec.json','model_protocol_frozen_at':protocol['created_at'],
    'runtime_protocol':'outputs/research/twitter-runtime-v1/spec.json',
    'note':'Additional manual recording after event-clock start; model and cohort were frozen earlier. No outcomes, model API calls, official submissions or automatic monitoring.'},indent=2)+'\n')
predictor=SentimentPredictor(root/'outputs/models/twitter-roberta-sentiment-2022',runtime/'regression.json.gz',device='cpu',threads=2)
created=[]
with path.open('a') as stream:
    for row in pending:
        event=row['event'];value=predictor.predict(row['materials']);now=datetime.now(timezone.utc)
        deadlines=[parse(v) for v in [event.get('prediction_deadline'),row['api_receipt'].get('prediction_deadline')] if v]
        record={'schema':'em-local-candidate-shadow-v1','generated_at':now.isoformat(),'event':event,'source_record_key':row['record_key'],
            'predictions':[{'identifier_value':a['identifier_value'],'predicted_percentile':value} for a in event['focal_assets']],
            'within_recorded_prediction_deadline':bool(deadlines and now<min(deadlines)),
            'runtime':'frozen portable CardiffNLP CPU','encoder_revision':predictor.regression['source_revision'],
            'model_api_calls':0,'official_submission':False,'official_score_or_rank_proven':False,
            'note':'Unsubmitted local shadow from recorded official materials; no outcome-scored validation claim'}
        stream.write(json.dumps(record)+'\n');stream.flush()
        created.append({'event_id':event['event_id'],'within_deadline':record['within_recorded_prediction_deadline']})
print(json.dumps({'state':'local_shadows_recorded','created':created,'model_api_calls':0,'official_submissions':0}))
