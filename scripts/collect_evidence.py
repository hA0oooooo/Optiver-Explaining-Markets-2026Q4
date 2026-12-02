"""Collect immutable formal-event evidence; never enqueue a prediction or model call."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import modal

directory=Path(__file__).resolve().parents[1]/'outputs/research/prospective-v1'
directory.mkdir(parents=True,exist_ok=True)
store=modal.Dict.from_name('em-submission-evidence',create_if_missing=True)
rows=[{'record_key':key,**row} for key,row in store.items() if row['event']['event_type']!='TEST']
rows.sort(key=lambda row:(row['event'].get('event_datetime',''),row['recorded_at']))
(directory/'submission-evidence.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
summary={'collected_at':datetime.now(timezone.utc).isoformat(),'attempt_records':len(rows),
         'unique_events':len({row['event']['event_id'] for row in rows}),
         'api_request_succeeded':sum(row['api_request_succeeded'] for row in rows),
         'source_counts':dict(Counter(asset['source'] for row in rows for asset in row['assets'])),
         'model_api_calls_in_collection':0,'official_eligibility_or_score_proven':False}
(directory/'collection.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
