"""Local noncommercial FinBERT research, with a frozen chronological checkpoint."""
import argparse
from datetime import datetime, timezone
import json
import shutil
import time

import numpy as np

from experiments import research
from experiments.text import embedding_research

DIRECTORY=research.RUN/'finbert-sentiment-v1'
MODEL_ID='ProsusAI/finbert'
REVISION='5fcfed04a2ca89adf4170ec0a4715103ed7745db'
TERMS_REVISION='0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031'
MODEL=research.ROOT/'outputs/models/finbert-2020'
LABELS=['positive','negative','neutral']
FEATURE_NAMES=[f'{stat}_{label}' for stat in ['mean','maximum','share'] for label in LABELS]


def download():
    from huggingface_hub import snapshot_download,hf_hub_download
    snapshot_download(MODEL_ID,revision=REVISION,token=False,local_dir=MODEL,
                      allow_patterns=['config.json','pytorch_model.bin','vocab.txt'])
    hf_hub_download(MODEL_ID,'README.md',revision=TERMS_REVISION,token=False,local_dir=MODEL/'current-terms')
    print('Original 2020 checkpoint and current usage terms downloaded; no inference API calls')


def convert():
    import torch
    from safetensors.torch import save_file,load_file
    state=torch.load(MODEL/'pytorch_model.bin',map_location='cpu',weights_only=True)
    state={key:value.detach().contiguous() for key,value in state.items()}
    save_file(state,str(MODEL/'model.safetensors'),metadata={'format':'pt'})
    restored=load_file(str(MODEL/'model.safetensors'))
    assert state.keys()==restored.keys() and all(torch.equal(value,restored[key]) for key,value in state.items())
    research.save(DIRECTORY/'conversion.json',{'revision':REVISION,'tensor_count':len(state),
        'weights_only_loader':True,'all_tensor_values_preserved':True,'training_performed':False})
    print('Restricted weights-only load converted to safetensors with exact tensor equality')


def probe():
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    labels=[model.config.id2label[i].lower() for i in range(3)]
    assert set(labels)==set(LABELS)
    inputs=tokenizer(['Revenue increased and the company raised guidance.','Revenue declined and the company lowered guidance.'],padding=True,return_tensors='pt')
    with torch.inference_mode():
        cpu=model(**inputs).logits.softmax(dim=-1).numpy()
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=model.to(device)
        actual=model(**inputs.to(device)).logits.softmax(dim=-1).cpu().numpy()
    error=float(np.max(np.abs(cpu-actual)))
    assert error<1e-4 and np.allclose(actual.sum(axis=1),1,atol=1e-6)
    record={'status':'ok','device':device,'label_order':labels,'cpu_device_max_abs_difference':error,
            'probability_row_sums':actual.sum(axis=1).tolist(),'torch':torch.__version__,'transformers':transformers.__version__,'model_api_calls':0}
    research.save(DIRECTORY/'local-inference-probe.json',record)
    print(json.dumps(record))


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('FinBERT protocol already frozen')
    original=json.loads((research.RUN/'lexical-v1/spec.json').read_text())
    selection=json.loads((research.RUN/'lexical-v1/selection.json').read_text())
    baseline=next(row for row in selection['development_scores'] if row['config']==selection['config'])
    resource=json.loads((research.RUN/'finbert-resource-probe.json').read_text())
    assert resource['selected_checkpoint_revision']==REVISION
    assert all(datetime.fromisoformat(f['lastCommit']['date'].replace('Z','+00:00')).year<2025 for f in resource['selected_files'])
    checked=json.loads((DIRECTORY/'local-inference-probe.json').read_text())
    assert json.loads((DIRECTORY/'conversion.json').read_text())['all_tensor_values_preserved']
    research.save(DIRECTORY/'spec.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'Domain-trained financial sentiment identifies contextual polarity and adverse facts missed by sparse words or generic retrieval embeddings',
        'encoder':{'model':MODEL_ID,'revision':REVISION,'fine_tuning':False,'device':checked['device'],
                   'torch':checked['torch'],'transformers':checked['transformers'],
                   'sequence_length':128,'batch_size':32,'label_order':checked['label_order'],
                   'pooling':'Each supplied fact separately; split long facts into non-overlapping 126-token chunks. Token-weighted mean within each fact; equal-fact mean, class maxima and argmax shares within each document. No facts discarded'},
        'train':original['train'],'development':original['development'],'validation':original['validation'],
        'target':selection['config']['target'],'word_vectorizer':original['vectorizer'],'baseline_config':selection['config'],
        'baseline_development_score':baseline['delta_r_squared'],'feature_names':FEATURE_NAMES,
        'candidates':[{'variant':variant,'alpha':alpha} for variant in ['sentiment','word+sentiment'] for alpha in [1.,10.,100.]],
        'selection':'Maximum full-Q2 official delta R2, then freeze selection before Q3 encoding or scoring',
        'development_gate':{'minimum_gain':.005},'temporal_gate':{'minimum_n':100,'minimum_gain':.01,'ci_lower_above':0,'coverage':1.},
        'input':'Only supplied earnings-call-facts; no separate ticker field, preview, future outcome, surprise or teacher prediction enters the classifier',
        'production_gate':'No deployment. Research-only checkpoint; any later production candidate requires its own qualified prospective test and appropriate use rights',
        'usage_scope':'Local noncommercial research only. Current model weights CC-BY-NC-SA-4.0; repository code Apache license does not replace weights license',
        'source':'https://huggingface.co/ProsusAI/finbert','terms_revision':TERMS_REVISION,
        'limitations':'Financial sentiment is not a return forecast. Q2 is repeatedly explored; Q3 baseline and other methods were viewed, so temporal validation is not a new blind holdout or official Q4 improvement. Historical checkpoint provenance does not reveal its complete training corpus.',
        'model_api_calls':0})
    shutil.copyfile(research.ROOT/'experiments/text/finbert_research.py',DIRECTORY/'encoder-source.py')
    shutil.copyfile(research.ROOT/'experiments/text/embedding_research.py',DIRECTORY/'trainer-source.py')


def aggregate(probabilities, offsets):
    result=[]
    for begin,end in zip(offsets,offsets[1:]):
        facts=probabilities[begin:end]
        if not len(facts):facts=np.array([[0.,0.,1.]])
        shares=np.bincount(facts.argmax(axis=1),minlength=3)/len(facts)
        result.append(np.concatenate([facts.mean(axis=0),facts.max(axis=0),shares]))
    return np.array(result)


def encode(quarters):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    spec=json.loads((DIRECTORY/'spec.json').read_text());config=spec['encoder']
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(config['device']).eval()
    order=[config['label_order'].index(label) for label in LABELS]
    for quarter in quarters:
        destination=DIRECTORY/f'{quarter}-features.npy'
        cases=research.period_cases(research.read_archive(quarter))
        ids=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
        if destination.exists():
            previous=json.loads((DIRECTORY/f'{quarter}-features.json').read_text())
            assert previous['cases']==ids and previous['encoder_revision']==REVISION
            continue
        started=time.monotonic();facts=[];offsets=[0]
        for case in cases:
            facts.extend(fact for item in case['bundle']['items'] for fact in item['content'] if fact.strip())
            offsets.append(len(facts))
        tokens=tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
        chunks=[];owners=[];weights=[]
        for fact_id,ids_tokens in enumerate(tokens):
            for part in embedding_research.token_chunks(ids_tokens,config['sequence_length']-2):
                chunks.append(tokenizer.prepare_for_model(part,add_special_tokens=True,truncation=False))
                owners.append(fact_id);weights.append(max(1,len(part)))
        permutation=sorted(range(len(chunks)),key=lambda i:len(chunks[i]['input_ids']))
        sums=np.zeros((len(facts),3));totals=np.zeros(len(facts))
        for offset in range(0,len(chunks),config['batch_size']):
            selected=permutation[offset:offset+config['batch_size']]
            batch=tokenizer.pad([chunks[i] for i in selected],padding=True,return_tensors='pt').to(config['device'])
            with torch.inference_mode():
                probabilities=model(**batch).logits.softmax(dim=-1).cpu().numpy()[:,order]
            indices=[owners[i] for i in selected];w=np.array([weights[i] for i in selected])
            np.add.at(sums,indices,probabilities*w[:,None]);np.add.at(totals,indices,w)
        probabilities=sums/totals[:,None]
        matrix=aggregate(probabilities,offsets)
        assert matrix.shape==(len(cases),9) and np.isfinite(matrix).all()
        assert np.allclose(matrix[:,:3].sum(axis=1),1,atol=1e-5)
        np.save(destination,matrix.astype(np.float32),allow_pickle=False)
        research.save(DIRECTORY/f'{quarter}-features.json',{'quarter':quarter,'cases':ids,'encoder_revision':REVISION,
            'feature_names':FEATURE_NAMES,'facts':len(facts),'chunks':len(chunks),'tokens':sum(map(len,tokens)),
            'zero_facts':sum(a==b for a,b in zip(offsets,offsets[1:])),'seconds':round(time.monotonic()-started,3),
            'contains_outcome_labels':False})
        print(f'{quarter}: {len(cases)} documents, {len(facts)} financial facts classified locally',flush=True)


def run():
    assert (research.ROOT/'experiments/text/finbert_research.py').read_bytes()==(DIRECTORY/'encoder-source.py').read_bytes()
    assert (research.ROOT/'experiments/text/embedding_research.py').read_bytes()==(DIRECTORY/'trainer-source.py').read_bytes()
    embedding_research.run(directory=DIRECTORY,revision=REVISION,validation_encoder=encode)
    report=json.loads((DIRECTORY/'report.json').read_text())
    report.update(usage_scope=json.loads((DIRECTORY/'spec.json').read_text())['usage_scope'],production_license_reviewed=False)
    research.save(DIRECTORY/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['download','convert','probe','prepare','encode','run'])
    args=parser.parse_args()
    if args.action=='download':download()
    elif args.action=='convert':convert()
    elif args.action=='probe':probe()
    elif args.action=='prepare':prepare()
    elif args.action=='encode':
        spec=json.loads((DIRECTORY/'spec.json').read_text());encode(spec['train']+[spec['development']])
    else:run()
