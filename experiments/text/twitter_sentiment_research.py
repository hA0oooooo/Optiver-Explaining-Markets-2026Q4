"""Frozen CC BY 4.0 sentiment features; local inference only."""
import argparse
from datetime import datetime,timezone
import json
import shutil
import time

import numpy as np

from experiments import research
from experiments.text import embedding_research as er
from experiments.text.finbert_research import aggregate,FEATURE_NAMES,LABELS

DIRECTORY=research.RUN/'twitter-sentiment-v1'
MODEL_ID='cardiffnlp/twitter-roberta-base-sentiment-latest'
REVISION='3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7'
MODEL=research.ROOT/'outputs/models/twitter-roberta-sentiment-2022'


def preprocess(text):
    return ' '.join('@user' if word.startswith('@') and len(word)>1 else 'http' if word.startswith('http') else word
                    for word in text.split(' '))


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID,revision=REVISION,token=False,local_dir=MODEL,
        allow_patterns=['config.json','pytorch_model.bin','vocab.json','merges.txt','special_tokens_map.json','README.md'])
    (MODEL/'ATTRIBUTION.md').write_text(
        '# Attribution\n\nCardiff NLP: Twitter-roBERTa-base for Sentiment Analysis, updated 2022\n\n'
        'Model: https://huggingface.co/'+MODEL_ID+'/tree/'+REVISION+'\n\n'
        'License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/\n\n'
        'Daniel Loureiro, Francesco Barbieri, Leonardo Neves, Luis Espinosa Anke, Jose Camacho-Collados\n\n'
        'TimeLMs: Diachronic Language Models from Twitter, ACL 2022\n'
        'https://aclanthology.org/2022.acl-demo.25/\n\n'
        'Local changes: convert original tensors to safetensors without training; '
        'derive fact-level sentiment statistics and fit a separate historical return-residual regressor\n'
        'No endorsement by the original authors is implied\n')
    print('Pinned public weights and attribution saved; no model API calls')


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
    print('Converted restricted weights-only load; all tensor values preserved')


def probe():
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    labels=[model.config.id2label[i].lower() for i in range(3)];assert set(labels)==set(LABELS)
    inputs=tokenizer(['Revenue increased and the company raised guidance.','Revenue declined and the company lowered guidance.'],padding=True,return_tensors='pt')
    with torch.inference_mode():
        cpu=model(**inputs).logits.softmax(dim=-1).numpy()
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=model.to(device);actual=model(**inputs.to(device)).logits.softmax(dim=-1).cpu().numpy()
    error=float(np.max(np.abs(cpu-actual)));assert error<1e-4 and np.allclose(actual.sum(1),1,atol=1e-6)
    record={'status':'ok','device':device,'label_order':labels,'cpu_device_max_abs_difference':error,
        'torch':torch.__version__,'transformers':transformers.__version__,'model_api_calls':0}
    research.save(DIRECTORY/'local-inference-probe.json',record);print(json.dumps(record))


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Sentiment experiment already frozen')
    previous=json.loads((research.RUN/'finbert-sentiment-v1/spec.json').read_text())
    resource=json.loads((research.RUN/'twitter-sentiment-resource-probe.json').read_text())
    checked=json.loads((DIRECTORY/'local-inference-probe.json').read_text())
    assert resource['sha']==REVISION and resource['cardData']['license']=='cc-by-4.0'
    assert all(datetime.fromisoformat(f['lastCommit']['date'].replace('Z','+00:00'))<datetime(2025,10,1,tzinfo=timezone.utc) for f in resource['selected_files'])
    assert json.loads((DIRECTORY/'conversion.json').read_text())['all_tensor_values_preserved']
    inherited={key:previous[key] for key in ['train','development','validation','target','word_vectorizer','baseline_config',
        'baseline_development_score','feature_names','candidates','selection','development_gate','temporal_gate']}
    research.save(DIRECTORY/'spec.json',{
        **inherited,'created_at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'An independently trained general sentiment classifier with explicit commercially permissive attribution terms may retain useful contextual polarity when the financial checkpoint cannot yet be used in competition',
        'encoder':{'model':MODEL_ID,'revision':REVISION,'fine_tuning':False,'device':checked['device'],
            'torch':checked['torch'],'transformers':checked['transformers'],'label_order':checked['label_order'],
            'sequence_length':128,'batch_size':32,'preprocessing':'Official @user/http placeholders; preserve financial numbers',
            'pooling':previous['encoder']['pooling']},
        'input':previous['input'],'model_api_calls':0,'license':'cc-by-4.0',
        'source':'https://huggingface.co/'+MODEL_ID+'/blob/'+REVISION+'/README.md',
        'attribution':'outputs/models/twitter-roberta-sentiment-2022/ATTRIBUTION.md',
        'production_gate':'No automatic deployment. A frozen future-event cohort and production runtime/official-path checks are still required',
        'limitations':'Tweet sentiment is not financial tone or a return forecast. Q2 was repeatedly explored; Q3 scores from earlier methods were seen. Historical validation is not an independent blind test or official Q4 improvement. Model-card training corpus dates are author-reported, not independently audited.'})
    shutil.copyfile(research.ROOT/'experiments/text/twitter_sentiment_research.py',DIRECTORY/'encoder-source.py')
    shutil.copyfile(research.ROOT/'experiments/text/embedding_research.py',DIRECTORY/'trainer-source.py')


def encode(quarters):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    spec=json.loads((DIRECTORY/'spec.json').read_text());config=spec['encoder']
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True).to(config['device']).eval()
    order=[config['label_order'].index(label) for label in LABELS]
    for quarter in quarters:
        destination=DIRECTORY/f'{quarter}-features.npy';cases=research.period_cases(research.read_archive(quarter))
        identities=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
        if destination.exists():
            record=json.loads((DIRECTORY/f'{quarter}-features.json').read_text())
            assert record['cases']==identities and record['encoder_revision']==REVISION
            continue
        started=time.monotonic();facts=[];offsets=[0]
        for case in cases:
            facts.extend(preprocess(fact) for item in case['bundle']['items'] if item['id']=='earnings-call-facts'
                         for fact in item['content'] if fact.strip());offsets.append(len(facts))
        tokens=tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
        chunks=[];owners=[];weights=[]
        for i,ids in enumerate(tokens):
            for part in er.token_chunks(ids,config['sequence_length']-2):
                chunks.append(tokenizer.prepare_for_model(part,add_special_tokens=True,truncation=False))
                owners.append(i);weights.append(max(1,len(part)))
        permutation=sorted(range(len(chunks)),key=lambda i:len(chunks[i]['input_ids']))
        sums=np.zeros((len(facts),3));totals=np.zeros(len(facts))
        for offset in range(0,len(chunks),config['batch_size']):
            selected=permutation[offset:offset+config['batch_size']]
            batch=tokenizer.pad([chunks[i] for i in selected],padding=True,return_tensors='pt').to(config['device'])
            with torch.inference_mode():probabilities=model(**batch).logits.softmax(dim=-1).cpu().numpy()[:,order]
            indices=[owners[i] for i in selected];w=np.array([weights[i] for i in selected])
            np.add.at(sums,indices,probabilities*w[:,None]);np.add.at(totals,indices,w)
        matrix=aggregate(sums/totals[:,None],offsets)
        assert matrix.shape==(len(cases),9) and np.isfinite(matrix).all() and np.allclose(matrix[:,:3].sum(1),1,atol=1e-5)
        np.save(destination,matrix.astype(np.float32),allow_pickle=False)
        research.save(DIRECTORY/f'{quarter}-features.json',{'quarter':quarter,'cases':identities,'encoder_revision':REVISION,
            'feature_names':FEATURE_NAMES,'facts':len(facts),'chunks':len(chunks),'tokens':sum(map(len,tokens)),
            'zero_facts':sum(a==b for a,b in zip(offsets,offsets[1:])),'seconds':round(time.monotonic()-started,3),
            'contains_outcome_labels':False})
        print(f'{quarter}: {len(cases)} documents, {len(facts)} facts classified locally',flush=True)


def run():
    assert (research.ROOT/'experiments/text/twitter_sentiment_research.py').read_bytes()==(DIRECTORY/'encoder-source.py').read_bytes()
    assert (research.ROOT/'experiments/text/embedding_research.py').read_bytes()==(DIRECTORY/'trainer-source.py').read_bytes()
    er.run(directory=DIRECTORY,revision=REVISION,validation_encoder=encode)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['download','convert','probe','prepare','encode','run']);args=parser.parse_args()
    if args.action=='download':download()
    elif args.action=='convert':convert()
    elif args.action=='probe':probe()
    elif args.action=='prepare':prepare()
    elif args.action=='encode':
        spec=json.loads((DIRECTORY/'spec.json').read_text());encode(spec['train']+[spec['development']])
    else:run()
