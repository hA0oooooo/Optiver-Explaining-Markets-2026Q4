"""Test fixed sentiment-encoder context against the stronger sentiment baseline."""
import argparse
from datetime import datetime,timezone
import json
import shutil
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from experiments import research
from experiments.text import embedding_research as er
from experiments.text import twitter_sentiment_research as sentiment
from experiments.text.lexical_research import targets
from explaining_markets.lexical import facts_text

DIRECTORY=research.RUN/'sentiment-context-v1'


def normalize(rows):
    return rows/np.maximum(np.linalg.norm(rows,axis=1,keepdims=True),1e-12)


def pool_facts(sums,totals,offsets):
    facts=normalize(sums/np.maximum(totals[:,None],1.))
    documents=np.zeros((len(offsets)-1,sums.shape[1]))
    for i,(begin,end) in enumerate(zip(offsets,offsets[1:])):
        if end>begin:documents[i]=facts[begin:end].mean(0)
    return normalize(documents)


def prepare():
    if (DIRECTORY/'spec.json').exists():raise FileExistsError('Context protocol already frozen')
    prior=json.loads((sentiment.DIRECTORY/'spec.json').read_text())
    selection=json.loads((sentiment.DIRECTORY/'selection.json').read_text())
    baseline=next(row for row in selection['development_scores'] if row['config']==selection['config'])
    inherited={key:prior[key] for key in ['train','development','validation','target','word_vectorizer','development_gate','temporal_gate']}
    research.save(DIRECTORY/'spec.json',{
        **inherited,'created_at':datetime.now(timezone.utc).isoformat(),
        'hypothesis':'The fixed sentiment classifier last-layer contextual vectors retain information beyond its three sentiment probabilities; they may improve forecasts beyond the already selected word-plus-sentiment candidate',
        'encoder':{**prior['encoder'],'output':'Last transformer layer first-token hidden state, 768 dimensions',
            'pooling':'L2-normalize each chunk first-token vector; token-weighted mean of chunks within each fact, then normalize the fact. Equal-fact mean within each document, then normalize document. Empty facts give an all-zero context vector'},
        'sentiment_source':'outputs/research/twitter-sentiment-v1','baseline_config':selection['config'],
        'baseline_development_score':baseline['delta_r_squared'],
        'candidates':[{'variant':variant,'alpha':alpha} for variant in ['sentiment+context','word+sentiment+context'] for alpha in [1.,10.,100.]],
        'selection':'Maximum full-Q2 delta R2, compared with the stronger frozen word-plus-sentiment alpha=10 control; freeze before Q3 context encoding or scoring',
        'input':prior['input'],'license':prior['license'],'model_api_calls':0,
        'production_gate':'No automatic promotion; any new candidate requires its own frozen future-event validation and portable-runtime checks',
        'source':'https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/roberta#transformers.RobertaForSequenceClassification',
        'limitations':'Q2 has been repeatedly explored and earlier Q3 method scores were seen. Historical validation is exploratory temporal evidence, not a new blind test or official Q4 improvement. Contextual dimensions have no established economic interpretation.'})
    shutil.copyfile(research.ROOT/'experiments/text/latent_sentiment_research.py',DIRECTORY/'source.py')


def encode(quarters):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    spec=json.loads((DIRECTORY/'spec.json').read_text());config=spec['encoder']
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(sentiment.MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(sentiment.MODEL,local_files_only=True,
        trust_remote_code=False,use_safetensors=True).to(config['device']).eval()
    for quarter in quarters:
        destination=DIRECTORY/f'{quarter}-features.npy';cases=research.period_cases(research.read_archive(quarter))
        identities=[{'event_id':c['event_id'],'ticker':c['ticker']} for c in cases]
        if destination.exists():
            previous=json.loads((DIRECTORY/f'{quarter}-features.json').read_text())
            assert previous['cases']==identities and previous['encoder_revision']==sentiment.REVISION
            continue
        started=time.monotonic();facts=[];offsets=[0]
        for case in cases:
            facts.extend(sentiment.preprocess(fact) for item in case['bundle']['items'] if item['id']=='earnings-call-facts'
                         for fact in item['content'] if fact.strip());offsets.append(len(facts))
        tokens=tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
        chunks=[];owners=[];weights=[]
        for i,ids in enumerate(tokens):
            for part in er.token_chunks(ids,config['sequence_length']-2):
                chunks.append(tokenizer.prepare_for_model(part,add_special_tokens=True,truncation=False))
                owners.append(i);weights.append(max(1,len(part)))
        permutation=sorted(range(len(chunks)),key=lambda i:len(chunks[i]['input_ids']))
        sums=np.zeros((len(facts),model.config.hidden_size));totals=np.zeros(len(facts))
        for offset in range(0,len(chunks),config['batch_size']):
            selected=permutation[offset:offset+config['batch_size']]
            batch=tokenizer.pad([chunks[i] for i in selected],padding=True,return_tensors='pt').to(config['device'])
            with torch.inference_mode():
                vectors=model(**batch,output_hidden_states=True).hidden_states[-1][:,0]
                vectors=torch.nn.functional.normalize(vectors,p=2,dim=1).cpu().numpy()
            indices=[owners[i] for i in selected];w=np.array([weights[i] for i in selected])
            np.add.at(sums,indices,vectors*w[:,None]);np.add.at(totals,indices,w)
        matrix=pool_facts(sums,totals,offsets)
        assert matrix.shape==(len(cases),768) and np.isfinite(matrix).all()
        np.save(destination,matrix.astype(np.float32),allow_pickle=False)
        research.save(DIRECTORY/f'{quarter}-features.json',{'quarter':quarter,'cases':identities,
            'encoder_revision':sentiment.REVISION,'dimensions':768,'facts':len(facts),'chunks':len(chunks),
            'tokens':sum(map(len,tokens)),'zero_facts':sum(a==b for a,b in zip(offsets,offsets[1:])),
            'seconds':round(time.monotonic()-started,3),'contains_outcome_labels':False})
        print(f'{quarter}: {len(cases)} documents encoded into fixed 768-dimensional context',flush=True)


def matrix(word,probabilities,context,variant):
    blocks=[csr_matrix(probabilities),csr_matrix(context)]
    if variant=='word+sentiment+context':blocks.insert(0,word)
    return hstack(blocks,format='csr')


def run():
    if (DIRECTORY/'report.json').exists():raise FileExistsError('Context experiment already completed')
    assert (research.ROOT/'experiments/text/latent_sentiment_research.py').read_bytes()==(DIRECTORY/'source.py').read_bytes()
    spec=json.loads((DIRECTORY/'spec.json').read_text())
    sets=[research.period_cases(research.read_archive(q)) for q in spec['train']]
    train=[c for cases in sets for c in cases];dev=research.period_cases(research.read_archive(spec['development']))
    assert not ({(c['event_id'],c['ticker']) for c in train}&{(c['event_id'],c['ticker']) for c in dev})
    texts=[facts_text(c['bundle']) for c in train];dev_texts=[facts_text(c['bundle']) for c in dev]
    params={**spec['word_vectorizer'],'ngram_range':tuple(spec['word_vectorizer']['ngram_range'])}
    word=TfidfVectorizer(**params);x=word.fit_transform(texts);dx=word.transform(dev_texts)
    probs=np.vstack([er.features(q,cases,sentiment.DIRECTORY) for q,cases in zip(spec['train'],sets)])
    context=np.vstack([er.features(q,cases,DIRECTORY) for q,cases in zip(spec['train'],sets)])
    dp=er.features(spec['development'],dev,sentiment.DIRECTORY);dc=er.features(spec['development'],dev,DIRECTORY)
    target=np.concatenate([targets(cases,spec['target']) for cases in sets])
    control=Ridge(alpha=spec['baseline_config']['alpha'],solver='lsqr',tol=1e-6).fit(er.combine(x,probs,'word+sentiment'),target)
    control_score=research.score(dev,er.predictions(control,er.combine(dx,dp,'word+sentiment'),dev_texts))
    assert abs(control_score['delta_r_squared']-spec['baseline_development_score'])<1e-9
    screens=[]
    for config in spec['candidates']:
        regressor=Ridge(alpha=config['alpha'],solver='lsqr',tol=1e-6).fit(matrix(x,probs,context,config['variant']),target)
        values=er.predictions(regressor,matrix(dx,dp,dc,config['variant']),dev_texts)
        screens.append({'config':config,**research.score(dev,values)})
    best=max(screens,key=lambda row:row['delta_r_squared']);gain=best['delta_r_squared']-control_score['delta_r_squared']
    selection={'config':best['config'],'development_scores':screens,'control_score':control_score,'gain':gain,
        'development_gate_passed':gain>=spec['development_gate']['minimum_gain'],'frozen_at':datetime.now(timezone.utc).isoformat()}
    research.save(DIRECTORY/'selection.json',selection)
    report={'state':'rejected_development','selection':selection,'validation_accessed':False,
        'model_api_calls':0,'production_changed':False,'limitations':spec['limitations']}
    if selection['development_gate_passed']:
        final=train+dev;word=TfidfVectorizer(**params);x=word.fit_transform(texts+dev_texts)
        p=np.vstack([probs,dp]);e=np.vstack([context,dc]);target=np.concatenate([targets(cases,spec['target']) for cases in sets+[dev]])
        config=best['config'];regressor=Ridge(alpha=config['alpha'],solver='lsqr',tol=1e-6).fit(matrix(x,p,e,config['variant']),target)
        joblib.dump({'word':word,'regressor':regressor,'config':config,'encoder_revision':sentiment.REVISION},DIRECTORY/'research-model.joblib.gz',compress=3)
        encode([spec['validation']]);validation=research.period_cases(research.read_archive(spec['validation']))
        assert not ({(c['event_id'],c['ticker']) for c in final}&{(c['event_id'],c['ticker']) for c in validation})
        val_texts=[facts_text(c['bundle']) for c in validation]
        vp=er.features(spec['validation'],validation,sentiment.DIRECTORY);vc=er.features(spec['validation'],validation,DIRECTORY)
        values=er.predictions(regressor,matrix(word.transform(val_texts),vp,vc,config['variant']),val_texts)
        previous=json.loads((sentiment.DIRECTORY/'report.json').read_text())
        assert previous['cases']==[{'event_id':c['event_id'],'ticker':c['ticker']} for c in validation]
        score=research.score(validation,values);paired=research.paired_gain(validation,previous['values'],values);gate=spec['temporal_gate']
        passed=score['n']>=gate['minimum_n'] and score['coverage']==len(validation) and paired['gain']>=gate['minimum_gain'] and paired['day_cluster_bootstrap_95ci'][0]>gate['ci_lower_above']
        report.update(state='ready_for_prospective' if passed else 'rejected_temporal_validation',validation_accessed=True,
            score=score,control_score=previous['score'],paired=paired,temporal_gate_passed=passed,train_n=len(final),values=values,cases=previous['cases'])
    research.save(DIRECTORY/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['selection','values','cases']}),flush=True)
    print(json.dumps({'best_development':best,'gain_vs_stronger_control':gain}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','encode','run']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='encode':
        spec=json.loads((DIRECTORY/'spec.json').read_text());encode(spec['train']+[spec['development']])
    else:run()
