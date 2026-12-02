"""Portable facts predictor for the fixed CardiffNLP candidate; no network calls."""
from collections import Counter
import gzip
import json
import math
import re

LABELS=['positive','negative','neutral']


def predict_features(regression,text,features):
    if not text.strip():return .5
    words=re.findall(r'(?u)\b\w\w+\b',text.lower())
    counts=Counter(words+[a+' '+b for a,b in zip(words,words[1:])])
    terms=[(1+math.log(n),regression['word_features'][term]) for term,n in counts.items()
           if term in regression['word_features']]
    norm=math.sqrt(math.fsum((tf*value[0])**2 for tf,value in terms))
    word=math.fsum(tf*value[0]*value[1]/norm for tf,value in terms) if norm else 0.
    sentiment=math.fsum(weight*float(value) for weight,value in zip(regression['sentiment_coefficients'],features))
    value=regression['intercept']+regression['offset']+word+sentiment
    return max(0.,min(1.,value))


class SentimentPredictor:
    def __init__(self,model_path,regression_path,*,device='cpu',threads=2):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        with gzip.open(regression_path,'rt') as stream:self.regression=json.load(stream)
        assert self.regression['format']=='tfidf-sentiment-ridge-v1'
        assert len(self.regression['sentiment_coefficients'])==9
        self.config=self.regression['encoder'];self.torch=torch;self.device=device
        torch.set_num_threads(threads)
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True,
            trust_remote_code=False,use_safetensors=True).to(device).eval()
        actual=[self.model.config.id2label[i].lower() for i in range(3)]
        assert actual==self.config['label_order']
        self.order=[actual.index(label) for label in LABELS]

    def features(self,bundles):
        import numpy as np
        facts=[];offsets=[0]
        for bundle in bundles:
            for item in bundle.get('items',[]):
                if item.get('id')!='earnings-call-facts':continue
                content=item['content']
                if not isinstance(content,list) or any(not isinstance(f,str) for f in content):
                    raise TypeError('earnings-call-facts must be a list of strings')
                for fact in content:
                    if fact.strip():facts.append(' '.join('@user' if w.startswith('@') and len(w)>1 else 'http' if w.startswith('http') else w for w in fact.split(' ')))
            offsets.append(len(facts))
        probabilities=np.empty((0,3))
        if facts:
            tokens=self.tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
            chunks=[];owners=[];weights=[];width=self.config['sequence_length']-2
            for i,ids in enumerate(tokens):
                for part in [ids[j:j+width] for j in range(0,len(ids),width)] or [[]]:
                    chunks.append(self.tokenizer.prepare_for_model(part,add_special_tokens=True,truncation=False))
                    owners.append(i);weights.append(max(1,len(part)))
            permutation=sorted(range(len(chunks)),key=lambda i:len(chunks[i]['input_ids']))
            sums=np.zeros((len(facts),3));totals=np.zeros(len(facts))
            for offset in range(0,len(chunks),self.config['batch_size']):
                selected=permutation[offset:offset+self.config['batch_size']]
                batch=self.tokenizer.pad([chunks[i] for i in selected],padding=True,return_tensors='pt').to(self.device)
                with self.torch.inference_mode():p=self.model(**batch).logits.softmax(dim=-1).cpu().numpy()[:,self.order]
                indices=[owners[i] for i in selected];w=np.array([weights[i] for i in selected])
                np.add.at(sums,indices,p*w[:,None]);np.add.at(totals,indices,w)
            probabilities=sums/totals[:,None]
        result=[]
        for begin,end in zip(offsets,offsets[1:]):
            rows=probabilities[begin:end]
            if not len(rows):rows=np.array([[0.,0.,1.]])
            shares=np.bincount(rows.argmax(axis=1),minlength=3)/len(rows)
            result.append(np.concatenate([rows.mean(0),rows.max(0),shares]))
        return np.array(result,dtype=np.float32)

    def predict(self,bundle):
        from explaining_markets.lexical import facts_text
        return predict_features(self.regression,facts_text(bundle),self.features([bundle])[0])
