"""Local facts-only inference for the fixed three-class sentiment candidate."""
import numpy as np

from experiments.text.embedding_research import token_chunks
from experiments.text.finbert_research import aggregate,LABELS


def encode_bundles(bundles,model_path,config,preprocess):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    facts=[];offsets=[0]
    for bundle in bundles:
        facts.extend(preprocess(fact) for item in bundle.get('items',[]) if item.get('id')=='earnings-call-facts'
                     for fact in item.get('content',[]) if fact.strip())
        offsets.append(len(facts))
    if not facts:return aggregate(np.empty((0,3)),offsets)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True,
        trust_remote_code=False,use_safetensors=True).to(config['device']).eval()
    order=[config['label_order'].index(label) for label in LABELS]
    assert [model.config.id2label[i].lower() for i in range(3)]==config['label_order']
    tokens=tokenizer(facts,add_special_tokens=False,truncation=False)['input_ids']
    chunks=[];owners=[];weights=[]
    for i,ids in enumerate(tokens):
        for part in token_chunks(ids,config['sequence_length']-2):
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
    result=aggregate(sums/totals[:,None],offsets).astype(np.float32)
    assert result.shape==(len(bundles),9) and np.isfinite(result).all()
    return result
