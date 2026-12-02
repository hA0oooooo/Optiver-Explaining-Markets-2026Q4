import gzip
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from scipy.sparse import csr_matrix, hstack

from explaining_markets.lexical import export_model, facts_text, load_model, predict_text


def test_fact_extraction_excludes_labels_preview_and_statistics():
    bundle={"items":[{"id":"earnings-call-facts","content":["guidance raised", "margin fell"]},
                     {"id":"earnings-preview","content":"DO_NOT_SEND"},
                     {"id":"option-implied-stats","content":{"label":"DO_NOT_SEND"}}],
            "car1":"DO_NOT_SEND", "baseline_predictions":{"p":"DO_NOT_SEND"}}
    assert facts_text(bundle)=="guidance raised\nmargin fell"


def test_portable_model_matches_sklearn_after_serialization(tmp_path):
    texts=["Guidance raised 10%, revenue grew", "guidance cut; margin margin fell",
           "revenue grew 10%; higher higher margin", "弱增长 outlook stable"]
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    x=vectorizer.fit_transform(texts)
    regressor=Ridge(alpha=1,solver="lsqr",tol=1e-9).fit(x,[.8,.2,.7,.4])
    model=export_model(vectorizer,regressor,0,{"name":"test"})
    path=tmp_path/"model.json.gz"
    with gzip.open(path,"wt") as f:
        json.dump(model,f)
    model=load_model(path)
    unseen=["HIGHER margin, guidance cut", "弱增长 guidance grew", "never observed vocabulary"]
    expected=np.clip(regressor.predict(vectorizer.transform(unseen)),0,1)
    np.testing.assert_allclose([predict_text(model,t) for t in unseen],expected,atol=1e-12)
    assert predict_text(model,"")==.5


def test_portable_model_preserves_joint_numeric_feature():
    texts=["guidance raised","guidance reduced","revenue grew","margin fell"]
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    features=vectorizer.fit_transform(texts)
    history=np.array([-.3,.2,0.,.4])
    joint=hstack([features,csr_matrix(history.reshape(-1,1))],format="csr")
    regressor=Ridge(alpha=1,solver="lsqr",tol=1e-9).fit(joint,[.8,.3,.6,.2])
    model=export_model(vectorizer,regressor,0,{"name":"joint-test"})
    model['history_coefficient']=float(regressor.coef_[-1])
    expected=np.clip(regressor.predict(joint),0,1)
    actual=[predict_text(model,text,history_value=h) for text,h in zip(texts,history)]
    np.testing.assert_allclose(actual,expected,atol=1e-12)
