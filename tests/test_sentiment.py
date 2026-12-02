import pytest

from explaining_markets.sentiment import predict_features


def regression(**updates):
    return {'word_features':{},'intercept':0.,'offset':.5,'sentiment_coefficients':[0.]*9,**updates}


def test_clipping_occurs_after_combining_word_and_sentiment_contributions():
    model=regression(intercept=-.6,sentiment_coefficients=[.3]+[0.]*8)
    assert predict_features(model,'earnings',[1.]+[0.]*8)==pytest.approx(.2)
    assert predict_features(model,'earnings',[0.]*9)==0.
    assert predict_features(regression(intercept=1.),'earnings',[0.]*9)==1.


def test_out_of_vocabulary_and_empty_facts_keep_the_trained_intercept_and_neutral_rule():
    model=regression(intercept=.1,sentiment_coefficients=[.2]+[0.]*8)
    assert predict_features(model,'unknown words',[.5]+[0.]*8)==pytest.approx(.7)
    assert predict_features(model,'  \n',[.5]+[0.]*8)==.5
