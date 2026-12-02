from experiments.text.twitter_sentiment_research import preprocess


def test_official_placeholder_preprocessing_keeps_financial_quantities_and_punctuation():
    text='@company EPS $1.25 grew 12%, guidance $4.10-$4.30 https://example.org/report'
    assert preprocess(text)=='@user EPS $1.25 grew 12%, guidance $4.10-$4.30 http'
    assert preprocess('Revenue was $1.2 billion, down 7%')=='Revenue was $1.2 billion, down 7%'
