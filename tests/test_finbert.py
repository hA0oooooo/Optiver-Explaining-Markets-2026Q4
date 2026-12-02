import numpy as np

from experiments.text.finbert_research import aggregate


def test_financial_fact_summary_preserves_positive_negative_and_tail_signals():
    p=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    result=aggregate(p,[0,2,3,3])
    np.testing.assert_allclose(result[0],[.5,.5,0,1,1,0,.5,.5,0])
    np.testing.assert_allclose(result[1],[0,0,1,0,0,1,0,0,1])
    np.testing.assert_allclose(result[2],result[1])
    assert result.shape==(3,9) and np.isfinite(result).all()
