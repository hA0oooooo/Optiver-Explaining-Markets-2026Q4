import numpy as np

from experiments.text.distill_research import teacher_targets


def test_teacher_targets_use_published_predictions_without_outcomes():
    cases=[{'references':{'gemini/ea-explain-contemp-summary':.2,'openai/ea-explain-contemp-summary':.4},'surprise_pct':0},
           {'references':{'openai/ea-explain-contemp-summary':.6},'surprise_pct':.5},
           {'references':{},'surprise_pct':1}]
    values=teacher_targets(cases,{'teacher':'mean','target':'teacher_rank'})
    np.testing.assert_allclose(values[:2],[.3,.6])
    assert np.isnan(values[2])


def test_teacher_residualization_keeps_missing_labels_missing():
    cases=[{'references':{'gemini/ea-explain-contemp-summary':v},'surprise_pct':s}
           for s,v in [(0,.2),(.25,.6),(.75,.5),(1,.8)]]
    cases.append({'references':{},'surprise_pct':.5})
    values=teacher_targets(cases,{'teacher':'gemini','target':'surprise_residual'})
    assert np.isnan(values[-1])
    assert abs(values[:4].sum())<1e-12
    assert abs(np.dot(values[:4],[0,.25,.75,1]))<1e-12
