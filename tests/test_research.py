import json

import pytest

from experiments import research
from explaining_markets.scoring import ols_fit2, percentile_ranks


def test_frozen_scorer_ties_constants_and_affine_invariance():
    assert percentile_ranks([5, 2, 2]) == [1, .25, .25]
    points = [(.1, .3, .1), (.7, .1, .8), (.2, .8, .5), (.8, .9, .9)]
    fit = ols_fit2(points)
    flipped = ols_fit2([(1-x, s, y) for x, s, y in points])
    assert fit.r_squared == pytest.approx(flipped.r_squared)
    constant = ols_fit2([(.5, s, y) for _, s, y in points])
    assert constant.beta == 0


def test_historical_material_boundary_excludes_labels_and_late_previews():
    record = {"metrics": {"surprise": 123}, "event_returns": {"car1": 456},
              "baseline_predictions": {"prediction": .9}, "disclosure": {"items": [
                  {"id": "earnings-call-facts", "content": ["Guidance was cut"]},
                  {"id": "earnings-preview", "content": "No cutoff attestation"},
                  {"id": "option-implied-stats", "content": {"as_of": "future"}},
              ]}}
    assert research.permitted_bundle(record) == {"items": [
        {"id": "earnings-call-facts", "kind": "facts", "content": ["Guidance was cut"]}
    ]}


def test_missing_predictions_stay_in_the_denominator():
    cases = [{"surprise_pct": s, "y": y} for s, y in [(0, .5), (.3, 1), (.6, 0), (1, .7)]]
    result = research.score(cases, [.2, None, .8, .4])
    filled = research.score(cases, [.2, (.2+.8+.4)/3, .8, .4])
    assert result["n"] == 4 and result["coverage"] == 3 and result["imputed"] == 1
    assert result["delta_r_squared"] == pytest.approx(filled["delta_r_squared"])


def test_cache_identity_changes_with_materials_and_prompt_but_not_labels():
    case = {"event_id": "e1", "ticker": "ACME", "bundle": {"items": []}, "y": .9}
    strategy = {"system_prompt": "original"}
    key = research.cache_key(case, strategy)
    assert key == research.cache_key({**case, "y": .1}, strategy)
    assert key != research.cache_key(case, {"system_prompt": "new"})
    assert key != research.cache_key({**case, "bundle": {"items": ["new"]}}, strategy)


def test_cache_identity_includes_actual_inference_configuration():
    case = {"event_id": "e1", "ticker": "ACME", "bundle": {"items": []}}
    strategy = {"system_prompt": "original", "model": "deepseek-v4-pro", "effort": "max", "max_tokens": 8192}
    key = research.cache_key(case, strategy)
    for field, value in [("effort", "high"), ("model", "deepseek-flash"), ("max_tokens", 4096), ("protocol", 2)]:
        assert key != research.cache_key(case, {**strategy, field: value})


def test_protocol7_cache_records_custom_deadline_and_preserves_legacy_identity():
    case={"event_id":"e1","ticker":"ACME","bundle":{"items":[]}}
    old={"system_prompt":"frozen","protocol":6,"model":"deepseek-v4-pro","effort":"max","max_tokens":8192}
    assert research.cache_key(case,old)==research.cache_key(case,{**old,"timeout_seconds":180})
    new={**old,"protocol":7,"timeout_seconds":180}
    assert research.cache_key(case,new)!=research.cache_key(case,{**new,"timeout_seconds":110})
    assert research.strategy_config(new)["timeout_seconds"]==180


def test_budget_counts_pending_requests_after_restart_and_completion_once(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    budget = research.Budget(1, .1)
    row = {"key": "one"}
    budget.reserve(row, .05)
    restarted = research.Budget(1, .1)
    assert restarted.calls == 1 and restarted.spent == .05
    with pytest.raises(RuntimeError, match="budget"):
        restarted.reserve({"key": "two"}, .01)
    row.update(status="ok", charged_usd_upper=.02)
    budget.finish(row, .05)
    assert len(research.ledger()) == 1
    assert research.Budget(2, .1).spent == .02


def test_failed_requests_are_charged_conservatively(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    budget = research.Budget(2, .1)
    row = {"key": "one"}
    budget.reserve(row, .08)
    row["status"] = "error"
    budget.finish(row, .08)
    with pytest.raises(RuntimeError, match="budget"):
        budget.reserve({"key": "two"}, .03)


def test_persistent_research_policy_cannot_be_bypassed_by_larger_cli_budget(tmp_path,monkeypatch):
    monkeypatch.setattr(research,'RUN',tmp_path)
    research.save(tmp_path/'spending-policy.json',{'research':{'max_calls_cumulative':1,'max_usd_cumulative':.05}})
    budget=research.Budget(100,100)
    assert budget.max_calls==1 and budget.max_usd==.05
    with pytest.raises(RuntimeError,match='budget'):
        budget.reserve({'key':'over-limit'},.06)


def test_explicit_unlimited_research_policy_keeps_request_accounting(tmp_path,monkeypatch):
    monkeypatch.setattr(research,'RUN',tmp_path)
    research.save(tmp_path/'spending-policy.json',{'research':{'max_calls_cumulative':None,'max_usd_cumulative':None}})
    budget=research.Budget(None,None)
    row={'key':'full-round'}
    budget.reserve(row,100)
    row.update(status='ok',charged_usd_upper=75)
    budget.finish(row,100)
    restarted=research.Budget(None,None)
    assert restarted.calls==1 and restarted.spent==75
    assert restarted.max_calls==float('inf') and restarted.max_usd==float('inf')


def test_period_ranks_include_assets_without_surprise_in_return_ranking():
    records = []
    for i, (car, surprise) in enumerate([(0, 0), (.1, None), (.2, 1)]):
        records.append({"event_id": str(i), "event_type": "EARNINGS_RELEASE", "event_datetime": "2026-01-01",
                        "knowledge_cutoff": "2025-12-31", "focal_assets": [{"identifier_value": "A"}],
                        "event_returns": {"A": {"car1": car}},
                        "metrics": {"earnings_surprise": {"surprise_status": "ok", "surprise": surprise}}})
    cases = research.period_cases(records)
    assert [x["event_id"] for x in cases] == ["0", "2"]
    assert [x["y"] for x in cases] == [0, 1]
    assert [x["surprise_pct"] for x in cases] == [0, 1]


def test_rejected_development_candidate_never_enters_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    monkeypatch.setattr(research, "load_dotenv", lambda *args: None)
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("DEEPSEEK_REASONING_EFFORT", "max")
    monkeypatch.setenv("DEEPSEEK_MAX_TOKENS", "8192")
    monkeypatch.setattr("sys.argv", ["experiments/research.py", "cycle"])
    calls = []
    monkeypatch.setattr(research, "evaluate", lambda split, name, *args: calls.append((split, name)))
    monkeypatch.setattr(research, "propose", lambda *args: None)
    monkeypatch.setattr(research, "summarize", lambda split, name: {"delta_r_squared": .1 if name == "baseline" else .01})
    monkeypatch.setattr(research, "report", lambda: None)
    research.main()
    assert calls == [("dev", "baseline"), ("dev", "candidate"), ("holdout", "baseline")]


def test_failed_request_records_cause_types_without_private_error_messages(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    research.save(tmp_path / "strategies/test.json", {"system_prompt": "example", "effort": "high", "protocol": 2})
    def broken(**kwargs):
        assert kwargs["deepseek_effort"] == "high"
        try:
            raise OSError(8, "private connection detail")
        except OSError as cause:
            raise RuntimeError("private wrapper detail") from cause
    monkeypatch.setattr(research, "_ask_llm", broken)
    case = {"event_id": "e1", "ticker": "ACME", "event_type": "EARNINGS_RELEASE", "bundle": {"items": []},
            "surprise_pct": .5, "y": .5}
    research.evaluate("dev", "test", research.Budget(1, 1), 1, [case])
    row = research.ledger()[0]
    assert row["error_cause_chain"] == ["RuntimeError", "OSError"]
    assert row["error_errno"] == 8
    assert "private" not in json.dumps(row)


def test_evaluate_cli_uses_only_the_frozen_plan_in_its_frozen_order(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    monkeypatch.setattr(research, "load_dotenv", lambda *args: None)
    research.save(tmp_path / "cohort.json", {"dev": {"cases": [{"event_id": k} for k in ['a','b','c']]}})
    research.save(tmp_path / "plan.json", {"case_ids": ['c','a']})
    monkeypatch.setattr('sys.argv', ['experiments/research.py','evaluate','--strategy','candidate','--plan','plan.json'])
    received = []
    monkeypatch.setattr(research, "evaluate", lambda split, name, budget, workers, cases: received.extend(cases))
    research.main()
    assert [c['event_id'] for c in received] == ['c','a']


def test_paired_bootstrap_preserves_missing_cases_and_identical_arms():
    cases = [{"event_datetime": f"2026-09-{1+i//4:02d}T12:00:00Z", "y": (i*7%19)/19,
              "surprise_pct": i/15} for i in range(16)]
    values = [None if i==3 else (i*3%13)/13 for i in range(16)]
    result = research.paired_gain(cases, values, values, repeats=100)
    assert result["gain"] == 0
    assert result["day_cluster_bootstrap_95ci"] == [0, 0]
    assert result["bootstrap_valid_replicates"] > 50


def test_confirmation_freezes_new_post_release_events_before_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    research.save(tmp_path / 'official-signature-report.json', {'screen_passed':True})
    research.save(tmp_path / 'cohort.json', {'holdout':{'cases':[{'event_id':'0'},{'event_id':'1'}]}})
    research.save(tmp_path / 'strategies/official-signature-v1.json', {'system_prompt':'candidate', 'protocol':2})
    cases=[{'event_id':str(i),'event_datetime':'2026-09-01T12:00:00+00:00',
            'knowledge_cutoff':'2026-08-20T12:00:00+00:00' if i>4 else '2026-07-01T12:00:00+00:00',
            'bundle':{'items':['facts']}} for i in range(150)]
    monkeypatch.setattr(research, 'read_archive', lambda quarter: [])
    monkeypatch.setattr(research, 'period_cases', lambda rows: cases)
    research.prepare_confirmation()
    spec=json.loads((tmp_path/'confirmation.json').read_text())
    assert len(spec['cases']) == 100
    assert all(int(c['event_id'])>4 for c in spec['cases'])
    assert spec['budget']['max_usd_cumulative'] == 6
    with pytest.raises(FileExistsError):
        research.prepare_confirmation()


def test_invalidated_transport_run_cannot_be_silently_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "RUN", tmp_path)
    research.save(tmp_path/'confirmation-status.json', {'state':'invalidated_transport'})
    with pytest.raises(RuntimeError, match='replacement protocol'):
        research.confirmation(None)
