import pytest

from explaining_markets.spending import committed,configured_limit,transact


def test_unlimited_budget_retains_accounting_deduplication_and_provider_stop():
    state={}
    limit=configured_limit('unlimited')
    assert limit is None
    assert configured_limit('0.50')==.5
    assert transact(state,'reserve',{'key':'one','bound':100},limit)['allowed']
    transact(state,'finish',{'key':'one','charged_usd_upper':77,'prediction':.6},limit)
    assert transact(state,'reserve',{'key':'one','bound':100},limit)['cached_prediction']==.6
    assert transact(state,'reserve',{'key':'two','bound':200},limit)['allowed']
    transact(state,'finish',{'key':'two','charged_usd_upper':150,'http_status':402},limit)
    assert not transact(state,'reserve',{'key':'three','bound':1},limit)['allowed']
    assert transact(state,'status',{},limit)['limit_usd'] is None
    assert committed(state)==227


def test_reservations_block_overspend_and_settle_usage_once():
    state={}
    assert transact(state,'reserve',{'key':'one','bound':.03},.05)['allowed']
    assert not transact(state,'reserve',{'key':'two','bound':.03},.05)['allowed']
    transact(state,'finish',{'key':'one','charged_usd_upper':.01,'prediction':.6},.05)
    transact(state,'finish',{'key':'one','charged_usd_upper':.01,'prediction':.6},.05)
    assert committed(state)==pytest.approx(.01)
    assert transact(state,'reserve',{'key':'one','bound':.03},.05)['cached_prediction']==.6
    assert transact(state,'reserve',{'key':'two','bound':.03},.05)['allowed']
    assert committed(state)==pytest.approx(.04)


@pytest.mark.parametrize('status',[401,402,403,429])
def test_provider_limits_stop_new_requests_for_the_bucket(status):
    state={}
    transact(state,'reserve',{'key':'one','bound':.03},.5)
    transact(state,'finish',{'key':'one','charged_usd_upper':.03,'http_status':status},.5)
    assert not transact(state,'reserve',{'key':'two','bound':.03},.5)['allowed']
    assert committed(state)==pytest.approx(.03)
