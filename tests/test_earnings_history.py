from explaining_markets.earnings_history import previous_surprise


def test_history_excludes_unfinished_quarter_even_when_event_is_old_enough():
    index={'ACME':[{'event_id':'q4','event_datetime':'2025-11-14T20:00:00+00:00',
                    'quarter_end':'2026-01-01T00:00:00+00:00','surprise_pct':.8},
                   {'event_id':'q1','event_datetime':'2026-03-15T20:00:00+00:00',
                    'quarter_end':'2026-04-01T00:00:00+00:00','surprise_pct':.1}]}
    value,event=previous_surprise(index,'ACME','2026-03-31T23:59:59Z')
    assert event=='q4' and abs(value-.3)<1e-12
    value,event=previous_surprise(index,'ACME','2026-04-01T00:00:00Z')
    assert event=='q1' and abs(value+.4)<1e-12
    assert previous_surprise(index,'MISSING','2026-04-01T00:00:00Z')==(0.,None)


def test_history_requires_fourteen_days_and_handles_timezones():
    index={'ACME':[{'event_id':'past','event_datetime':'2025-12-31T20:00:00+00:00',
                    'quarter_end':'2026-01-01T00:00:00+00:00','surprise_pct':.8}]}
    assert previous_surprise(index,'ACME','2026-01-14T03:59:59+08:00')==(0.,None)
    assert previous_surprise(index,'ACME','2026-01-15T04:00:00+08:00')[1]=='past'
