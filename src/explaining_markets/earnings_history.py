"""Prior earnings features restricted to completed calendar quarters."""
from datetime import datetime, timedelta


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def previous_surprise(index, ticker, cutoff):
    cutoff = parse_time(cutoff)
    eligible = [r for r in index.get(ticker, [])
                if parse_time(r["quarter_end"]) <= cutoff
                and parse_time(r["event_datetime"]) <= cutoff-timedelta(days=14)]
    if not eligible:
        return 0., None
    latest = max(eligible, key=lambda r: parse_time(r["event_datetime"]))
    return latest["surprise_pct"]-.5, latest["event_id"]
