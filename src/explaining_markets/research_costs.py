"""Conservative Pro token costs, with an explicitly verified off-peak quote."""
from datetime import datetime, timedelta, timezone


def usd(usage, factor=1.0):
    return factor * (usage.get("prompt_tokens", 0) * 1.32e-6
                     + usage.get("completion_tokens", 0) * 3.96e-6)


def request_bound(text, max_tokens=8192, factor=1.0):
    return factor * ((len(text.encode()) + 2048) * 1.32e-6 + max_tokens * 3.96e-6)


def price_factor(start=None, horizon_seconds=600):
    """Ignore holiday discounts; any weekday peak in the interval uses peak rates."""
    start = (start or datetime.now(timezone.utc)).astimezone(timezone.utc)
    end = start + timedelta(seconds=horizon_seconds)
    points = [start, end]
    cursor = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    while cursor < end:
        points.append(cursor)
        cursor += timedelta(hours=1)
    return 1.0 if any(p.weekday() < 5 and (1 <= p.hour < 4 or 6 <= p.hour < 10)
                      for p in points) else .5
