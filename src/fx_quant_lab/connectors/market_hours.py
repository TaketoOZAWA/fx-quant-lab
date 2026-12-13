"""FX market hours and weekend/maintenance detection helpers (NFR-02)."""

from __future__ import annotations

from datetime import UTC, datetime


def is_fx_weekend_close(now_utc: datetime | None = None) -> bool:
    """Return True during typical global FX weekend closure (UTC).

    Conservative window:
      - Friday 22:00 UTC to Sunday 21:00 UTC (covers both US DST and standard time).
    Broker-reported status (`OPEN` / `CLOSE` / `MAINTENANCE`) should be used as the
    authoritative signal whenever available.
    """
    dt = (now_utc or datetime.now(UTC)).astimezone(UTC)
    weekday = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    hour = dt.hour

    if weekday == 4 and hour >= 22:
        return True
    if weekday == 5:
        return True
    return weekday == 6 and hour < 21


def compute_backoff_delay(
    attempt: int,
    *,
    initial_delay_sec: float = 1.0,
    max_delay_sec: float = 60.0,
    backoff_factor: float = 2.0,
) -> float:
    """Compute bounded exponential backoff delay in seconds (NFR-01)."""
    if attempt <= 0:
        return min(initial_delay_sec, max_delay_sec)
    delay = initial_delay_sec * (backoff_factor ** (attempt - 1))
    return float(min(delay, max_delay_sec))
