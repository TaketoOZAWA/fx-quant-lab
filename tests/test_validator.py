"""Tests for TickValidator, weekend close detection, and exponential backoff (NFR-01..03)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fx_quant_lab.config import TickValidationConfig
from fx_quant_lab.connectors.market_hours import compute_backoff_delay, is_fx_weekend_close
from fx_quant_lab.connectors.validator import TickValidator
from fx_quant_lab.models.market import Tick


def test_validator_filters_duplicate_out_of_order_spread_and_spike() -> None:
    validator = TickValidator(TickValidationConfig(max_spread_pips=10.0, max_price_jump_pct=0.02))
    t0 = datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC)

    tick1 = Tick(symbol="USD_JPY", timestamp=t0, bid=150.000, ask=150.002)
    assert validator.validate(tick1) == (True, None)

    # Exact duplicate
    ok, reason = validator.validate(tick1)
    assert not ok
    assert reason == "duplicate_tick"

    # Out-of-order timestamp
    older = Tick(symbol="USD_JPY", timestamp=t0 - timedelta(seconds=1), bid=150.001, ask=150.003)
    ok, reason = validator.validate(older)
    assert not ok
    assert reason == "out_of_order_timestamp"

    # Excessive spread (20 pips > 10 pips)
    wide = Tick(symbol="USD_JPY", timestamp=t0 + timedelta(seconds=1), bid=150.000, ask=150.200)
    ok, reason = validator.validate(wide)
    assert not ok
    assert reason is not None and reason.startswith("excessive_spread:")

    # Price spike (+5% > 2%)
    spike = Tick(symbol="USD_JPY", timestamp=t0 + timedelta(seconds=2), bid=157.500, ask=157.502)
    ok, reason = validator.validate(spike)
    assert not ok
    assert reason is not None and reason.startswith("price_spike:")

    # Valid next tick
    tick2 = Tick(symbol="USD_JPY", timestamp=t0 + timedelta(seconds=3), bid=150.010, ask=150.012)
    assert validator.validate(tick2) == (True, None)
    assert validator.stats.accepted == 2
    assert validator.stats.rejected_duplicate == 1
    assert validator.stats.rejected_out_of_order == 1
    assert validator.stats.rejected_excessive_spread == 1
    assert validator.stats.rejected_price_spike == 1


def test_weekend_close_detection_and_backoff() -> None:
    # Saturday 12:00 UTC -> closed
    assert is_fx_weekend_close(datetime(2026, 5, 16, 12, 0, tzinfo=UTC)) is True
    # Sunday 20:59 UTC -> closed
    assert is_fx_weekend_close(datetime(2026, 5, 17, 20, 59, tzinfo=UTC)) is True
    # Sunday 21:00 UTC -> open
    assert is_fx_weekend_close(datetime(2026, 5, 17, 21, 0, tzinfo=UTC)) is False
    # Wednesday 10:00 UTC -> open
    assert is_fx_weekend_close(datetime(2026, 5, 13, 10, 0, tzinfo=UTC)) is False

    assert compute_backoff_delay(1, initial_delay_sec=1.0, max_delay_sec=10.0) == 1.0
    assert compute_backoff_delay(2, initial_delay_sec=1.0, max_delay_sec=10.0) == 2.0
    assert compute_backoff_delay(3, initial_delay_sec=1.0, max_delay_sec=10.0) == 4.0
    assert compute_backoff_delay(6, initial_delay_sec=1.0, max_delay_sec=10.0) == 10.0
