"""Smoke tests for initial project setup, configuration, and domain models."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from fx_quant_lab import __version__
from fx_quant_lab.config import load_settings
from fx_quant_lab.logging import configure_logging, get_logger
from fx_quant_lab.models.market import OHLCBar, OrderSide, Signal, Tick


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_load_settings_from_default_yaml() -> None:
    settings, _ = load_settings(Path("config/settings.yaml"))
    assert settings.app.timezone_storage == "UTC"
    assert settings.market_data.provider == "gmo_fx"
    assert "USD_JPY" in settings.market_data.symbols
    assert "1m" in settings.market_data.timeframes


def test_tick_normalizes_timestamp_to_utc() -> None:
    jst = timezone(timedelta(hours=9))
    tick = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 1, 2, 9, 0, 0, tzinfo=jst),
        bid=150.100,
        ask=150.102,
        provider="gmo_fx",
    )
    assert tick.timestamp == datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)
    assert tick.mid == pytest.approx(150.101)
    assert tick.spread == pytest.approx(0.002)


def test_tick_rejects_naive_timestamp_and_inverted_spread() -> None:
    with pytest.raises(ValidationError):
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 1, 2, 0, 0, 0),
            bid=150.100,
            ask=150.102,
        )

    with pytest.raises(ValidationError):
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC),
            bid=150.200,
            ask=150.100,
        )


def test_ohlc_bar_and_signal_validation() -> None:
    ts = datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)
    bar = OHLCBar(
        symbol="EUR_USD",
        timeframe="1m",
        timestamp=ts,
        open=1.0850,
        high=1.0860,
        low=1.0840,
        close=1.0855,
        tick_volume=42,
        spread_mean=0.0001,
        spread_max=0.0002,
    )
    assert bar.tick_volume == 42

    signal = Signal(
        symbol="EUR_USD",
        timestamp=ts,
        side=OrderSide.BUY,
        strength=0.8,
        strategy_name="dummy_momentum",
    )
    assert signal.side == OrderSide.BUY


def test_configure_logging_smoke() -> None:
    configure_logging(level="INFO", json_output=True)
    logger = get_logger(__name__)
    logger.info("smoke_test_initialized", component="setup")
