"""Tests for Polars tick-to-OHLC bar resampling (FR-03, FR-06)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from fx_quant_lab.models.market import Tick
from fx_quant_lab.storage.resampler import (
    dataframe_to_bars,
    resample_bars,
    resample_ticks_to_bars,
    ticks_to_dataframe,
)


def test_resample_ticks_to_1m_and_5m_bars() -> None:
    ticks = [
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 0, 5, tzinfo=UTC),
            bid=150.000,
            ask=150.002,
        ),  # mid=150.001, spread=0.002
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 0, 30, tzinfo=UTC),
            bid=150.050,
            ask=150.056,
        ),  # mid=150.053, spread=0.006
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 0, 55, tzinfo=UTC),
            bid=149.980,
            ask=149.984,
        ),  # mid=149.982, spread=0.004
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 1, 10, tzinfo=UTC),
            bid=150.010,
            ask=150.012,
        ),  # mid=150.011, spread=0.002
    ]

    ticks_df = ticks_to_dataframe(ticks)
    bars_1m_df = resample_ticks_to_bars(ticks_df, "1m")
    bars_1m = dataframe_to_bars(bars_1m_df)

    assert len(bars_1m) == 2
    first = bars_1m[0]
    assert first.timestamp == datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC)
    assert first.open == pytest.approx(150.001)
    assert first.high == pytest.approx(150.053)
    assert first.low == pytest.approx(149.982)
    assert first.close == pytest.approx(149.982)
    assert first.tick_volume == 3
    assert first.spread_mean == pytest.approx(0.004)
    assert first.spread_max == pytest.approx(0.006)

    bars_5m_df = resample_ticks_to_bars(ticks_df, "5m")
    assert bars_5m_df.height == 1
    assert bars_5m_df["tick_volume"][0] == 4


def test_resample_rejects_unsupported_timeframe() -> None:
    df = ticks_to_dataframe([])
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        resample_ticks_to_bars(df, "7m")


def test_resample_bars_rolls_up_1m_to_5m() -> None:
    ticks = [
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, i, 10, tzinfo=UTC),
            bid=150.00 + i * 0.01,
            ask=150.01 + i * 0.01,
        )
        for i in range(5)
    ]
    bars_1m = resample_ticks_to_bars(ticks_to_dataframe(ticks), "1m")
    assert bars_1m.height == 5

    bars_5m = resample_bars(bars_1m, "5m")
    assert bars_5m.height == 1
    assert bars_5m["timeframe"][0] == "5m"
    assert bars_5m["open"][0] == pytest.approx(150.005)
    assert bars_5m["close"][0] == pytest.approx(150.045)
    assert bars_5m["tick_volume"][0] == 5
