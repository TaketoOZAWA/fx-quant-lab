"""Tests for causal feature engineering and strategy look-ahead safety (NFR-04)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from fx_quant_lab.research.backtest import verify_no_lookahead
from fx_quant_lab.research.features import (
    add_atr,
    add_bollinger_bands,
    add_donchian_channel,
    add_moving_averages,
    add_returns,
    add_rsi,
    add_time_features,
)
from fx_quant_lab.research.strategies import (
    MeanReversionZScoreStrategy,
    MovingAverageCrossStrategy,
    VolatilityBreakoutStrategy,
)
from fx_quant_lab.research.strategy import BaseStrategy


def _synthetic_bars(n: int = 200) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = [start + timedelta(minutes=i) for i in range(n)]
    returns = rng.normal(0.0, 0.0005, size=n)
    closes = 150.0 * np.exp(np.cumsum(returns))
    opens = np.empty_like(closes)
    opens[0] = 150.0
    opens[1:] = closes[:-1]
    highs = np.maximum(opens, closes) + rng.uniform(0.01, 0.05, size=n)
    lows = np.minimum(opens, closes) - rng.uniform(0.01, 0.05, size=n)
    return pl.DataFrame(
        {
            "symbol": ["USD_JPY"] * n,
            "timeframe": ["1m"] * n,
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "tick_volume": [10] * n,
            "spread_mean": [0.003] * n,
            "spread_max": [0.005] * n,
        }
    )


def test_feature_columns_and_bounds() -> None:
    bars = _synthetic_bars(100)
    df = add_returns(bars, periods=(1, 5))
    df = add_moving_averages(df, sma_windows=(5, 20), ema_windows=(10,))
    df = add_atr(df, window=14)
    df = add_rsi(df, window=14)
    df = add_bollinger_bands(df, window=20)
    df = add_donchian_channel(df, window=10)
    df = add_time_features(df)

    for col in [
        "ret_1",
        "log_ret_5",
        "sma_5",
        "ema_10",
        "atr_14",
        "rsi_14",
        "zscore_20",
        "donchian_high_10",
        "hour_sin",
    ]:
        assert col in df.columns

    valid_rsi = df["rsi_14"].drop_nulls()
    assert valid_rsi.min() >= 0.0  # type: ignore[operator]
    assert valid_rsi.max() <= 100.0  # type: ignore[operator]
    assert df["atr_14"].drop_nulls().min() >= 0.0  # type: ignore[operator]


def test_reference_strategies_have_no_lookahead_bias() -> None:
    bars = _synthetic_bars(200)
    for strategy in [
        MovingAverageCrossStrategy(fast_window=10, slow_window=30),
        MeanReversionZScoreStrategy(window=20, entry_z=1.5, exit_z=0.3),
        VolatilityBreakoutStrategy(channel_window=15, atr_window=10),
    ]:
        assert verify_no_lookahead(strategy, bars) is True


def test_verify_no_lookahead_detects_leaky_strategy() -> None:
    class LeakyStrategy(BaseStrategy):
        @property
        def name(self) -> str:
            return "leaky"

        def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
            # Deliberately peeks at future close (-1 shift)
            sig = pl.when(pl.col("close").shift(-1) > pl.col("close")).then(1).otherwise(-1)
            return bars.with_columns(sig.fill_null(0).cast(pl.Int8).alias("signal"))

    bars = _synthetic_bars(100)
    assert verify_no_lookahead(LeakyStrategy(), bars) is False
