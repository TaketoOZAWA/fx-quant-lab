"""Tests for chronological IS/OOS split and Walk-Forward Analysis (FR-09)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from fx_quant_lab.research.backtest import BacktestConfig
from fx_quant_lab.research.strategies import MovingAverageCrossStrategy
from fx_quant_lab.research.strategy import BaseStrategy
from fx_quant_lab.research.walk_forward import WalkForwardAnalyzer, train_test_split_bars


def _make_trending_bars(n: int = 600) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = pl.datetime_range(
        start=start,
        end=start + timedelta(hours=n - 1),
        interval="1h",
        eager=True,
        time_zone="UTC",
    )
    t = np.arange(n, dtype=np.float64)
    # Slow sine wave + small noise so trend strategies generate clean trades
    closes = 150.0 + 3.0 * np.sin(t / 30.0) + rng.normal(0.0, 0.05, size=n)
    opens = np.empty_like(closes)
    opens[0] = closes[0]
    opens[1:] = closes[:-1]
    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.05,
            "low": np.minimum(opens, closes) - 0.05,
            "close": closes,
            "spread_mean": np.full(n, 0.003),
        }
    )


def test_train_test_split_preserves_chronological_order() -> None:
    bars = _make_trending_bars(100)
    train_df, test_df = train_test_split_bars(bars, train_ratio=0.7)
    assert train_df.height == 70
    assert test_df.height == 30
    assert train_df["timestamp"][-1] < test_df["timestamp"][0]


def test_walk_forward_analyzer_runs_multiple_folds_without_leakage() -> None:
    bars = _make_trending_bars(500)

    def factory(params: dict[str, Any]) -> BaseStrategy:
        return MovingAverageCrossStrategy(
            fast_window=int(params["fast"]),
            slow_window=int(params["slow"]),
        )

    param_grid = [
        {"fast": 5, "slow": 20},
        {"fast": 10, "slow": 30},
        {"fast": 15, "slow": 45},
    ]

    analyzer = WalkForwardAnalyzer(
        BacktestConfig(initial_capital=1_000_000.0, position_size=10_000.0),
        objective="sharpe_ratio",
    )
    wfa = analyzer.run(
        bars,
        factory,
        param_grid,
        train_bars=200,
        test_bars=100,
        step_bars=100,
        expanding=False,
    )

    assert len(wfa.folds) == 3
    for fold in wfa.folds:
        assert fold.train_end < fold.test_start
        assert fold.best_params in param_grid

    assert wfa.oos_equity_curve.height == 300
    assert wfa.oos_metrics.final_equity == pytest.approx(wfa.folds[-1].test_metrics.final_equity)
