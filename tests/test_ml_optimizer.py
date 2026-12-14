"""Tests for leak-free Optuna LightGBM optimizer (FR-09, NFR-04)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from fx_quant_lab.research.backtest import BacktestConfig, verify_no_lookahead
from fx_quant_lab.research.ml_optimizer import optimize_lgbm_strategy
from fx_quant_lab.research.ml_strategy import LightGBMStrategy


def _make_bars(n: int = 900) -> pl.DataFrame:
    rng = np.random.default_rng(77)
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = pl.datetime_range(
        start=start,
        end=start + timedelta(hours=n - 1),
        interval="1h",
        eager=True,
        time_zone="UTC",
    )
    t = np.arange(n, dtype=np.float64)
    closes = 150.0 + 2.0 * np.sin(t / 20.0) + np.cumsum(rng.normal(0.0, 0.04, size=n))
    opens = np.empty_like(closes)
    opens[0] = closes[0]
    opens[1:] = closes[:-1]
    return pl.DataFrame(
        {
            "symbol": ["USD_JPY"] * n,
            "timeframe": ["1h"] * n,
            "timestamp": timestamps,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.05,
            "low": np.minimum(opens, closes) - 0.05,
            "close": closes,
            "tick_volume": [100] * n,
            "spread_mean": [0.005] * n,
            "spread_max": [0.01] * n,
        }
    )


def test_optimize_lgbm_strategy_runs_trials_and_preserves_causality(tmp_path: Path) -> None:
    bars = _make_bars(900)
    res = optimize_lgbm_strategy(
        bars,
        backtest_config=BacktestConfig(pip_size=0.01),
        train_ratio=0.7,
        inner_val_ratio=0.3,
        n_trials=3,
        min_trades=1,
        seed=42,
    )
    assert res.trials_completed == 3
    assert res.best_strategy.is_fitted is True
    assert res.oos_equity_curve.height == 270
    assert verify_no_lookahead(res.best_strategy, bars.slice(630)) is True

    out = tmp_path / "opt.joblib"
    res.best_strategy.save(out)
    loaded = LightGBMStrategy.load(out)
    assert loaded.config == res.best_config
