"""Tests for LightGBMStrategy: causality (NFR-04), save/load, and ML walk-forward (FR-09)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine, verify_no_lookahead
from fx_quant_lab.research.ml_strategy import (
    LightGBMStrategy,
    MLStrategyConfig,
    run_ml_walk_forward,
)


def _make_bars(n: int = 800) -> pl.DataFrame:
    rng = np.random.default_rng(2026)
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = pl.datetime_range(
        start=start,
        end=start + timedelta(minutes=15 * (n - 1)),
        interval="15m",
        eager=True,
        time_zone="UTC",
    )
    t = np.arange(n, dtype=np.float64)
    # Mild cyclical signal + noise so LightGBM can learn non-trivial probabilities
    closes = 150.0 + 1.5 * np.sin(t / 25.0) + np.cumsum(rng.normal(0.0, 0.03, size=n))
    opens = np.empty_like(closes)
    opens[0] = closes[0]
    opens[1:] = closes[:-1]
    return pl.DataFrame(
        {
            "symbol": ["USD_JPY"] * n,
            "timeframe": ["15m"] * n,
            "timestamp": timestamps,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.04,
            "low": np.minimum(opens, closes) - 0.04,
            "close": closes,
            "tick_volume": [50] * n,
            "spread_mean": [0.005] * n,
            "spread_max": [0.01] * n,
        }
    )


def test_lgbm_strategy_fit_causality_and_save_load(tmp_path: Path) -> None:
    bars = _make_bars(500)
    train_df = bars.slice(0, 350)
    test_df = bars.slice(350)

    cfg = MLStrategyConfig(
        horizon_bars=5,
        buy_threshold=0.52,
        sell_threshold=0.48,
        n_estimators=50,
        min_child_samples=20,
    )
    strat = LightGBMStrategy(cfg)
    report = strat.fit(train_df)

    assert strat.is_fitted is True
    assert report.samples_used > 100
    assert 0.0 <= report.val_auc <= 1.0
    assert len(report.top_features) > 0

    # NFR-04: Must pass strict look-ahead causality check
    assert verify_no_lookahead(strat, test_df) is True

    # Save & load must produce identical signals
    model_path = tmp_path / "lgbm.joblib"
    strat.save(model_path)
    loaded = LightGBMStrategy.load(model_path)

    sig1 = strat.generate_signals(test_df)["signal"]
    sig2 = loaded.generate_signals(test_df)["signal"]
    assert sig1.equals(sig2)

    bt = BacktestEngine(BacktestConfig(pip_size=0.01)).run(loaded, test_df)
    assert bt.equity_curve.height == test_df.height


def test_ml_walk_forward_retrains_per_fold_without_leakage() -> None:
    bars = _make_bars(700)
    cfg = MLStrategyConfig(
        horizon_bars=5,
        buy_threshold=0.52,
        sell_threshold=0.48,
        n_estimators=40,
        min_child_samples=20,
    )
    wfa = run_ml_walk_forward(
        bars,
        ml_config=cfg,
        backtest_config=BacktestConfig(pip_size=0.01),
        train_bars=300,
        test_bars=150,
        step_bars=150,
    )
    assert len(wfa.fold_reports) == 2
    assert wfa.oos_equity_curve.height == 300
    assert wfa.last_strategy.is_fitted is True


def test_lgbm_regime_filters_suppress_disallowed_sessions_and_low_atr() -> None:
    bars = _make_bars(500)
    cfg = MLStrategyConfig(
        horizon_bars=5,
        buy_threshold=0.51,
        sell_threshold=0.49,
        n_estimators=40,
        min_child_samples=20,
        min_atr_pct=0.0001,
        allowed_sessions=("Tokyo",),
    )
    strat = LightGBMStrategy(cfg)
    strat.fit(bars.slice(0, 350))
    test_df = bars.slice(350)
    assert verify_no_lookahead(strat, test_df) is True

    out = strat.generate_signals(test_df)
    # Any non-Tokyo row (UTC hour >= 7) must have signal == 0
    non_tokyo = out.filter(pl.col("timestamp").dt.hour() >= 7)
    assert non_tokyo["signal"].abs().sum() == 0

    # Extreme min_atr_pct must suppress all signals
    strict_strat = LightGBMStrategy(
        MLStrategyConfig(
            horizon_bars=5,
            buy_threshold=0.51,
            sell_threshold=0.49,
            min_atr_pct=1.0,
        ),
        model=strat._model,
    )
    assert strict_strat.generate_signals(test_df)["signal"].abs().sum() == 0
