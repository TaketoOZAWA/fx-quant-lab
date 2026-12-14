"""Tests for BacktestEngine costs, 1-bar execution lag, metrics, and NFR-05 performance."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.strategies import MovingAverageCrossStrategy
from fx_quant_lab.research.strategy import BaseStrategy


class StaticSignalStrategy(BaseStrategy):
    def __init__(self, signals: list[int]) -> None:
        self._signals = signals

    @property
    def name(self) -> str:
        return "static_signal"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        return bars.with_columns(pl.Series("signal", self._signals, dtype=pl.Int8))


def test_next_bar_open_execution_and_exact_costs_and_swap(tmp_path: Path) -> None:
    # 5 daily bars so swap accrues across UTC day boundaries
    timestamps = [datetime(2026, 5, 11 + i, 0, 0, tzinfo=UTC) for i in range(5)]
    bars = pl.DataFrame(
        {
            "symbol": ["USD_JPY"] * 5,
            "timeframe": ["1d"] * 5,
            "timestamp": timestamps,
            "open": [150.0, 150.0, 151.0, 152.0, 152.0],
            "high": [150.5, 151.5, 152.5, 152.5, 152.5],
            "low": [149.5, 149.5, 150.5, 151.5, 151.5],
            "close": [150.0, 151.0, 152.0, 152.0, 152.0],
            "tick_volume": [100] * 5,
            "spread_mean": [0.02] * 5,  # 2 pips
            "spread_max": [0.03] * 5,
        }
    )

    # Signal long at bar 0 close -> entered at bar 1 open (150.0)
    # Signal flat at bar 2 close -> exited at bar 3 open (152.0)
    # Gross PnL = (152.0 - 150.0) * 10,000 = +20,000
    # One-way cost = (0.5 * 0.02 + 0.01) * 10,000 = 200 -> round-trip = 400
    # Swap held across bar 1->2 and bar 2->3 (2 days) * +150 = +300
    # Expected net PnL = 20,000 - 400 + 300 = +19,900
    strategy = StaticSignalStrategy([1, 1, 0, 0, 0])
    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        position_size=10_000.0,
        pip_size=0.01,
        slippage_pips=1.0,
        swap_long_per_day=150.0,
        swap_short_per_day=-150.0,
    )
    res = BacktestEngine(cfg).run(strategy, bars)

    # Position at bar 0 must be 0 (1-bar lag)
    assert res.equity_curve["position"].to_list() == [0, 1, 1, 0, 0]
    assert res.metrics.total_trades == 1
    assert res.metrics.total_cost_spread_slippage == pytest.approx(400.0)
    assert res.metrics.total_swap_pnl == pytest.approx(300.0)
    assert res.metrics.final_equity == pytest.approx(1_019_900.0)
    assert res.metrics.win_rate == pytest.approx(1.0)
    assert res.trades[0].holding_minutes == pytest.approx(2880.0)

    # Verify report formatting and artifact saving (FR-10)
    report_text = res.metrics.format_report(res.strategy_name)
    assert "Sharpe Ratio" in report_text
    assert "Max Drawdown" in report_text
    res.save_report(tmp_path / "report")
    assert (tmp_path / "report" / "metrics.json").exists()
    assert (tmp_path / "report" / "equity_curve.parquet").exists()


def test_one_year_1m_bars_performance_nfr_05() -> None:
    """NFR-05: 1 year of 1-minute bars (~370,000 rows) must complete within seconds."""
    n = 370_000
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = pl.datetime_range(
        start=start,
        end=start + timedelta(minutes=n - 1),
        interval="1m",
        eager=True,
        time_zone="UTC",
    )
    closes = 150.0 + np.cumsum(rng.normal(0.0, 0.01, size=n))
    opens = np.empty_like(closes)
    opens[0] = 150.0
    opens[1:] = closes[:-1]
    bars = pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.005,
            "low": np.minimum(opens, closes) - 0.005,
            "close": closes,
            "spread_mean": np.full(n, 0.003),
        }
    )

    strategy = MovingAverageCrossStrategy(fast_window=20, slow_window=60)
    t0 = time.perf_counter()
    res = BacktestEngine().run(strategy, bars)
    elapsed = time.perf_counter() - t0

    assert res.equity_curve.height == n
    assert res.metrics.total_trades > 0
    assert elapsed < 10.0, f"Backtest took {elapsed:.2f}s (exceeds NFR-05 budget)"


def test_atr_stop_loss_and_take_profit_barriers() -> None:
    timestamps = [datetime(2026, 5, 11, i, 0, tzinfo=UTC) for i in range(6)]
    # Bar 0..1 establish ATR ~= 1.0 (high-low = 1.0)
    # Signal LONG at bar 1 close -> entered at bar 2 open = 150.0
    # SL = 1.5 * ATR = 148.5, TP = 2.0 * ATR = 152.0
    # Bar 3 drops to low=148.0 -> must trigger SL at 148.5!
    bars = pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": [150.0, 150.0, 150.0, 150.0, 149.0, 149.0],
            "high": [150.5, 150.5, 150.5, 150.2, 149.5, 149.5],
            "low": [149.5, 149.5, 149.5, 148.0, 148.5, 148.5],
            "close": [150.0, 150.0, 150.0, 148.2, 149.0, 149.0],
            "spread_mean": [0.0] * 6,
        }
    )
    cfg = BacktestConfig(
        pip_size=0.01,
        default_spread_pips=0.0,
        slippage_pips=0.0,
        stop_loss_atr_mult=1.5,
        take_profit_atr_mult=2.0,
        atr_window=2,
    )
    res = BacktestEngine(cfg).run(StaticSignalStrategy([0, 1, 1, 1, 1, 1]), bars)
    assert len(res.trades) == 1
    assert res.trades[0].exit_price == pytest.approx(148.5)
    assert res.trades[0].net_pnl == pytest.approx(-15_000.0)
    # Cooldown prevents immediate re-entry on the same signal direction
    assert res.equity_curve["position"][-1] == 0
