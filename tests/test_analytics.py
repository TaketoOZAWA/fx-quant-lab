"""Tests for post-trade analytics: MFE/MAE, session/ATR breakdown, and paper fills."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fx_quant_lab.research.analytics import (
    analyze_paper_fills,
    analyze_trades,
    classify_fx_session,
)
from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.strategy import BaseStrategy


class ScriptedStrategy(BaseStrategy):
    def __init__(self, signals: list[int]) -> None:
        self._signals = signals

    @property
    def name(self) -> str:
        return "scripted"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        return bars.with_columns(pl.Series("signal", self._signals, dtype=pl.Int8))


def test_classify_fx_session_windows() -> None:
    assert classify_fx_session(datetime(2026, 5, 11, 2, 0, tzinfo=UTC)) == "Tokyo"
    assert classify_fx_session(datetime(2026, 5, 11, 9, 0, tzinfo=UTC)) == "London"
    assert classify_fx_session(datetime(2026, 5, 11, 14, 0, tzinfo=UTC)) == "NY_Overlap"
    assert classify_fx_session(datetime(2026, 5, 11, 19, 0, tzinfo=UTC)) == "NY"
    assert classify_fx_session(datetime(2026, 5, 11, 23, 0, tzinfo=UTC)) == "OffHours"


def test_analyze_trades_computes_mfe_mae_and_saves_report(tmp_path: Path) -> None:
    t0 = datetime(2026, 5, 11, 8, 0, tzinfo=UTC)  # London
    timestamps = [t0 + timedelta(hours=i) for i in range(6)]
    bars = pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": [150.0, 150.0, 150.5, 150.2, 150.2, 150.2],
            "high": [150.1, 151.0, 150.8, 150.4, 150.3, 150.3],
            "low": [149.9, 149.5, 150.0, 150.0, 150.0, 150.0],
            "close": [150.0, 150.5, 150.2, 150.2, 150.2, 150.2],
            "spread_mean": [0.005] * 6,
        }
    )
    # Enter LONG at bar 1 open (150.0), exit at bar 3 open (150.2)
    # Peak high during [bar1, bar2] = 151.0 -> MFE = 1.00 = 100 pips
    # Trough low during [bar1, bar2] = 149.5 -> MAE = 0.50 = 50 pips
    bt_res = BacktestEngine(BacktestConfig(pip_size=0.01, slippage_pips=0.0)).run(
        ScriptedStrategy([1, 1, 0, 0, 0, 0]),
        bars,
    )
    report = analyze_trades(bt_res, bars, pip_size=0.01, atr_window=2)
    assert report.total_trades == 1
    assert report.avg_mfe_pips == pytest.approx(100.0)
    assert report.avg_mae_pips == pytest.approx(50.0)
    assert "London" in report.format_report()

    out_dir = tmp_path / "analytics"
    report.save_report(out_dir)
    assert (out_dir / "trades_enriched.parquet").exists()
    assert (out_dir / "post_trade_summary.json").exists()


def test_analyze_paper_fills_summarizes_closed_records(tmp_path: Path) -> None:
    fills_path = tmp_path / "paper_fills.jsonl"
    records = [
        {
            "action": "OPEN",
            "symbol": "USD_JPY",
            "timestamp_utc": "2026-05-11T02:00:00+00:00",
            "realized_pnl": 0.0,
        },
        {
            "action": "CLOSE",
            "symbol": "USD_JPY",
            "timestamp_utc": "2026-05-11T03:00:00+00:00",
            "realized_pnl": 1500.0,
            "reason": "signal_flat",
        },
        {
            "action": "CLOSE",
            "symbol": "USD_JPY",
            "timestamp_utc": "2026-05-11T04:00:00+00:00",
            "realized_pnl": -500.0,
            "reason": "signal_flip",
        },
    ]
    fills_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    summary = analyze_paper_fills(fills_path)
    assert summary.height == 1
    assert summary["closed_trades"][0] == 2
    assert summary["win_rate"][0] == pytest.approx(0.5)
    assert summary["total_pnl"][0] == pytest.approx(1000.0)
