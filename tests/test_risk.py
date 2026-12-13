"""Tests for ATR position sizing and kill-switch risk manager (FR-12, FR-13)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_quant_lab.config import RiskConfig
from fx_quant_lab.execution.risk import PositionSizer, RiskManager


def test_position_sizer_respects_risk_budget_step_and_bounds() -> None:
    cfg = RiskConfig(
        risk_per_trade_pct=0.01,
        atr_stop_multiplier=2.0,
        min_size_units=100.0,
        max_size_units=50_000.0,
        size_step_units=100.0,
    )
    sizer = PositionSizer(cfg)

    # Equity=1,000,000 -> 1% budget = 10,000 JPY; ATR=0.25 -> stop=0.50 -> 20,000 units
    assert sizer.calculate_units(equity=1_000_000.0, atr=0.25) == pytest.approx(20_000.0)

    # Very tight ATR should clamp to max_size_units
    assert sizer.calculate_units(equity=1_000_000.0, atr=0.01) == pytest.approx(50_000.0)

    # Huge ATR -> below min_size_units -> 0
    assert sizer.calculate_units(equity=1_000.0, atr=10.0) == 0.0


def test_risk_manager_triggers_daily_loss_and_mdd_kill_switches() -> None:
    cfg = RiskConfig(max_daily_loss_pct=0.03, max_drawdown_pct=0.10)
    day1 = datetime(2026, 5, 11, 10, 0, tzinfo=UTC)
    day2 = datetime(2026, 5, 12, 10, 0, tzinfo=UTC)

    rm = RiskManager(1_000_000.0, cfg, start_utc=day1)

    # Normal 2% daily loss -> allowed
    d1 = rm.evaluate(980_000.0, now_utc=day1)
    assert d1.trading_allowed is True
    assert d1.kill_switch_triggered is False

    # 3.5% daily loss -> triggers kill switch
    d2 = rm.evaluate(965_000.0, now_utc=day1)
    assert d2.trading_allowed is False
    assert d2.kill_switch_triggered is True
    assert rm.is_halted is True

    # Reset and test multi-day max drawdown (>10%) without breaching 3% daily loss
    rm.reset_kill_switch(1_000_000.0, now_utc=day1)
    rm.evaluate(1_100_000.0, now_utc=day1)  # New peak = 1.1M
    # Next day starts at 985,000 (down >10% from 1.1M peak, even though day2 daily loss = 0%)
    d3 = rm.evaluate(985_000.0, now_utc=day2)
    assert d3.trading_allowed is False
    assert d3.kill_switch_triggered is True
    assert d3.reason is not None and "max_drawdown_exceeded" in d3.reason


def test_risk_manager_persists_and_restores_state(tmp_path: Path) -> None:
    state_path = tmp_path / "risk_state.json"
    cfg = RiskConfig(max_daily_loss_pct=0.03, max_drawdown_pct=0.10)
    day1 = datetime(2026, 5, 11, 10, 0, tzinfo=UTC)

    rm1 = RiskManager(1_000_000.0, cfg, start_utc=day1, state_path=state_path)
    rm1.evaluate(1_150_000.0, now_utc=day1)  # Updates peak equity
    rm1.evaluate(950_000.0, now_utc=day1)  # Triggers kill-switch
    assert rm1.is_halted is True
    assert state_path.exists()

    # Restarted instance must remember peak_equity and halted status
    rm2 = RiskManager(1_000_000.0, cfg, start_utc=day1, state_path=state_path)
    assert rm2.peak_equity == pytest.approx(1_150_000.0)
    assert rm2.is_halted is True
    assert rm2.halt_reason is not None
