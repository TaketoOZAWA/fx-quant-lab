"""Tests for PaperExecutor virtual fills, PnL tracking, and kill-switch flattening (FR-11)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_quant_lab.execution.paper import PaperExecutor
from fx_quant_lab.models.market import OrderSide, Signal, Tick


@pytest.mark.asyncio
async def test_paper_executor_open_mtm_flip_and_close_all(tmp_path: Path) -> None:
    log_path = tmp_path / "fills.jsonl"
    exe = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.5, fills_log_path=log_path)

    t1 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 0, tzinfo=UTC),
        bid=150.000,
        ask=150.010,
    )
    exe.update_market_tick(t1)

    buy_sig = Signal(
        symbol="USD_JPY",
        timestamp=t1.timestamp,
        side=OrderSide.BUY,
        strategy_name="test_strat",
    )
    order_id = await exe.submit_signal(buy_sig, size_lots=10_000.0)
    assert order_id.startswith("paper-")
    # Entry price = ask (150.010) + 0.5 pip (0.005) = 150.015
    assert exe.positions["USD_JPY"].entry_price == pytest.approx(150.015)

    # Price moves up to 151.000 / 151.010
    t2 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 5, tzinfo=UTC),
        bid=151.000,
        ask=151.010,
    )
    exe.update_market_tick(t2)
    # Unrealized PnL = (151.000 - 150.015) * 10,000 = +9,850
    assert exe.current_equity() == pytest.approx(1_009_850.0)

    # Close all positions (close price = bid 151.000 - 0.005 = 150.995 -> realized +9,800)
    await exe.close_all_positions(reason="kill_switch")
    assert exe.positions == {}
    assert exe.realized_pnl == pytest.approx(9_800.0)
    assert exe.current_equity() == pytest.approx(1_009_800.0)
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 2


@pytest.mark.asyncio
async def test_paper_executor_persists_and_restores_state_across_restart(tmp_path: Path) -> None:
    state_path = tmp_path / "paper_state.json"
    t1 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 0, tzinfo=UTC),
        bid=150.000,
        ask=150.010,
    )
    exe1 = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.0, state_path=state_path)
    exe1.update_market_tick(t1)
    await exe1.submit_signal(
        Signal(
            symbol="USD_JPY",
            timestamp=t1.timestamp,
            side=OrderSide.BUY,
            strategy_name="ma_cross",
        ),
        size_lots=10_000.0,
    )
    assert state_path.exists()

    # Simulate process restart
    exe2 = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.0, state_path=state_path)
    assert "USD_JPY" in exe2.positions
    assert exe2.positions["USD_JPY"].entry_price == pytest.approx(150.010)

    t2 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 5, tzinfo=UTC),
        bid=150.510,
        ask=150.520,
    )
    exe2.update_market_tick(t2)
    await exe2.close_position("USD_JPY", reason="signal_flat")
    assert exe2.positions == {}
    assert exe2.realized_pnl == pytest.approx(5_000.0)

    # Third restart must preserve realized_pnl and empty positions
    exe3 = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.0, state_path=state_path)
    assert exe3.positions == {}
    assert exe3.realized_pnl == pytest.approx(5_000.0)


@pytest.mark.asyncio
async def test_paper_executor_triggers_stop_loss_barrier(tmp_path: Path) -> None:
    state_path = tmp_path / "sl_state.json"
    exe = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.0, state_path=state_path)
    t1 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 0, tzinfo=UTC),
        bid=150.00,
        ask=150.00,
    )
    exe.update_market_tick(t1)
    await exe.submit_signal(
        Signal(symbol="USD_JPY", timestamp=t1.timestamp, side=OrderSide.BUY, strategy_name="lgbm"),
        size_lots=10_000.0,
    )
    exe.set_position_barriers("USD_JPY", stop_loss_price=149.50, take_profit_price=151.00)

    # Restore from disk and verify SL triggers on adverse tick
    exe_restored = PaperExecutor(
        initial_capital=1_000_000.0, slippage_pips=0.0, state_path=state_path
    )
    t2 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 5, tzinfo=UTC),
        bid=149.40,
        ask=149.41,
    )
    exe_restored.update_market_tick(t2)
    hit = await exe_restored.check_barriers_for_tick(t2)
    assert hit == "stop_loss"
    assert exe_restored.positions == {}
    assert exe_restored.realized_pnl == pytest.approx(-6_000.0)
