"""End-to-end tests for TradingRunner: live ticks -> signal -> fill -> kill-switch (FR-11..15)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from fx_quant_lab.config import RiskConfig
from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.execution.paper import PaperExecutor
from fx_quant_lab.execution.risk import PositionSizer, RiskManager
from fx_quant_lab.execution.runner import TradingRunner
from fx_quant_lab.models.market import OHLCBar, Tick
from fx_quant_lab.monitoring.notifier import BaseNotifier
from fx_quant_lab.research.strategy import BaseStrategy


class AlwaysBuyStrategy(BaseStrategy):
    @property
    def name(self) -> str:
        return "always_buy"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        return bars.with_columns(pl.lit(1, dtype=pl.Int8).alias("signal"))


class RecordingNotifier(BaseNotifier):
    def __init__(self) -> None:
        self.events: list[tuple[str, str, str]] = []

    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        self.events.append((level, title, message))


class StreamConnector(BaseMarketDataConnector):
    def __init__(self, ticks: list[Tick]) -> None:
        self._ticks = ticks
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "mock_fx"

    async def stream_ticks(self, symbols: Sequence[str]) -> AsyncIterator[Tick]:
        for t in self._ticks:
            if t.symbol in symbols:
                yield t

    async def fetch_historical_bars(
        self, symbol: str, timeframe: str, start_utc: datetime, end_utc: datetime
    ) -> list[OHLCBar]:
        return []

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_trading_runner_executes_paper_order_and_triggers_kill_switch() -> None:
    t0 = datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC)
    ticks = [
        # Bar 0 (10:00)
        Tick(symbol="USD_JPY", timestamp=t0 + timedelta(seconds=10), bid=150.00, ask=150.01),
        # Bar 1 (10:01) -> Bar 0 completes -> AlwaysBuy opens LONG position
        Tick(
            symbol="USD_JPY", timestamp=t0 + timedelta(minutes=1, seconds=5), bid=150.00, ask=150.01
        ),
        # Severe adverse crash -> equity drops > 3% -> Kill-switch flattens & halts
        Tick(
            symbol="USD_JPY",
            timestamp=t0 + timedelta(minutes=1, seconds=30),
            bid=145.00,
            ask=145.01,
        ),
        # Post-halt tick must not re-open anything
        Tick(
            symbol="USD_JPY", timestamp=t0 + timedelta(minutes=2, seconds=5), bid=145.00, ask=145.01
        ),
    ]

    risk_cfg = RiskConfig(
        risk_per_trade_pct=0.01,
        max_daily_loss_pct=0.03,
        max_drawdown_pct=0.10,
        min_size_units=100.0,
        max_size_units=50_000.0,
    )
    connector = StreamConnector(ticks)
    executor = PaperExecutor(initial_capital=1_000_000.0, slippage_pips=0.0)
    risk_manager = RiskManager(1_000_000.0, risk_cfg, start_utc=t0)
    notifier = RecordingNotifier()

    runner = TradingRunner(
        connector=connector,
        strategy=AlwaysBuyStrategy(),
        executor=executor,
        risk_manager=risk_manager,
        sizer=PositionSizer(risk_cfg),
        symbols=["USD_JPY"],
        timeframe="1m",
        risk_config=risk_cfg,
        notifier=notifier,
    )

    await runner.run()

    assert connector.closed is True
    assert risk_manager.is_halted is True
    assert executor.positions == {}  # Flattened by kill-switch
    assert len(executor.fills) == 2  # 1 OPEN + 1 CLOSE
    levels = [lvl for lvl, _, _ in notifier.events]
    assert "INFO" in levels
    assert "CRITICAL" in levels
