"""Real-time signal-to-execution trading runner with risk guardrails (FR-11..FR-15)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence

from fx_quant_lab.config import RiskConfig
from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.execution.base import BaseExecutor
from fx_quant_lab.execution.paper import PaperExecutor
from fx_quant_lab.execution.risk import PositionSizer, RiskManager
from fx_quant_lab.logging import get_logger
from fx_quant_lab.models.market import OrderSide, Signal, Tick
from fx_quant_lab.monitoring.notifier import BaseNotifier
from fx_quant_lab.monitoring.webhook import LogOnlyNotifier
from fx_quant_lab.research.backtest import infer_pip_size
from fx_quant_lab.research.features import add_atr
from fx_quant_lab.research.strategy import BaseStrategy
from fx_quant_lab.storage.resampler import resample_ticks_to_bars, ticks_to_dataframe


class TradingRunner:
    """Connects live ticks -> strategy signals -> ATR sizing -> kill-switch -> executor."""

    def __init__(
        self,
        *,
        connector: BaseMarketDataConnector,
        strategy: BaseStrategy,
        executor: BaseExecutor,
        risk_manager: RiskManager,
        sizer: PositionSizer,
        symbols: Sequence[str],
        timeframe: str = "1m",
        risk_config: RiskConfig | None = None,
        notifier: BaseNotifier | None = None,
        max_tick_history: int = 5000,
    ) -> None:
        self._connector = connector
        self._strategy = strategy
        self._executor = executor
        self._risk_manager = risk_manager
        self._sizer = sizer
        self._symbols = list(symbols)
        self._timeframe = timeframe
        self._risk_config = risk_config or RiskConfig()
        self._notifier = notifier or LogOnlyNotifier()
        self._max_tick_history = max_tick_history
        self._ticks_by_symbol: dict[str, list[Tick]] = defaultdict(list)
        self._last_bar_ts: dict[str, object] = {}
        self._last_signal_dir: dict[str, int] = defaultdict(int)
        self._logger = get_logger(__name__)

    def _current_equity(self) -> float:
        if isinstance(self._executor, PaperExecutor):
            return self._executor.current_equity()
        return self._risk_manager.peak_equity

    async def process_tick(self, tick: Tick) -> str | None:
        """Process one incoming tick, returning order_id if an order was submitted."""
        if isinstance(self._executor, PaperExecutor):
            self._executor.update_market_tick(tick)

        equity = self._current_equity()
        decision = self._risk_manager.evaluate(equity, now_utc=tick.timestamp)
        if decision.kill_switch_triggered:
            reason = decision.reason or "risk_limit_exceeded"
            await self._executor.close_all_positions(reason=reason)
            await self._notifier.send(
                "KILL SWITCH ACTIVATED",
                f"Trading halted ({reason}). Equity={equity:,.2f}",
                level="CRITICAL",
            )
            return None
        if not decision.trading_allowed:
            return None

        buf = self._ticks_by_symbol[tick.symbol]
        buf.append(tick)
        if len(buf) > self._max_tick_history:
            del buf[: len(buf) - self._max_tick_history]

        bars = resample_ticks_to_bars(ticks_to_dataframe(buf), self._timeframe)
        if bars.height < 2:
            return None

        # Evaluate only completed bars (exclude current forming bar) to prevent look-ahead
        completed = bars.slice(0, bars.height - 1)
        latest_bar_ts = completed["timestamp"][-1]
        if self._last_bar_ts.get(tick.symbol) == latest_bar_ts:
            return None
        self._last_bar_ts[tick.symbol] = latest_bar_ts

        sig_df = self._strategy.generate_signals(completed)
        sig_val = int(sig_df["signal"][-1] or 0)
        if sig_val == 0 or sig_val == self._last_signal_dir[tick.symbol]:
            return None

        atr_win = self._risk_config.atr_window
        atr_df = add_atr(completed, window=atr_win)
        atr_raw = atr_df[f"atr_{atr_win}"][-1]
        atr_val = float(atr_raw) if atr_raw is not None else 0.0
        size_units = self._sizer.calculate_units(
            equity=equity,
            atr=atr_val,
            fallback_stop_distance=20.0 * infer_pip_size(tick.symbol),
        )
        if size_units <= 0.0:
            return None

        side = OrderSide.BUY if sig_val > 0 else OrderSide.SELL
        signal = Signal(
            symbol=tick.symbol,
            timestamp=tick.timestamp,
            side=side,
            strength=1.0,
            strategy_name=self._strategy.name,
        )
        order_id = await self._executor.submit_signal(signal, size_units)
        self._last_signal_dir[tick.symbol] = sig_val
        await self._notifier.send(
            f"Order Executed: {signal.symbol}",
            f"Side={side.value}, Size={size_units:,.0f}, Strategy={self._strategy.name}, "
            f"OrderID={order_id}",
            level="INFO",
        )
        return order_id

    async def run(self, *, duration_sec: float | None = None) -> None:
        """Stream live ticks until halted by kill-switch, cancelled, or duration ends."""
        self._logger.info(
            "trading_runner_started",
            strategy=self._strategy.name,
            symbols=self._symbols,
            timeframe=self._timeframe,
        )

        async def _loop() -> None:
            async for tick in self._connector.stream_ticks(self._symbols):
                await self.process_tick(tick)
                if self._risk_manager.is_halted:
                    self._logger.warning(
                        "trading_runner_halted", reason=self._risk_manager.halt_reason
                    )
                    break

        try:
            if duration_sec is not None:
                try:
                    await asyncio.wait_for(_loop(), timeout=duration_sec)
                except TimeoutError:
                    self._logger.info("trading_runner_duration_reached", duration_sec=duration_sec)
            else:
                await _loop()
        finally:
            await self._connector.close()
            self._logger.info("trading_runner_stopped")
