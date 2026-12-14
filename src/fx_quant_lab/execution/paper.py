"""Paper-trading executor simulating realistic Bid/Ask + slippage fills (FR-11, FR-14)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fx_quant_lab.execution.base import BaseExecutor
from fx_quant_lab.logging import get_logger
from fx_quant_lab.models.market import OrderSide, Signal, Tick
from fx_quant_lab.research.backtest import infer_pip_size


@dataclass(slots=True)
class PaperPosition:
    """Open virtual FX position with optional stop-loss / take-profit barriers."""

    symbol: str
    side: OrderSide
    size_units: float
    entry_price: float
    entry_time: datetime
    stop_loss_price: float | None = None
    take_profit_price: float | None = None

    def unrealized_pnl(self, tick: Tick) -> float:
        mark_price = tick.bid if self.side == OrderSide.BUY else tick.ask
        direction = 1.0 if self.side == OrderSide.BUY else -1.0
        return direction * (mark_price - self.entry_price) * self.size_units

    def check_barrier(self, tick: Tick) -> str | None:
        """Return 'stop_loss' or 'take_profit' if the latest tick breaches a barrier."""
        mark = tick.bid if self.side == OrderSide.BUY else tick.ask
        if self.side == OrderSide.BUY:
            if self.stop_loss_price is not None and mark <= self.stop_loss_price:
                return "stop_loss"
            if self.take_profit_price is not None and mark >= self.take_profit_price:
                return "take_profit"
        else:
            if self.stop_loss_price is not None and mark >= self.stop_loss_price:
                return "stop_loss"
            if self.take_profit_price is not None and mark <= self.take_profit_price:
                return "take_profit"
        return None


@dataclass(frozen=True, slots=True)
class PaperFill:
    """Recorded virtual fill event."""

    order_id: str
    symbol: str
    action: str
    side: str
    size_units: float
    fill_price: float
    timestamp_utc: str
    realized_pnl: float
    reason: str = ""


class PaperExecutor(BaseExecutor):
    """In-memory + JSONL paper-trading simulator using live Bid/Ask ticks (FR-11)."""

    def __init__(
        self,
        *,
        initial_capital: float = 1_000_000.0,
        slippage_pips: float = 0.1,
        fills_log_path: Path | None = None,
        state_path: Path | None = None,
    ) -> None:
        self._initial_capital = initial_capital
        self._realized_pnl = 0.0
        self._slippage_pips = slippage_pips
        self._fills_log_path = fills_log_path
        self._state_path = state_path
        self._positions: dict[str, PaperPosition] = {}
        self._latest_ticks: dict[str, Tick] = {}
        self._fills: list[PaperFill] = []
        self._logger = get_logger(__name__)
        if self._state_path is not None and self._state_path.exists():
            self._load_state(self._state_path)

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "initial_capital": self._initial_capital,
            "realized_pnl": self._realized_pnl,
            "positions": {
                sym: {
                    "symbol": pos.symbol,
                    "side": pos.side.value,
                    "size_units": pos.size_units,
                    "entry_price": pos.entry_price,
                    "entry_time": pos.entry_time.isoformat(),
                    "stop_loss_price": pos.stop_loss_price,
                    "take_profit_price": pos.take_profit_price,
                }
                for sym, pos in self._positions.items()
            },
        }
        tmp_path = self._state_path.with_name(f".{self._state_path.name}.{uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self._state_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _load_state(self, path: Path) -> None:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        self._initial_capital = float(raw.get("initial_capital", self._initial_capital))
        self._realized_pnl = float(raw.get("realized_pnl", 0.0))
        positions_raw = raw.get("positions", {})
        if isinstance(positions_raw, dict):
            for sym, p in positions_raw.items():
                self._positions[str(sym)] = PaperPosition(
                    symbol=str(p["symbol"]),
                    side=OrderSide(str(p["side"])),
                    size_units=float(p["size_units"]),
                    entry_price=float(p["entry_price"]),
                    entry_time=datetime.fromisoformat(str(p["entry_time"])).astimezone(UTC),
                    stop_loss_price=(
                        float(p["stop_loss_price"])
                        if p.get("stop_loss_price") is not None
                        else None
                    ),
                    take_profit_price=(
                        float(p["take_profit_price"])
                        if p.get("take_profit_price") is not None
                        else None
                    ),
                )
        self._logger.info(
            "paper_state_restored",
            path=str(path),
            realized_pnl=self._realized_pnl,
            open_positions=len(self._positions),
        )

    @property
    def positions(self) -> dict[str, PaperPosition]:
        return dict(self._positions)

    @property
    def fills(self) -> list[PaperFill]:
        return list(self._fills)

    @property
    def realized_pnl(self) -> float:
        return self._realized_pnl

    def update_market_tick(self, tick: Tick) -> None:
        self._latest_ticks[tick.symbol] = tick

    def current_equity(self) -> float:
        unrealized = sum(
            pos.unrealized_pnl(self._latest_ticks[sym])
            for sym, pos in self._positions.items()
            if sym in self._latest_ticks
        )
        return self._initial_capital + self._realized_pnl + unrealized

    def _fill_price(self, tick: Tick, side: OrderSide) -> float:
        slip = self._slippage_pips * infer_pip_size(tick.symbol)
        return (tick.ask + slip) if side == OrderSide.BUY else (tick.bid - slip)

    def _record_fill(self, fill: PaperFill) -> None:
        self._fills.append(fill)
        if self._fills_log_path is not None:
            self._fills_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._fills_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(fill)) + "\n")

    def _close_symbol(self, symbol: str, reason: str) -> float:
        pos = self._positions.pop(symbol, None)
        if pos is None:
            return 0.0

        tick = self._latest_ticks.get(symbol)
        close_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
        close_price = self._fill_price(tick, close_side) if tick is not None else pos.entry_price
        ts = tick.timestamp if tick is not None else datetime.now(UTC)
        direction = 1.0 if pos.side == OrderSide.BUY else -1.0
        pnl = direction * (close_price - pos.entry_price) * pos.size_units
        self._realized_pnl += pnl

        self._record_fill(
            PaperFill(
                order_id=f"paper-{uuid4().hex[:12]}",
                symbol=symbol,
                action="CLOSE",
                side=close_side.value,
                size_units=pos.size_units,
                fill_price=close_price,
                timestamp_utc=ts.isoformat(),
                realized_pnl=pnl,
                reason=reason,
            )
        )
        self._logger.info(
            "paper_position_closed",
            symbol=symbol,
            side=pos.side.value,
            close_price=close_price,
            realized_pnl=pnl,
            reason=reason,
        )
        self._save_state()
        return pnl

    async def submit_signal(self, signal: Signal, size_lots: float) -> str:
        if size_lots <= 0.0:
            raise ValueError("Order size must be positive.")
        tick = self._latest_ticks.get(signal.symbol)
        if tick is None:
            raise RuntimeError(f"No market tick available for {signal.symbol}.")

        existing = self._positions.get(signal.symbol)
        if existing is not None:
            if existing.side == signal.side:
                return f"paper-noop-{signal.symbol}"
            self._close_symbol(signal.symbol, reason="signal_flip")

        price = self._fill_price(tick, signal.side)
        order_id = f"paper-{uuid4().hex[:12]}"
        self._positions[signal.symbol] = PaperPosition(
            symbol=signal.symbol,
            side=signal.side,
            size_units=size_lots,
            entry_price=price,
            entry_time=tick.timestamp,
        )
        self._record_fill(
            PaperFill(
                order_id=order_id,
                symbol=signal.symbol,
                action="OPEN",
                side=signal.side.value,
                size_units=size_lots,
                fill_price=price,
                timestamp_utc=tick.timestamp.isoformat(),
                realized_pnl=0.0,
                reason=signal.strategy_name,
            )
        )
        self._logger.info(
            "paper_order_filled",
            order_id=order_id,
            symbol=signal.symbol,
            side=signal.side.value,
            size_units=size_lots,
            fill_price=price,
        )
        self._save_state()
        return order_id

    def set_position_barriers(
        self,
        symbol: str,
        *,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
    ) -> None:
        """Attach SL/TP barrier prices to an open virtual position and persist state."""
        pos = self._positions.get(symbol)
        if pos is None:
            return
        pos.stop_loss_price = stop_loss_price
        pos.take_profit_price = take_profit_price
        self._save_state()

    async def check_barriers_for_tick(self, tick: Tick) -> str | None:
        """Close the symbol position if `tick` hits its SL or TP barrier."""
        pos = self._positions.get(tick.symbol)
        if pos is None:
            return None
        hit = pos.check_barrier(tick)
        if hit is not None:
            self._close_symbol(tick.symbol, reason=hit)
        return hit

    async def close_position(self, symbol: str, reason: str) -> None:
        self._close_symbol(symbol, reason=reason)

    async def close_all_positions(self, reason: str) -> None:
        for symbol in list(self._positions.keys()):
            self._close_symbol(symbol, reason=reason)
