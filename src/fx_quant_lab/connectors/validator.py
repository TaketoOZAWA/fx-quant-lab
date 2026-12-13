"""Tick data integrity validator (NFR-03)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fx_quant_lab.config import TickValidationConfig
from fx_quant_lab.models.market import Tick


@dataclass(slots=True)
class ValidationStats:
    """Counters for accepted and rejected ticks."""

    accepted: int = 0
    rejected_duplicate: int = 0
    rejected_out_of_order: int = 0
    rejected_excessive_spread: int = 0
    rejected_price_spike: int = 0


class TickValidator:
    """Stateful per-symbol validator for duplicate, out-of-order, and outlier ticks (NFR-03)."""

    def __init__(self, config: TickValidationConfig | None = None) -> None:
        self._config = config or TickValidationConfig()
        self._last_tick: dict[str, Tick] = {}
        self.stats = ValidationStats()

    @staticmethod
    def _pip_size(symbol: str) -> float:
        """Return standard pip size (0.01 for JPY crosses, 0.0001 otherwise)."""
        return 0.01 if symbol.upper().endswith("JPY") else 0.0001

    def validate(self, tick: Tick) -> tuple[bool, str | None]:
        """Validate a single tick.

        Returns `(True, None)` if valid, or `(False, reason)` if rejected.
        """
        spread_pips = tick.spread / self._pip_size(tick.symbol)
        if spread_pips > self._config.max_spread_pips:
            self.stats.rejected_excessive_spread += 1
            return False, f"excessive_spread:{spread_pips:.2f}pips"

        prev = self._last_tick.get(tick.symbol)
        if prev is not None:
            if tick.timestamp == prev.timestamp and tick.bid == prev.bid and tick.ask == prev.ask:
                self.stats.rejected_duplicate += 1
                return False, "duplicate_tick"

            if tick.timestamp < prev.timestamp:
                self.stats.rejected_out_of_order += 1
                return False, "out_of_order_timestamp"

            jump_pct = abs(tick.mid - prev.mid) / prev.mid
            if jump_pct > self._config.max_price_jump_pct:
                self.stats.rejected_price_spike += 1
                return False, f"price_spike:{jump_pct:.4%}"

        self._last_tick[tick.symbol] = tick
        self.stats.accepted += 1
        return True, None

    def last_timestamp(self, symbol: str) -> datetime | None:
        """Return the last accepted UTC timestamp for a symbol, if any."""
        prev = self._last_tick.get(symbol)
        return prev.timestamp if prev is not None else None
