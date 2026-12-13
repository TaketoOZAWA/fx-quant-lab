"""Abstract interface for paper and live order execution (FR-11, FR-12, FR-13)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from fx_quant_lab.models.market import Signal


class BaseExecutor(ABC):
    """Order execution interface shared by paper-trading and live-trading modes."""

    @abstractmethod
    async def submit_signal(self, signal: Signal, size_lots: float) -> str:
        """Submit an order derived from a strategy signal and return an order ID."""

    @abstractmethod
    async def close_position(self, symbol: str, reason: str) -> None:
        """Close the open position for a specific symbol (e.g., flat signal exit)."""

    @abstractmethod
    async def close_all_positions(self, reason: str) -> None:
        """Emergency kill-switch action to flatten all open positions (FR-13)."""
