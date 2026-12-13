"""Abstract interface for broker market data connectors (FR-01, FR-04, NFR-06)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from datetime import datetime

from fx_quant_lab.models.market import OHLCBar, Tick


class BaseMarketDataConnector(ABC):
    """Adapter interface isolating broker-specific WebSocket/REST details."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier for the data provider (e.g., 'gmo_fx', 'mt5')."""

    @abstractmethod
    def stream_ticks(self, symbols: Sequence[str]) -> AsyncIterator[Tick]:
        """Yield normalized ticks in real time for the requested symbols."""

    @abstractmethod
    async def fetch_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[OHLCBar]:
        """Fetch historical OHLC bars for backfill or research (FR-04)."""

    @abstractmethod
    async def close(self) -> None:
        """Gracefully close network resources."""
