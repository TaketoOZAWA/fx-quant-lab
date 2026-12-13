"""Abstract interface for partitioned time-series storage (FR-05, FR-06)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

import polars as pl

from fx_quant_lab.models.market import OHLCBar, Tick


class BaseMarketDataStore(ABC):
    """Persistence contract for tick and OHLC bar data."""

    @abstractmethod
    def write_ticks(self, ticks: Sequence[Tick]) -> int:
        """Persist normalized ticks and return the count of stored records."""

    @abstractmethod
    def read_ticks(
        self,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pl.DataFrame:
        """Load ticks for a symbol within [start_utc, end_utc] as a Polars DataFrame."""

    @abstractmethod
    def write_bars(self, bars: Sequence[OHLCBar]) -> int:
        """Persist resampled OHLC bars and return the count of stored records."""

    @abstractmethod
    def read_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pl.DataFrame:
        """Load OHLC bars for a symbol and timeframe within [start_utc, end_utc]."""
