"""Common strategy interface to ensure look-ahead-free evaluation (FR-07, NFR-04)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl


class BaseStrategy(ABC):
    """Base class for all quantitative trading strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique strategy identifier."""

    @abstractmethod
    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        """Compute causal trading signals from historical bar data.

        Implementations MUST NOT reference future rows (NFR-04).
        Returns a DataFrame aligned with `bars` containing at least a `signal`
        column (`1` = long, `-1` = short, `0` = flat).
        """
