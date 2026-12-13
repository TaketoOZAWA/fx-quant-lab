"""Real-time market data ingestion pipeline (FR-01, FR-03, FR-05, FR-06)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from datetime import time as dt_time

from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.logging import get_logger
from fx_quant_lab.models.market import Tick
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore
from fx_quant_lab.storage.resampler import resample_ticks_to_bars


class MarketDataCollector:
    """Streams real-time ticks, persists partitioned Parquet files, and updates OHLC bars."""

    def __init__(
        self,
        connector: BaseMarketDataConnector,
        store: ParquetMarketDataStore,
        *,
        symbols: Sequence[str],
        timeframes: Sequence[str] = ("1m", "5m", "15m", "1h"),
        flush_interval_sec: float = 10.0,
        flush_max_ticks: int = 500,
    ) -> None:
        self._connector = connector
        self._store = store
        self._symbols = list(symbols)
        self._timeframes = list(timeframes)
        self._flush_interval_sec = flush_interval_sec
        self._flush_max_ticks = flush_max_ticks
        self._buffer: list[Tick] = []
        self._last_flush_mono = time.monotonic()
        self._total_ticks_stored = 0
        self._logger = get_logger(__name__)

    @property
    def total_ticks_stored(self) -> int:
        return self._total_ticks_stored

    def flush(self) -> int:
        """Persist buffered ticks and update affected OHLC bar partitions."""
        if not self._buffer:
            self._last_flush_mono = time.monotonic()
            return 0

        batch = self._buffer
        self._buffer = []
        self._last_flush_mono = time.monotonic()

        written = self._store.write_ticks(batch)
        self._total_ticks_stored += written

        # Identify affected (symbol, UTC date) pairs and re-resample from persisted ticks
        # so bars spanning flush boundaries remain completely accurate.
        affected_days = {(t.symbol, t.timestamp.date()) for t in batch}
        bars_updated = 0
        for symbol, day in affected_days:
            day_start = datetime.combine(day, dt_time.min, tzinfo=UTC)
            day_end = datetime.combine(day, dt_time.max, tzinfo=UTC)
            day_ticks = self._store.read_ticks(symbol, day_start, day_end)
            if day_ticks.is_empty():
                continue
            for tf in self._timeframes:
                bars_df = resample_ticks_to_bars(day_ticks, tf)
                bars_updated += self._store.write_bars_df(bars_df)

        self._logger.info(
            "buffer_flushed",
            ticks_written=written,
            bars_updated=bars_updated,
            total_ticks_stored=self._total_ticks_stored,
        )
        return written

    async def run(self, *, duration_sec: float | None = None) -> int:
        """Run the ingestion loop until cancelled or `duration_sec` elapses."""
        self._logger.info(
            "collector_started",
            provider=self._connector.provider_name,
            symbols=self._symbols,
            timeframes=self._timeframes,
            duration_sec=duration_sec,
        )

        async def _consume() -> None:
            async for tick in self._connector.stream_ticks(self._symbols):
                self._buffer.append(tick)
                now = time.monotonic()
                if (
                    len(self._buffer) >= self._flush_max_ticks
                    or (now - self._last_flush_mono) >= self._flush_interval_sec
                ):
                    self.flush()

        try:
            if duration_sec is not None:
                try:
                    await asyncio.wait_for(_consume(), timeout=duration_sec)
                except TimeoutError:
                    self._logger.info("collector_duration_reached", duration_sec=duration_sec)
            else:
                await _consume()
        except asyncio.CancelledError:
            self._logger.info("collector_cancelled")
            raise
        finally:
            self.flush()
            await self._connector.close()
            self._logger.info(
                "collector_stopped",
                total_ticks_stored=self._total_ticks_stored,
            )

        return self._total_ticks_stored
