"""Tests for chunked resumable backfill service (FR-04)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fx_quant_lab.backfill import backfill_symbol_bars
from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.models.market import OHLCBar, Tick
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore


class CountingHistoricalConnector(BaseMarketDataConnector):
    def __init__(self) -> None:
        self.fetch_calls = 0

    @property
    def provider_name(self) -> str:
        return "mock_hist"

    async def stream_ticks(self, symbols: Sequence[str]) -> AsyncIterator[Tick]:
        if False:
            yield Tick(symbol="USD_JPY", timestamp=datetime.now(UTC), bid=1.0, ask=1.0)

    async def fetch_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[OHLCBar]:
        self.fetch_calls += 1
        bars: list[OHLCBar] = []
        cur = start_utc.astimezone(UTC)
        while cur <= end_utc.astimezone(UTC):
            if cur.weekday() < 5:
                bars.append(
                    OHLCBar(
                        symbol=symbol,
                        timeframe=timeframe,
                        timestamp=cur,
                        open=150.0,
                        high=150.1,
                        low=149.9,
                        close=150.05,
                        tick_volume=10,
                        spread_mean=0.005,
                        spread_max=0.01,
                    )
                )
            cur += timedelta(days=1)
        return bars

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_backfill_chunks_and_resumes_by_skipping_existing_days(tmp_path: Path) -> None:
    connector = CountingHistoricalConnector()
    store = ParquetMarketDataStore(
        ticks_dir=tmp_path / "ticks",
        bars_dir=tmp_path / "bars",
        duckdb_path=tmp_path / "test.duckdb",
    )
    # Mon 2026-05-11 .. Fri 2026-05-15 (5 weekdays)
    start = datetime(2026, 5, 11, 0, 0, tzinfo=UTC)
    end = datetime(2026, 5, 15, 23, 59, tzinfo=UTC)

    s1 = await backfill_symbol_bars(
        connector,
        store,
        symbol="USD_JPY",
        timeframe="1m",
        start_utc=start,
        end_utc=end,
        chunk_days=2,
        skip_existing=True,
    )
    assert s1.total_chunks == 3
    assert s1.skipped_chunks == 0
    assert s1.failed_chunks == 0
    assert s1.bars_written == 5
    assert connector.fetch_calls == 3

    # Re-running with skip_existing=True must skip all 3 chunks without API calls
    s2 = await backfill_symbol_bars(
        connector,
        store,
        symbol="USD_JPY",
        timeframe="1m",
        start_utc=start,
        end_utc=end,
        chunk_days=2,
        skip_existing=True,
    )
    assert s2.skipped_chunks == 3
    assert s2.bars_written == 0
    assert connector.fetch_calls == 3
