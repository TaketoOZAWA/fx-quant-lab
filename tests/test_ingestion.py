"""Tests for real-time MarketDataCollector pipeline (FR-01, FR-03, FR-05)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.ingestion import MarketDataCollector
from fx_quant_lab.models.market import OHLCBar, Tick
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore


class FakeConnector(BaseMarketDataConnector):
    def __init__(self, ticks: list[Tick]) -> None:
        self._ticks = ticks
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "fake_fx"

    async def stream_ticks(self, symbols: Sequence[str]) -> AsyncIterator[Tick]:
        for tick in self._ticks:
            if tick.symbol in symbols:
                yield tick

    async def fetch_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[OHLCBar]:
        return []

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_collector_persists_ticks_and_resamples_bars(tmp_path: Path) -> None:
    ticks = [
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 0, 10, tzinfo=UTC),
            bid=150.00,
            ask=150.01,
            provider="fake_fx",
        ),
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 0, 40, tzinfo=UTC),
            bid=150.04,
            ask=150.05,
            provider="fake_fx",
        ),
        Tick(
            symbol="USD_JPY",
            timestamp=datetime(2026, 5, 11, 10, 1, 5, tzinfo=UTC),
            bid=150.02,
            ask=150.03,
            provider="fake_fx",
        ),
    ]
    connector = FakeConnector(ticks)
    store = ParquetMarketDataStore(
        ticks_dir=tmp_path / "ticks",
        bars_dir=tmp_path / "bars",
        duckdb_path=tmp_path / "test.duckdb",
    )
    collector = MarketDataCollector(
        connector,
        store,
        symbols=["USD_JPY"],
        timeframes=["1m", "5m"],
        flush_max_ticks=2,
    )

    stored_count = await collector.run()
    assert stored_count == 3
    assert connector.closed is True

    stored_ticks = store.read_ticks(
        "USD_JPY",
        datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC),
        datetime(2026, 5, 11, 10, 5, 0, tzinfo=UTC),
    )
    assert stored_ticks.height == 3

    bars_1m = store.read_bars(
        "USD_JPY",
        "1m",
        datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC),
        datetime(2026, 5, 11, 10, 5, 0, tzinfo=UTC),
    )
    assert bars_1m.height == 2

    bars_5m = store.read_bars(
        "USD_JPY",
        "5m",
        datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC),
        datetime(2026, 5, 11, 10, 5, 0, tzinfo=UTC),
    )
    assert bars_5m.height == 1
    assert bars_5m["tick_volume"][0] == 3
