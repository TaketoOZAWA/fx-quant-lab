"""Tests for partitioned Parquet + DuckDB market data store (FR-04, FR-05, FR-06)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fx_quant_lab.models.market import OHLCBar, Tick
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore


def _make_store(tmp_path: Path) -> ParquetMarketDataStore:
    return ParquetMarketDataStore(
        ticks_dir=tmp_path / "ticks",
        bars_dir=tmp_path / "bars",
        duckdb_path=tmp_path / "test.duckdb",
    )


def test_write_deduplicate_and_read_ticks_across_days(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    t1 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 23, 59, 50, tzinfo=UTC),
        bid=150.00,
        ask=150.01,
        provider="gmo_fx",
    )
    t2 = Tick(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 12, 0, 0, 10, tzinfo=UTC),
        bid=150.02,
        ask=150.03,
        provider="gmo_fx",
    )

    store.write_ticks([t1, t2])
    # Re-write t1 to verify deduplication on append
    store.write_ticks([t1])

    df = store.read_ticks(
        "USD_JPY",
        datetime(2026, 5, 11, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 5, 12, 23, 59, 59, tzinfo=UTC),
    )
    assert df.height == 2
    assert store.tick_partition_path("USD_JPY", t1.timestamp.date()).exists()
    assert store.tick_partition_path("USD_JPY", t2.timestamp.date()).exists()

    # Verify DuckDB query over partitioned Parquet ticks
    agg = store.query_duckdb("SELECT symbol, COUNT(*) AS cnt FROM ticks GROUP BY symbol")
    assert agg["cnt"][0] == 2


def test_write_read_bars_and_csv_import(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    bar = OHLCBar(
        symbol="EUR_USD",
        timeframe="1m",
        timestamp=datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC),
        open=1.0850,
        high=1.0860,
        low=1.0845,
        close=1.0855,
        tick_volume=12,
        spread_mean=0.0001,
        spread_max=0.0002,
    )
    store.write_bars([bar])

    csv_file = tmp_path / "historical.csv"
    csv_file.write_text(
        "timestamp,open,high,low,close,tick_volume\n"
        "2026-05-11T10:01:00Z,1.0855,1.0870,1.0850,1.0865,20\n"
        "2026-05-11T10:02:00Z,1.0865,1.0868,1.0860,1.0862,15\n",
        encoding="utf-8",
    )
    imported = store.import_bars_from_csv(csv_file, symbol="EUR_USD", timeframe="1m")
    assert imported == 2

    df = store.read_bars(
        "EUR_USD",
        "1m",
        datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC),
        datetime(2026, 5, 11, 10, 5, 0, tzinfo=UTC),
    )
    assert df.height == 3
    assert df["close"][-1] == 1.0862

    duck_df = store.query_duckdb(
        "SELECT symbol, MAX(high) AS max_high FROM bars WHERE timeframe = '1m' GROUP BY symbol"
    )
    assert duck_df["max_high"][0] == 1.0870
