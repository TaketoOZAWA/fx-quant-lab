"""Partitioned Parquet + DuckDB time-series market data store (FR-04, FR-05, FR-06)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import duckdb
import polars as pl

from fx_quant_lab.models.market import OHLCBar, Tick
from fx_quant_lab.storage.base import BaseMarketDataStore
from fx_quant_lab.storage.resampler import BAR_SCHEMA, ticks_to_dataframe

TICK_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
    "bid": pl.Float64(),
    "ask": pl.Float64(),
    "provider": pl.String(),
}


def _atomic_write_parquet(df: pl.DataFrame, target_path: Path) -> None:
    """Write Parquet atomically via a temporary sibling file to avoid partial writes."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid4().hex}.tmp")
    try:
        df.write_parquet(tmp_path, compression="zstd")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _iter_dates(start_utc: datetime, end_utc: datetime) -> list[date]:
    start_d = start_utc.astimezone(UTC).date()
    end_d = end_utc.astimezone(UTC).date()
    dates: list[date] = []
    cursor = start_d
    while cursor <= end_d:
        dates.append(cursor)
        cursor += timedelta(days=1)
    return dates


class ParquetMarketDataStore(BaseMarketDataStore):
    """Date- and symbol-partitioned Parquet store with DuckDB SQL query support."""

    def __init__(
        self,
        *,
        ticks_dir: Path = Path("data/ticks"),
        bars_dir: Path = Path("data/bars"),
        duckdb_path: Path = Path("data/fx_quant_lab.duckdb"),
    ) -> None:
        self._ticks_dir = ticks_dir
        self._bars_dir = bars_dir
        self._duckdb_path = duckdb_path

    def tick_partition_path(self, symbol: str, day: date) -> Path:
        return self._ticks_dir / f"symbol={symbol}" / f"date={day.isoformat()}" / "ticks.parquet"

    def bar_partition_path(self, timeframe: str, symbol: str, day: date) -> Path:
        return (
            self._bars_dir
            / f"timeframe={timeframe}"
            / f"symbol={symbol}"
            / f"date={day.isoformat()}"
            / "bars.parquet"
        )

    def write_ticks(self, ticks: Sequence[Tick]) -> int:
        """Persist ticks partitioned by symbol and UTC date with deduplication."""
        if not ticks:
            return 0
        df = ticks_to_dataframe(ticks)
        return self.write_ticks_df(df)

    def write_ticks_df(self, df: pl.DataFrame) -> int:
        if df.is_empty():
            return 0

        normalized = df.select(list(TICK_SCHEMA.keys())).with_columns(
            pl.col("timestamp").dt.date().alias("_date")
        )
        total_written = 0

        for (symbol, day), part_df in normalized.group_by(["symbol", "_date"], maintain_order=True):
            assert isinstance(symbol, str)
            assert isinstance(day, date)
            incoming = part_df.drop("_date")
            path = self.tick_partition_path(symbol, day)

            if path.exists():
                existing = pl.read_parquet(path)
                merged = pl.concat([existing, incoming], how="vertical")
            else:
                merged = incoming

            merged = merged.unique(subset=["symbol", "timestamp", "bid", "ask"], keep="last").sort(
                "timestamp"
            )
            _atomic_write_parquet(merged, path)
            total_written += incoming.height

        return total_written

    def read_ticks(
        self,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pl.DataFrame:
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        paths = [
            p
            for d in _iter_dates(start, end)
            if (p := self.tick_partition_path(symbol, d)).exists()
        ]
        if not paths:
            return pl.DataFrame(schema=TICK_SCHEMA)

        frames = [pl.read_parquet(p) for p in paths]
        combined = pl.concat(frames, how="vertical")
        return combined.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).sort(
            "timestamp"
        )

    def write_bars(self, bars: Sequence[OHLCBar]) -> int:
        """Persist OHLC bars partitioned by timeframe, symbol, and UTC date."""
        if not bars:
            return 0
        df = pl.DataFrame(
            {
                "symbol": [b.symbol for b in bars],
                "timeframe": [b.timeframe for b in bars],
                "timestamp": [b.timestamp for b in bars],
                "open": [b.open for b in bars],
                "high": [b.high for b in bars],
                "low": [b.low for b in bars],
                "close": [b.close for b in bars],
                "tick_volume": [b.tick_volume for b in bars],
                "spread_mean": [b.spread_mean for b in bars],
                "spread_max": [b.spread_max for b in bars],
            },
            schema=BAR_SCHEMA,
        )
        return self.write_bars_df(df)

    def write_bars_df(self, df: pl.DataFrame) -> int:
        if df.is_empty():
            return 0

        normalized = df.select(list(BAR_SCHEMA.keys())).with_columns(
            pl.col("timestamp").dt.date().alias("_date")
        )
        total_written = 0

        for (timeframe, symbol, day), part_df in normalized.group_by(
            ["timeframe", "symbol", "_date"], maintain_order=True
        ):
            assert isinstance(timeframe, str)
            assert isinstance(symbol, str)
            assert isinstance(day, date)
            incoming = part_df.drop("_date")
            path = self.bar_partition_path(timeframe, symbol, day)

            if path.exists():
                existing = pl.read_parquet(path)
                merged = pl.concat([existing, incoming], how="vertical")
            else:
                merged = incoming

            merged = merged.unique(subset=["symbol", "timeframe", "timestamp"], keep="last").sort(
                "timestamp"
            )
            _atomic_write_parquet(merged, path)
            total_written += incoming.height

        return total_written

    def read_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pl.DataFrame:
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        paths = [
            p
            for d in _iter_dates(start, end)
            if (p := self.bar_partition_path(timeframe, symbol, d)).exists()
        ]
        if not paths:
            return pl.DataFrame(schema=BAR_SCHEMA)

        frames = [pl.read_parquet(p) for p in paths]
        combined = pl.concat(frames, how="vertical")
        return combined.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).sort(
            "timestamp"
        )

    def import_bars_from_csv(
        self,
        csv_path: Path,
        *,
        symbol: str,
        timeframe: str,
        timestamp_col: str = "timestamp",
    ) -> int:
        """Import historical OHLC bars from CSV into partitioned Parquet storage (FR-04).

        Required CSV columns: `timestamp` (or `timestamp_col`), `open`, `high`, `low`, `close`.
        Optional columns: `tick_volume`, `spread_mean`, `spread_max`.
        """
        raw = pl.read_csv(csv_path, try_parse_dates=True)
        ts_expr = pl.col(timestamp_col)
        col_dtype = raw.schema[timestamp_col]
        if col_dtype == pl.String():
            ts_expr = ts_expr.str.to_datetime(time_zone="UTC")
        elif isinstance(col_dtype, pl.Datetime):
            tz = col_dtype.time_zone
            ts_expr = (
                ts_expr.dt.replace_time_zone("UTC")
                if tz is None
                else ts_expr.dt.convert_time_zone("UTC")
            )

        tick_vol_expr = (
            pl.col("tick_volume").cast(pl.Int64)
            if "tick_volume" in raw.columns
            else pl.lit(0, dtype=pl.Int64)
        )
        spread_mean_expr = (
            pl.col("spread_mean").cast(pl.Float64)
            if "spread_mean" in raw.columns
            else pl.lit(0.0, dtype=pl.Float64)
        )
        spread_max_expr = (
            pl.col("spread_max").cast(pl.Float64)
            if "spread_max" in raw.columns
            else pl.lit(0.0, dtype=pl.Float64)
        )

        df = raw.select(
            pl.lit(symbol).alias("symbol"),
            pl.lit(timeframe).alias("timeframe"),
            ts_expr.cast(pl.Datetime(time_unit="us", time_zone="UTC")).alias("timestamp"),
            pl.col("open").cast(pl.Float64).alias("open"),
            pl.col("high").cast(pl.Float64).alias("high"),
            pl.col("low").cast(pl.Float64).alias("low"),
            pl.col("close").cast(pl.Float64).alias("close"),
            tick_vol_expr.alias("tick_volume"),
            spread_mean_expr.alias("spread_mean"),
            spread_max_expr.alias("spread_max"),
        )
        return self.write_bars_df(df)

    def query_duckdb(self, sql: str) -> pl.DataFrame:
        """Execute an analytical DuckDB SQL query with Parquet views registered (FR-05)."""
        self._duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(self._duckdb_path))
        try:
            ticks_glob = (self._ticks_dir / "**" / "*.parquet").as_posix()
            bars_glob = (self._bars_dir / "**" / "*.parquet").as_posix()
            if list(self._ticks_dir.glob("**/*.parquet")):
                con.execute(
                    f"CREATE OR REPLACE TEMP VIEW ticks AS "
                    f"SELECT * FROM read_parquet('{ticks_glob}', hive_partitioning=true)"
                )
            if list(self._bars_dir.glob("**/*.parquet")):
                con.execute(
                    f"CREATE OR REPLACE TEMP VIEW bars AS "
                    f"SELECT * FROM read_parquet('{bars_glob}', hive_partitioning=true)"
                )
            arrow_table = con.sql(sql).to_arrow_table()
            result = pl.from_arrow(arrow_table)
            assert isinstance(result, pl.DataFrame)
            return result
        finally:
            con.close()
