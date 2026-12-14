"""Polars-based high-speed tick-to-OHLC bar resampler (FR-03, FR-06)."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from fx_quant_lab.models.market import OHLCBar, Tick

# Mapping from standard timeframe strings to Polars `group_by_dynamic` duration syntax
TIMEFRAME_TO_POLARS_EVERY: dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "10m": "10m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

BAR_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "timeframe": pl.String(),
    "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "tick_volume": pl.Int64(),
    "spread_mean": pl.Float64(),
    "spread_max": pl.Float64(),
}


def ticks_to_dataframe(ticks: Sequence[Tick]) -> pl.DataFrame:
    """Convert a sequence of Tick models into a UTC Polars DataFrame."""
    if not ticks:
        return pl.DataFrame(
            schema={
                "symbol": pl.String(),
                "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
                "bid": pl.Float64(),
                "ask": pl.Float64(),
                "provider": pl.String(),
            }
        )

    return pl.DataFrame(
        {
            "symbol": [t.symbol for t in ticks],
            "timestamp": [t.timestamp for t in ticks],
            "bid": [t.bid for t in ticks],
            "ask": [t.ask for t in ticks],
            "provider": [t.provider for t in ticks],
        },
        schema={
            "symbol": pl.String(),
            "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
            "bid": pl.Float64(),
            "ask": pl.Float64(),
            "provider": pl.String(),
        },
    )


def resample_ticks_to_bars(ticks_df: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    """Resample a tick DataFrame into mid-price OHLC bars with spread statistics (FR-03)."""
    every = TIMEFRAME_TO_POLARS_EVERY.get(timeframe)
    if every is None:
        supported = ", ".join(sorted(TIMEFRAME_TO_POLARS_EVERY))
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {supported}")

    if ticks_df.is_empty():
        return pl.DataFrame(schema=BAR_SCHEMA)

    enriched = ticks_df.sort(["symbol", "timestamp"]).with_columns(
        ((pl.col("bid") + pl.col("ask")) / 2.0).alias("mid"),
        (pl.col("ask") - pl.col("bid")).alias("spread"),
    )

    bars = (
        enriched.group_by_dynamic(
            index_column="timestamp",
            every=every,
            group_by="symbol",
            closed="left",
            label="left",
        )
        .agg(
            pl.col("mid").first().alias("open"),
            pl.col("mid").max().alias("high"),
            pl.col("mid").min().alias("low"),
            pl.col("mid").last().alias("close"),
            pl.len().cast(pl.Int64).alias("tick_volume"),
            pl.col("spread").mean().alias("spread_mean"),
            pl.col("spread").max().alias("spread_max"),
        )
        .with_columns(pl.lit(timeframe).alias("timeframe"))
        .select(list(BAR_SCHEMA.keys()))
        .sort(["symbol", "timestamp"])
    )
    return bars


def resample_bars(bars_df: pl.DataFrame, target_timeframe: str) -> pl.DataFrame:
    """Roll up lower-timeframe OHLC bars (e.g. 1m) into a higher timeframe (e.g. 5m, 1h)."""
    every = TIMEFRAME_TO_POLARS_EVERY.get(target_timeframe)
    if every is None:
        supported = ", ".join(sorted(TIMEFRAME_TO_POLARS_EVERY))
        raise ValueError(f"Unsupported timeframe '{target_timeframe}'. Supported: {supported}")

    if bars_df.is_empty():
        return pl.DataFrame(schema=BAR_SCHEMA)

    return (
        bars_df.sort(["symbol", "timestamp"])
        .group_by_dynamic(
            index_column="timestamp",
            every=every,
            group_by="symbol",
            closed="left",
            label="left",
        )
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("tick_volume").sum().cast(pl.Int64).alias("tick_volume"),
            pl.col("spread_mean").mean().alias("spread_mean"),
            pl.col("spread_max").max().alias("spread_max"),
        )
        .with_columns(pl.lit(target_timeframe).alias("timeframe"))
        .select(list(BAR_SCHEMA.keys()))
        .sort(["symbol", "timestamp"])
    )


def dataframe_to_bars(bars_df: pl.DataFrame) -> list[OHLCBar]:
    """Convert a Polars bar DataFrame into validated OHLCBar models."""
    return [
        OHLCBar(
            symbol=row["symbol"],
            timeframe=row["timeframe"],
            timestamp=row["timestamp"],
            open=row["open"],
            high=row["high"],
            low=row["low"],
            close=row["close"],
            tick_volume=row["tick_volume"],
            spread_mean=row["spread_mean"],
            spread_max=row["spread_max"],
        )
        for row in bars_df.iter_rows(named=True)
    ]
