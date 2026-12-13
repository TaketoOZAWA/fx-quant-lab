"""Causal (look-ahead-free) feature engineering library using Polars (NFR-04, NFR-05)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl


def add_returns(df: pl.DataFrame, periods: Sequence[int] = (1, 5, 15)) -> pl.DataFrame:
    """Add backward-looking simple and log returns."""
    exprs: list[pl.Expr] = []
    for p in periods:
        exprs.append(pl.col("close").pct_change(n=p).alias(f"ret_{p}"))
        exprs.append((pl.col("close") / pl.col("close").shift(p)).log().alias(f"log_ret_{p}"))
    return df.with_columns(exprs)


def add_moving_averages(
    df: pl.DataFrame,
    sma_windows: Sequence[int] = (20, 50),
    ema_windows: Sequence[int] = (12, 26),
) -> pl.DataFrame:
    """Add causal Simple Moving Averages (SMA) and Exponential Moving Averages (EMA)."""
    exprs: list[pl.Expr] = [
        pl.col("close").rolling_mean(window_size=w).alias(f"sma_{w}") for w in sma_windows
    ]
    exprs.extend(
        pl.col("close").ewm_mean(span=w, adjust=False, min_samples=w).alias(f"ema_{w}")
        for w in ema_windows
    )
    return df.with_columns(exprs)


def add_atr(df: pl.DataFrame, window: int = 14) -> pl.DataFrame:
    """Add True Range and Average True Range (ATR)."""
    prev_close = pl.col("close").shift(1)
    tr = pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )
    return (
        df.with_columns(tr.alias("_tr"))
        .with_columns(pl.col("_tr").rolling_mean(window_size=window).alias(f"atr_{window}"))
        .drop("_tr")
    )


def add_rsi(df: pl.DataFrame, window: int = 14) -> pl.DataFrame:
    """Add causal Relative Strength Index (RSI) in [0, 100]."""
    delta = pl.col("close").diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)

    avg_gain = gain.ewm_mean(alpha=1.0 / window, adjust=False, min_samples=window)
    avg_loss = loss.ewm_mean(alpha=1.0 / window, adjust=False, min_samples=window)

    rs = avg_gain / avg_loss.replace(0.0, None)
    rsi = pl.when(avg_loss == 0.0).then(100.0).otherwise(100.0 - (100.0 / (1.0 + rs)))
    return df.with_columns(rsi.alias(f"rsi_{window}"))


def add_bollinger_bands(
    df: pl.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
) -> pl.DataFrame:
    """Add causal Bollinger Bands and rolling Z-score."""
    mean_expr = pl.col("close").rolling_mean(window_size=window)
    std_expr = pl.col("close").rolling_std(window_size=window)
    zscore_expr = (pl.col("close") - mean_expr) / std_expr.replace(0.0, None)
    return df.with_columns(
        mean_expr.alias(f"bb_mid_{window}"),
        (mean_expr + num_std * std_expr).alias(f"bb_upper_{window}"),
        (mean_expr - num_std * std_expr).alias(f"bb_lower_{window}"),
        zscore_expr.alias(f"zscore_{window}"),
    )


def add_donchian_channel(df: pl.DataFrame, window: int = 20) -> pl.DataFrame:
    """Add prior-bar Donchian high/low channels (shifted by 1 to avoid same-bar leakage)."""
    return df.with_columns(
        pl.col("high").rolling_max(window_size=window).shift(1).alias(f"donchian_high_{window}"),
        pl.col("low").rolling_min(window_size=window).shift(1).alias(f"donchian_low_{window}"),
    )


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add cyclical UTC hour-of-day and day-of-week features."""
    hour = pl.col("timestamp").dt.hour().cast(pl.Float64)
    dow = pl.col("timestamp").dt.weekday().cast(pl.Float64)
    two_pi = 2.0 * math.pi
    return df.with_columns(
        (hour * (two_pi / 24.0)).sin().alias("hour_sin"),
        (hour * (two_pi / 24.0)).cos().alias("hour_cos"),
        (dow * (two_pi / 7.0)).sin().alias("dow_sin"),
        (dow * (two_pi / 7.0)).cos().alias("dow_cos"),
    )
