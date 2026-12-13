"""Reference quantitative strategies implementing BaseStrategy (FR-07, NFR-04)."""

from __future__ import annotations

import polars as pl

from fx_quant_lab.research.features import (
    add_atr,
    add_bollinger_bands,
    add_donchian_channel,
    add_moving_averages,
)
from fx_quant_lab.research.strategy import BaseStrategy


class MovingAverageCrossStrategy(BaseStrategy):
    """Trend-following SMA crossover strategy."""

    def __init__(self, fast_window: int = 20, slow_window: int = 50) -> None:
        if fast_window <= 0 or slow_window <= 0:
            raise ValueError("MA windows must be positive.")
        if fast_window >= slow_window:
            raise ValueError("fast_window must be strictly smaller than slow_window.")
        self.fast_window = fast_window
        self.slow_window = slow_window

    @property
    def name(self) -> str:
        return f"ma_cross_{self.fast_window}_{self.slow_window}"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        df = add_moving_averages(
            bars,
            sma_windows=(self.fast_window, self.slow_window),
            ema_windows=(),
        )
        fast_col = f"sma_{self.fast_window}"
        slow_col = f"sma_{self.slow_window}"
        signal = (
            pl.when(pl.col(fast_col).is_null() | pl.col(slow_col).is_null())
            .then(0)
            .when(pl.col(fast_col) > pl.col(slow_col))
            .then(1)
            .when(pl.col(fast_col) < pl.col(slow_col))
            .then(-1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("signal")
        )
        return df.with_columns(signal)


class MeanReversionZScoreStrategy(BaseStrategy):
    """Mean-reversion strategy driven by rolling close Z-score."""

    def __init__(
        self,
        window: int = 20,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2.")
        if entry_z <= 0 or exit_z < 0 or exit_z >= entry_z:
            raise ValueError("Require 0 <= exit_z < entry_z.")
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    @property
    def name(self) -> str:
        return f"mean_reversion_z_{self.window}_{self.entry_z:.1f}_{self.exit_z:.1f}"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        df = add_bollinger_bands(bars, window=self.window)
        z_col = f"zscore_{self.window}"
        z_vals = df[z_col].to_list()

        # Stateful hysteresis: enter at +/-entry_z, exit when reverting within +/-exit_z
        signals: list[int] = []
        state = 0
        for z in z_vals:
            if z is None:
                state = 0
            elif state == 0:
                if z <= -self.entry_z:
                    state = 1
                elif z >= self.entry_z:
                    state = -1
            elif state == 1:
                if z >= -self.exit_z:
                    state = 0
            elif state == -1 and z <= self.exit_z:
                state = 0
            signals.append(state)

        return df.with_columns(pl.Series("signal", signals, dtype=pl.Int8))


class VolatilityBreakoutStrategy(BaseStrategy):
    """Donchian channel breakout filtered by minimum ATR volatility."""

    def __init__(
        self,
        channel_window: int = 20,
        atr_window: int = 14,
        min_atr: float = 0.0,
    ) -> None:
        if channel_window < 2 or atr_window < 1:
            raise ValueError("Invalid channel_window or atr_window.")
        self.channel_window = channel_window
        self.atr_window = atr_window
        self.min_atr = min_atr

    @property
    def name(self) -> str:
        return f"vol_breakout_{self.channel_window}_{self.atr_window}"

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        df = add_donchian_channel(bars, window=self.channel_window)
        df = add_atr(df, window=self.atr_window)

        hi_col = f"donchian_high_{self.channel_window}"
        lo_col = f"donchian_low_{self.channel_window}"
        atr_col = f"atr_{self.atr_window}"

        closes = df["close"].to_list()
        highs = df[hi_col].to_list()
        lows = df[lo_col].to_list()
        atrs = df[atr_col].to_list()

        signals: list[int] = []
        state = 0
        for close, hi, lo, atr in zip(closes, highs, lows, atrs, strict=True):
            if hi is None or lo is None or atr is None:
                state = 0
            elif atr >= self.min_atr:
                if close > hi:
                    state = 1
                elif close < lo:
                    state = -1
            signals.append(state)

        return df.with_columns(pl.Series("signal", signals, dtype=pl.Int8))
