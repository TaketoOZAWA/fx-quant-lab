"""Vectorized look-ahead-free FX backtesting engine (FR-08, FR-10, NFR-04, NFR-05)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fx_quant_lab.research.features import add_atr
from fx_quant_lab.research.metrics import (
    PerformanceMetrics,
    TradeRecord,
    compute_performance_metrics,
)
from fx_quant_lab.research.strategy import BaseStrategy


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Execution and cost assumptions for FX backtesting (FR-08)."""

    initial_capital: float = 1_000_000.0
    position_size: float = 10_000.0
    pip_size: float = 0.01
    default_spread_pips: float = 0.3
    slippage_pips: float = 0.1
    swap_long_per_day: float = 0.0
    swap_short_per_day: float = 0.0
    stop_loss_atr_mult: float | None = None
    take_profit_atr_mult: float | None = None
    atr_window: int = 14


@dataclass(slots=True)
class BacktestResult:
    """Complete output of a backtest run."""

    strategy_name: str
    metrics: PerformanceMetrics
    equity_curve: pl.DataFrame
    trades: list[TradeRecord]

    def save_report(self, output_dir: Path) -> None:
        """Persist metrics JSON and equity curve Parquet to `output_dir` (FR-10)."""
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(
            json.dumps(self.metrics.to_dict(), indent=2),
            encoding="utf-8",
        )
        self.equity_curve.write_parquet(output_dir / "equity_curve.parquet")


def infer_pip_size(symbol: str) -> float:
    return 0.01 if symbol.upper().endswith("JPY") else 0.0001


def _extract_trades(
    timestamps: list[datetime],
    opens: np.ndarray[Any, np.dtype[np.float64]],
    positions: np.ndarray[Any, np.dtype[np.int8]],
    trade_costs: np.ndarray[Any, np.dtype[np.float64]],
    bar_swaps: np.ndarray[Any, np.dtype[np.float64]],
    position_size: float,
) -> list[TradeRecord]:
    """Extract closed round-trip trades from position transitions in O(N_changes)."""
    if positions.size == 0:
        return []

    prev_pos = np.empty_like(positions)
    prev_pos[0] = 0
    prev_pos[1:] = positions[:-1]
    change_idx = np.flatnonzero(positions != prev_pos)

    trades: list[TradeRecord] = []
    open_side = 0
    entry_idx = -1
    entry_price = 0.0
    entry_cost = 0.0

    for idx in change_idx:
        new_side = int(positions[idx])
        price = float(opens[idx])

        if open_side != 0:
            exit_cost = float(trade_costs[idx]) * (1.0 if new_side == 0 else 0.5)
            swap_sum = float(np.sum(bar_swaps[entry_idx:idx]))
            gross_pnl = open_side * (price - entry_price) * position_size
            total_cost = entry_cost + exit_cost
            holding_min = (timestamps[idx] - timestamps[entry_idx]).total_seconds() / 60.0
            trades.append(
                TradeRecord(
                    entry_time=timestamps[entry_idx],
                    exit_time=timestamps[idx],
                    side=open_side,
                    entry_price=entry_price,
                    exit_price=price,
                    net_pnl=gross_pnl - total_cost + swap_sum,
                    cost=total_cost,
                    swap_pnl=swap_sum,
                    holding_minutes=holding_min,
                )
            )
            open_side = 0

        if new_side != 0:
            open_side = new_side
            entry_idx = int(idx)
            entry_price = price
            entry_cost = float(trade_costs[idx]) * (1.0 if prev_pos[idx] == 0 else 0.5)

    return trades


class BacktestEngine:
    """High-speed vectorized backtester enforcing 1-bar execution delay (NFR-04, NFR-05)."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self._config = config or BacktestConfig()

    @property
    def config(self) -> BacktestConfig:
        return self._config

    def run(self, strategy: BaseStrategy, bars: pl.DataFrame) -> BacktestResult:
        """Execute `strategy` on `bars` with next-bar-open execution and full transaction costs."""
        if bars.is_empty():
            empty_eq = pl.DataFrame(
                schema={
                    "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
                    "equity": pl.Float64(),
                    "drawdown": pl.Float64(),
                    "position": pl.Int8(),
                }
            )
            metrics = compute_performance_metrics(
                empty_eq,
                [],
                initial_capital=self._config.initial_capital,
                total_cost=0.0,
                total_swap=0.0,
            )
            return BacktestResult(strategy.name, metrics, empty_eq, [])

        ordered = bars.sort("timestamp")
        sig_df = strategy.generate_signals(ordered)
        if "signal" not in sig_df.columns:
            raise ValueError(f"Strategy '{strategy.name}' must output a 'signal' column.")

        raw_signals = sig_df["signal"].fill_null(0).cast(pl.Int8).to_numpy()
        signals = np.clip(raw_signals, -1, 1).astype(np.int8)

        if (
            self._config.stop_loss_atr_mult is not None
            or self._config.take_profit_atr_mult is not None
        ):
            return self._run_with_atr_barriers(strategy.name, ordered, signals)

        # Structural look-ahead prevention (NFR-04):
        # Signal computed at bar t close is executed at bar t+1 open.
        positions = np.zeros_like(signals)
        positions[1:] = signals[:-1]

        opens = ordered["open"].to_numpy().astype(np.float64)
        closes = ordered["close"].to_numpy().astype(np.float64)

        default_spread = self._config.default_spread_pips * self._config.pip_size
        if "spread_mean" in ordered.columns:
            obs_spread = ordered["spread_mean"].fill_null(0.0).to_numpy().astype(np.float64)
            spreads = np.where(obs_spread > 0.0, obs_spread, default_spread)
        else:
            spreads = np.full(opens.size, default_spread, dtype=np.float64)

        slippage = self._config.slippage_pips * self._config.pip_size
        prev_pos = np.zeros_like(positions)
        prev_pos[1:] = positions[:-1]
        pos_delta = np.abs(positions.astype(np.int16) - prev_pos.astype(np.int16))

        trade_costs = pos_delta * (0.5 * spreads + slippage) * self._config.position_size

        prev_close = np.empty_like(closes)
        prev_close[0] = opens[0]
        prev_close[1:] = closes[:-1]
        gap_pnl = prev_pos * (opens - prev_close) * self._config.position_size
        intrabar_pnl = positions * (closes - opens) * self._config.position_size

        day_ordinals = ordered["timestamp"].dt.date().cast(pl.Int32).to_numpy()
        day_diff = np.zeros(day_ordinals.size, dtype=np.int32)
        day_diff[1:] = np.maximum(0, day_ordinals[1:] - day_ordinals[:-1])
        swap_rate = np.where(
            prev_pos > 0,
            self._config.swap_long_per_day,
            np.where(prev_pos < 0, self._config.swap_short_per_day, 0.0),
        )
        bar_swaps = (day_diff * swap_rate).astype(np.float64)

        net_bar_pnl = gap_pnl + intrabar_pnl - trade_costs + bar_swaps
        equity = self._config.initial_capital + np.cumsum(net_bar_pnl)
        running_peak = np.maximum.accumulate(np.maximum(equity, self._config.initial_capital))
        drawdown = (equity - running_peak) / running_peak

        equity_curve = pl.DataFrame(
            {
                "timestamp": ordered["timestamp"],
                "equity": equity,
                "drawdown": drawdown,
                "position": positions,
            }
        )
        trades = _extract_trades(
            ordered["timestamp"].to_list(),
            opens,
            positions,
            trade_costs,
            bar_swaps,
            self._config.position_size,
        )
        metrics = compute_performance_metrics(
            equity_curve,
            trades,
            initial_capital=self._config.initial_capital,
            total_cost=float(np.sum(trade_costs)),
            total_swap=float(np.sum(bar_swaps)),
        )
        return BacktestResult(strategy.name, metrics, equity_curve, trades)

    def _run_with_atr_barriers(
        self,
        strategy_name: str,
        ordered: pl.DataFrame,
        signals: np.ndarray[Any, np.dtype[np.int8]],
    ) -> BacktestResult:
        """Causal bar loop supporting ATR stop-loss & take-profit barriers (SL wins ties)."""
        cfg = self._config
        atrs = (
            add_atr(ordered, window=cfg.atr_window)[f"atr_{cfg.atr_window}"]
            .fill_null(0.0)
            .to_numpy()
            .astype(np.float64)
        )
        opens = ordered["open"].to_numpy().astype(np.float64)
        highs = ordered["high"].to_numpy().astype(np.float64)
        lows = ordered["low"].to_numpy().astype(np.float64)
        closes = ordered["close"].to_numpy().astype(np.float64)
        timestamps: list[datetime] = ordered["timestamp"].to_list()

        def_sp = cfg.default_spread_pips * cfg.pip_size
        if "spread_mean" in ordered.columns:
            obs = ordered["spread_mean"].fill_null(0.0).to_numpy().astype(np.float64)
            spreads = np.where(obs > 0.0, obs, def_sp)
        else:
            spreads = np.full(opens.size, def_sp, dtype=np.float64)
        one_way = (0.5 * spreads + cfg.slippage_pips * cfg.pip_size) * cfg.position_size
        day_ord = ordered["timestamp"].dt.date().cast(pl.Int32).to_numpy()

        n = opens.size
        equity = np.empty(n, dtype=np.float64)
        pos_series = np.zeros(n, dtype=np.int8)
        realized = cfg.initial_capital
        total_cost = 0.0
        total_swap = 0.0
        trades: list[TradeRecord] = []

        pos = entry_idx = cooldown_side = 0
        entry_px = entry_cost = trade_swap = 0.0
        sl_px: float | None = None
        tp_px: float | None = None

        def _close_pos(idx: int, exit_px: float) -> None:
            nonlocal realized, total_cost, pos, sl_px, tp_px
            ex_cost = float(one_way[idx])
            gross = pos * (exit_px - entry_px) * cfg.position_size
            realized += gross - ex_cost
            total_cost += ex_cost
            trades.append(
                TradeRecord(
                    entry_time=timestamps[entry_idx],
                    exit_time=timestamps[idx],
                    side=pos,
                    entry_price=entry_px,
                    exit_price=exit_px,
                    net_pnl=gross - (entry_cost + ex_cost) + trade_swap,
                    cost=entry_cost + ex_cost,
                    swap_pnl=trade_swap,
                    holding_minutes=(timestamps[idx] - timestamps[entry_idx]).total_seconds()
                    / 60.0,
                )
            )
            pos = 0
            sl_px = tp_px = None

        for i in range(n):
            target = int(signals[i - 1]) if i > 0 else 0
            if cooldown_side != 0 and target != cooldown_side:
                cooldown_side = 0

            if pos != 0 and i > 0:
                dd = int(day_ord[i] - day_ord[i - 1])
                if dd > 0:
                    sw = dd * (cfg.swap_long_per_day if pos > 0 else cfg.swap_short_per_day)
                    realized += sw
                    trade_swap += sw
                    total_swap += sw

            if pos != 0 and target != pos:
                _close_pos(i, float(opens[i]))

            if pos == 0 and target != 0 and target != cooldown_side:
                pos = target
                entry_px = float(opens[i])
                entry_idx = i
                entry_cost = float(one_way[i])
                trade_swap = 0.0
                realized -= entry_cost
                total_cost += entry_cost
                prev_atr = float(atrs[i - 1]) if i > 0 else 0.0
                if prev_atr > 0.0:
                    if cfg.stop_loss_atr_mult is not None:
                        d = prev_atr * cfg.stop_loss_atr_mult
                        sl_px = entry_px - d if pos > 0 else entry_px + d
                    if cfg.take_profit_atr_mult is not None:
                        d = prev_atr * cfg.take_profit_atr_mult
                        tp_px = entry_px + d if pos > 0 else entry_px - d

            if pos != 0:
                hit_sl = (
                    (sl_px is not None and float(lows[i]) <= sl_px)
                    if pos > 0
                    else (sl_px is not None and float(highs[i]) >= sl_px)
                )
                hit_tp = (
                    (tp_px is not None and float(highs[i]) >= tp_px)
                    if pos > 0
                    else (tp_px is not None and float(lows[i]) <= tp_px)
                )
                if hit_sl or hit_tp:
                    exit_px = sl_px if hit_sl else tp_px
                    assert exit_px is not None
                    cooldown_side = pos
                    _close_pos(i, exit_px)

            pos_series[i] = pos
            unr = pos * (float(closes[i]) - entry_px) * cfg.position_size if pos != 0 else 0.0
            equity[i] = realized + unr

        peak = np.maximum.accumulate(np.maximum(equity, cfg.initial_capital))
        eq_df = pl.DataFrame(
            {
                "timestamp": ordered["timestamp"],
                "equity": equity,
                "drawdown": (equity - peak) / peak,
                "position": pos_series,
            }
        )
        metrics = compute_performance_metrics(
            eq_df,
            trades,
            initial_capital=cfg.initial_capital,
            total_cost=total_cost,
            total_swap=total_swap,
        )
        return BacktestResult(strategy_name, metrics, eq_df, trades)


def verify_no_lookahead(
    strategy: BaseStrategy,
    bars: pl.DataFrame,
    *,
    check_fraction: float = 0.7,
) -> bool:
    """Verify causal signal invariance under both truncation and future perturbation (NFR-04)."""
    ordered = bars.sort("timestamp")
    cutoff = int(ordered.height * check_fraction)
    if cutoff < 2 or cutoff >= ordered.height:
        return True

    full_signals = strategy.generate_signals(ordered)["signal"].slice(0, cutoff)
    trunc_signals = strategy.generate_signals(ordered.slice(0, cutoff))["signal"]
    if not full_signals.equals(trunc_signals, null_equal=True):
        return False

    # Perturb future OHLC values significantly; causal signals before `cutoff` must not change
    head = ordered.slice(0, cutoff)
    tail_up = ordered.slice(cutoff).with_columns(
        (pl.col("open") * 2.0).alias("open"),
        (pl.col("high") * 2.0).alias("high"),
        (pl.col("low") * 2.0).alias("low"),
        (pl.col("close") * 2.0).alias("close"),
    )
    tail_down = ordered.slice(cutoff).with_columns(
        (pl.col("open") * 0.5).alias("open"),
        (pl.col("high") * 0.5).alias("high"),
        (pl.col("low") * 0.5).alias("low"),
        (pl.col("close") * 0.5).alias("close"),
    )
    up_signals = strategy.generate_signals(pl.concat([head, tail_up]))["signal"].slice(0, cutoff)
    down_signals = strategy.generate_signals(pl.concat([head, tail_down]))["signal"].slice(
        0, cutoff
    )
    return bool(
        full_signals.equals(up_signals, null_equal=True)
        and full_signals.equals(down_signals, null_equal=True)
    )
