"""Performance metrics and trade analytics for backtest reporting (FR-10)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import polars as pl


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Closed round-trip trade summary."""

    entry_time: datetime
    exit_time: datetime
    side: int
    entry_price: float
    exit_price: float
    net_pnl: float
    cost: float
    swap_pnl: float
    holding_minutes: float


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Standard quantitative performance metrics (FR-10)."""

    initial_capital: float
    final_equity: float
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    risk_reward_ratio: float
    total_trades: int
    avg_holding_minutes: float
    total_cost_spread_slippage: float
    total_swap_pnl: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    def format_report(self, title: str = "Backtest Report") -> str:
        pf = "inf" if math.isinf(self.profit_factor) else f"{self.profit_factor:.2f}"
        rr = "inf" if math.isinf(self.risk_reward_ratio) else f"{self.risk_reward_ratio:.2f}"
        return "\n".join(
            [
                f"=== {title} ===",
                f"Initial Capital   : {self.initial_capital:,.2f}",
                f"Final Equity      : {self.final_equity:,.2f}",
                f"Total Return      : {self.total_return:.2%}",
                f"CAGR              : {self.cagr:.2%}",
                f"Sharpe Ratio      : {self.sharpe_ratio:.3f}",
                f"Sortino Ratio     : {self.sortino_ratio:.3f}",
                f"Max Drawdown      : {self.max_drawdown:.2%}",
                f"Profit Factor     : {pf}",
                f"Win Rate          : {self.win_rate:.2%}",
                f"Risk/Reward Ratio : {rr}",
                f"Total Trades      : {self.total_trades}",
                f"Avg Holding (min) : {self.avg_holding_minutes:.1f}",
                f"Spread+Slip Cost  : {self.total_cost_spread_slippage:,.2f}",
                f"Total Swap PnL    : {self.total_swap_pnl:,.2f}",
            ]
        )


def _compute_return_ratios(equity_curve: pl.DataFrame) -> tuple[float, float]:
    daily_eq = (
        equity_curve.select(["timestamp", "equity"])
        .with_columns(pl.col("timestamp").dt.date().alias("_day"))
        .group_by("_day", maintain_order=True)
        .agg(pl.col("equity").last().alias("equity"))
    )
    eq_arr = daily_eq["equity"].to_numpy()
    if eq_arr.size < 3:
        eq_arr = equity_curve["equity"].to_numpy()

    ret = np.diff(eq_arr) / np.where(eq_arr[:-1] > 0, eq_arr[:-1], np.nan)
    ret = ret[np.isfinite(ret)]
    if ret.size < 2:
        return 0.0, 0.0

    mean_ret = float(np.mean(ret))
    std_ret = float(np.std(ret, ddof=1))
    sharpe = (mean_ret / std_ret) * math.sqrt(252.0) if std_ret > 1e-12 else 0.0

    downside = ret[ret < 0.0]
    if downside.size >= 1:
        down_std = float(np.sqrt(np.mean(downside**2)))
        sortino = (mean_ret / down_std) * math.sqrt(252.0) if down_std > 1e-12 else 0.0
    else:
        sortino = 0.0
    return sharpe, sortino


def compute_performance_metrics(
    equity_curve: pl.DataFrame,
    trades: list[TradeRecord],
    *,
    initial_capital: float,
    total_cost: float,
    total_swap: float,
) -> PerformanceMetrics:
    """Compute FR-10 metrics from an equity curve and closed trade records."""
    if equity_curve.is_empty():
        return PerformanceMetrics(
            initial_capital,
            initial_capital,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0.0,
            total_cost,
            total_swap,
        )

    final_equity = float(equity_curve["equity"][-1])
    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0 else 0.0
    first_ts: datetime = equity_curve["timestamp"][0]
    last_ts: datetime = equity_curve["timestamp"][-1]
    elapsed_days = (last_ts - first_ts).total_seconds() / 86400.0
    if elapsed_days >= 1.0 and final_equity > 0 and initial_capital > 0:
        cagr = (final_equity / initial_capital) ** (365.25 / elapsed_days) - 1.0
    else:
        cagr = total_return

    max_dd = float(np.max(np.abs(equity_curve["drawdown"].to_numpy())))
    sharpe, sortino = _compute_return_ratios(equity_curve)

    total_trades = len(trades)
    if total_trades > 0:
        wins = [t.net_pnl for t in trades if t.net_pnl > 0.0]
        losses = [t.net_pnl for t in trades if t.net_pnl < 0.0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        win_rate = len(wins) / total_trades
        pf = (
            gross_profit / gross_loss
            if gross_loss > 0.0
            else (float("inf") if gross_profit > 0.0 else 0.0)
        )
        avg_win = gross_profit / len(wins) if wins else 0.0
        avg_loss = gross_loss / len(losses) if losses else 0.0
        rr = avg_win / avg_loss if avg_loss > 0.0 else (float("inf") if avg_win > 0.0 else 0.0)
        avg_hold = sum(t.holding_minutes for t in trades) / total_trades
    else:
        win_rate = pf = rr = avg_hold = 0.0

    return PerformanceMetrics(
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return=total_return,
        cagr=cagr,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        profit_factor=pf,
        win_rate=win_rate,
        risk_reward_ratio=rr,
        total_trades=total_trades,
        avg_holding_minutes=avg_hold,
        total_cost_spread_slippage=total_cost,
        total_swap_pnl=total_swap,
    )
