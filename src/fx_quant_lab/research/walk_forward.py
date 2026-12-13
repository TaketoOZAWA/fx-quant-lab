"""In-sample / Out-of-sample split and Walk-Forward Analysis (FR-09)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import polars as pl

from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.metrics import (
    PerformanceMetrics,
    TradeRecord,
    compute_performance_metrics,
)
from fx_quant_lab.research.strategy import BaseStrategy


def train_test_split_bars(
    bars: pl.DataFrame,
    *,
    train_ratio: float = 0.7,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chronologically split bars into In-Sample and Out-of-Sample slices."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be strictly between 0 and 1.")
    ordered = bars.sort("timestamp")
    split_idx = int(ordered.height * train_ratio)
    return ordered.slice(0, split_idx), ordered.slice(split_idx)


@dataclass(frozen=True, slots=True)
class WalkForwardFoldResult:
    """Per-fold In-Sample selection and Out-of-Sample evaluation summary."""

    fold_index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    best_params: dict[str, Any]
    train_score: float
    test_metrics: PerformanceMetrics


@dataclass(slots=True)
class WalkForwardResult:
    """Aggregated Out-of-Sample Walk-Forward Analysis result (FR-09)."""

    folds: list[WalkForwardFoldResult]
    oos_equity_curve: pl.DataFrame
    oos_metrics: PerformanceMetrics


class WalkForwardAnalyzer:
    """Rolling or expanding Walk-Forward Analysis engine preventing overfitting (FR-09)."""

    def __init__(
        self,
        backtest_config: BacktestConfig | None = None,
        *,
        objective: str = "sharpe_ratio",
    ) -> None:
        self._config = backtest_config or BacktestConfig()
        self._objective = objective

    def _score(self, metrics: PerformanceMetrics) -> float:
        value = getattr(metrics, self._objective, None)
        if not isinstance(value, (int, float)):
            raise ValueError(f"Unsupported objective metric '{self._objective}'.")
        return float(value)

    def run(
        self,
        bars: pl.DataFrame,
        strategy_factory: Callable[[dict[str, Any]], BaseStrategy],
        param_grid: Sequence[dict[str, Any]],
        *,
        train_bars: int,
        test_bars: int,
        step_bars: int | None = None,
        expanding: bool = False,
    ) -> WalkForwardResult:
        """Select parameters strictly on IS windows and evaluate sequentially on OOS windows."""
        if not param_grid:
            raise ValueError("param_grid must contain at least one parameter set.")
        if train_bars <= 0 or test_bars <= 0:
            raise ValueError("train_bars and test_bars must be positive.")

        step = step_bars or test_bars
        ordered = bars.sort("timestamp")
        n = ordered.height
        if n < train_bars + test_bars:
            raise ValueError(
                f"Insufficient bars ({n}) for train_bars={train_bars} + test_bars={test_bars}."
            )

        folds: list[WalkForwardFoldResult] = []
        oos_curves: list[pl.DataFrame] = []
        all_oos_trades: list[TradeRecord] = []
        total_oos_cost = 0.0
        total_oos_swap = 0.0
        running_capital = self._config.initial_capital
        fold_idx = 0
        test_start_idx = train_bars

        while test_start_idx + test_bars <= n:
            train_start_idx = 0 if expanding else test_start_idx - train_bars
            train_df = ordered.slice(train_start_idx, test_start_idx - train_start_idx)
            test_df = ordered.slice(test_start_idx, test_bars)

            is_engine = BacktestEngine(self._config)
            best_params = dict(param_grid[0])
            best_score = float("-inf")
            for params in param_grid:
                res = is_engine.run(strategy_factory(params), train_df)
                score = self._score(res.metrics)
                if score > best_score:
                    best_score = score
                    best_params = dict(params)

            oos_cfg = replace(self._config, initial_capital=running_capital)
            oos_res = BacktestEngine(oos_cfg).run(strategy_factory(best_params), test_df)

            running_capital = oos_res.metrics.final_equity
            oos_curves.append(oos_res.equity_curve)
            all_oos_trades.extend(oos_res.trades)
            total_oos_cost += oos_res.metrics.total_cost_spread_slippage
            total_oos_swap += oos_res.metrics.total_swap_pnl

            folds.append(
                WalkForwardFoldResult(
                    fold_index=fold_idx,
                    train_start=train_df["timestamp"][0],
                    train_end=train_df["timestamp"][-1],
                    test_start=test_df["timestamp"][0],
                    test_end=test_df["timestamp"][-1],
                    best_params=best_params,
                    train_score=best_score,
                    test_metrics=oos_res.metrics,
                )
            )
            fold_idx += 1
            test_start_idx += step

        combined_eq = pl.concat(oos_curves, how="vertical").sort("timestamp")
        peak = combined_eq["equity"].cum_max().clip(lower_bound=self._config.initial_capital)
        combined_eq = combined_eq.with_columns(((pl.col("equity") - peak) / peak).alias("drawdown"))
        oos_metrics = compute_performance_metrics(
            combined_eq,
            all_oos_trades,
            initial_capital=self._config.initial_capital,
            total_cost=total_oos_cost,
            total_swap=total_oos_swap,
        )
        return WalkForwardResult(folds=folds, oos_equity_curve=combined_eq, oos_metrics=oos_metrics)
