"""Leak-free Optuna hyperparameter & threshold optimization for LightGBMStrategy (FR-09)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
import polars as pl

from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.metrics import PerformanceMetrics
from fx_quant_lab.research.ml_strategy import LightGBMStrategy, MLStrategyConfig, MLTrainReport
from fx_quant_lab.research.walk_forward import train_test_split_bars


@dataclass(slots=True)
class MLOptimizeResult:
    """Output of a leak-free Optuna optimization + Out-of-Sample evaluation run."""

    best_config: MLStrategyConfig
    best_inner_val_score: float
    trials_completed: int
    final_train_report: MLTrainReport
    oos_metrics: PerformanceMetrics
    oos_equity_curve: pl.DataFrame
    best_strategy: LightGBMStrategy


def optimize_lgbm_strategy(
    bars: pl.DataFrame,
    *,
    backtest_config: BacktestConfig | None = None,
    train_ratio: float = 0.7,
    inner_val_ratio: float = 0.3,
    n_trials: int = 20,
    min_trades: int = 10,
    seed: int = 42,
) -> MLOptimizeResult:
    """Optimize LightGBM hyperparameters & thresholds strictly inside the IS window.

    Chronological split structure (zero OOS leakage):
      [---- inner_train ----][-- inner_val (Optuna objective) --] | [-- OOS (untouched test) --]
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    bt_cfg = backtest_config or BacktestConfig()
    is_df, oos_df = train_test_split_bars(bars, train_ratio=train_ratio)
    inner_train_df, inner_val_df = train_test_split_bars(is_df, train_ratio=1.0 - inner_val_ratio)

    bt_engine = BacktestEngine(bt_cfg)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def _objective(trial: optuna.Trial) -> float:
        horizon = trial.suggest_categorical("horizon_bars", [4, 6, 8, 12, 18, 24])
        buy_th = trial.suggest_float("buy_threshold", 0.53, 0.68, step=0.01)
        cfg = MLStrategyConfig(
            horizon_bars=int(horizon),
            buy_threshold=float(buy_th),
            sell_threshold=round(1.0 - float(buy_th), 4),
            n_estimators=trial.suggest_int("n_estimators", 80, 300, step=20),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            num_leaves=trial.suggest_int("num_leaves", 7, 31),
            min_child_samples=trial.suggest_int("min_child_samples", 30, 150, step=10),
            subsample=trial.suggest_float("subsample", 0.6, 0.95, step=0.05),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 0.95, step=0.05),
            random_state=seed,
        )

        # Purge tail of inner_train by `horizon` bars to prevent label overlap with inner_val
        purged_train = inner_train_df.slice(0, max(0, inner_train_df.height - int(horizon)))
        if purged_train.height < 150:
            return -10.0

        strat = LightGBMStrategy(cfg)
        try:
            strat.fit(purged_train, val_ratio=0.15)
        except ValueError:
            return -10.0

        val_res = bt_engine.run(strat, inner_val_df)
        metrics = val_res.metrics
        if metrics.total_trades < min_trades:
            # Penalize degenerate zero-trade or ultra-sparse configs
            return -5.0 + 0.1 * metrics.total_trades
        return float(metrics.sharpe_ratio)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

    bp: dict[str, Any] = study.best_params
    buy_th = float(bp["buy_threshold"])
    best_cfg = MLStrategyConfig(
        horizon_bars=int(bp["horizon_bars"]),
        buy_threshold=buy_th,
        sell_threshold=round(1.0 - buy_th, 4),
        n_estimators=int(bp["n_estimators"]),
        learning_rate=float(bp["learning_rate"]),
        num_leaves=int(bp["num_leaves"]),
        min_child_samples=int(bp["min_child_samples"]),
        subsample=float(bp["subsample"]),
        colsample_bytree=float(bp["colsample_bytree"]),
        random_state=seed,
    )

    # Fit final model on purged IS window and evaluate once on untouched OOS
    purged_is = is_df.slice(0, max(0, is_df.height - best_cfg.horizon_bars))
    final_strategy = LightGBMStrategy(best_cfg)
    train_report = final_strategy.fit(purged_is)
    oos_res = bt_engine.run(final_strategy, oos_df)

    return MLOptimizeResult(
        best_config=best_cfg,
        best_inner_val_score=float(study.best_value),
        trials_completed=len(study.trials),
        final_train_report=train_report,
        oos_metrics=oos_res.metrics,
        oos_equity_curve=oos_res.equity_curve,
        best_strategy=final_strategy,
    )
