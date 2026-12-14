"""Leak-free Optuna hyperparameter & threshold optimization for LightGBMStrategy (FR-09)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import optuna
import polars as pl

from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.metrics import PerformanceMetrics
from fx_quant_lab.research.ml_strategy import (
    LightGBMStrategy,
    MLStrategyConfig,
    MLTrainReport,
    build_ml_features,
)
from fx_quant_lab.research.walk_forward import train_test_split_bars

_SESSION_PROFILES: dict[str, tuple[str, ...] | None] = {
    "all": None,
    "tokyo_london": ("Tokyo", "London"),
    "tokyo_london_overlap": ("Tokyo", "London", "NY_Overlap"),
    "non_offhours": ("Tokyo", "London", "NY_Overlap", "NY"),
}


@dataclass(slots=True)
class MLOptimizeResult:
    """Output of a leak-free Optuna optimization + Out-of-Sample evaluation run."""

    best_config: MLStrategyConfig
    best_backtest_config: BacktestConfig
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

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Pre-compute causal ATR quantiles strictly from inner_train (zero leakage)
    inner_atr_arr = (
        build_ml_features(inner_train_df)["atr_14_pct"].drop_nulls().to_numpy().astype(np.float64)
    )
    atr_quantiles = {
        q: float(np.quantile(inner_atr_arr, q)) if inner_atr_arr.size >= 10 else 0.0
        for q in (0.0, 0.25, 0.35, 0.50)
    }

    def _objective(trial: optuna.Trial) -> float:
        horizon = trial.suggest_categorical("horizon_bars", [4, 6, 8, 12, 18, 24])
        buy_th = trial.suggest_float("buy_threshold", 0.53, 0.68, step=0.01)
        atr_q = float(trial.suggest_categorical("min_atr_quantile", [0.0, 0.25, 0.35, 0.50]))
        sess_key = str(trial.suggest_categorical("session_profile", list(_SESSION_PROFILES.keys())))
        sl_mult = trial.suggest_categorical("stop_loss_atr_mult", [None, 1.5, 2.0, 2.5, 3.0])
        tp_mult = trial.suggest_categorical("take_profit_atr_mult", [None, 2.0, 3.0, 4.0, 5.0])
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
            class_weight="balanced",
            min_atr_pct=atr_quantiles[atr_q],
            allowed_sessions=_SESSION_PROFILES[sess_key],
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

        trial_bt = replace(
            bt_cfg,
            stop_loss_atr_mult=float(sl_mult) if sl_mult is not None else None,
            take_profit_atr_mult=float(tp_mult) if tp_mult is not None else None,
        )
        val_res = BacktestEngine(trial_bt).run(strat, inner_val_df)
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
    best_atr_q = float(bp["min_atr_quantile"])
    best_sess_key = str(bp["session_profile"])
    best_sl = bp["stop_loss_atr_mult"]
    best_tp = bp["take_profit_atr_mult"]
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
        class_weight="balanced",
        min_atr_pct=atr_quantiles[best_atr_q],
        allowed_sessions=_SESSION_PROFILES[best_sess_key],
    )
    best_bt_cfg = replace(
        bt_cfg,
        stop_loss_atr_mult=float(best_sl) if best_sl is not None else None,
        take_profit_atr_mult=float(best_tp) if best_tp is not None else None,
    )

    # Fit final model on purged IS window and evaluate once on untouched OOS
    purged_is = is_df.slice(0, max(0, is_df.height - best_cfg.horizon_bars))
    final_strategy = LightGBMStrategy(best_cfg)
    train_report = final_strategy.fit(purged_is)
    oos_res = BacktestEngine(best_bt_cfg).run(final_strategy, oos_df)

    return MLOptimizeResult(
        best_config=best_cfg,
        best_backtest_config=best_bt_cfg,
        best_inner_val_score=float(study.best_value),
        trials_completed=len(study.trials),
        final_train_report=train_report,
        oos_metrics=oos_res.metrics,
        oos_equity_curve=oos_res.equity_curve,
        best_strategy=final_strategy,
    )
