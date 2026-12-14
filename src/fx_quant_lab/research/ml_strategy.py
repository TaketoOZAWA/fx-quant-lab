"""LightGBM ML trading strategy and walk-forward trainer (FR-07, FR-09, NFR-04)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from fx_quant_lab.research.analytics import classify_fx_session
from fx_quant_lab.research.backtest import BacktestConfig, BacktestEngine
from fx_quant_lab.research.features import (
    add_atr,
    add_bollinger_bands,
    add_moving_averages,
    add_returns,
    add_rsi,
    add_time_features,
)
from fx_quant_lab.research.metrics import (
    PerformanceMetrics,
    TradeRecord,
    compute_performance_metrics,
)
from fx_quant_lab.research.strategy import BaseStrategy

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_15",
    "ret_60",
    "ema_diff_12_26",
    "sma_ratio_20_50",
    "rsi_14",
    "atr_14_pct",
    "zscore_20",
    "spread_pct",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


@dataclass(frozen=True, slots=True)
class MLStrategyConfig:
    """Hyperparameters and signal thresholds for LightGBMStrategy."""

    horizon_bars: int = 15
    buy_threshold: float = 0.55
    sell_threshold: float = 0.45
    n_estimators: int = 200
    learning_rate: float = 0.03
    num_leaves: int = 31
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    class_weight: str | None = "balanced"
    min_atr_pct: float = 0.0
    allowed_sessions: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class MLTrainReport:
    """Diagnostic summary returned by LightGBMStrategy.fit()."""

    samples_used: int
    positive_ratio: float
    train_auc: float
    val_auc: float
    top_features: list[tuple[str, float]]


def build_ml_features(bars: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal ML feature columns from OHLC bars (NFR-04)."""
    df = add_returns(bars, periods=(1, 5, 15, 60))
    df = add_moving_averages(df, sma_windows=(20, 50), ema_windows=(12, 26))
    df = add_atr(df, window=14)
    df = add_rsi(df, window=14)
    df = add_bollinger_bands(df, window=20)
    df = add_time_features(df)

    spread_expr = (
        (pl.col("spread_mean").fill_null(0.0) / pl.col("close"))
        if "spread_mean" in df.columns
        else pl.lit(0.0, dtype=pl.Float64)
    )
    return df.with_columns(
        ((pl.col("ema_12") - pl.col("ema_26")) / pl.col("close")).alias("ema_diff_12_26"),
        ((pl.col("sma_20") / pl.col("sma_50")) - 1.0).alias("sma_ratio_20_50"),
        (pl.col("atr_14") / pl.col("close")).alias("atr_14_pct"),
        spread_expr.alias("spread_pct"),
    )


class LightGBMStrategy(BaseStrategy):
    """Causal LightGBM classifier emitting long/short/flat signals from up-probability."""

    def __init__(
        self,
        config: MLStrategyConfig | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        self._config = config or MLStrategyConfig()
        if not (0.0 < self._config.sell_threshold < self._config.buy_threshold < 1.0):
            raise ValueError("Require 0 < sell_threshold < buy_threshold < 1.")
        self._model: Any = model

    @property
    def name(self) -> str:
        return f"lgbm_h{self._config.horizon_bars}"

    @property
    def config(self) -> MLStrategyConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def fit(self, train_bars: pl.DataFrame, *, val_ratio: float = 0.2) -> MLTrainReport:
        """Train LightGBM on chronological bars with purge gap to prevent label leakage."""
        ordered = train_bars.sort("timestamp")
        h = self._config.horizon_bars
        feat_df = build_ml_features(ordered).with_columns(
            (pl.col("close").shift(-h) > pl.col("close")).cast(pl.Int8).alias("_target")
        )

        clean = feat_df.select([*ML_FEATURE_COLUMNS, "_target"]).drop_nulls()
        if clean.height < max(100, h * 3):
            raise ValueError(f"Insufficient clean rows ({clean.height}) to train LightGBMStrategy.")

        x_all = clean.select(list(ML_FEATURE_COLUMNS)).to_numpy().astype(np.float64)
        y_all = clean["_target"].to_numpy().astype(np.int32)

        val_len = max(20, int(clean.height * val_ratio))
        train_end = clean.height - val_len - h
        if train_end < 50:
            raise ValueError("Insufficient training rows after chronological purge gap.")

        x_train, y_train = x_all[:train_end], y_all[:train_end]
        x_val, y_val = x_all[train_end + h :], y_all[train_end + h :]

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self._config.n_estimators,
            learning_rate=self._config.learning_rate,
            num_leaves=self._config.num_leaves,
            min_child_samples=self._config.min_child_samples,
            subsample=self._config.subsample,
            colsample_bytree=self._config.colsample_bytree,
            class_weight=self._config.class_weight,
            random_state=self._config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            x_train,
            y_train,
            eval_X=x_val,
            eval_y=y_val,
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        self._model = clf

        p_train = np.asarray(clf.predict_proba(x_train), dtype=np.float64)[:, 1]
        p_val = np.asarray(clf.predict_proba(x_val), dtype=np.float64)[:, 1]
        train_auc = float(roc_auc_score(y_train, p_train)) if np.unique(y_train).size == 2 else 0.5
        val_auc = float(roc_auc_score(y_val, p_val)) if np.unique(y_val).size == 2 else 0.5

        importances = clf.feature_importances_.astype(np.float64)
        total_imp = float(np.sum(importances)) or 1.0
        ranked = sorted(
            (
                (col, float(imp / total_imp))
                for col, imp in zip(ML_FEATURE_COLUMNS, importances, strict=True)
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return MLTrainReport(
            samples_used=int(x_train.shape[0]),
            positive_ratio=float(np.mean(y_train)),
            train_auc=train_auc,
            val_auc=val_auc,
            top_features=ranked[:8],
        )

    def generate_signals(self, bars: pl.DataFrame) -> pl.DataFrame:
        """Predict causal up-probabilities and map to 1 (long), -1 (short), or 0 (flat)."""
        if self._model is None:
            raise RuntimeError("LightGBMStrategy must be fitted or loaded before inference.")

        feat_df = build_ml_features(bars)
        x_mat = feat_df.select(list(ML_FEATURE_COLUMNS)).to_numpy().astype(np.float64)
        valid_mask = np.all(np.isfinite(x_mat), axis=1)

        probs = np.full(x_mat.shape[0], 0.5, dtype=np.float64)
        signals = np.zeros(x_mat.shape[0], dtype=np.int8)

        if np.any(valid_mask):
            p_up = self._model.predict_proba(x_mat[valid_mask])[:, 1]
            probs[valid_mask] = p_up
            sig_valid = np.where(
                p_up >= self._config.buy_threshold,
                1,
                np.where(p_up <= self._config.sell_threshold, -1, 0),
            ).astype(np.int8)
            signals[valid_mask] = sig_valid

        # Apply causal regime filters derived from post-trade analytics
        if self._config.min_atr_pct > 0.0:
            atr_pct = feat_df["atr_14_pct"].fill_null(0.0).to_numpy().astype(np.float64)
            signals = np.where(atr_pct >= self._config.min_atr_pct, signals, 0).astype(np.int8)

        if self._config.allowed_sessions is not None:
            allowed = frozenset(self._config.allowed_sessions)
            sess_ok = np.array(
                [classify_fx_session(ts) in allowed for ts in feat_df["timestamp"].to_list()],
                dtype=bool,
            )
            signals = np.where(sess_ok, signals, 0).astype(np.int8)

        return feat_df.with_columns(
            pl.Series("p_up", probs, dtype=pl.Float64),
            pl.Series("signal", signals, dtype=pl.Int8),
        )

    def save(self, path: Path) -> None:
        """Persist fitted model and config via joblib."""
        if self._model is None:
            raise RuntimeError("Cannot save an unfitted LightGBMStrategy.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"config": self._config, "model": self._model}, path)

    @classmethod
    def load(cls, path: Path) -> LightGBMStrategy:
        """Restore a saved LightGBMStrategy artifact."""
        bundle: dict[str, Any] = joblib.load(path)
        return cls(config=bundle["config"], model=bundle["model"])


@dataclass(slots=True)
class MLWalkForwardResult:
    """Out-of-sample walk-forward summary for periodically retrained LightGBM models."""

    fold_reports: list[MLTrainReport]
    oos_equity_curve: pl.DataFrame
    oos_metrics: PerformanceMetrics
    last_strategy: LightGBMStrategy


def run_ml_walk_forward(
    bars: pl.DataFrame,
    *,
    ml_config: MLStrategyConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    train_bars: int,
    test_bars: int,
    step_bars: int | None = None,
    expanding: bool = False,
) -> MLWalkForwardResult:
    """Retrain LightGBMStrategy strictly on each IS window and evaluate sequentially on OOS."""
    cfg_ml = ml_config or MLStrategyConfig()
    cfg_bt = backtest_config or BacktestConfig()
    step = step_bars or test_bars
    ordered = bars.sort("timestamp")
    n = ordered.height
    if n < train_bars + test_bars:
        raise ValueError(
            f"Insufficient bars ({n}) for train_bars={train_bars} + test_bars={test_bars}."
        )

    fold_reports: list[MLTrainReport] = []
    oos_curves: list[pl.DataFrame] = []
    all_trades: list[TradeRecord] = []
    total_cost = 0.0
    total_swap = 0.0
    running_capital = cfg_bt.initial_capital
    last_strategy: LightGBMStrategy | None = None

    test_start = train_bars
    while test_start + test_bars <= n:
        train_start = 0 if expanding else test_start - train_bars
        train_df = ordered.slice(train_start, test_start - train_start)
        test_df = ordered.slice(test_start, test_bars)

        strat = LightGBMStrategy(cfg_ml)
        report = strat.fit(train_df)
        fold_reports.append(report)
        last_strategy = strat

        oos_res = BacktestEngine(replace(cfg_bt, initial_capital=running_capital)).run(
            strat, test_df
        )
        running_capital = oos_res.metrics.final_equity
        oos_curves.append(oos_res.equity_curve)
        all_trades.extend(oos_res.trades)
        total_cost += oos_res.metrics.total_cost_spread_slippage
        total_swap += oos_res.metrics.total_swap_pnl
        test_start += step

    assert last_strategy is not None
    combined_eq = pl.concat(oos_curves, how="vertical").sort("timestamp")
    peak = combined_eq["equity"].cum_max().clip(lower_bound=cfg_bt.initial_capital)
    combined_eq = combined_eq.with_columns(((pl.col("equity") - peak) / peak).alias("drawdown"))
    oos_metrics = compute_performance_metrics(
        combined_eq,
        all_trades,
        initial_capital=cfg_bt.initial_capital,
        total_cost=total_cost,
        total_swap=total_swap,
    )
    return MLWalkForwardResult(
        fold_reports=fold_reports,
        oos_equity_curve=combined_eq,
        oos_metrics=oos_metrics,
        last_strategy=last_strategy,
    )
