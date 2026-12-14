"""Research Layer: Feature engineering, strategies, backtesting, and WFA (FR-07..FR-10)."""

from fx_quant_lab.research.analytics import (
    PostTradeReport,
    analyze_paper_fills,
    analyze_trades,
    classify_fx_session,
)
from fx_quant_lab.research.backtest import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    infer_pip_size,
    verify_no_lookahead,
)
from fx_quant_lab.research.metrics import PerformanceMetrics, TradeRecord
from fx_quant_lab.research.ml_optimizer import MLOptimizeResult, optimize_lgbm_strategy
from fx_quant_lab.research.ml_strategy import (
    ML_FEATURE_COLUMNS,
    LightGBMStrategy,
    MLStrategyConfig,
    MLTrainReport,
    MLWalkForwardResult,
    build_ml_features,
    run_ml_walk_forward,
)
from fx_quant_lab.research.strategies import (
    MeanReversionZScoreStrategy,
    MovingAverageCrossStrategy,
    VolatilityBreakoutStrategy,
)
from fx_quant_lab.research.strategy import BaseStrategy
from fx_quant_lab.research.walk_forward import (
    WalkForwardAnalyzer,
    WalkForwardFoldResult,
    WalkForwardResult,
    train_test_split_bars,
)

__all__ = [
    "ML_FEATURE_COLUMNS",
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "BaseStrategy",
    "LightGBMStrategy",
    "MLOptimizeResult",
    "MLStrategyConfig",
    "MLTrainReport",
    "MLWalkForwardResult",
    "MeanReversionZScoreStrategy",
    "MovingAverageCrossStrategy",
    "PerformanceMetrics",
    "PostTradeReport",
    "TradeRecord",
    "VolatilityBreakoutStrategy",
    "WalkForwardAnalyzer",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "analyze_paper_fills",
    "analyze_trades",
    "build_ml_features",
    "classify_fx_session",
    "infer_pip_size",
    "optimize_lgbm_strategy",
    "run_ml_walk_forward",
    "train_test_split_bars",
    "verify_no_lookahead",
]
