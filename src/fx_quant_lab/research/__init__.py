"""Research Layer: Feature engineering, strategies, backtesting, and WFA (FR-07..FR-10)."""

from fx_quant_lab.research.backtest import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    infer_pip_size,
    verify_no_lookahead,
)
from fx_quant_lab.research.metrics import PerformanceMetrics, TradeRecord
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
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "BaseStrategy",
    "MeanReversionZScoreStrategy",
    "MovingAverageCrossStrategy",
    "PerformanceMetrics",
    "TradeRecord",
    "VolatilityBreakoutStrategy",
    "WalkForwardAnalyzer",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "infer_pip_size",
    "train_test_split_bars",
    "verify_no_lookahead",
]
