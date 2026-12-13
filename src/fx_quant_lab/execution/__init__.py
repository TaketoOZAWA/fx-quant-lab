"""Execution Layer: Paper trading, live order execution, and risk management (Phase 3)."""

from fx_quant_lab.execution.base import BaseExecutor
from fx_quant_lab.execution.gmo_fx_live import GmoFxLiveExecutor, build_gmo_auth_headers
from fx_quant_lab.execution.paper import PaperExecutor, PaperFill, PaperPosition
from fx_quant_lab.execution.risk import PositionSizer, RiskDecision, RiskManager
from fx_quant_lab.execution.runner import TradingRunner

__all__ = [
    "BaseExecutor",
    "GmoFxLiveExecutor",
    "PaperExecutor",
    "PaperFill",
    "PaperPosition",
    "PositionSizer",
    "RiskDecision",
    "RiskManager",
    "TradingRunner",
    "build_gmo_auth_headers",
]
