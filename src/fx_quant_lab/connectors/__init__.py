"""Connector Layer: Broker-agnostic market data adapters (NFR-06)."""

from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.connectors.gmo_fx import GmoFxConnector
from fx_quant_lab.connectors.validator import TickValidator, ValidationStats

__all__ = [
    "BaseMarketDataConnector",
    "GmoFxConnector",
    "TickValidator",
    "ValidationStats",
]
