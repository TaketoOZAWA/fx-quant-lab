"""Market data and trading signal domain models (FR-03, FR-06, NFR-03)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_utc(dt: datetime) -> datetime:
    """Ensure datetime is timezone-aware and normalized to UTC (FR-06)."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware (UTC required).")
    return dt.astimezone(UTC)


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class Tick(BaseModel):
    """Normalized market tick record."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=3)
    timestamp: datetime
    bid: float = Field(gt=0)
    ask: float = Field(gt=0)
    provider: str = "unknown"

    @field_validator("timestamp")
    @classmethod
    def validate_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def validate_bid_ask(self) -> Tick:
        if self.ask < self.bid:
            raise ValueError(f"Ask ({self.ask}) must be >= Bid ({self.bid}).")
        return self

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


class OHLCBar(BaseModel):
    """Resampled OHLC bar with spread statistics and tick count (FR-03)."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=3)
    timeframe: str = Field(min_length=2)
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    tick_volume: int = Field(ge=0)
    spread_mean: float = Field(ge=0)
    spread_max: float = Field(ge=0)

    @field_validator("timestamp")
    @classmethod
    def validate_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def validate_ohlc(self) -> OHLCBar:
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("OHLC high must be >= open, close, and low.")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("OHLC low must be <= open, close, and high.")
        return self


class Signal(BaseModel):
    """Trading signal emitted by a strategy."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=3)
    timestamp: datetime
    side: OrderSide
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    strategy_name: str = Field(min_length=1)

    @field_validator("timestamp")
    @classmethod
    def validate_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)
