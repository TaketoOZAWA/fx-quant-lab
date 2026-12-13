"""ATR-based position sizing and kill-switch risk management (FR-12, FR-13)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fx_quant_lab.config import RiskConfig


class PositionSizer:
    """Computes risk-capped order size (base currency units) from equity and ATR (FR-12)."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self._config = config or RiskConfig()

    def calculate_units(
        self,
        *,
        equity: float,
        atr: float,
        fallback_stop_distance: float | None = None,
    ) -> float:
        """Compute position size in base units so ATR stop loss <= risk_per_trade_pct * equity."""
        if equity <= 0.0:
            return 0.0

        stop_distance = (
            atr * self._config.atr_stop_multiplier if atr > 0.0 else (fallback_stop_distance or 0.0)
        )
        if stop_distance <= 0.0:
            return 0.0

        risk_budget = equity * self._config.risk_per_trade_pct
        raw_units = risk_budget / stop_distance

        step = self._config.size_step_units
        stepped = math.floor(raw_units / step) * step
        if stepped < self._config.min_size_units:
            return 0.0
        return float(min(stepped, self._config.max_size_units))


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Outcome of a pre-trade / mark-to-market risk check."""

    trading_allowed: bool
    kill_switch_triggered: bool
    reason: str | None = None
    daily_loss_pct: float = 0.0
    drawdown_pct: float = 0.0


class RiskManager:
    """Tracks daily loss and peak-to-trough drawdown, enforcing an automatic kill-switch (FR-13)."""

    def __init__(
        self,
        initial_equity: float,
        config: RiskConfig | None = None,
        *,
        start_utc: datetime | None = None,
        state_path: Path | None = None,
    ) -> None:
        self._config = config or RiskConfig()
        self._state_path = state_path
        self._peak_equity = initial_equity
        self._day_start_equity = initial_equity
        self._current_day: date = (start_utc or datetime.now(UTC)).astimezone(UTC).date()
        self._halted = False
        self._halt_reason: str | None = None
        if self._state_path is not None and self._state_path.exists():
            self._load_state(self._state_path)

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "peak_equity": self._peak_equity,
            "day_start_equity": self._day_start_equity,
            "current_day": self._current_day.isoformat(),
            "halted": self._halted,
            "halt_reason": self._halt_reason,
        }
        tmp_path = self._state_path.with_name(f".{self._state_path.name}.{uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self._state_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _load_state(self, path: Path) -> None:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        self._peak_equity = float(raw.get("peak_equity", self._peak_equity))
        self._day_start_equity = float(raw.get("day_start_equity", self._day_start_equity))
        day_str = raw.get("current_day")
        if isinstance(day_str, str):
            self._current_day = date.fromisoformat(day_str)
        self._halted = bool(raw.get("halted", False))
        reason = raw.get("halt_reason")
        self._halt_reason = str(reason) if reason is not None else None

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str | None:
        return self._halt_reason

    @property
    def peak_equity(self) -> float:
        return self._peak_equity

    def evaluate(
        self,
        current_equity: float,
        now_utc: datetime | None = None,
    ) -> RiskDecision:
        """Evaluate current equity against daily loss and max drawdown limits."""
        now_day = (now_utc or datetime.now(UTC)).astimezone(UTC).date()
        state_changed = False
        if now_day > self._current_day:
            self._current_day = now_day
            self._day_start_equity = current_equity
            state_changed = True

        if current_equity > self._peak_equity:
            self._peak_equity = current_equity
            state_changed = True

        daily_loss_pct = (
            max(0.0, (self._day_start_equity - current_equity) / self._day_start_equity)
            if self._day_start_equity > 0.0
            else 0.0
        )
        drawdown_pct = (
            max(0.0, (self._peak_equity - current_equity) / self._peak_equity)
            if self._peak_equity > 0.0
            else 0.0
        )

        if self._halted:
            return RiskDecision(
                trading_allowed=False,
                kill_switch_triggered=False,
                reason=self._halt_reason,
                daily_loss_pct=daily_loss_pct,
                drawdown_pct=drawdown_pct,
            )

        if daily_loss_pct >= self._config.max_daily_loss_pct:
            self._halted = True
            self._halt_reason = (
                f"daily_loss_limit_exceeded:{daily_loss_pct:.2%}>="
                f"{self._config.max_daily_loss_pct:.2%}"
            )
            self._save_state()
            return RiskDecision(
                trading_allowed=False,
                kill_switch_triggered=True,
                reason=self._halt_reason,
                daily_loss_pct=daily_loss_pct,
                drawdown_pct=drawdown_pct,
            )

        if drawdown_pct >= self._config.max_drawdown_pct:
            self._halted = True
            self._halt_reason = (
                f"max_drawdown_exceeded:{drawdown_pct:.2%}>={self._config.max_drawdown_pct:.2%}"
            )
            self._save_state()
            return RiskDecision(
                trading_allowed=False,
                kill_switch_triggered=True,
                reason=self._halt_reason,
                daily_loss_pct=daily_loss_pct,
                drawdown_pct=drawdown_pct,
            )

        if state_changed:
            self._save_state()

        return RiskDecision(
            trading_allowed=True,
            kill_switch_triggered=False,
            reason=None,
            daily_loss_pct=daily_loss_pct,
            drawdown_pct=drawdown_pct,
        )

    def reset_kill_switch(self, current_equity: float, now_utc: datetime | None = None) -> None:
        """Manually reset the kill-switch after operator review."""
        self._halted = False
        self._halt_reason = None
        self._peak_equity = current_equity
        self._day_start_equity = current_equity
        self._current_day = (now_utc or datetime.now(UTC)).astimezone(UTC).date()
        self._save_state()
