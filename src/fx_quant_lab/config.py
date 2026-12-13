"""Application configuration loader combining YAML settings and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseModel):
    name: str = "fx-quant-lab"
    timezone_storage: Literal["UTC"] = "UTC"
    timezone_display: str = "Asia/Tokyo"


class WebSocketConfig(BaseModel):
    reconnect_initial_delay_sec: float = Field(default=1.0, gt=0)
    reconnect_max_delay_sec: float = Field(default=60.0, gt=0)
    reconnect_backoff_factor: float = Field(default=2.0, gt=1.0)
    ping_interval_sec: float = Field(default=20.0, gt=0)
    ping_timeout_sec: float = Field(default=10.0, gt=0)


class TickValidationConfig(BaseModel):
    max_spread_pips: float = Field(default=50.0, gt=0)
    max_price_jump_pct: float = Field(default=0.05, gt=0, lt=1.0)


class MarketDataConfig(BaseModel):
    provider: str = "gmo_fx"
    symbols: list[str] = Field(default_factory=lambda: ["USD_JPY", "EUR_JPY", "EUR_USD"])
    timeframes: list[str] = Field(default_factory=lambda: ["1m", "5m", "15m", "1h"])
    websocket: WebSocketConfig = Field(default_factory=WebSocketConfig)
    validation: TickValidationConfig = Field(default_factory=TickValidationConfig)


class StorageConfig(BaseModel):
    base_dir: Path = Path("data")
    ticks_dir: Path = Path("data/ticks")
    bars_dir: Path = Path("data/bars")
    duckdb_path: Path = Path("data/fx_quant_lab.duckdb")


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_output: bool = True
    log_dir: Path = Path("logs")


class RiskConfig(BaseModel):
    """Risk management and position sizing thresholds (FR-12, FR-13)."""

    risk_per_trade_pct: float = Field(default=0.01, gt=0.0, le=0.1)
    atr_window: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    max_daily_loss_pct: float = Field(default=0.03, gt=0.0, le=0.5)
    max_drawdown_pct: float = Field(default=0.10, gt=0.0, le=0.9)
    min_size_units: float = Field(default=100.0, gt=0.0)
    max_size_units: float = Field(default=100_000.0, gt=0.0)
    size_step_units: float = Field(default=100.0, gt=0.0)


class ExecutionConfig(BaseModel):
    """Execution mode and paper-trading defaults (FR-11)."""

    mode: Literal["paper", "live"] = "paper"
    initial_capital: float = Field(default=1_000_000.0, gt=0.0)
    slippage_pips: float = Field(default=0.1, ge=0.0)
    paper_fills_path: Path = Path("logs/paper_fills.jsonl")
    paper_state_path: Path = Path("logs/paper_state.json")
    risk_state_path: Path = Path("logs/risk_state.json")
    warmup_bars: int = Field(default=200, ge=0)


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    market_data: MarketDataConfig = Field(default_factory=MarketDataConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)


class EnvSecrets(BaseSettings):
    """Secret and environment-specific settings loaded from `.env` / OS env (NFR-07)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    fx_quant_env: str = "development"
    fx_quant_log_level: str | None = None
    fx_quant_config_path: Path = Path("config/settings.yaml")

    gmo_fx_api_key: SecretStr = SecretStr("")
    gmo_fx_api_secret: SecretStr = SecretStr("")
    discord_webhook_url: SecretStr = SecretStr("")
    slack_webhook_url: SecretStr = SecretStr("")


def load_settings(config_path: Path | None = None) -> tuple[Settings, EnvSecrets]:
    """Load YAML configuration and environment secrets."""
    env = EnvSecrets()
    target_path = config_path or env.fx_quant_config_path

    raw_data: dict[str, object] = {}
    if target_path.exists():
        loaded = yaml.safe_load(target_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    settings = Settings.model_validate(raw_data)
    if env.fx_quant_log_level:
        settings.logging.level = env.fx_quant_log_level

    return settings, env
