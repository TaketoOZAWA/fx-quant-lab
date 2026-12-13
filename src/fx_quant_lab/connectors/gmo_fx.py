"""GMO Coin Forex (FX) Public WebSocket & REST connector (FR-01, FR-04, NFR-01, NFR-02, NFR-06)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import aiohttp
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from fx_quant_lab.config import TickValidationConfig, WebSocketConfig
from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.connectors.market_hours import compute_backoff_delay, is_fx_weekend_close
from fx_quant_lab.connectors.validator import TickValidator
from fx_quant_lab.logging import get_logger
from fx_quant_lab.models.market import OHLCBar, Tick

GMO_FX_PUBLIC_REST_URL = "https://forex-api.coin.z.com/public"
GMO_FX_PUBLIC_WS_URL = "wss://forex-api.coin.z.com/ws/public/v1"

TIMEFRAME_TO_GMO_INTERVAL: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1hour",
    "4h": "4hour",
    "8h": "8hour",
    "12h": "12hour",
    "1d": "1day",
    "1w": "1week",
    "1M": "1month",
}

YEARLY_KLINE_INTERVALS = frozenset({"4hour", "8hour", "12hour", "1day", "1week", "1month"})


class GmoFxConnector(BaseMarketDataConnector):
    """Market data connector for GMO Coin Foreign Exchange Public API."""

    def __init__(
        self,
        *,
        ws_config: WebSocketConfig | None = None,
        validation_config: TickValidationConfig | None = None,
        rest_base_url: str = GMO_FX_PUBLIC_REST_URL,
        ws_url: str = GMO_FX_PUBLIC_WS_URL,
        subscribe_interval_sec: float = 1.1,
        closed_poll_interval_sec: float = 60.0,
        rest_request_interval_sec: float = 0.25,
    ) -> None:
        self._ws_config = ws_config or WebSocketConfig()
        self._validator = TickValidator(validation_config)
        self._rest_base_url = rest_base_url.rstrip("/")
        self._ws_url = ws_url
        # GMO Coin enforces max 1 subscribe/unsubscribe request per second per IP
        self._subscribe_interval_sec = max(subscribe_interval_sec, 1.05)
        self._closed_poll_interval_sec = closed_poll_interval_sec
        self._rest_request_interval_sec = rest_request_interval_sec
        self._session: aiohttp.ClientSession | None = None
        self._closed = False
        self._logger = get_logger(__name__)

    @property
    def provider_name(self) -> str:
        return "gmo_fx"

    @property
    def validator(self) -> TickValidator:
        return self._validator

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=15.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def fetch_market_status(self) -> str:
        """Query GMO Coin `/v1/status` and return market status (OPEN, CLOSE, MAINTENANCE)."""
        session = await self._get_session()
        url = f"{self._rest_base_url}/v1/status"
        async with session.get(url) as resp:
            resp.raise_for_status()
            payload: dict[str, Any] = await resp.json()
        data = payload.get("data", {})
        return str(data.get("status", "UNKNOWN")).upper()

    @staticmethod
    def parse_ticker_message(raw_message: str | bytes, provider: str = "gmo_fx") -> Tick | None:
        """Parse a GMO Coin WebSocket ticker JSON payload into a normalized UTC Tick."""
        data: dict[str, Any] = json.loads(raw_message)
        if "bid" not in data or "ask" not in data or "symbol" not in data:
            return None

        if str(data.get("status", "OPEN")).upper() != "OPEN":
            return None

        ts_raw = str(data["timestamp"])
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(UTC)
        return Tick(
            symbol=str(data["symbol"]),
            timestamp=ts,
            bid=float(data["bid"]),
            ask=float(data["ask"]),
            provider=provider,
        )

    async def stream_ticks(self, symbols: Sequence[str]) -> AsyncIterator[Tick]:
        """Stream real-time ticks with exponential backoff and market-close awareness."""
        symbol_list = list(symbols)
        if not symbol_list:
            return

        attempt = 0
        while not self._closed:
            try:
                status = await self.fetch_market_status()
                if status != "OPEN":
                    self._logger.info(
                        "market_closed_waiting",
                        provider=self.provider_name,
                        market_status=status,
                        sleep_sec=self._closed_poll_interval_sec,
                    )
                    attempt = 0
                    await asyncio.sleep(self._closed_poll_interval_sec)
                    continue
            except Exception as exc:
                if is_fx_weekend_close():
                    self._logger.info(
                        "weekend_close_fallback_waiting",
                        provider=self.provider_name,
                        error=str(exc),
                        sleep_sec=self._closed_poll_interval_sec,
                    )
                    attempt = 0
                    await asyncio.sleep(self._closed_poll_interval_sec)
                    continue
                self._logger.warning("status_check_failed", error=str(exc))

            try:
                self._logger.info(
                    "ws_connecting",
                    url=self._ws_url,
                    symbols=symbol_list,
                    attempt=attempt,
                )
                async with websockets.connect(
                    self._ws_url,
                    ping_interval=self._ws_config.ping_interval_sec,
                    ping_timeout=self._ws_config.ping_timeout_sec,
                ) as ws:
                    attempt = 0
                    for idx, symbol in enumerate(symbol_list):
                        if idx > 0:
                            await asyncio.sleep(self._subscribe_interval_sec)
                        sub_msg = {
                            "command": "subscribe",
                            "channel": "ticker",
                            "symbol": symbol,
                        }
                        await ws.send(json.dumps(sub_msg))
                        self._logger.info("ws_subscribed", symbol=symbol, channel="ticker")

                    async for raw_msg in ws:
                        if self._closed:
                            break
                        try:
                            tick = self.parse_ticker_message(raw_msg, provider=self.provider_name)
                        except (ValueError, KeyError, json.JSONDecodeError) as exc:
                            self._logger.warning("tick_parse_failed", error=str(exc))
                            continue

                        if tick is None:
                            continue

                        is_valid, reason = self._validator.validate(tick)
                        if not is_valid:
                            self._logger.debug(
                                "tick_rejected",
                                symbol=tick.symbol,
                                reason=reason,
                                timestamp=tick.timestamp.isoformat(),
                            )
                            continue

                        yield tick

            except asyncio.CancelledError:
                self._logger.info("ws_stream_cancelled", provider=self.provider_name)
                raise
            except (ConnectionClosed, WebSocketException, OSError, TimeoutError) as exc:
                if self._closed:
                    break
                attempt += 1
                delay = compute_backoff_delay(
                    attempt,
                    initial_delay_sec=self._ws_config.reconnect_initial_delay_sec,
                    max_delay_sec=self._ws_config.reconnect_max_delay_sec,
                    backoff_factor=self._ws_config.reconnect_backoff_factor,
                )
                self._logger.warning(
                    "ws_disconnected_reconnecting",
                    provider=self.provider_name,
                    error=str(exc),
                    attempt=attempt,
                    retry_in_sec=delay,
                )
                await asyncio.sleep(delay)

    async def _fetch_kline_side(
        self,
        symbol: str,
        price_type: str,
        interval: str,
        date_param: str,
    ) -> list[dict[str, Any]]:
        session = await self._get_session()
        url = f"{self._rest_base_url}/v1/klines"
        params = {
            "symbol": symbol,
            "priceType": price_type,
            "interval": interval,
            "date": date_param,
        }
        async with session.get(url, params=params) as resp:
            if resp.status == 404:
                return []
            resp.raise_for_status()
            payload: dict[str, Any] = await resp.json()

        if payload.get("status") != 0:
            return []
        data = payload.get("data", [])
        return data if isinstance(data, list) else []

    @staticmethod
    def _date_keys_for_range(
        start_utc: datetime, end_utc: datetime, gmo_interval: str
    ) -> list[str]:
        """Generate GMO Coin `date` query values covering [start_utc, end_utc]."""
        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        if gmo_interval in YEARLY_KLINE_INTERVALS:
            return [str(year) for year in range(start.year, end.year + 1)]

        keys: list[str] = []
        cursor = (start - timedelta(days=1)).date()
        end_date = (end + timedelta(days=1)).date()
        while cursor <= end_date:
            keys.append(cursor.strftime("%Y%m%d"))
            cursor += timedelta(days=1)
        return keys

    async def fetch_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[OHLCBar]:
        """Fetch historical OHLC bars from GMO Coin REST API (BID + ASK merged to Mid)."""
        gmo_interval = TIMEFRAME_TO_GMO_INTERVAL.get(timeframe)
        if gmo_interval is None:
            supported = ", ".join(sorted(TIMEFRAME_TO_GMO_INTERVAL))
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {supported}")

        start = start_utc.astimezone(UTC)
        end = end_utc.astimezone(UTC)
        date_keys = self._date_keys_for_range(start, end, gmo_interval)

        bid_by_ts: dict[int, dict[str, Any]] = {}
        ask_by_ts: dict[int, dict[str, Any]] = {}

        for key in date_keys:
            bids = await self._fetch_kline_side(symbol, "BID", gmo_interval, key)
            await asyncio.sleep(self._rest_request_interval_sec)
            asks = await self._fetch_kline_side(symbol, "ASK", gmo_interval, key)
            await asyncio.sleep(self._rest_request_interval_sec)

            for row in bids:
                bid_by_ts[int(row["openTime"])] = row
            for row in asks:
                ask_by_ts[int(row["openTime"])] = row

        bars: list[OHLCBar] = []
        for open_ms in sorted(bid_by_ts.keys()):
            ts = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC)
            if ts < start or ts > end:
                continue

            b = bid_by_ts[open_ms]
            a = ask_by_ts.get(open_ms)

            b_open, b_high, b_low, b_close = (
                float(b["open"]),
                float(b["high"]),
                float(b["low"]),
                float(b["close"]),
            )

            if a is not None:
                a_open, a_high, a_low, a_close = (
                    float(a["open"]),
                    float(a["high"]),
                    float(a["low"]),
                    float(a["close"]),
                )
                o = (b_open + a_open) / 2.0
                h = (b_high + a_high) / 2.0
                low = (b_low + a_low) / 2.0
                c = (b_close + a_close) / 2.0
                spreads = [
                    max(0.0, a_open - b_open),
                    max(0.0, a_high - b_high),
                    max(0.0, a_low - b_low),
                    max(0.0, a_close - b_close),
                ]
                spread_mean = sum(spreads) / len(spreads)
                spread_max = max(spreads)
            else:
                o, h, low, c = b_open, b_high, b_low, b_close
                spread_mean = 0.0
                spread_max = 0.0

            h = max(h, o, c, low)
            low = min(low, o, c, h)

            bars.append(
                OHLCBar(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=ts,
                    open=o,
                    high=h,
                    low=low,
                    close=c,
                    tick_volume=0,
                    spread_mean=spread_mean,
                    spread_max=spread_max,
                )
            )

        return bars

    async def close(self) -> None:
        """Stop streaming and close the aiohttp session."""
        self._closed = True
        if self._session is not None and not self._session.closed:
            await self._session.close()
