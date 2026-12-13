"""GMO Coin Forex Private API live order executor (Phase 3, NFR-06, NFR-07)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

import aiohttp
from pydantic import SecretStr

from fx_quant_lab.execution.base import BaseExecutor
from fx_quant_lab.logging import get_logger
from fx_quant_lab.models.market import Signal

GMO_FX_PRIVATE_REST_URL = "https://forex-api.coin.z.com/private"


def build_gmo_auth_headers(
    *,
    api_key: SecretStr,
    api_secret: SecretStr,
    method: str,
    path: str,
    body_str: str = "",
    timestamp_ms: str | None = None,
) -> dict[str, str]:
    """Generate HMAC-SHA256 authentication headers for GMO Coin Private API (NFR-07)."""
    key = api_key.get_secret_value().strip()
    secret = api_secret.get_secret_value().strip()
    if not key or not secret:
        raise RuntimeError("GMO_FX_API_KEY and GMO_FX_API_SECRET must be configured in .env.")

    ts = timestamp_ms or str(int(time.time() * 1000))
    text = f"{ts}{method.upper()}{path}{body_str}"
    sign = hmac.new(secret.encode("ascii"), text.encode("ascii"), hashlib.sha256).hexdigest()
    return {
        "API-KEY": key,
        "API-TIMESTAMP": ts,
        "API-SIGN": sign,
        "Content-Type": "application/json",
    }


class GmoFxLiveExecutor(BaseExecutor):
    """Live execution adapter for GMO Coin Forex Private API with explicit safety lock."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        api_secret: SecretStr,
        enable_live_trading: bool = False,
        base_url: str = GMO_FX_PRIVATE_REST_URL,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._enable_live_trading = enable_live_trading
        self._base_url = base_url.rstrip("/")
        self._external_session = session
        self._owned_session: aiohttp.ClientSession | None = None
        self._logger = get_logger(__name__)

    def _assert_live_enabled(self) -> None:
        if not self._enable_live_trading:
            raise RuntimeError(
                "Live trading is locked. Set enable_live_trading=True explicitly "
                "after verification."
            )

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._external_session is not None:
            return self._external_session
        if self._owned_session is None or self._owned_session.closed:
            self._owned_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0))
        return self._owned_session

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self._assert_live_enabled()
        body_str = json.dumps(body, separators=(",", ":"))
        headers = build_gmo_auth_headers(
            api_key=self._api_key,
            api_secret=self._api_secret,
            method="POST",
            path=path,
            body_str=body_str,
        )
        session = await self._get_session()
        async with session.post(f"{self._base_url}{path}", data=body_str, headers=headers) as resp:
            resp.raise_for_status()
            payload: dict[str, Any] = await resp.json()
        if payload.get("status") != 0:
            raise RuntimeError(f"GMO Private API error on {path}: {payload.get('messages')}")
        return payload

    async def submit_signal(self, signal: Signal, size_lots: float) -> str:
        """Submit a MARKET order to GMO Coin `/v1/order`."""
        if size_lots <= 0.0:
            raise ValueError("Order size must be positive.")

        payload = await self._post(
            "/v1/order",
            {
                "symbol": signal.symbol,
                "side": signal.side.value,
                "executionType": "MARKET",
                "size": str(int(size_lots)),
            },
        )
        data = payload.get("data", [])
        order_id = str(data[0].get("orderId", "unknown")) if isinstance(data, list) and data else ""
        self._logger.info(
            "live_order_submitted",
            order_id=order_id,
            symbol=signal.symbol,
            side=signal.side.value,
            size_units=int(size_lots),
        )
        return order_id

    async def close_position(self, symbol: str, reason: str) -> None:
        """Close all open positions for a single symbol via `/v1/closeBulkOrder`."""
        await self._close_positions(reason=reason, target_symbol=symbol)

    async def close_all_positions(self, reason: str) -> None:
        """Flatten all open positions via `/v1/closeBulkOrder` (FR-13)."""
        await self._close_positions(reason=reason, target_symbol=None)

    async def _close_positions(self, *, reason: str, target_symbol: str | None) -> None:
        self._assert_live_enabled()
        self._logger.warning("live_close_positions", reason=reason, symbol=target_symbol or "ALL")
        path = "/v1/openPositions"
        headers = build_gmo_auth_headers(
            api_key=self._api_key,
            api_secret=self._api_secret,
            method="GET",
            path=path,
        )
        session = await self._get_session()
        async with session.get(f"{self._base_url}{path}", headers=headers) as resp:
            resp.raise_for_status()
            pos_payload: dict[str, Any] = await resp.json()

        rows = pos_payload.get("data", {}).get("list", [])
        totals: dict[tuple[str, str], int] = {}
        for row in rows:
            sym = str(row["symbol"])
            if target_symbol is not None and sym != target_symbol:
                continue
            close_side = "SELL" if str(row["side"]).upper() == "BUY" else "BUY"
            totals[(sym, close_side)] = totals.get((sym, close_side), 0) + int(float(row["size"]))

        for (sym, close_side), total_size in totals.items():
            await self._post(
                "/v1/closeBulkOrder",
                {
                    "symbol": sym,
                    "side": close_side,
                    "executionType": "MARKET",
                    "size": str(total_size),
                },
            )

    async def close(self) -> None:
        if self._owned_session is not None and not self._owned_session.closed:
            await self._owned_session.close()
