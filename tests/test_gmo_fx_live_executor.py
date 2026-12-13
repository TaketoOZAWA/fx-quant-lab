"""Tests for GmoFxLiveExecutor HMAC auth, safety lock, and mocked REST calls (NFR-06, NFR-07)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

from fx_quant_lab.execution.gmo_fx_live import GmoFxLiveExecutor, build_gmo_auth_headers
from fx_quant_lab.models.market import OrderSide, Signal


def test_build_gmo_auth_headers_hmac_signature_and_missing_key_error() -> None:
    headers = build_gmo_auth_headers(
        api_key=SecretStr("test_key"),
        api_secret=SecretStr("test_secret"),
        method="POST",
        path="/v1/order",
        body_str='{"symbol":"USD_JPY"}',
        timestamp_ms="1700000000000",
    )
    assert headers["API-KEY"] == "test_key"
    assert headers["API-TIMESTAMP"] == "1700000000000"
    assert len(headers["API-SIGN"]) == 64

    with pytest.raises(RuntimeError, match="GMO_FX_API_KEY"):
        build_gmo_auth_headers(
            api_key=SecretStr(""),
            api_secret=SecretStr(""),
            method="GET",
            path="/v1/openPositions",
        )


@pytest.mark.asyncio
async def test_live_executor_blocks_when_locked_and_submits_when_unlocked() -> None:
    sig = Signal(
        symbol="USD_JPY",
        timestamp=datetime(2026, 5, 11, 10, 0, tzinfo=UTC),
        side=OrderSide.BUY,
        strategy_name="ma_cross",
    )

    locked = GmoFxLiveExecutor(
        api_key=SecretStr("k"),
        api_secret=SecretStr("s"),
        enable_live_trading=False,
    )
    with pytest.raises(RuntimeError, match="Live trading is locked"):
        await locked.submit_signal(sig, 10_000.0)

    # Mock aiohttp session for unlocked live order submission
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = AsyncMock(return_value={"status": 0, "data": [{"orderId": 987654}]})

    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    ctx.__aexit__ = AsyncMock(return_value=None)

    session = MagicMock()
    session.post = MagicMock(return_value=ctx)

    unlocked = GmoFxLiveExecutor(
        api_key=SecretStr("k"),
        api_secret=SecretStr("s"),
        enable_live_trading=True,
        session=session,
    )
    order_id = await unlocked.submit_signal(sig, 10_000.0)
    assert order_id == "987654"
    session.post.assert_called_once()
    call_kwargs: dict[str, Any] = session.post.call_args.kwargs
    assert "API-SIGN" in call_kwargs["headers"]
