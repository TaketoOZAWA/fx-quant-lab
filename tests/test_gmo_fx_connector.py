"""Tests for GmoFxConnector message parsing and historical bar merging."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from fx_quant_lab.connectors.gmo_fx import GmoFxConnector


def test_parse_ticker_message_open_and_close() -> None:
    open_msg = json.dumps(
        {
            "symbol": "USD_JPY",
            "ask": "155.102",
            "bid": "155.100",
            "timestamp": "2026-05-11T01:02:03.12345Z",
            "status": "OPEN",
        }
    )
    tick = GmoFxConnector.parse_ticker_message(open_msg)
    assert tick is not None
    assert tick.symbol == "USD_JPY"
    assert tick.bid == pytest.approx(155.100)
    assert tick.ask == pytest.approx(155.102)
    assert tick.timestamp == datetime(2026, 5, 11, 1, 2, 3, 123450, tzinfo=UTC)

    closed_msg = json.dumps(
        {
            "symbol": "USD_JPY",
            "ask": "155.102",
            "bid": "155.100",
            "timestamp": "2026-05-16T01:02:03.000Z",
            "status": "CLOSE",
        }
    )
    assert GmoFxConnector.parse_ticker_message(closed_msg) is None

    # Non-ticker frame (e.g. subscribe ack)
    assert GmoFxConnector.parse_ticker_message(json.dumps({"channel": "ticker"})) is None


@pytest.mark.asyncio
async def test_fetch_historical_bars_merges_bid_and_ask() -> None:
    connector = GmoFxConnector(rest_request_interval_sec=0.0)
    open_ms = int(datetime(2026, 5, 11, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)

    async def fake_fetch(
        symbol: str, price_type: str, interval: str, date_param: str
    ) -> list[dict[str, Any]]:
        if date_param != "20260511":
            return []
        if price_type == "BID":
            return [
                {
                    "openTime": str(open_ms),
                    "open": "150.000",
                    "high": "150.100",
                    "low": "149.900",
                    "close": "150.050",
                }
            ]
        return [
            {
                "openTime": str(open_ms),
                "open": "150.004",
                "high": "150.106",
                "low": "149.902",
                "close": "150.054",
            }
        ]

    connector._fetch_kline_side = AsyncMock(side_effect=fake_fetch)  # type: ignore[method-assign]

    bars = await connector.fetch_historical_bars(
        "USD_JPY",
        "1m",
        datetime(2026, 5, 11, 9, 59, 0, tzinfo=UTC),
        datetime(2026, 5, 11, 10, 5, 0, tzinfo=UTC),
    )
    await connector.close()

    assert len(bars) == 1
    bar = bars[0]
    assert bar.open == pytest.approx(150.002)
    assert bar.high == pytest.approx(150.103)
    assert bar.low == pytest.approx(149.901)
    assert bar.close == pytest.approx(150.052)
    assert bar.spread_mean == pytest.approx(0.004)
    assert bar.spread_max == pytest.approx(0.006)
