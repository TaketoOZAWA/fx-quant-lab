"""Tests for Discord / Slack webhook notifiers and CompositeNotifier (FR-15)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

from fx_quant_lab.monitoring.notifier import BaseNotifier
from fx_quant_lab.monitoring.webhook import (
    CompositeNotifier,
    DiscordWebhookNotifier,
    SlackWebhookNotifier,
)


def _mock_session() -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=None)
    session = MagicMock()
    session.post = MagicMock(return_value=ctx)
    return session


@pytest.mark.asyncio
async def test_discord_and_slack_notifiers_post_expected_payloads() -> None:
    session = _mock_session()
    discord = DiscordWebhookNotifier(SecretStr("https://discord.example/hook"), session=session)
    await discord.send("Order Filled", "BUY USD_JPY", level="INFO")
    assert session.post.call_count == 1
    discord_payload = session.post.call_args.kwargs["json"]
    assert "embeds" in discord_payload
    assert "[INFO] Order Filled" in discord_payload["embeds"][0]["title"]

    slack = SlackWebhookNotifier(SecretStr("https://hooks.slack.example/abc"), session=session)
    await slack.send("Daily Summary", "+12,000 JPY", level="WARNING")
    assert session.post.call_count == 2
    slack_payload = session.post.call_args.kwargs["json"]
    assert "[WARNING] Daily Summary" in slack_payload["text"]


@pytest.mark.asyncio
async def test_composite_notifier_isolates_channel_failures() -> None:
    class FailingNotifier(BaseNotifier):
        async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
            raise RuntimeError("network down")

    received: list[tuple[str, str, str]] = []

    class RecordingNotifier(BaseNotifier):
        async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
            received.append((level, title, message))

    comp = CompositeNotifier([FailingNotifier(), RecordingNotifier()])
    await comp.send("Alert", "Recovered", level="CRITICAL")
    assert received == [("CRITICAL", "Alert", "Recovered")]
