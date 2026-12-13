"""Webhook notifiers for Discord and Slack (FR-15, NFR-07)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import aiohttp
from pydantic import SecretStr

from fx_quant_lab.logging import get_logger
from fx_quant_lab.monitoring.notifier import BaseNotifier

_DISCORD_COLORS: dict[str, int] = {
    "INFO": 0x3498DB,
    "WARNING": 0xF39C12,
    "ERROR": 0xE74C3C,
    "CRITICAL": 0x992D22,
}


class LogOnlyNotifier(BaseNotifier):
    """Fallback notifier that writes alerts only to structured logs."""

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        self._logger.info("notification", level=level.upper(), title=title, message=message)


class DiscordWebhookNotifier(BaseNotifier):
    """Sends structured embed alerts to a Discord Webhook URL."""

    def __init__(
        self,
        webhook_url: SecretStr,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._webhook_url = webhook_url
        self._external_session = session
        self._logger = get_logger(__name__)

    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        url = self._webhook_url.get_secret_value().strip()
        if not url:
            return

        lvl = level.upper()
        payload = {
            "embeds": [
                {
                    "title": f"[{lvl}] {title}",
                    "description": message,
                    "color": _DISCORD_COLORS.get(lvl, 0x3498DB),
                }
            ]
        }
        await self._post_json(url, payload)

    async def _post_json(self, url: str, payload: Mapping[str, object]) -> None:
        if self._external_session is not None:
            async with self._external_session.post(url, json=payload) as resp:
                resp.raise_for_status()
            return

        timeout = aiohttp.ClientTimeout(total=10.0)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(url, json=payload) as resp,
        ):
            resp.raise_for_status()


class SlackWebhookNotifier(BaseNotifier):
    """Sends formatted alerts to a Slack Incoming Webhook URL."""

    def __init__(
        self,
        webhook_url: SecretStr,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._webhook_url = webhook_url
        self._external_session = session
        self._logger = get_logger(__name__)

    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        url = self._webhook_url.get_secret_value().strip()
        if not url:
            return

        payload = {"text": f"*[{level.upper()}] {title}*\n{message}"}
        if self._external_session is not None:
            async with self._external_session.post(url, json=payload) as resp:
                resp.raise_for_status()
            return

        timeout = aiohttp.ClientTimeout(total=10.0)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(url, json=payload) as resp,
        ):
            resp.raise_for_status()


class CompositeNotifier(BaseNotifier):
    """Fan-out notifier delivering alerts to multiple channels resiliently."""

    def __init__(self, notifiers: Sequence[BaseNotifier]) -> None:
        self._notifiers = list(notifiers)
        self._logger = get_logger(__name__)

    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        for notifier in self._notifiers:
            try:
                await notifier.send(title, message, level=level)
            except Exception as exc:
                # Never expose webhook URLs in error logs (NFR-07)
                self._logger.warning(
                    "notification_delivery_failed",
                    notifier=type(notifier).__name__,
                    error=type(exc).__name__,
                )
