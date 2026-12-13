"""Abstract interface for external alert notifications (FR-15)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseNotifier(ABC):
    """Webhook notifier contract (Discord / Slack / etc.)."""

    @abstractmethod
    async def send(self, title: str, message: str, *, level: str = "INFO") -> None:
        """Send an alert or summary notification."""
