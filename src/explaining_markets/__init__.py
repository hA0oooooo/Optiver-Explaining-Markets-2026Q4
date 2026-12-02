"""Financial event prediction, scoring, and submission."""

from explaining_markets.webhook_verification import (
    WebhookVerificationError,
    verify_webhook,
)

__all__ = ["WebhookVerificationError", "verify_webhook"]
