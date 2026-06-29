"""Feishu / Lark (飞书) bot channel adapter.

Handles:
    - URL verification (challenge)
    - Event subscription (message received)
    - Card message sending
"""

from __future__ import annotations

import json
import time

import httpx
from loguru import logger

from src.config import settings


class FeishuAdapter:
    """Adapter for Feishu/Lark bot messaging.

    Usage in FastAPI:
        @app.post("/channels/feishu")
        async def handle_event(..., feishu: FeishuAdapter = Depends()):
            return await feishu.handle_event(...)
    """

    def __init__(self, app_id: str, app_secret: str, verification_token: str = ""):
        self.app_id = app_id
        self.app_secret = app_secret
        self.verification_token = verification_token
        self._tenant_access_token: str | None = None
        self._token_expiry: float = 0

    async def _get_access_token(self) -> str:
        """Get or refresh tenant access token."""
        if self._tenant_access_token and time.time() < self._token_expiry:
            return self._tenant_access_token

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{settings.feishu_base_url}/auth/v3/tenant_access_token/internal",
                json={"app_id": self.app_id, "app_secret": self.app_secret},
            )

        data = resp.json()
        if data.get("code") != 0:
            raise Exception(f"Failed to get Feishu token: {data}")

        self._tenant_access_token = data["tenant_access_token"]
        self._token_expiry = time.time() + data.get("expire", 7200) - 300  # 5min buffer
        logger.debug("[feishu] Refreshed tenant access token")
        return self._tenant_access_token

    def verify_challenge(self, body: dict) -> dict | None:
        """Handle Feishu URL verification challenge.

        Supports both v1 (type=url_verification) and v2 (top-level challenge) formats.
        """
        # v1: {"type": "url_verification", "token": "...", "challenge": "..."}
        if body.get("type") == "url_verification":
            token = body.get("token", "")
            challenge = body.get("challenge", "")
            if self.verification_token and token != self.verification_token:
                logger.warning("[feishu] Verification token mismatch")
                return None
            return {"challenge": challenge}

        # v2: {"challenge": "...", "token": "..."} at top level
        challenge = body.get("challenge")
        if challenge:
            token = body.get("token", "")
            if self.verification_token and token != self.verification_token:
                return None
            return {"challenge": challenge}

        return None

    async def handle_event(self, body: dict) -> dict:
        """Handle an incoming Feishu event.

        Args:
            body: Raw event JSON

        Returns:
            Response dict
        """
        # URL verification
        challenge_resp = self.verify_challenge(body)
        if challenge_resp:
            return challenge_resp

        # Event handling
        event = body.get("event", {})
        event_type = body.get("header", {}).get("event_type", "")

        if event_type == "im.message.receive_v1":
            msg_type = event.get("message", {}).get("message_type", "text")
            content_str = event.get("message", {}).get("content", "{}")
            open_id = event.get("sender", {}).get("sender_id", {}).get("open_id", "")

            content = self._parse_content(msg_type, content_str)
            logger.debug(f"[feishu] Received msg from {open_id}: {content[:100]}")

            # Return empty 200 to acknowledge, reply via send_message
            return {}

        logger.debug(f"[feishu] Unhandled event type: {event_type}")
        return {}

    def _parse_content(self, msg_type: str, content_str: str) -> str:
        """Parse the content field from Feishu message."""
        try:
            content_json = json.loads(content_str)
            if msg_type == "text":
                return content_json.get("text", "")
            return json.dumps(content_json, ensure_ascii=False)
        except json.JSONDecodeError:
            return content_str

    async def send_message(self, open_id: str, text: str, msg_type: str = "text"):
        """Send a message to a user via Feishu API."""
        token = await self._get_access_token()

        content = json.dumps({"text": text}) if msg_type == "text" else text

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{settings.feishu_base_url}/im/v1/messages",
                params={"receive_id_type": "open_id"},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={
                    "receive_id": open_id,
                    "msg_type": msg_type,
                    "content": content,
                },
            )

        data = resp.json()
        if data.get("code") != 0:
            logger.error(f"[feishu] Failed to send message: {data}")
        return data
