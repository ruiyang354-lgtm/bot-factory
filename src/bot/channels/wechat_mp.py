"""WeChat Official Account (微信公众号) channel adapter.

Handles:
    - Message verification (GET with signature check)
    - Message receiving (POST with XML body)
    - Auto-reply via persona
"""

from __future__ import annotations

import hashlib
import time
import xml.etree.ElementTree as ET

from loguru import logger


class WeChatMPAdapter:
    """Adapter for WeChat Official Account messaging.

    Usage in FastAPI:
        @app.get("/channels/wechat")
        async def verify(..., mp: WeChatMPAdapter = Depends()):
            return mp.verify_signature(...)

        @app.post("/channels/wechat")
        async def handle_message(..., mp: WeChatMPAdapter = Depends()):
            return await mp.handle_message(...)
    """

    def __init__(self, token: str):
        self.token = token

    def verify_signature(
        self,
        signature: str,
        timestamp: str,
        nonce: str,
        echostr: str,
    ) -> str | None:
        """Verify WeChat server signature. Returns echostr on success, None on failure."""
        tmp_list = sorted([self.token, timestamp, nonce])
        tmp_str = "".join(tmp_list)
        expected = hashlib.sha1(tmp_str.encode()).hexdigest()

        if expected == signature:
            return echostr
        logger.warning("[wechat_mp] Signature verification failed")
        return None

    def parse_message(self, xml_body: str) -> dict:
        """Parse incoming WeChat message XML into a dict.

        Returns:
            {msg_type, from_user, to_user, content, msg_id, create_time}
        """
        try:
            root = ET.fromstring(xml_body)
            return {
                "msg_type": root.findtext("MsgType", "text"),
                "from_user": root.findtext("FromUserName", ""),
                "to_user": root.findtext("ToUserName", ""),
                "content": root.findtext("Content", ""),
                "msg_id": root.findtext("MsgId", ""),
                "create_time": root.findtext("CreateTime", ""),
                "event": root.findtext("Event", ""),
                "event_key": root.findtext("EventKey", ""),
            }
        except ET.ParseError as e:
            logger.error(f"[wechat_mp] Failed to parse XML: {e}")
            return {"msg_type": "unknown"}

    def build_reply(self, to_user: str, from_user: str, content: str) -> str:
        """Build a WeChat text reply XML."""
        timestamp = int(time.time())
        return f"""<xml>
<ToUserName><![CDATA[{to_user}]]></ToUserName>
<FromUserName><![CDATA[{from_user}]]></FromUserName>
<CreateTime>{timestamp}</CreateTime>
<MsgType><![CDATA[text]]></MsgType>
<Content><![CDATA[{content}]]></Content>
</xml>"""
