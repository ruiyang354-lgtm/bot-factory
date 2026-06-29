"""Channel routes — WeChat MP, Feishu, and other messaging platforms.

These routes expose the channel adapters as public HTTP endpoints
that third-party platforms can call via webhook.

v0.4: Wired to core chat pipeline — channel messages get real AI replies.
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, Response
from loguru import logger
from sqlalchemy import select

from src.bot.channels.feishu import FeishuAdapter
from src.bot.channels.wechat_mp import WeChatMPAdapter
from src.bot.chat_pipeline import process_chat_message
from src.config import settings
from src.db.database import async_session
from src.db.models import Persona as PersonaModel
from src.db.models import Tenant

router = APIRouter(prefix="/channels", tags=["Channels"])


# ── Helpers ──────────────────────────────────────────────
async def _resolve_persona_in_session(db, tenant_id: str) -> PersonaModel:
    """Resolve the first active persona for a tenant within an existing session.

    Returns persona or raises HTTPException (503).
    """
    # Find tenant
    result = await db.execute(
        select(Tenant).where(
            Tenant.tenant_id == tenant_id,
            Tenant.is_active,
        )
    )
    tenant = result.scalar_one_or_none()
    if tenant is None:
        raise HTTPException(
            status_code=503,
            detail=f"Tenant {tenant_id} not found or inactive",
        )

    # Find first active persona for this tenant
    persona_result = await db.execute(
        select(PersonaModel).where(
            PersonaModel.tenant_id == tenant.id,
            PersonaModel.is_active,
        ).order_by(PersonaModel.created_at.desc()).limit(1)
    )
    persona = persona_result.scalar_one_or_none()
    if persona is None:
        raise HTTPException(
            status_code=503,
            detail=f"No active persona found for tenant {tenant_id}",
        )

    return persona


# ── WeChat Official Account ──────────────────────────────
def _get_wechat_mp() -> WeChatMPAdapter | None:
    """Get WeChat MP adapter if token is configured."""
    token = settings.wechat_mp_token
    if not token:
        return None
    return WeChatMPAdapter(token=token)


@router.get("/wechat-mp")
async def wechat_mp_verify(
    signature: str = Query(..., description="WeChat signature"),
    timestamp: str = Query(..., description="Timestamp"),
    nonce: str = Query(..., description="Nonce"),
    echostr: str = Query(..., description="Echo string"),
):
    """WeChat Official Account server URL verification (GET).

    Called by WeChat when configuring the server URL.
    Must return the echostr parameter on successful signature verification.
    """
    mp = _get_wechat_mp()
    if mp is None:
        raise HTTPException(
            status_code=503,
            detail="WeChat MP not configured (set WECHAT_MP_TOKEN in .env)",
        )

    result = mp.verify_signature(signature, timestamp, nonce, echostr)
    if result is None:
        raise HTTPException(status_code=403, detail="Signature verification failed")

    logger.info("[wechat_mp] Server verification succeeded")
    return PlainTextResponse(content=result)


@router.post("/wechat-mp")
async def wechat_mp_message(request: Request):
    """WeChat Official Account message callback (POST).

    Receives user messages from WeChat, routes to AI persona,
    and returns the AI reply in WeChat XML format.
    """
    mp = _get_wechat_mp()
    if mp is None:
        raise HTTPException(
            status_code=503,
            detail="WeChat MP not configured (set WECHAT_MP_TOKEN in .env)",
        )

    # Read raw XML body
    body = await request.body()
    xml_text = body.decode("utf-8")
    msg = mp.parse_message(xml_text)
    logger.info(f"[wechat_mp] Received {msg.get('msg_type')} from {msg.get('from_user')}")

    # Resolve tenant + persona
    tenant_id = settings.wechat_mp_tenant_id
    if not tenant_id:
        raise HTTPException(
            status_code=503,
            detail="WeChat MP tenant not configured (set WECHAT_MP_TENANT_ID in .env)",
        )

    # Handle message types
    reply_text = ""

    if msg.get("msg_type") == "text":
        user_text = msg.get("content", "")
        if user_text:
            try:
                async with async_session() as db:
                    persona = await _resolve_persona_in_session(db, tenant_id)
                    result = await process_chat_message(
                        persona=persona,
                        message=user_text,
                        db=db,
                        tenant_id=tenant_id,
                    )
                    reply_text = result.reply
                    logger.info(
                        f"[wechat_mp] AI reply {len(reply_text)} chars "
                        f"→ conv {result.conversation_id}"
                    )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"[wechat_mp] Pipeline failed: {e}")
                reply_text = "抱歉，AI 服务暂时不可用，请稍后再试～"

    elif msg.get("msg_type") == "event":
        event = msg.get("event", "")
        if event == "subscribe":
            reply_text = (
                "欢迎关注！🌸\n\n"
                "我是茉莉，您的专属穿搭顾问。\n"
                "想找什么风格的衣服？直接告诉我就好～"
            )
        elif event == "unsubscribe":
            reply_text = ""  # No reply needed
        else:
            reply_text = f"收到事件：{event}"

    elif msg.get("msg_type") == "image":
        reply_text = "收到您的图片啦～不过我暂时还不能看图，方便的话用文字描述一下？🌸"
    else:
        reply_text = "收到您的消息，客服正在路上～"

    # Build XML reply
    if reply_text:
        reply_xml = mp.build_reply(
            to_user=msg.get("from_user", ""),
            from_user=msg.get("to_user", ""),
            content=reply_text,
        )
        return Response(content=reply_xml, media_type="application/xml")
    else:
        return Response(content="success")


# ── Feishu / Lark ────────────────────────────────────────
def _get_feishu() -> FeishuAdapter | None:
    """Get Feishu adapter if configured."""
    app_id = settings.feishu_app_id
    app_secret = settings.feishu_app_secret
    if not app_id or not app_secret:
        return None
    return FeishuAdapter(app_id=app_id, app_secret=app_secret)


@router.post("/feishu")
async def feishu_event(request: Request, background_tasks: BackgroundTasks):
    """Feishu / Lark event subscription endpoint.

    Receives message events from Feishu and returns AI-generated replies
    via the Feishu send_message API (within 3s 200 OK requirement).
    """
    feishu = _get_feishu()
    if feishu is None:
        raise HTTPException(
            status_code=503,
            detail="Feishu not configured (set FEISHU_APP_ID + FEISHU_APP_SECRET in .env)",
        )

    body = await request.json()

    # Handle URL verification challenge
    if feishu.verify_challenge(body):
        challenge = body.get("challenge", "")
        logger.info("[feishu] URL verification succeeded")
        return {"challenge": challenge}

    # Handle event
    event_type = body.get("header", {}).get("event_type", "")
    event = body.get("event", {})

    if event_type == "im.message.receive_v1":
        _msg_type = event.get("message", {}).get("message_type", "text")
        content_str = event.get("message", {}).get("content", "{}")
        open_id = event.get("sender", {}).get("sender_id", {}).get("open_id", "")

        # Parse message content (JSON string in Feishu)
        import json
        try:
            content = json.loads(content_str)
        except json.JSONDecodeError:
            content = {"text": content_str}

        user_text = content.get("text", "")

        if user_text and open_id:
            tenant_id = settings.feishu_tenant_id
            if tenant_id:
                # Process in background: resolve tenant+persona, call pipeline, send reply
                background_tasks.add_task(
                    _feishu_reply,
                    feishu=feishu,
                    tenant_id=tenant_id,
                    open_id=open_id,
                    user_text=user_text,
                )
            else:
                logger.warning("[feishu] FEISHU_TENANT_ID not configured, cannot reply")

    # Always return 200 OK within 3 seconds (Feishu requirement)
    return {"code": 0, "msg": "ok"}


async def _feishu_reply(
    feishu: FeishuAdapter,
    tenant_id: str,
    open_id: str,
    user_text: str,
):
    """Background task: resolve persona, run chat pipeline, send reply via Feishu API."""
    try:
        async with async_session() as db:
            persona = await _resolve_persona_in_session(db, tenant_id)
            result = await process_chat_message(
                persona=persona,
                message=user_text,
                db=db,
                tenant_id=tenant_id,
            )

        # Send reply via Feishu API
        resp = await feishu.send_message(open_id, result.reply)
        logger.info(
            f"[feishu] AI reply sent to {open_id}: "
            f"{len(result.reply)} chars, conv={result.conversation_id}, "
            f"feishu_resp={resp.get('code')}"
        )
    except Exception as e:
        logger.error(f"[feishu] Background reply failed: {e}")
        try:
            await feishu.send_message(open_id, "抱歉，AI 服务暂时不可用，请稍后再试～")
        except Exception:
            pass
