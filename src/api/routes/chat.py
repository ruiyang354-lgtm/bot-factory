"""Chat endpoints — streaming conversation with AI personas.

v0.3: RAG + memory + corrections + content safety + image support.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import check_rate_limit, get_current_tenant, get_persona_or_404
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationListItem,
)
from src.bot.chat_pipeline import prepare_chat
from src.bot.safety import check_message_cooldown, moderate_message
from src.db.database import get_db
from src.db.models import (
    Conversation as ConversationModel,
)
from src.db.models import (
    Message as MessageModel,
)
from src.db.models import (
    Tenant,
)
from src.llm.router import get_llm_router
from src.llm.stream import _sse_event, stream_completion

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/{persona_id}")
async def chat(
    persona_id: str,
    req: ChatRequest,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    _rate_limit: None = Depends(check_rate_limit),
):
    """Send a message to a persona and get a reply.

    When stream=true (default), returns SSE streaming response.
    When stream=false, returns the complete reply as JSON.

    Supports optional image (base64) for vision-enabled chat.
    """
    # ── ⓪ Content Safety ─────────────────────────────────
    safety_result = await moderate_message(
        req.message,
        tenant_id=tenant.tenant_id,
        persona_id=persona_id,
    )
    if not safety_result.is_safe:
        raise HTTPException(
            status_code=422,
            detail=f"消息被拦截: {safety_result.blocked_reason}",
        )

    # ── Cooldown check (per-tenant+conversation) ──────────
    cooldown_key = f"{tenant.tenant_id}:{req.conversation_id or 'new'}"
    cooldown_err = check_message_cooldown(cooldown_key)
    if cooldown_err:
        raise HTTPException(status_code=429, detail=cooldown_err)

    # ── Validate persona ──────────────────────────────────
    persona = await get_persona_or_404(persona_id, db, tenant.id, require_active=True)

    # ── Shared pre-LLM pipeline ────────────────────────────
    ctx = await prepare_chat(
        persona=persona, message=req.message, db=db,
        conversation_id=req.conversation_id, image=req.image,
    )

    # ── Streaming response ──────────────────────────────────
    if req.stream:
        async def event_generator():
            full_reply = []

            async for chunk in stream_completion(ctx.llm_messages):
                # Intercept [DONE] — send it last, after meta+conversation_id
                if chunk.strip() == "data: [DONE]":
                    logger.info(
                        f"[STREAM] Intercepted [DONE], will send after meta "
                        f"with conv_id={ctx.conversation.conversation_id}"
                    )
                    continue
                yield chunk
                # Collect full reply from SSE data
                if chunk.startswith("data: ") and '"content"' in chunk:
                    try:
                        import json
                        d = json.loads(chunk[6:].strip())
                        if d.get("type") == "token":
                            full_reply.append(d.get("content", ""))
                    except Exception:
                        pass

            # Save assistant message after streaming completes
            reply_text = "".join(full_reply)
            if reply_text:
                # Estimate tokens: ~1 token per char for Chinese, ~0.75 for English
                est_output = len(reply_text)
                est_input = sum(len(m["content"]) for m in ctx.llm_messages)
                est_total = est_input + est_output

                from src.db.database import async_session
                async with async_session() as save_session:
                    save_msg = MessageModel(
                        conversation_id=ctx.conversation.id,
                        role="assistant",
                        content=reply_text,
                        tokens_used=est_total,
                    )
                    save_session.add(save_msg)
                    await save_session.commit()

            # Send conversation_id THEN [DONE]
            yield _sse_event({"type": "meta", "conversation_id": ctx.conversation.conversation_id})
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # ── Non-streaming response ──────────────────────────────
    try:
        router = get_llm_router()
        llm_resp = await router.chat(ctx.llm_messages)
        reply = llm_resp.text
        tokens_used = (
            llm_resp.usage.get("input_tokens", 0)
            + llm_resp.usage.get("output_tokens", 0)
        )
    except Exception as e:
        logger.warning(f"LLM call failed: {e}")
        reply = f"（抱歉，LLM 调用失败：{e}。请检查 .env 中的 API Key 配置。）"
        tokens_used = None
        # Create a minimal response object for the return below
        from types import SimpleNamespace
        llm_resp = SimpleNamespace(text=reply, usage={})

    # Save assistant message
    assistant_msg = MessageModel(
        conversation_id=ctx.conversation.id,
        role="assistant",
        content=reply,
        tokens_used=tokens_used,
    )
    db.add(assistant_msg)

    return ChatResponse(
        conversation_id=ctx.conversation.conversation_id,
        persona_id=persona.persona_id,
        reply=llm_resp.text,
        tokens_used=assistant_msg.tokens_used,
    )


@router.get("/{persona_id}/history", response_model=list[ConversationListItem])
async def list_conversations(
    persona_id: str,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    limit: int = 20,
):
    """List conversation history for a persona."""
    persona = await get_persona_or_404(persona_id, db, tenant.id)

    # Get conversations with message counts
    from sqlalchemy import func as sa_func
    conv_result = await db.execute(
        select(ConversationModel, sa_func.count(MessageModel.id).label("msg_count"))
        .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
        .where(ConversationModel.persona_id == persona.id)
        .group_by(ConversationModel.id)
        .order_by(ConversationModel.updated_at.desc())
        .limit(limit)
    )
    rows = conv_result.all()

    return [
        ConversationListItem(
            conversation_id=conv.conversation_id,
            persona_id=persona.persona_id,
            persona_name=persona.name,
            title=conv.title,
            message_count=msg_count,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )
        for conv, msg_count in rows
    ]


@router.get("/{persona_id}/history/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    persona_id: str,
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Get a single conversation with all messages."""
    result = await db.execute(
        select(ConversationModel).where(
            ConversationModel.conversation_id == conversation_id,
            ConversationModel.tenant_id == tenant.id,
        )
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    msgs_result = await db.execute(
        select(MessageModel)
        .where(MessageModel.conversation_id == conversation.id)
        .order_by(MessageModel.created_at)
    )
    messages = msgs_result.scalars().all()

    return ConversationDetail(
        conversation_id=conversation.conversation_id,
        persona_id=persona_id,
        title=conversation.title,
        messages=[
            {"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()}
            for m in messages
        ],
        created_at=conversation.created_at,
    )
