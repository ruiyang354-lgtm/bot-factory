"""Core chat pipeline — reusable across HTTP API and channel adapters.

Encapsulates the full message→reply flow without HTTP-layer concerns
(auth, rate-limit, streaming response construction).

Performance target: pre-LLM pipeline < 80ms for 秒答 experience.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.bot.context import build_fast_prompt, build_system_prompt
from src.bot.memory import ConversationMemory
from src.bot.rag import search_knowledge_base
from src.bot.safety import moderate_message
from src.db.models import (
    Conversation as ConversationModel,
)
from src.db.models import (
    Correction as CorrectionModel,
)
from src.db.models import (
    Message as MessageModel,
)
from src.db.models import (
    Persona as PersonaModel,
)
from src.llm.router import get_llm_router

# ── Thresholds ────────────────────────────────────────
MAX_HISTORY_FETCH = 100
SUMMARY_THRESHOLD = 20
KEEP_RECENT = 20


@dataclass
class PipelineResult:
    """Result from a chat pipeline invocation."""
    reply: str
    conversation_id: str
    tokens_used: int | None = None


@dataclass
class ChatContext:
    """Prepared chat context — ready for LLM invocation.

    Built by prepare_chat() after running the full pre-LLM pipeline.
    The caller handles LLM invocation and saving the assistant reply.
    """
    conversation: ConversationModel
    llm_messages: list[dict[str, str]]
    persona: PersonaModel


async def _get_recent_messages(
    conversation_id: int, db: AsyncSession, limit: int = MAX_HISTORY_FETCH
) -> list[dict]:
    """Get recent messages for context window, in chronological order."""
    result = await db.execute(
        select(MessageModel)
        .where(MessageModel.conversation_id == conversation_id)
        .order_by(MessageModel.created_at.desc())
        .limit(limit)
    )
    messages = result.scalars().all()
    return [
        {"role": m.role, "content": m.content}
        for m in reversed(messages)
    ]


async def prepare_chat(
    persona: PersonaModel,
    message: str,
    db: AsyncSession,
    *,
    conversation_id: str | None = None,
    image: str | None = None,
) -> ChatContext:
    """Execute pre-LLM pipeline steps and return prepared context.

    Handles:
      - Find or create conversation
      - Save user message (with optional image analysis)
      - Load corrections
      - RAG knowledge search
      - Build system prompt
      - Memory management (sliding window + summarization)
      - Build final llm_messages list
      - Commit to DB

    The caller is responsible for:
      - Content safety/moderate (already done upstream)
      - Actual LLM invocation
      - Saving the assistant response
      - Streaming orchestration (if applicable)
    """
    t0 = time.perf_counter()

    # ── Find or create conversation ───────────────────────
    conversation = None
    if conversation_id:
        conv_result = await db.execute(
            select(ConversationModel).where(
                ConversationModel.conversation_id == conversation_id,
                ConversationModel.tenant_id == persona.tenant_id,
            )
        )
        conversation = conv_result.scalar_one_or_none()

    if conversation is None:
        conversation = ConversationModel(
            tenant_id=persona.tenant_id,
            persona_id=persona.id,
            title=message[:50] if len(message) > 50 else message,
        )
        db.add(conversation)
        await db.flush()

    t_conv = time.perf_counter()

    # ── Save user message ──────────────────────────────────
    user_content = message

    if image:
        try:
            from src.llm.router import analyze_image
            image_description = await analyze_image(
                image,
                prompt=f"用户发送了一张图片，请用中文详细描述图片内容。用户说「{message[:100]}」",
            )
            user_content = (
                f"[用户发送了一张图片]\n"
                f"[图片描述: {image_description}]\n\n"
                f"用户消息: {message}"
            )
        except Exception as e:
            logger.warning(f"[pipeline] Image analysis failed (non-fatal): {e}")
            user_content = f"[用户发送了一张图片]\n\n用户消息: {message}"

    user_msg = MessageModel(
        conversation_id=conversation.id,
        role="user",
        content=user_content,
    )
    db.add(user_msg)
    await db.flush()

    t_save = time.perf_counter()

    # ── Corrections ────────────────────────────────────────
    corr_result = await db.execute(
        select(CorrectionModel).where(CorrectionModel.persona_id == persona.id)
    )
    corrections = corr_result.scalars().all()
    corrections_list = None
    if corrections:
        corrections_list = [
            {
                "scene": c.scene,
                "wrong_behavior": c.wrong_behavior,
                "correct_behavior": c.correct_behavior,
            }
            for c in corrections
        ]
        logger.info(f"[pipeline] Loaded {len(corrections_list)} corrections for {persona.name}")

    t_corr = time.perf_counter()

    # ── RAG ────────────────────────────────────────────────
    rag_context = None
    try:
        rag_result = await search_knowledge_base(
            query=message,
            persona_id=persona.persona_id,
        )
        if rag_result:
            rag_context = rag_result
            logger.info(f"[pipeline] RAG retrieved {len(rag_result)} chars of context")
    except Exception as e:
        logger.warning(f"[pipeline] RAG search failed (non-fatal): {e}")

    t_rag = time.perf_counter()

    # ── Build system prompt ────────────────────────────────
    # Use fast prompt for new conversations (秒答 <1s), full prompt for existing
    is_new = conversation_id is None
    if is_new:
        system_prompt = build_fast_prompt(persona)
        logger.debug(f"[pipeline] Using FAST prompt ({len(system_prompt)} chars)")
    else:
        system_prompt = build_system_prompt(
            persona,
            corrections=corrections_list,
            rag_context=rag_context,
        )

    t_prompt = time.perf_counter()

    # ── Get history + memory management ────────────────────
    history = await _get_recent_messages(conversation.id, db)

    if len(history) > SUMMARY_THRESHOLD:
        recent_msgs = history[-KEEP_RECENT:]
        older_msgs = history[:-KEEP_RECENT]
        memory_summary = None

        try:
            memory = ConversationMemory()
            memory_summary = await memory.summarize(older_msgs, conversation.summary)
            conversation.summary = memory_summary
            logger.info(
                f"[pipeline] Summarized {len(older_msgs)} older msgs → "
                f"{len(memory_summary)} chars for conv {conversation.conversation_id}"
            )
        except Exception as e:
            logger.warning(f"[pipeline] Summarization failed (non-fatal): {e}")
            memory_summary = conversation.summary

        llm_messages = [{"role": "system", "content": system_prompt}]
        if memory_summary:
            llm_messages.append({
                "role": "system",
                "content": f"## 之前对话摘要\n\n{memory_summary}",
            })
        llm_messages.extend(recent_msgs)
    else:
        llm_messages = [{"role": "system", "content": system_prompt}]
        llm_messages.extend(history)

    t_mem = time.perf_counter()

    # ── Commit before LLM call (release DB lock) ───────────
    await db.commit()

    total_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        f"[pipeline] prepare_chat done in {total_ms:.0f}ms "
        f"(conv={(t_conv-t0)*1000:.0f}ms "
        f"save={(t_save-t_conv)*1000:.0f}ms "
        f"corr={(t_corr-t_save)*1000:.0f}ms "
        f"rag={(t_rag-t_corr)*1000:.0f}ms "
        f"prompt={(t_prompt-t_rag)*1000:.0f}ms "
        f"mem+commit={(time.perf_counter()-t_prompt)*1000:.0f}ms)"
    )

    return ChatContext(
        conversation=conversation,
        llm_messages=llm_messages,
        persona=persona,
    )


async def process_chat_message(
    persona: PersonaModel,
    message: str,
    db: AsyncSession,
    *,
    conversation_id: str | None = None,
    image: str | None = None,
    tenant_id: str = "",
) -> PipelineResult:
    """Process a chat message through the full pipeline.

    Args:
        persona: The target persona ORM model instance.
        message: User's text message.
        db: Async database session.
        conversation_id: Existing conversation_id string (creates new if None).
        image: Optional base64-encoded image for vision chat.
        tenant_id: Tenant identifier (for safety logging).

    Returns:
        PipelineResult with reply, conversation_id, and tokens_used.
    """

    # ── ⓪ Content Safety ─────────────────────────────────
    safety_result = await moderate_message(
        message,
        tenant_id=tenant_id,
        persona_id=persona.persona_id,
    )
    if not safety_result.is_safe:
        return PipelineResult(
            reply=f"（消息被拦截：{safety_result.blocked_reason}）",
            conversation_id=conversation_id or "",
            tokens_used=0,
        )

    # ── Shared pre-LLM pipeline ────────────────────────────
    ctx = await prepare_chat(
        persona=persona, message=message, db=db,
        conversation_id=conversation_id, image=image,
    )

    # ── Call LLM ───────────────────────────────────────────
    try:
        router = get_llm_router()
        llm_resp = await router.chat(ctx.llm_messages)
        reply = llm_resp.text
        tokens_used = (
            llm_resp.usage.get("input_tokens", 0)
            + llm_resp.usage.get("output_tokens", 0)
        )
    except Exception as e:
        logger.warning(f"[pipeline] LLM call failed: {e}")
        reply = f"（抱歉，AI 暂时不可用：{e}。请稍后再试。）"
        tokens_used = 0

    # ── Save assistant reply ───────────────────────────────
    assistant_msg = MessageModel(
        conversation_id=ctx.conversation.id,
        role="assistant",
        content=reply,
        tokens_used=tokens_used,
    )
    db.add(assistant_msg)
    await db.commit()

    return PipelineResult(
        reply=reply,
        conversation_id=ctx.conversation.conversation_id,
        tokens_used=tokens_used,
    )
