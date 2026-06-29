"""Conversation memory — sliding window + auto-summarization.

Two-tier memory system:
    1. Short-term: Recent N messages kept in full (sliding window)
    2. Long-term: Older messages compressed into a running summary

When the conversation exceeds the summary threshold, the oldest messages
are summarized via LLM and the summary is prepended to the context window.
"""

from __future__ import annotations

from loguru import logger

from src.config import settings
from src.llm.router import LLMConfig, LLMRouter, get_llm_router


class ConversationMemory:
    """Manages sliding window memory and auto-summarization for long conversations.

    Usage:
        memory = ConversationMemory()
        summary = await memory.summarize_old_messages(messages, existing_summary)
    """

    def __init__(self, router: LLMRouter | None = None):
        self.router = router or get_llm_router()

    async def summarize(
        self,
        messages: list[dict[str, str]],
        existing_summary: str | None = None,
    ) -> str:
        """Summarize a list of messages into a concise summary.

        Args:
            messages: Messages to summarize (oldest first)
            existing_summary: Previous summary to merge with

        Returns:
            Concise summary string (200-500 chars)
        """
        if not messages:
            return existing_summary or ""

        # Build summary prompt
        conversation_text = "\n".join(
            f"[{m['role']}]: {m['content'][:200]}" for m in messages
        )

        existing_text = ""
        if existing_summary:
            existing_text = f"\n之前对话摘要：{existing_summary}\n"

        prompt = f"""请将以下对话内容摘要为 200-500 字的简洁摘要。保留：
- 关键事件和话题
- 重要的情感互动
- 达成的共识或决定
- 未解决的问题

{existing_text}

## 新对话内容

{conversation_text}

## 摘要要求
- 200-500 字
- 中文
- 按时间顺序
- 保留关键细节但去除冗余
- 如果和之前的摘要内容有重复或冲突，以新内容为准

只输出摘要文本。"""

        try:
            resp = await self.router.chat(
                messages=[
                    {"role": "system", "content": "你是一个对话摘要系统。将对话压缩为简洁摘要。"},
                    {"role": "user", "content": prompt},
                ],
                config=LLMConfig(temperature=0.3, max_tokens=500),
            )
            return resp.text.strip()
        except Exception as e:
            logger.warning(f"[memory] Summarization failed: {e}")
            # Fallback: simple truncation summary
            return f"[对话摘要 — 共 {len(messages)} 条消息，涉及 {len(set(m.get('role') for m in messages))} 个话题]"

    async def build_context_with_summary(
        self,
        recent_messages: list[dict[str, str]],
        older_messages: list[dict[str, str]],
        existing_summary: str | None = None,
    ) -> str:
        """Build a context string with summary + recent messages.

        Args:
            recent_messages: Last N messages to keep in full
            older_messages: Older messages to summarize
            existing_summary: Previous summary to update

        Returns:
            Context string: "## 之前对话摘要\\n{summary}\\n\\n## 最近对话\\n{recent}"
        """
        # Summarize old messages
        if older_messages:
            summary = await self.summarize(older_messages, existing_summary)
        else:
            summary = existing_summary or ""

        # Build context
        parts = []
        if summary:
            parts.append(f"## 之前对话摘要\n\n{summary}")

        if recent_messages:
            recent_text = "\n".join(
                f"[{m['role']}]: {m['content']}" for m in recent_messages
            )
            parts.append(f"## 最近对话\n\n{recent_text}")

        return "\n\n".join(parts)

    def sliding_window(
        self,
        messages: list[dict[str, str]],
        max_messages: int | None = None,
        preserve_system: bool = True,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Split messages into recent (keep) and old (summarize).

        Args:
            messages: All messages (system + conversation)
            max_messages: Max messages to keep in window
            preserve_system: Keep system message in recent window

        Returns:
            (recent_messages, older_messages)
        """
        max_msgs = max_messages or settings.max_context_messages

        # Separate system messages
        system_msgs = [m for m in messages if m["role"] == "system"] if preserve_system else []
        conv_msgs = [m for m in messages if m["role"] != "system"]

        if len(conv_msgs) <= max_msgs:
            return system_msgs + conv_msgs, []

        # Split: recent N messages in window, rest in old
        recent = conv_msgs[-max_msgs:]
        old = conv_msgs[:-max_msgs]

        return system_msgs + recent, old
