"""Conversation session manager — create, restore, and manage chat sessions.

Handles:
    - Session lifecycle (create / restore / end)
    - Message history with sliding window
    - Token budget tracking
    - Title auto-generation from first message
"""

from __future__ import annotations

from datetime import UTC, datetime

from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db.models import (
    Conversation as ConversationModel,
)
from src.db.models import (
    Message as MessageModel,
)
from src.db.models import (
    Persona as PersonaModel,
)


class ConversationSession:
    """Manages a single conversation session.

    Usage:
        session = ConversationSession(db_session, persona, conversation_id="conv_xxx")
        messages = await session.get_context_messages()
        await session.add_message("user", "Hello!")
        await session.add_message("assistant", "Hi there!")
    """

    def __init__(
        self,
        db: AsyncSession,
        persona: PersonaModel,
        conversation: ConversationModel | None = None,
    ):
        self.db = db
        self.persona = persona
        self.conversation = conversation
        self._messages: list[MessageModel] = []
        self._token_count: int = 0

    @classmethod
    async def create(
        cls,
        db: AsyncSession,
        persona: PersonaModel,
        tenant_id: int,
        title: str | None = None,
    ) -> ConversationSession:
        """Create a new conversation session."""
        conversation = ConversationModel(
            tenant_id=tenant_id,
            persona_id=persona.id,
            title=title or "New Chat",
        )
        db.add(conversation)
        await db.flush()
        logger.debug(f"Created conversation {conversation.conversation_id}")
        return cls(db, persona, conversation)

    @classmethod
    async def restore(
        cls,
        db: AsyncSession,
        persona: PersonaModel,
        conversation_id: str,
    ) -> ConversationSession | None:
        """Restore an existing conversation session."""
        result = await db.execute(
            select(ConversationModel).where(
                ConversationModel.conversation_id == conversation_id,
                ConversationModel.persona_id == persona.id,
            )
        )
        conversation = result.scalar_one_or_none()
        if conversation is None:
            return None
        return cls(db, persona, conversation)

    @property
    def conversation_id(self) -> str:
        return self.conversation.conversation_id if self.conversation else ""

    async def get_context_messages(
        self,
        max_messages: int | None = None,
        include_summary: bool = True,
    ) -> list[dict[str, str]]:
        """Get messages formatted for LLM context window.

        Returns messages in chronological order, with optional summary
        for older messages beyond the sliding window.
        """
        max_messages = max_messages or settings.max_context_messages

        # Load messages from DB if not cached
        if not self._messages:
            result = await self.db.execute(
                select(MessageModel)
                .where(MessageModel.conversation_id == self.conversation.id)
                .order_by(MessageModel.created_at.desc())
                .limit(max_messages)
            )
            self._messages = list(reversed(result.scalars().all()))

        messages = []
        for msg in self._messages:
            messages.append({"role": msg.role, "content": msg.content})

        return messages

    async def add_message(self, role: str, content: str, tokens_used: int | None = None):
        """Add a message to the conversation and persist to DB."""
        msg = MessageModel(
            conversation_id=self.conversation.id,
            role=role,
            content=content,
            tokens_used=tokens_used,
        )
        self.db.add(msg)
        self._messages.append(msg)

        # Auto-generate title from first user message
        if role == "user" and (not self.conversation.title or self.conversation.title == "New Chat"):
            self.conversation.title = content[:50] if len(content) > 50 else content

        # Update conversation timestamp
        self.conversation.updated_at = datetime.now(UTC)

        await self.db.flush()

    async def get_message_count(self) -> int:
        """Get total message count for this conversation."""
        result = await self.db.execute(
            select(func.count()).select_from(MessageModel).where(
                MessageModel.conversation_id == self.conversation.id
            )
        )
        return result.scalar() or 0

    async def should_summarize(self) -> bool:
        """Check if the conversation should be summarized (exceeds threshold)."""
        count = await self.get_message_count()
        return count >= settings.conversation_summary_threshold
