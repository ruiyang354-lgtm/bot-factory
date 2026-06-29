"""Tests for conversation memory — sliding window + auto-summarization."""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.bot.memory import ConversationMemory
from src.llm.router import LLMResponse, LLMProvider


class TestSlidingWindow:
    """Sliding window message splitting."""

    def test_small_conversation_no_split(self):
        memory = ConversationMemory()
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        recent, old = memory.sliding_window(messages, max_messages=10)
        assert len(recent) == 2
        assert len(old) == 0

    def test_long_conversation_splits(self):
        memory = ConversationMemory()
        messages = [{"role": "user", "content": f"msg{i}"} for i in range(50)]
        recent, old = memory.sliding_window(messages, max_messages=10)
        assert len(recent) == 10
        assert len(old) == 40
        # Recent should be the last 10
        assert recent[0]["content"] == "msg40"
        assert recent[-1]["content"] == "msg49"

    def test_preserves_system_messages(self):
        memory = ConversationMemory()
        messages = [
            {"role": "system", "content": "You are a bot."},
            {"role": "user", "content": "msg1"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "msg2"},
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "msg3"},
        ]
        recent, old = memory.sliding_window(messages, max_messages=2)
        # system msg should be preserved in recent
        assert recent[0]["role"] == "system"
        assert len(recent) == 3  # system + 2 recent conv messages

    def test_no_preserve_system(self):
        memory = ConversationMemory()
        messages = [
            {"role": "system", "content": "You are a bot."},
            {"role": "user", "content": "msg1"},
            {"role": "user", "content": "msg2"},
            {"role": "user", "content": "msg3"},
        ]
        recent, old = memory.sliding_window(messages, max_messages=2, preserve_system=False)
        assert recent[0]["role"] != "system"
        assert len(recent) == 2

    def test_exact_threshold_no_split(self):
        memory = ConversationMemory()
        messages = [{"role": "user", "content": f"m{i}"} for i in range(5)]
        recent, old = memory.sliding_window(messages, max_messages=5)
        assert len(recent) == 5
        assert len(old) == 0

    def test_empty_messages(self):
        memory = ConversationMemory()
        recent, old = memory.sliding_window([])
        assert recent == []
        assert old == []


class TestSummarize:
    """Summarization functionality."""

    @pytest.mark.asyncio
    async def test_summarize_empty_messages(self):
        memory = ConversationMemory()
        result = await memory.summarize([])
        assert result == ""

    @pytest.mark.asyncio
    async def test_summarize_returns_existing_on_empty(self):
        memory = ConversationMemory()
        result = await memory.summarize([], existing_summary="previous summary")
        assert result == "previous summary"

    @pytest.mark.asyncio
    async def test_summarize_with_llm(self):
        """Test summarization with a mocked LLM router."""
        mock_router = MagicMock()
        mock_router.chat = AsyncMock(return_value=LLMResponse(
            text="摘要内容：用户讨论了天气和旅行计划。",
            provider=LLMProvider.CLAUDE,
            model="claude-test",
        ))

        memory = ConversationMemory(router=mock_router)
        messages = [
            {"role": "user", "content": "今天天气真好"},
            {"role": "assistant", "content": "是的，适合出去玩"},
            {"role": "user", "content": "去哪玩呢"},
        ]

        result = await memory.summarize(messages)
        assert "天气" in result
        mock_router.chat.assert_called_once()

    @pytest.mark.asyncio
    async def test_summarize_merges_existing(self):
        mock_router = MagicMock()
        mock_router.chat = AsyncMock(return_value=LLMResponse(
            text="更新摘要：美食推荐+旅行计划。",
            provider=LLMProvider.CLAUDE,
            model="claude-test",
        ))

        memory = ConversationMemory(router=mock_router)
        messages = [{"role": "user", "content": "推荐几家餐厅"}]

        result = await memory.summarize(messages, existing_summary="之前讨论了天气")
        assert "美食" in result
        mock_router.chat.assert_called_once()

    @pytest.mark.asyncio
    async def test_summarize_llm_failure_fallback(self):
        """When LLM fails, fallback returns a basic summary."""
        mock_router = MagicMock()
        mock_router.chat = AsyncMock(side_effect=Exception("LLM timeout"))

        memory = ConversationMemory(router=mock_router)
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]

        result = await memory.summarize(messages)
        # Should have a fallback summary
        assert len(result) > 0
        assert "条消息" in result  # Fallback format: "共 N 条消息..."


class TestBuildContextWithSummary:
    """Context building with summary."""

    @pytest.mark.asyncio
    async def test_build_with_summary_and_recent(self):
        mock_router = MagicMock()
        mock_router.chat = AsyncMock(return_value=LLMResponse(
            text="之前的对话摘要。",
            provider=LLMProvider.CLAUDE,
            model="claude-test",
        ))

        memory = ConversationMemory(router=mock_router)
        older = [{"role": "user", "content": "old msg"}, {"role": "assistant", "content": "old reply"}]
        recent = [{"role": "user", "content": "new msg"}, {"role": "assistant", "content": "new reply"}]

        result = await memory.build_context_with_summary(recent, older)

        assert "对话摘要" in result
        assert "new msg" in result
        assert "old msg" not in result  # Old content is summarized, not in full

    @pytest.mark.asyncio
    async def test_build_no_older_messages(self):
        memory = ConversationMemory()
        recent = [{"role": "user", "content": "hello"}]

        result = await memory.build_context_with_summary(recent, [], existing_summary="之前摘要")

        assert "之前摘要" in result
        assert "hello" in result

    @pytest.mark.asyncio
    async def test_build_empty_all(self):
        memory = ConversationMemory()
        result = await memory.build_context_with_summary([], [])
        assert result == ""
