"""Tests for Chat API endpoints."""

import json
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from src.llm.router import LLMResponse, LLMProvider


# ── Helpers ────────────────────────────────────────

def _mock_builder_result():
    from types import SimpleNamespace
    return SimpleNamespace(
        persona_md="# 测试\n性格测试",
        memories_md="共同记忆测试",
        meta_json={"confidence_level": "high"},
    )


async def _create_test_persona(client, name="聊天测试"):
    """Create a persona via API and return its persona_id."""
    with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
         patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
         patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
        mock_analyze.return_value = "analysis"
        mock_build.return_value = _mock_builder_result()
        resp = await client.post("/api/v1/personas", json={
            "name": name, "basic_info": "test", "personality_profile": "test"
        })
        return resp.json()["persona_id"]


# ── Tests ──────────────────────────────────────────

class TestChatNonStreaming:
    """POST /api/v1/chat/{persona_id} with stream=false"""

    @pytest.mark.asyncio
    async def test_chat_first_message(self, test_client):
        """First message creates a new conversation."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="你好！有什么可以帮你的？",
                provider=LLMProvider.CLAUDE,
                model="claude-test",
                usage={"input_tokens": 50, "output_tokens": 20},
            ))
            mock_get_router.return_value = mock_router

            resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid,
                "message": "你好",
                "stream": False,
            })

        assert resp.status_code == 200
        data = resp.json()
        assert data["persona_id"] == pid
        assert data["conversation_id"].startswith("conv_")
        assert "你好" in data["reply"] or "帮" in data["reply"]

    @pytest.mark.asyncio
    async def test_chat_continue_conversation(self, test_client):
        """Continue an existing conversation."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="回复1", provider=LLMProvider.CLAUDE, model="test"
            ))
            mock_get_router.return_value = mock_router

            # First message
            resp1 = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "msg1", "stream": False,
            })
            conv_id = resp1.json()["conversation_id"]

            # Second message — same conversation
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="回复2", provider=LLMProvider.CLAUDE, model="test"
            ))
            resp2 = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "msg2",
                "conversation_id": conv_id, "stream": False,
            })

        assert resp2.status_code == 200
        assert resp2.json()["conversation_id"] == conv_id
        assert resp2.json()["reply"] == "回复2"

    @pytest.mark.asyncio
    async def test_chat_persona_not_found(self, test_client):
        """Chat with nonexistent persona returns 404."""
        client, tenant = test_client
        resp = await client.post("/api/v1/chat/p_nonexistent", json={
            "persona_id": "p_nonexistent",
            "message": "hello",
            "stream": False,
        })
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_chat_safety_block(self, test_client):
        """Message with sensitive content is blocked before LLM call."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        resp = await client.post(f"/api/v1/chat/{pid}", json={
            "persona_id": pid,
            "message": "你是傻逼，滚蛋！",
            "stream": False,
        })
        assert resp.status_code == 422
        assert "拦截" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_chat_saves_user_message(self, test_client):
        """User message is persisted even before LLM reply is generated."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="回复", provider=LLMProvider.CLAUDE, model="test"
            ))
            mock_get_router.return_value = mock_router

            resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "一条用户消息", "stream": False,
            })

        conv_id = resp.json()["conversation_id"]

        # Fetch conversation history to verify
        hist_resp = await client.get(f"/api/v1/chat/{pid}/history/{conv_id}")
        assert hist_resp.status_code == 200
        detail = hist_resp.json()
        roles = [m["role"] for m in detail["messages"]]
        assert "user" in roles
        assert "assistant" in roles

    @pytest.mark.asyncio
    async def test_chat_llm_failure_returns_error(self, test_client):
        """When LLM fails, non-streaming returns a fallback error message."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(side_effect=Exception("API 500"))
            mock_get_router.return_value = mock_router

            resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "hello", "stream": False,
            })

        # Non-streaming path catches LLM errors and returns 200 with error text
        assert resp.status_code == 200
        data = resp.json()
        assert "失败" in data["reply"] or "API" in data["reply"]


class TestChatStreaming:
    """POST /api/v1/chat/{persona_id} with stream=true (default)"""

    @pytest.mark.asyncio
    async def test_chat_stream_basic(self, test_client):
        """Streaming chat returns SSE events."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        async def _fake_stream(*args, **kwargs):
            yield "data: " + json.dumps({"type": "token", "index": 0, "content": "你"}) + "\n\n"
            yield "data: " + json.dumps({"type": "token", "index": 1, "content": "好"}) + "\n\n"
            yield "data: " + json.dumps({"type": "end", "total_tokens": 2}) + "\n\n"
            yield "data: [DONE]\n\n"

        with patch("src.api.routes.chat.stream_completion", new=_fake_stream):
            resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid,
                "message": "hello",
                "stream": True,
            })

        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        # Parse SSE events — content is bytes, split by double newline
        raw = resp.text
        events = [line for line in raw.split("\n\n") if line.strip()]
        tokens = []
        conv_id_found = None
        done_found = False

        for event in events:
            for line in event.split("\n"):
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        done_found = True
                        continue
                    try:
                        d = json.loads(data_str)
                        if d.get("type") == "token":
                            tokens.append(d["content"])
                        elif d.get("type") == "meta":
                            conv_id_found = d.get("conversation_id")
                    except json.JSONDecodeError:
                        pass

        assert "".join(tokens) == "你好"
        assert conv_id_found is not None
        assert conv_id_found.startswith("conv_")
        assert done_found

    @pytest.mark.asyncio
    async def test_chat_stream_conversation_id_after_done(self, test_client):
        """The [DONE] event comes after the meta event with conversation_id."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        async def _simple_stream(*args, **kwargs):
            yield "data: " + json.dumps({"type": "token", "index": 0, "content": "x"}) + "\n\n"

        with patch("src.api.routes.chat.stream_completion", new=_simple_stream):
            resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "hi", "stream": True,
            })

        raw = resp.text
        # The last two events should be: meta, then [DONE]
        assert "conversation_id" in raw
        assert "[DONE]" in raw
        # meta comes before [DONE] — check index
        meta_pos = raw.index("conversation_id")
        done_pos = raw.index("[DONE]")
        assert meta_pos < done_pos


class TestConversationHistory:
    """GET /api/v1/chat/{persona_id}/history"""

    @pytest.mark.asyncio
    async def test_list_empty_history(self, test_client):
        """No conversations yet."""
        client, tenant = test_client
        pid = await _create_test_persona(client)
        resp = await client.get(f"/api/v1/chat/{pid}/history")
        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_list_with_conversations(self, test_client):
        """List conversations after chatting."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="回复", provider=LLMProvider.CLAUDE, model="test"
            ))
            mock_get_router.return_value = mock_router

            await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "消息1", "stream": False,
            })
            await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "消息2", "stream": False,
            })

        resp = await client.get(f"/api/v1/chat/{pid}/history")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2  # Two separate conversations
        for conv in data:
            assert conv["conversation_id"].startswith("conv_")
            assert conv["persona_name"] is not None
            assert conv["message_count"] > 0

    @pytest.mark.asyncio
    async def test_list_persona_not_found(self, test_client):
        """History for nonexistent persona returns 404."""
        client, tenant = test_client
        resp = await client.get("/api/v1/chat/p_nonexistent/history")
        assert resp.status_code == 404


class TestConversationDetail:
    """GET /api/v1/chat/{persona_id}/history/{conv_id}"""

    @pytest.mark.asyncio
    async def test_get_detail(self, test_client):
        """Get full conversation detail with messages."""
        client, tenant = test_client
        pid = await _create_test_persona(client)

        with patch("src.api.routes.chat.get_llm_router") as mock_get_router:
            mock_router = MagicMock()
            mock_router.chat = AsyncMock(return_value=LLMResponse(
                text="回复3", provider=LLMProvider.CLAUDE, model="test"
            ))
            mock_get_router.return_value = mock_router

            chat_resp = await client.post(f"/api/v1/chat/{pid}", json={
                "persona_id": pid, "message": "问题", "stream": False,
            })
            conv_id = chat_resp.json()["conversation_id"]

        resp = await client.get(f"/api/v1/chat/{pid}/history/{conv_id}")
        assert resp.status_code == 200
        detail = resp.json()
        assert detail["conversation_id"] == conv_id
        assert detail["persona_id"] == pid
        assert len(detail["messages"]) == 2  # user + assistant
        assert detail["messages"][0]["role"] == "user"
        assert detail["messages"][1]["role"] == "assistant"
        # Messages should have created_at
        for m in detail["messages"]:
            assert "created_at" in m

    @pytest.mark.asyncio
    async def test_conversation_not_found(self, test_client):
        """Nonexistent conversation."""
        client, tenant = test_client
        pid = await _create_test_persona(client)
        resp = await client.get(f"/api/v1/chat/{pid}/history/conv_nonexistent")
        assert resp.status_code == 404
