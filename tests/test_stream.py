"""Tests for SSE streaming utilities."""

import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.llm.stream import _sse_event, stream_completion


class TestSSEEvent:
    """SSE event formatting."""

    def test_formats_simple_event(self):
        result = _sse_event({"type": "start"})
        assert result.startswith("data: ")
        assert result.endswith("\n\n")

    def test_payload_is_valid_json(self):
        result = _sse_event({"type": "token", "content": "你好"})
        # Strip prefix/suffix to get JSON
        json_str = result[6:-2]  # remove "data: " and "\n\n"
        parsed = json.loads(json_str)
        assert parsed["type"] == "token"
        assert parsed["content"] == "你好"

    def test_unicode_preserved(self):
        result = _sse_event({"type": "token", "content": "中文🎉"})
        assert "中文🎉" in result

    def test_index_in_event(self):
        result = _sse_event({"type": "token", "index": 5, "content": "x"})
        parsed = json.loads(result[6:-2])
        assert parsed["index"] == 5


class TestStreamCompletion:
    """Streaming completion pipeline."""

    @pytest.mark.asyncio
    async def test_yields_start_event(self):
        async def _empty(*args, **kwargs):
            return
            yield  # pragma: no cover

        with patch("src.llm.stream.get_llm_router") as mock_router:
            mock_router.return_value.chat_stream = _empty

            chunks = []
            async for chunk in stream_completion([{"role": "user", "content": "hi"}]):
                chunks.append(chunk)

            assert len(chunks) >= 2  # start + end + [DONE]
            first = json.loads(chunks[0][6:-2])
            assert first["type"] == "start"

    @pytest.mark.asyncio
    async def test_yields_token_events(self):
        tokens = ["你", "好", "世", "界"]

        async def _token_stream(*args, **kwargs):
            for t in tokens:
                yield t

        with patch("src.llm.stream.get_llm_router") as mock_router:
            mock_router.return_value.chat_stream = _token_stream

            chunks = []
            async for chunk in stream_completion([{"role": "user", "content": "hi"}]):
                chunks.append(chunk)

            # start + 4 tokens + end + [DONE] = 7 events
            assert len(chunks) == 7

            # Verify token indices
            token_chunks = []
            for c in chunks:
                if c.startswith("data: ") and c.strip() != "data: [DONE]":
                    d = json.loads(c[6:-2])
                    if d.get("type") == "token":
                        token_chunks.append(d)

            assert len(token_chunks) == 4
            for i, tc in enumerate(token_chunks):
                assert tc["index"] == i
                assert tc["content"] == tokens[i]

    @pytest.mark.asyncio
    async def test_ends_with_done(self):
        async def _one_token(*args, **kwargs):
            yield "x"

        with patch("src.llm.stream.get_llm_router") as mock_router:
            mock_router.return_value.chat_stream = _one_token

            chunks = []
            async for chunk in stream_completion([{"role": "user", "content": "hi"}]):
                chunks.append(chunk)

            assert chunks[-1].strip() == "data: [DONE]"

    @pytest.mark.asyncio
    async def test_yields_end_event_before_done(self):
        async def _one_token(*args, **kwargs):
            yield "ok"

        with patch("src.llm.stream.get_llm_router") as mock_router:
            mock_router.return_value.chat_stream = _one_token

            chunks = []
            async for chunk in stream_completion([{"role": "user", "content": "hi"}]):
                chunks.append(chunk)

            # Second-to-last should be the "end" event
            end_chunk = chunks[-2]
            end_data = json.loads(end_chunk[6:-2])
            assert end_data["type"] == "end"
            assert end_data["total_tokens"] == 1

    @pytest.mark.asyncio
    async def test_error_handling(self):
        async def _failing_stream(*args, **kwargs):
            yield "start"
            raise ValueError("API error")

        with patch("src.llm.stream.get_llm_router") as mock_router:
            mock_router.return_value.chat_stream = _failing_stream

            chunks = []
            async for chunk in stream_completion([{"role": "user", "content": "hi"}]):
                chunks.append(chunk)

            # Should have error event
            error_found = False
            for c in chunks:
                if c.startswith("data: "):
                    d = json.loads(c[6:-2])
                    if d.get("type") == "error":
                        error_found = True
                        assert "API error" in d.get("message", "")
            assert error_found, "Expected an error event in stream"
