"""Streaming response utilities — SSE (Server-Sent Events) helpers.

Used by the chat endpoint to stream LLM responses token-by-token.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.llm.router import LLMConfig, get_llm_router


async def stream_completion(
    messages: list[dict[str, str]],
    config: LLMConfig | None = None,
) -> AsyncIterator[str]:
    """High-level streaming helper — yields SSE-formatted data chunks.

    Usage in a FastAPI endpoint:
        async def event_stream():
            async for chunk in stream_completion(messages):
                yield chunk
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    Each yielded chunk is a complete SSE line: "data: {json}\\n\\n"
    """
    router = get_llm_router()

    # Send start event
    yield _sse_event({"type": "start"})

    try:
        token_index = 0
        async for token in router.chat_stream(messages, config):
            yield _sse_event({
                "type": "token",
                "index": token_index,
                "content": token,
            })
            token_index += 1

        # Send done event
        yield _sse_event({"type": "end", "total_tokens": token_index})
        yield "data: [DONE]\n\n"

    except Exception as e:
        yield _sse_event({
            "type": "error",
            "message": str(e),
        })


def _sse_event(data: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
