"""Web chat widget — standalone HTML page served by the API.

A lightweight chat UI that connects to the Bot Factory API for real-time chat.
Serves as both a demo and the primary web integration channel.

Static assets are in ``src/bot/channels/static/``:
    - chat_widget.html  — full chat UI (HTML + CSS + JS)
    - embed.js          — embeddable floating-button widget
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

router = APIRouter(prefix="/widget", tags=["Web Widget"])

_STATIC_DIR = Path(__file__).resolve().parent / "static"

# ── Load static assets at import time ──────────────────
_CHAT_WIDGET_HTML = (_STATIC_DIR / "chat_widget.html").read_text(encoding="utf-8")
_EMBED_JS = (_STATIC_DIR / "embed.js").read_text(encoding="utf-8")


@router.get("/chat", response_class=HTMLResponse)
async def chat_widget():
    """Serve the chat widget HTML page."""
    return HTMLResponse(content=_CHAT_WIDGET_HTML)


@router.get("/embed")
async def embed_script():
    """Return the embeddable chat widget JavaScript.

    Usage:
        <script src="http://localhost:8000/api/v1/widget/embed"
                data-persona-id="p_xxx"
                data-api-key="bf_xxx"
                data-api-url="http://localhost:8000/api/v1">
        </script>

    The widget renders a floating chat button that opens the full chat UI in an iframe.
    """
    return Response(content=_EMBED_JS, media_type="application/javascript")
