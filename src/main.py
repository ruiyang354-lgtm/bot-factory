"""Bot Factory — FastAPI application entry point."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.config import DATA_DIR, EXES_DIR, settings

_STATIC_DIR = Path(__file__).resolve().parent / "bot" / "channels" / "static"


# ── Logging setup ────────────────────────────────────────
def setup_logging():
    """Configure loguru with console + rotating file output."""
    logger.remove()  # Remove default stderr handler

    # Console — colored, compact format
    logger.add(
        sink=lambda msg: print(msg, end=""),
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <7}</level> | "
            "<cyan>{extra[request_id]: <9}</cyan> | "
            "<level>{message}</level>"
        ),
        level="DEBUG" if settings.debug else "INFO",
        colorize=True,
    )

    # File — rotating, structured, for production
    logger.add(
        sink=DATA_DIR / "logs" / "bot_factory_{time:YYYY-MM-DD}.log",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <7} | "
            "{extra[request_id]} | {name}:{function}:{line} | {message}"
        ),
        level="INFO",
        rotation="10 MB",
        retention="30 days",
        compression="gz",
        enqueue=True,  # Thread-safe writes
    )

    # Bind a default request_id so the extra field always exists
    logger.configure(extra={"request_id": "--------"})


# ── Request-ID middleware ────────────────────────────────
from starlette.middleware.base import BaseHTTPMiddleware


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Add a unique request_id to each request for log correlation."""

    async def dispatch(self, request: Request, call_next):
        rid = uuid.uuid4().hex[:8]
        request.state.request_id = rid
        with logger.contextualize(request_id=rid):
            return await call_next(request)


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Log every request: method, path, status, duration."""

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"{request.method} {request.url.path} → {response.status_code} "
            f"({duration_ms:.1f}ms)"
        )
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — ensure directories and DB on startup."""
    setup_logging()
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    # Ensure data directories exist
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXES_DIR.mkdir(parents=True, exist_ok=True)
    chroma_dir = Path(settings.chroma_persist_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)

    # Init database tables
    from src.db.database import init_db
    await init_db()
    logger.info("Database initialized")

    # Preload RAG subsystem (embedding model + ChromaDB) — eliminates 1-3s first-call penalty
    import time
    t0 = time.perf_counter()
    try:
        from src.bot.rag import preload_rag
        preload_rag()
        logger.info(f"RAG subsystem preloaded in {(time.perf_counter()-t0)*1000:.0f}ms")
    except Exception as e:
        logger.warning(f"RAG preload skipped: {e}")

    yield

    logger.info(f"Shutting down {settings.app_name}")


app = FastAPI(
    title="Bot Factory API",
    description="AI Personality Factory — distill anyone into an AI chatbot, then chat with them. Built on create-ex framework.",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Request-ID (before CORS, before everything)
app.add_middleware(RequestIDMiddleware)

# CORS — credentials auto-disabled when origins=["*"] (browsers reject this combination)
_cors_is_wildcard = settings.cors_origins == ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=not _cors_is_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Access log (after CORS, before routes)
app.add_middleware(AccessLogMiddleware)


# ── Global Exception Handler ──────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all — prevents internal details from leaking to clients."""
    logger.exception(
        f"Unhandled exception on {request.method} {request.url.path}: {exc}"
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error" if not settings.debug else str(exc),
            "error_id": getattr(request.state, "request_id", "--------"),
        },
    )


# ── Health Check ──────────────────────────────────────
@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
    }


# ── Register API Routes ───────────────────────────────
from src.api.routes.admin import router as admin_router
from src.api.routes.channels import router as channels_router
from src.api.routes.chat import router as chat_router
from src.api.routes.knowledge import router as knowledge_router
from src.api.routes.personas import router as personas_router
from src.bot.channels.web_widget import router as widget_router

app.include_router(personas_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(knowledge_router, prefix="/api/v1")
app.include_router(channels_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")
app.include_router(widget_router, prefix="/api/v1")


# ── Static Pages ──────────────────────────────────────────
from fastapi.responses import HTMLResponse

_DEMO_PAGE_HTML = (_STATIC_DIR / "demo_page.html").read_text(encoding="utf-8")
_SHOWCASE_HTML = (_STATIC_DIR / "showcase.html").read_text(encoding="utf-8")


@app.get("/demo", response_class=HTMLResponse, tags=["Demo"])
async def demo_page():
    """Serve the branded demo landing page."""
    return HTMLResponse(content=_DEMO_PAGE_HTML)


@app.get("/showcase", response_class=HTMLResponse, tags=["Demo"])
async def showcase_page():
    """Serve the full-screen product showcase (use as video script + landing page)."""
    return HTMLResponse(content=_SHOWCASE_HTML)


# ── CLI launcher ───────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
