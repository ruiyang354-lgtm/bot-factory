"""Unified configuration management — reads from .env and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from .env file and environment."""

    # ── App ────────────────────────────────────────────
    app_name: str = "bot-factory"
    app_version: str = "0.1.0"
    debug: bool = Field(default=False, alias="DEBUG")

    # ── Server ─────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["*"]

    # ── Database ───────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://botfactory:botfactory@localhost:5432/botfactory",
        alias="DATABASE_URL",
    )

    # ── Vector Store ───────────────────────────────────
    chroma_persist_dir: str = Field(
        default="./chroma_data", alias="CHROMA_PERSIST_DIR"
    )

    # ── Embedding ───────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
        description="sentence-transformers model name for local embeddings",
    )
    embedding_device: str = Field(
        default="cpu",
        alias="EMBEDDING_DEVICE",
        description="Device for embedding model: cpu | cuda",
    )

    # ── LLM Providers ──────────────────────────────────
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com",
        alias="ANTHROPIC_BASE_URL",
        description="Anthropic API base URL. For DeepSeek Anthropic-compatible proxy use: https://api.deepseek.com/anthropic",
    )
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    dashscope_api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    dashscope_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="DASHSCOPE_BASE_URL",
        description="DashScope (Qwen) API base URL",
    )
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        alias="DEEPSEEK_BASE_URL",
        description="DeepSeek API base URL",
    )

    default_llm: str = Field(
        default="claude", alias="DEFAULT_LLM",
        description="Default LLM: claude | qwen | deepseek | openai"
    )
    default_model: str = Field(
        default="claude-sonnet-4-6", alias="DEFAULT_MODEL",
        description="Default model name"
    )

    # ── create-ex ──────────────────────────────────────
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")
    exes_dir: Path = Field(default=Path("./exes"), alias="EXES_DIR")
    prompts_dir: Path = Field(default=Path("./src/prompts"), alias="PROMPTS_DIR")
    max_versions: int = Field(default=10, alias="MAX_VERSIONS")

    # ── Bot Runtime ────────────────────────────────────
    max_context_messages: int = Field(default=30, alias="MAX_CONTEXT_MESSAGES")
    conversation_summary_threshold: int = Field(
        default=50, alias="CONVERSATION_SUMMARY_THRESHOLD"
    )
    max_corrections: int = Field(default=50, alias="MAX_CORRECTIONS")

    # ── Auth ───────────────────────────────────────────
    api_key_header: str = Field(default="X-API-Key", alias="API_KEY_HEADER")
    tenant_api_keys: dict[str, str] = Field(default={}, alias="TENANT_API_KEYS")

    # ── Channels ─────────────────────────────────────────
    wechat_mp_token: str = Field(default="", alias="WECHAT_MP_TOKEN")
    wechat_mp_tenant_id: str = Field(default="", alias="WECHAT_MP_TENANT_ID",
        description="Tenant ID that handles WeChat MP messages")
    feishu_app_id: str = Field(default="", alias="FEISHU_APP_ID")
    feishu_app_secret: str = Field(default="", alias="FEISHU_APP_SECRET")
    feishu_tenant_id: str = Field(default="", alias="FEISHU_TENANT_ID",
        description="Tenant ID that handles Feishu messages")
    feishu_base_url: str = Field(
        default="https://open.feishu.cn/open-apis",
        alias="FEISHU_BASE_URL",
        description="Feishu / Lark API base URL",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "allow",
    }


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


settings = get_settings()


# Convenience re-exports
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = settings.data_dir if settings.data_dir.is_absolute() else BASE_DIR / settings.data_dir
EXES_DIR = settings.exes_dir if settings.exes_dir.is_absolute() else BASE_DIR / settings.exes_dir
PROMPTS_DIR = settings.prompts_dir if settings.prompts_dir.is_absolute() else BASE_DIR / settings.prompts_dir
