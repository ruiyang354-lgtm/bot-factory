"""Alembic migration environment — async-aware, sync execution.

Reads the database URL from app settings and converts async drivers
(+asyncpg / +aiosqlite) to their sync equivalents for migration operations.
"""

from __future__ import annotations

import re
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import Connection

# ── Load settings & models ──────────────────────────────
from src.config import settings
from src.db.database import Base

# Import all models so Alembic can detect schema changes
from src.db.models import (  # noqa: F401
    Conversation,
    Correction,
    KnowledgeChunk,
    KnowledgeDocument,
    Message,
    Persona,
    Tenant,
)

# ── Alembic config object ───────────────────────────────
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Override sqlalchemy.url from app settings (sync variant)
target_metadata = Base.metadata


def _get_sync_url() -> str:
    """Convert the app's async database URL to a sync DBAPI URL.

    asyncpg  → psycopg2  (or falls back to plain postgresql://)
    aiosqlite → sqlite
    """
    url = settings.database_url
    # postgresql+asyncpg://...  → postgresql://...
    url = re.sub(r"^postgresql\+asyncpg", "postgresql", url)
    # sqlite+aiosqlite:///...   → sqlite:///...
    url = re.sub(r"^sqlite\+aiosqlite", "sqlite", url)
    return url


config.set_main_option("sqlalchemy.url", _get_sync_url())


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL to stdout)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode against a live database."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        _configure_and_run(connection)

    connectable.dispose()


def _configure_and_run(connection: Connection) -> None:
    """Configure Alembic context and run migrations.

    For SQLite, enables batch mode so ALTER TABLE works.
    """
    opts: dict = {"target_metadata": target_metadata}

    url = config.get_main_option("sqlalchemy.url") or ""
    if url.startswith("sqlite"):
        opts["render_as_batch"] = True

    context.configure(connection=connection, **opts)

    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
