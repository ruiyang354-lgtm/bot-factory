"""Database connection and session management (async SQLAlchemy).

Supports PostgreSQL (asyncpg) and SQLite (aiosqlite).
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.config import settings

_is_sqlite = settings.database_url.startswith("sqlite")

_engine_kwargs: dict = {"echo": settings.debug}
if _is_sqlite:
    _engine_kwargs["connect_args"] = {
        "timeout": 30,  # Wait up to 30s if DB is locked
    }
else:
    _engine_kwargs.update({"pool_size": 10, "max_overflow": 20})

engine = create_async_engine(settings.database_url, **_engine_kwargs)

async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def _setup_sqlite_pragmas():
    """Enable WAL mode for SQLite — allows concurrent reads during writes."""
    if not _is_sqlite:
        return
    async with engine.begin() as conn:
        await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
        await conn.exec_driver_sql("PRAGMA synchronous=NORMAL")


class Base(DeclarativeBase):
    """Declarative base for all models."""
    pass


async def get_db() -> AsyncSession:
    """FastAPI dependency — yields an async database session."""
    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db():
    """Run Alembic migrations on startup (upgrade to head).

    Replaces the old ``Base.metadata.create_all()`` approach.
    Alembic tracks schema changes incrementally — safe for production.

    Handles legacy databases created with ``create_all()`` by
    auto-stamping them to the current head revision.
    """
    import asyncio
    from pathlib import Path

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect as sa_inspect

    await _setup_sqlite_pragmas()

    _project_root = Path(__file__).resolve().parent.parent.parent
    alembic_ini = _project_root / "alembic.ini"
    migration_dir = _project_root / "src" / "db" / "migrations"

    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("script_location", str(migration_dir))

    # Detect legacy DB (tables exist but alembic_version missing → stamp)
    async with engine.connect() as conn:
        # Run in sync via run_sync to use SQLAlchemy inspector
        def _needs_stamp(sync_conn):
            insp = sa_inspect(sync_conn)
            tables = insp.get_table_names()
            has_user_tables = bool(tables)  # any tables at all
            has_alembic = "alembic_version" in tables
            return has_user_tables and not has_alembic

        needs_stamp = await conn.run_sync(_needs_stamp)

    if needs_stamp:
        import warnings
        warnings.warn(
            "Legacy database detected (no alembic_version). "
            "Stamping with current head revision. "
            "Future schema changes will be handled by Alembic."
        )
        await asyncio.to_thread(command.stamp, alembic_cfg, "head")
    else:
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
