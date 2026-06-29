"""Shared pytest fixtures."""

import pytest
import uuid
import tempfile
import os
from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import NullPool

from src.db.models import Base, Tenant
from src.db.database import get_db
from src.main import app

# Use file-based SQLite for tests so multiple connections share the same DB.
# :memory: creates per-connection independent databases in aiosqlite.
TEST_DB_PATH = None  # set in test_engine fixture


@pytest.fixture(scope="session")
def test_engine():
    """Create a shared test engine backed by a temp file."""
    global TEST_DB_PATH
    fd, TEST_DB_PATH = tempfile.mkstemp(suffix=".db", prefix="botfactory_test_")
    os.close(fd)
    db_url = f"sqlite+aiosqlite:///{TEST_DB_PATH}"
    engine = create_async_engine(db_url, poolclass=NullPool)
    yield engine
    # Cleanup
    Path(TEST_DB_PATH).unlink(missing_ok=True)


@pytest.fixture(scope="session")
async def test_tables(test_engine):
    """Create all tables once per test session."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture
async def db_session(test_engine, test_tables):
    """Provide a clean database session for each test (auto-rollback)."""
    test_sessionmaker = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False, autoflush=False,
    )
    async with test_sessionmaker() as session:
        yield session
        await session.rollback()


@pytest.fixture
async def tenant(db_session: AsyncSession):
    """Create a test tenant and return it."""
    t = Tenant(
        tenant_id=f"test_{uuid.uuid4().hex[:8]}",
        name="Test Tenant",
        api_key=f"bf_test_{uuid.uuid4().hex[:16]}",
        is_active=True,
    )
    db_session.add(t)
    await db_session.commit()
    await db_session.refresh(t)
    return t


@pytest.fixture
async def test_client(db_session, tenant):
    """Create an httpx AsyncClient with overridden DB + auth dependencies.

    Returns (httpx.AsyncClient, tenant) tuple for making test requests.
    """
    from httpx import ASGITransport, AsyncClient
    from src.api.dependencies import get_current_tenant

    # Override get_db to yield the test session (isolated per test)
    async def override_get_db():
        try:
            yield db_session
            await db_session.commit()  # Mirror original get_db behavior
        except Exception:
            await db_session.rollback()
            raise

    # Override auth to use our test tenant directly
    async def override_get_tenant():
        return tenant

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_tenant] = override_get_tenant

    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://test")

    yield client, tenant

    # Clean up
    app.dependency_overrides.clear()
    await client.aclose()
