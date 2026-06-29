"""API dependencies — authentication, tenant resolution, rate limiting."""

from __future__ import annotations

import time
from collections import defaultdict

from fastapi import Depends, Header, HTTPException, Request, status
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.database import get_db
from src.db.models import Persona as PersonaModel
from src.db.models import Tenant


async def get_current_tenant(
    x_api_key: str = Header(..., alias="X-API-Key", description="Tenant API key"),
    db: AsyncSession = Depends(get_db),
) -> Tenant:
    """Authenticate via X-API-Key header and return the tenant.

    Raises 401 if the key is missing or invalid.
    """
    result = await db.execute(
        select(Tenant).where(Tenant.api_key == x_api_key, Tenant.is_active)
    )
    tenant = result.scalar_one_or_none()
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key",
        )
    return tenant


# ── In-Memory Rate Limiter ──────────────────────────────
# Per-tenant sliding window counters.
# For production, replace with Redis-based implementation.

_rate_window: dict[str, list[float]] = defaultdict(list)


async def check_rate_limit(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    max_requests: int = 120,
    window_seconds: int = 60,
):
    """Rate limit per tenant: max_requests per window_seconds.

    Uses a sliding window in memory. Cleans expired entries on each check.

    Raises 429 if the limit is exceeded.
    """
    now = time.time()
    key = tenant.tenant_id

    # Clean expired entries
    entries = _rate_window[key]
    cutoff = now - window_seconds
    _rate_window[key] = [t for t in entries if t > cutoff]

    if len(_rate_window[key]) >= max_requests:
        retry_after = int(_rate_window[key][0] + window_seconds - now) + 1
        logger.warning(
            f"[rate-limit] Tenant {key} exceeded {max_requests}/{window_seconds}s "
            f"(retry after {retry_after}s)"
        )
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    _rate_window[key].append(now)


# ── Shared Route Helpers ─────────────────────────────────


async def get_persona_or_404(
    persona_id: str,
    db: AsyncSession,
    tenant_id: int,
    *,
    require_active: bool = False,
) -> PersonaModel:
    """Resolve an external persona_id to a Persona ORM instance.

    Raises HTTPException(404) if not found or not owned by the tenant.
    Optionally requires is_active=True (used by chat endpoint).
    """
    conditions = [
        PersonaModel.persona_id == persona_id,
        PersonaModel.tenant_id == tenant_id,
    ]
    if require_active:
        conditions.append(PersonaModel.is_active)

    result = await db.execute(select(PersonaModel).where(*conditions))
    persona = result.scalar_one_or_none()
    if persona is None:
        detail = "Persona not found"
        if require_active:
            detail = "Persona not found or inactive"
        raise HTTPException(status_code=404, detail=detail)
    return persona
