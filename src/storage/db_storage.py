"""Database-backed persona storage — alternative to file_storage.py.

For production use cases where persona data should live entirely in PostgreSQL
rather than the exes/ directory.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Persona as PersonaModel


async def load_persona_from_db(persona_id: str, db: AsyncSession) -> dict | None:
    """Load a persona from the database."""
    result = await db.execute(
        select(PersonaModel).where(PersonaModel.persona_id == persona_id)
    )
    persona = result.scalar_one_or_none()
    if persona is None:
        return None

    return {
        "persona_id": persona.persona_id,
        "name": persona.name,
        "slug": persona.slug,
        "persona_md": persona.persona_md,
        "memories_md": persona.memories_md,
        "meta_json": persona.meta_json,
        "version": persona.version,
    }
