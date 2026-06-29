"""Persona CRUD endpoints — create, read, update, delete AI personas."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_current_tenant, get_persona_or_404
from src.api.schemas import (
    CorrectionRecord,
    PersonaCreateRequest,
    PersonaListResponse,
    PersonaResponse,
    PersonaUpdateRequest,
)
from src.db.database import get_db
from src.db.models import Correction, Tenant
from src.db.models import Persona as PersonaModel
from src.llm.analyzer import PersonaAnalyzer
from src.llm.builder import PersonaBuilder
from src.storage.file_storage import save_persona_to_disk, slugify

router = APIRouter(prefix="/personas", tags=["Personas"])


@router.post("", response_model=PersonaResponse, status_code=status.HTTP_201_CREATED)
async def create_persona(
    req: PersonaCreateRequest,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Create a new AI persona from intake info and optional materials.

    Full create-ex pipeline:
    1. Parse attached materials (WeChat/SMS/social media) if provided
    2. Run PersonaAnalyzer → structured personality analysis via LLM
    3. Run PersonaBuilder → generate persona.md + memories.md via LLM
    4. Persist to database and disk (exes/ directory)
    """
    # ── Step 1: Parse materials (if provided) ─────────
    parsed_materials = ""
    if req.materials_text:
        parsed_materials = req.materials_text
    elif req.material_files:
        # Load and concatenate material files
        for fpath in req.material_files:
            try:
                from pathlib import Path
                content = Path(fpath).read_text(encoding="utf-8")
                parsed_materials += f"\n\n--- {Path(fpath).name} ---\n{content}"
            except Exception as e:
                logger.warning(f"Failed to read material file {fpath}: {e}")

    # ── Step 2: Run LLM analysis pipeline ─────────────
    analyzer = PersonaAnalyzer()
    builder = PersonaBuilder()

    try:
        analysis = await analyzer.analyze(
            name=req.name,
            basic_info=req.basic_info,
            personality_profile=req.personality_profile,
            labels=req.labels,
            materials_text=parsed_materials or None,
        )

        result = await builder.build(
            name=req.name,
            analysis=analysis,
            basic_info=req.basic_info,
            personality_profile=req.personality_profile,
            labels=req.labels,
        )
        persona_md = result.persona_md
        memories_md = result.memories_md
        meta_json = result.meta_json

    except Exception as e:
        logger.error(f"LLM pipeline failed for '{req.name}': {e}")
        # Fallback: create empty persona, user can add materials later
        persona_md = f"# {req.name}\n\n（LLM 分析失败: {e}）\n"
        memories_md = ""
        meta_json = {
            "basic_info": req.basic_info,
            "personality_profile": req.personality_profile,
            "labels": req.labels,
            "pipeline_error": str(e),
        }

    # ── Step 3: Persist to database ───────────────────
    persona = PersonaModel(
        tenant_id=tenant.id,
        name=req.name,
        slug=slugify(req.name),
        persona_md=persona_md,
        memories_md=memories_md,
        meta_json=meta_json,
    )
    db.add(persona)
    await db.flush()

    # ── Step 4: Persist to disk ───────────────────────
    await save_persona_to_disk(
        persona.persona_id, persona.name,
        persona.persona_md, persona.memories_md, persona.meta_json,
    )

    logger.info(f"Created persona {persona.persona_id} '{persona.name}' — "
                f"confidence: {meta_json.get('confidence_level', 'unknown')}")
    return PersonaResponse(
        persona_id=persona.persona_id,
        name=persona.name,
        slug=persona.slug,
        persona_md=persona.persona_md,
        memories_md=persona.memories_md,
        meta_json=persona.meta_json,
        version=persona.version,
        is_active=persona.is_active,
        created_at=persona.created_at,
    )


@router.get("", response_model=PersonaListResponse)
async def list_personas(
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    limit: int = 20,
    offset: int = 0,
):
    """List all personas belonging to the current tenant."""
    result = await db.execute(
        select(PersonaModel)
        .where(PersonaModel.tenant_id == tenant.id)
        .order_by(PersonaModel.updated_at.desc())
        .limit(limit)
        .offset(offset)
    )
    personas = result.scalars().all()

    # Proper count query
    from sqlalchemy import func
    count_query = select(func.count()).select_from(PersonaModel).where(PersonaModel.tenant_id == tenant.id)
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    return PersonaListResponse(
        items=[
            PersonaResponse(
                persona_id=p.persona_id,
                name=p.name,
                slug=p.slug,
                persona_md=p.persona_md,
                memories_md=p.memories_md,
                meta_json=p.meta_json,
                version=p.version,
                is_active=p.is_active,
                created_at=p.created_at,
                updated_at=p.updated_at,
            )
            for p in personas
        ],
        total=total,
    )


@router.get("/{persona_id}", response_model=PersonaResponse)
async def get_persona(
    persona_id: str,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Get a single persona by ID."""
    persona = await get_persona_or_404(persona_id, db, tenant.id)

    return PersonaResponse(
        persona_id=persona.persona_id,
        name=persona.name,
        slug=persona.slug,
        persona_md=persona.persona_md,
        memories_md=persona.memories_md,
        meta_json=persona.meta_json,
        version=persona.version,
        is_active=persona.is_active,
        created_at=persona.created_at,
        updated_at=persona.updated_at,
    )


@router.put("/{persona_id}", response_model=PersonaResponse)
async def update_persona(
    persona_id: str,
    req: PersonaUpdateRequest,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Evolve/update a persona — apply corrections or merge new materials."""
    persona = await get_persona_or_404(persona_id, db, tenant.id)

    # Apply corrections
    for corr in req.corrections:
        correction = Correction(
            persona_id=persona.id,
            scene=corr.get("scene", ""),
            wrong_behavior=corr.get("wrong", ""),
            correct_behavior=corr.get("correct", ""),
        )
        db.add(correction)

    persona.version += 1
    await db.flush()

    # Persist updated version to disk
    await save_persona_to_disk(persona.persona_id, persona.name, persona.persona_md, persona.memories_md, persona.meta_json)

    logger.info(f"Updated persona {persona_id} to v{persona.version}")

    return PersonaResponse(
        persona_id=persona.persona_id,
        name=persona.name,
        slug=persona.slug,
        persona_md=persona.persona_md,
        memories_md=persona.memories_md,
        meta_json=persona.meta_json,
        version=persona.version,
        is_active=persona.is_active,
        created_at=persona.created_at,
        updated_at=persona.updated_at,
    )


@router.delete("/{persona_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_persona(
    persona_id: str,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Delete a persona and all associated conversations."""
    persona = await get_persona_or_404(persona_id, db, tenant.id)

    await db.delete(persona)
    logger.info(f"Deleted persona {persona_id}")


@router.get("/{persona_id}/corrections", response_model=list[CorrectionRecord])
async def list_corrections(
    persona_id: str,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List all corrections for a persona (evolution history)."""
    result = await db.execute(
        select(Correction)
        .join(PersonaModel)
        .where(PersonaModel.persona_id == persona_id, PersonaModel.tenant_id == tenant.id)
        .order_by(Correction.created_at.desc())
    )
    corrections = result.scalars().all()
    return [
        CorrectionRecord(
            id=c.id,
            scene=c.scene,
            wrong_behavior=c.wrong_behavior,
            correct_behavior=c.correct_behavior,
            created_at=c.created_at,
        )
        for c in corrections
    ]
