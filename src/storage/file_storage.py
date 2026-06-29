"""File-based persona storage — backward-compatible with create-ex exes/ directory.

Maintains the same directory structure as the original create-ex skill:
    exes/{slug}/
    ├── persona.md
    ├── memories.md
    ├── meta.json
    └── versions/
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from src.config import EXES_DIR, settings


def slugify(name: str) -> str:
    """Convert a name to a filesystem-safe slug."""
    import re
    slug = name.lower().strip()
    slug = re.sub(r'[^\w\s-]', '', slug)
    slug = re.sub(r'[-\s]+', '_', slug)
    return slug or "unnamed"


async def save_persona_to_disk(
    persona_id: str,
    name: str,
    persona_md: str,
    memories_md: str,
    meta_json: dict,
) -> Path:
    """Save a persona to the exes/ directory (async for future I/O)."""
    slug = slugify(name)
    persona_dir = EXES_DIR / slug

    # Archive existing version if this is an update
    if persona_dir.exists() and persona_dir.joinpath("persona.md").exists():
        _archive_version(persona_dir)

    persona_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = persona_dir / "versions"
    versions_dir.mkdir(exist_ok=True)

    # Write files
    persona_dir.joinpath("persona.md").write_text(persona_md, encoding="utf-8")
    persona_dir.joinpath("memories.md").write_text(memories_md, encoding="utf-8")
    persona_dir.joinpath("meta.json").write_text(
        json.dumps({**meta_json, "persona_id": persona_id, "name": name, "slug": slug}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(f"Saved persona '{name}' to {persona_dir}")
    return persona_dir


def _archive_version(persona_dir: Path):
    """Archive the current version before an update. Keeps max ``settings.max_versions``."""
    versions_dir = persona_dir / "versions"
    versions_dir.mkdir(exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    backup_dir = versions_dir / f"backup_{timestamp}"
    backup_dir.mkdir(exist_ok=True)

    for fname in ["persona.md", "memories.md", "meta.json"]:
        src = persona_dir / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)

    # Prune old versions
    existing = sorted(versions_dir.iterdir(), key=lambda p: p.name, reverse=True)
    for old in existing[settings.max_versions:]:
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()


def load_persona_from_disk(slug: str) -> dict | None:
    """Load a persona from disk. Returns dict with persona_md, memories_md, meta_json, or None."""
    persona_dir = EXES_DIR / slug
    if not persona_dir.exists():
        return None

    return {
        "persona_md": persona_dir.joinpath("persona.md").read_text(encoding="utf-8"),
        "memories_md": persona_dir.joinpath("memories.md").read_text(encoding="utf-8"),
        "meta_json": json.loads(persona_dir.joinpath("meta.json").read_text(encoding="utf-8")),
    }
