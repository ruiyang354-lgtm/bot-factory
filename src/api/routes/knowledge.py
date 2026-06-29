"""Knowledge base upload & management endpoints.

Upload documents → chunk → embed → store in ChromaDB + SQLite.
Supports: text files, PDFs, and URL imports.
"""

from __future__ import annotations

import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_current_tenant
from src.api.schemas import (
    ImportUrlRequest,
    KnowledgeDocumentDetail,
    KnowledgeDocumentItem,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeSearchResultItem,
    KnowledgeStatsResponse,
    KnowledgeUploadResponse,
)
from src.bot.rag import (
    add_to_knowledge_base,
    chunk_text,
    delete_from_knowledge_base,
    search_knowledge_base,
)
from src.db.database import get_db
from src.db.models import (
    KnowledgeChunk,
    KnowledgeDocument,
    Tenant,
)
from src.db.models import (
    Persona as PersonaModel,
)

router = APIRouter(prefix="/knowledge", tags=["Knowledge"])

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def _extract_pdf_text(content: bytes, filename: str) -> str:
    """Extract text from a PDF file using pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="PDF support requires pdfplumber. Run: pip install pdfplumber",
        )

    text_parts = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    text = "\n\n".join(text_parts)
    if not text.strip():
        raise HTTPException(status_code=400, detail="PDF contains no extractable text.")
    logger.info(f"[knowledge] Extracted {len(text)} chars from {len(pdf.pages)} pages of '{filename}'")
    return text


async def _resolve_persona(db: AsyncSession, persona_id: str, tenant_id: int):
    """Resolve external persona_id to internal ID. Returns (internal_id, external_id) or raises."""
    p_result = await db.execute(
        select(PersonaModel).where(
            PersonaModel.persona_id == persona_id,
            PersonaModel.tenant_id == tenant_id,
        )
    )
    persona = p_result.scalar_one_or_none()
    if persona is None:
        raise HTTPException(status_code=404, detail="Persona not found")
    return persona.id, persona.persona_id


async def _ingest_document(
    db: AsyncSession,
    tenant_id: int,
    text: str,
    filename: str,
    persona_internal_id: int | None,
    persona_external_id: str | None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    original_path: str | None = None,
) -> KnowledgeDocument:
    """Shared ingestion pipeline: chunk → save doc/chunks → embed → store."""
    # Chunk
    metadata = {}
    if persona_external_id:
        metadata["persona_id"] = persona_external_id
    chunks = chunk_text(text, metadata=metadata, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Save document record
    doc = KnowledgeDocument(
        tenant_id=tenant_id,
        persona_id=persona_internal_id,
        filename=filename,
        original_path=original_path,
        chunk_count=len(chunks),
    )
    db.add(doc)
    await db.flush()

    # Save chunk records
    for c in chunks:
        chunk_record = KnowledgeChunk(
            document_id=doc.id,
            chunk_index=c["chunk_index"],
            content=c["content"],
            metadata_json=c["metadata"],
        )
        db.add(chunk_record)
    await db.flush()

    # Embed + store in ChromaDB
    try:
        await add_to_knowledge_base(
            document_id=doc.id,
            chunks=chunks,
            extra_metadata={"persona_id": persona_external_id} if persona_external_id else None,
        )
    except Exception as e:
        logger.error(f"[knowledge] Vector store failed (rolling back): {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to index document in vector store: {e}",
        )

    logger.info(
        f"[knowledge] Ingested '{filename}' → {len(chunks)} chunks "
        f"(persona={persona_external_id or 'global'}, chunk_size={chunk_size})"
    )
    return doc


@router.post("/upload", response_model=KnowledgeUploadResponse)
async def upload_knowledge(
    file: UploadFile = File(...),
    persona_id: str | None = Form(default=None, description="Associate with a persona"),
    chunk_size: int = Form(default=DEFAULT_CHUNK_SIZE, description="Chunk size in characters"),
    chunk_overlap: int = Form(default=DEFAULT_CHUNK_OVERLAP, description="Overlap between chunks"),
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Upload a document to the knowledge base.

    The file is chunked, embedded, and stored in the vector database.
    Supported formats: .txt, .md, .csv, .json, .pdf

    Returns document_id for later reference.
    """
    # Validate file size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max {MAX_FILE_SIZE // (1024*1024)}MB.",
        )

    filename = file.filename or "untitled"
    content_type = file.content_type or ""

    # ── Extract text based on file type ──────────────────
    if content_type == "application/pdf" or filename.lower().endswith(".pdf"):
        text = _extract_pdf_text(content, filename)
    else:
        # Plain text: try UTF-8 → GBK
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = content.decode("gbk")
            except UnicodeDecodeError:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot decode file. Please upload UTF-8 or GBK encoded text files.",
                )

    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    # Resolve persona
    persona_internal_id = None
    persona_external_id = None
    if persona_id:
        persona_internal_id, persona_external_id = await _resolve_persona(
            db, persona_id, tenant.id
        )

    doc = await _ingest_document(
        db=db,
        tenant_id=tenant.id,
        text=text,
        filename=filename,
        persona_internal_id=persona_internal_id,
        persona_external_id=persona_external_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return KnowledgeUploadResponse(
        document_id=doc.id,
        filename=doc.filename,
        chunk_count=doc.chunk_count,
    )


@router.post("/import-url", response_model=KnowledgeUploadResponse)
async def import_url_knowledge(
    body: ImportUrlRequest,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Import knowledge from a URL.

    Fetches the page, extracts readable text, then chunks/embeds/stores.
    """
    import httpx
    from bs4 import BeautifulSoup

    url = body.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    # Resolve persona BEFORE fetch — validates input before expensive external call
    persona_internal_id = None
    persona_external_id = None
    if body.persona_id:
        persona_internal_id, persona_external_id = await _resolve_persona(
            db, body.persona_id, tenant.id
        )

    # Fetch
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, follow_redirects=True)
            resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: HTTP {e.response.status_code}")
    except httpx.RequestError as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {e}")

    # Extract text from HTML (or use raw text if not HTML)
    content_type = resp.headers.get("content-type", "")
    if "text/html" in content_type:
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove script, style, nav, footer, header
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
    else:
        text = resp.text

    if not text.strip():
        raise HTTPException(status_code=400, detail="URL returned no readable content.")

    # Derive filename from URL
    from urllib.parse import urlparse
    parsed = urlparse(url)
    filename = parsed.path.rstrip("/").rsplit("/", 1)[-1] or parsed.netloc
    if not filename or len(filename) > 100:
        filename = parsed.netloc

    doc = await _ingest_document(
        db=db,
        tenant_id=tenant.id,
        text=text,
        filename=filename,
        persona_internal_id=persona_internal_id,
        persona_external_id=persona_external_id,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
        original_path=url,
    )

    logger.info(f"[knowledge] Imported URL '{url}' → {doc.chunk_count} chunks")
    return KnowledgeUploadResponse(
        document_id=doc.id,
        filename=doc.filename,
        chunk_count=doc.chunk_count,
    )


@router.post("/search", response_model=KnowledgeSearchResponse)
async def search_knowledge_endpoint(
    body: KnowledgeSearchRequest,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Search the knowledge base for relevant content.

    Returns top-K chunks with relevance scores. Optionally filter by persona.
    """
    # Search vector store
    rag_result = await search_knowledge_base(
        query=body.query,
        top_k=body.top_k,
        persona_id=body.persona_id,
    )

    if not rag_result:
        return KnowledgeSearchResponse(query=body.query, results=[], total_found=0)

    # Parse rag result lines and match with DB for metadata
    # The RAG returns: "[相关度: 85%] chunk content..."
    items = []
    for line in rag_result.strip().split("\n\n"):
        line = line.strip()
        if not line:
            continue

        # Extract relevance and content
        content = line
        relevance = 0.0
        if line.startswith("[相关度: ") and "] " in line:
            bracket_end = line.index("] ")
            pct_str = line[len("[相关度: "):bracket_end]
            try:
                relevance = float(pct_str.rstrip("%")) / 100.0
            except ValueError:
                relevance = 0.5
            content = line[bracket_end + 2:]

        # Try to match with DB chunks to get document info
        doc_id = 0
        filename = "unknown"
        chunk_index = 0

        # Search for this content in the DB
        try:
            from sqlalchemy import select as sa_select
            # Find by content prefix match (first 80 chars)
            search_prefix = content[:80]
            result = await db.execute(
                sa_select(KnowledgeChunk, KnowledgeDocument.filename)
                .join(KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id)
                .where(
                    KnowledgeDocument.tenant_id == tenant.id,
                    KnowledgeChunk.content.startswith(search_prefix),
                )
                .limit(1)
            )
            row = result.first()
            if row:
                chunk_row, doc_filename = row
                doc_id = chunk_row.document_id
                filename = doc_filename
                chunk_index = chunk_row.chunk_index
        except Exception as e:
            logger.warning(f"[knowledge] DB chunk lookup failed: {e}")

        items.append(KnowledgeSearchResultItem(
            document_id=doc_id,
            filename=filename,
            chunk_index=chunk_index,
            content=content[:500],
            relevance=round(relevance, 4),
        ))

    return KnowledgeSearchResponse(
        query=body.query,
        results=items,
        total_found=len(items),
    )


@router.get("/stats", response_model=KnowledgeStatsResponse)
async def get_knowledge_stats(
    persona_id: str | None = None,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Get aggregate statistics for the knowledge base."""
    from sqlalchemy import func as sa_func

    # Base query filtered by tenant
    doc_query = select(
        sa_func.count(KnowledgeDocument.id),
        sa_func.sum(KnowledgeDocument.chunk_count),
    ).where(KnowledgeDocument.tenant_id == tenant.id)

    if persona_id:
        persona_internal_id = None
        p_result = await db.execute(
            select(PersonaModel).where(
                PersonaModel.persona_id == persona_id,
                PersonaModel.tenant_id == tenant.id,
            )
        )
        persona = p_result.scalar_one_or_none()
        if persona:
            persona_internal_id = persona.id
            doc_query = doc_query.where(KnowledgeDocument.persona_id == persona_internal_id)

    stats_result = await db.execute(doc_query)
    row = stats_result.one()
    total_docs = row[0] or 0
    total_chunks = row[1] or 0

    # Total characters in chunks
    char_query = select(sa_func.sum(sa_func.length(KnowledgeChunk.content))).join(
        KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id
    ).where(KnowledgeDocument.tenant_id == tenant.id)
    if persona_id and persona_internal_id:
        char_query = char_query.where(KnowledgeDocument.persona_id == persona_internal_id)
    char_result = await db.execute(char_query)
    total_chars = char_result.scalar() or 0

    # Per-persona breakdown
    breakdown_result = await db.execute(
        select(
            PersonaModel.persona_id,
            PersonaModel.name,
            sa_func.count(KnowledgeDocument.id),
            sa_func.sum(KnowledgeDocument.chunk_count),
        )
        .outerjoin(KnowledgeDocument, KnowledgeDocument.persona_id == PersonaModel.id)
        .where(
            PersonaModel.tenant_id == tenant.id,
            PersonaModel.is_active,
        )
        .group_by(PersonaModel.id)
    )
    docs_by_persona = []
    for p_row in breakdown_result.all():
        p_ext_id, p_name, p_doc_count, p_chunk_count = p_row
        docs_by_persona.append({
            "persona_id": p_ext_id,
            "persona_name": p_name,
            "doc_count": p_doc_count or 0,
            "chunk_count": p_chunk_count or 0,
        })

    return KnowledgeStatsResponse(
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_characters=total_chars,
        docs_by_persona=docs_by_persona,
    )


@router.get("", response_model=list[KnowledgeDocumentItem])
async def list_knowledge(
    persona_id: str | None = None,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """List uploaded knowledge documents.

    Optionally filter by persona_id.
    """
    query = select(KnowledgeDocument).where(
        KnowledgeDocument.tenant_id == tenant.id
    )

    if persona_id:
        p_result = await db.execute(
            select(PersonaModel).where(
                PersonaModel.persona_id == persona_id,
                PersonaModel.tenant_id == tenant.id,
            )
        )
        persona = p_result.scalar_one_or_none()
        if persona:
            query = query.where(KnowledgeDocument.persona_id == persona.id)

    query = query.order_by(KnowledgeDocument.created_at.desc())
    result = await db.execute(query)
    docs = result.scalars().all()

    # Build response with persona_id strings
    items = []
    for doc in docs:
        p_ext_id = None
        if doc.persona_id:
            p_result = await db.execute(
                select(PersonaModel.persona_id).where(PersonaModel.id == doc.persona_id)
            )
            p_row = p_result.scalar_one_or_none()
            if p_row:
                p_ext_id = p_row

        items.append(KnowledgeDocumentItem(
            document_id=doc.id,
            filename=doc.filename,
            persona_id=p_ext_id,
            chunk_count=doc.chunk_count,
            created_at=doc.created_at,
        ))

    return items


@router.get("/{document_id}", response_model=KnowledgeDocumentDetail)
async def get_knowledge(
    document_id: int,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Get a knowledge document with all its chunks."""
    result = await db.execute(
        select(KnowledgeDocument).where(
            KnowledgeDocument.id == document_id,
            KnowledgeDocument.tenant_id == tenant.id,
        )
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")

    # Get persona external ID
    p_ext_id = None
    if doc.persona_id:
        p_result = await db.execute(
            select(PersonaModel.persona_id).where(PersonaModel.id == doc.persona_id)
        )
        p_row = p_result.scalar_one_or_none()
        if p_row:
            p_ext_id = p_row

    # Get chunks
    chunks_result = await db.execute(
        select(KnowledgeChunk)
        .where(KnowledgeChunk.document_id == doc.id)
        .order_by(KnowledgeChunk.chunk_index)
    )
    chunks = chunks_result.scalars().all()

    return KnowledgeDocumentDetail(
        document_id=doc.id,
        filename=doc.filename,
        persona_id=p_ext_id,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at,
        chunks=[
            {
                "chunk_index": c.chunk_index,
                "content": c.content,
                "metadata": c.metadata_json,
            }
            for c in chunks
        ],
    )


@router.delete("/{document_id}")
async def delete_knowledge(
    document_id: int,
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Delete a knowledge document and all its chunks."""
    result = await db.execute(
        select(KnowledgeDocument).where(
            KnowledgeDocument.id == document_id,
            KnowledgeDocument.tenant_id == tenant.id,
        )
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete from vector store
    try:
        await delete_from_knowledge_base(document_id)
    except Exception as e:
        logger.warning(f"[knowledge] Vector store delete failed (non-fatal): {e}")

    # Delete chunks from DB
    await db.execute(
        select(KnowledgeChunk).where(KnowledgeChunk.document_id == doc.id)
    )
    # Use delete query
    from sqlalchemy import delete as sa_delete
    await db.execute(sa_delete(KnowledgeChunk).where(KnowledgeChunk.document_id == doc.id))

    # Delete document
    await db.delete(doc)

    logger.info(f"[knowledge] Deleted document {document_id} ('{doc.filename}')")
    return {"status": "deleted", "document_id": document_id, "filename": doc.filename}
