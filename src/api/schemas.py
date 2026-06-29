"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


# ── Persona ───────────────────────────────────────────
class PersonaCreateRequest(BaseModel):
    """Request to create a new persona."""
    name: str = Field(..., description="Name / codename of the persona")
    basic_info: str = Field(default="", description="One-sentence basic info")
    personality_profile: str = Field(default="", description="One-sentence personality description")
    labels: dict[str, str] = Field(default_factory=dict, description="Personality labels (e.g., attachment_style, communication_style)")
    materials_text: str | None = Field(default=None, description="Raw chat text or social media posts")
    material_files: list[str] = Field(default_factory=list, description="File paths to uploaded materials")


class PersonaResponse(BaseModel):
    """Persona detail response."""
    persona_id: str
    name: str
    slug: str
    persona_md: str
    memories_md: str
    meta_json: dict
    version: int
    is_active: bool
    created_at: datetime | None = None
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}


class PersonaListResponse(BaseModel):
    """Paginated persona list."""
    items: list[PersonaResponse]
    total: int


class PersonaUpdateRequest(BaseModel):
    """Request to evolve/update a persona (追加材料 or 纠正)."""
    additional_materials: str | None = Field(default=None, description="New chat logs or documents to merge")
    corrections: list[dict] = Field(default_factory=list, description="Correction records: [{scene, wrong, correct}]")


class CorrectionRecord(BaseModel):
    """A single correction entry."""
    id: int
    scene: str
    wrong_behavior: str
    correct_behavior: str
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


# ── Chat ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    """Chat message request."""
    persona_id: str = Field(..., description="Target persona ID")
    message: str = Field(..., description="User message")
    conversation_id: str | None = Field(default=None, description="Existing conversation ID (creates new if omitted)")
    stream: bool = Field(default=True, description="Enable SSE streaming")
    image: str | None = Field(default=None, description="Base64-encoded image for vision-enabled chat")


class ChatResponse(BaseModel):
    """Non-streaming chat response."""
    conversation_id: str
    persona_id: str
    reply: str
    tokens_used: int | None = None


class ConversationListItem(BaseModel):
    """Item in conversation list."""
    conversation_id: str
    persona_id: str
    persona_name: str | None = None
    title: str
    message_count: int
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ConversationDetail(BaseModel):
    """Full conversation with messages."""
    conversation_id: str
    persona_id: str
    title: str
    messages: list[dict]
    created_at: datetime | None = None


# ── Knowledge ─────────────────────────────────────────
class KnowledgeUploadResponse(BaseModel):
    """Response after uploading a knowledge document."""
    document_id: int
    filename: str
    chunk_count: int


class KnowledgeDocumentItem(BaseModel):
    """A knowledge document in a list."""
    document_id: int
    filename: str
    persona_id: str | None = None
    chunk_count: int
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


class KnowledgeDocumentDetail(BaseModel):
    """Knowledge document with its chunks."""
    document_id: int
    filename: str
    persona_id: str | None = None
    chunk_count: int
    created_at: datetime | None = None
    chunks: list[dict] = []

    model_config = {"from_attributes": True}


class KnowledgeSearchRequest(BaseModel):
    """Search the knowledge base."""
    query: str = Field(..., description="Search query text")
    persona_id: str | None = Field(default=None, description="Filter by persona")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results")


class KnowledgeSearchResultItem(BaseModel):
    """A single search result chunk."""
    document_id: int
    filename: str
    chunk_index: int
    content: str
    relevance: float


class KnowledgeSearchResponse(BaseModel):
    """Search results."""
    query: str
    results: list[KnowledgeSearchResultItem]
    total_found: int


class ImportUrlRequest(BaseModel):
    """Import knowledge from a URL."""
    url: str = Field(..., description="URL to fetch and import")
    persona_id: str | None = Field(default=None, description="Associate with a persona")
    chunk_size: int = Field(default=500, ge=100, le=5000, description="Chunk size in characters")
    chunk_overlap: int = Field(default=50, ge=0, le=1000, description="Overlap between chunks")


class KnowledgeStatsResponse(BaseModel):
    """Aggregate knowledge base statistics."""
    total_documents: int
    total_chunks: int
    total_characters: int
    docs_by_persona: list[dict] = []


# ── Admin ─────────────────────────────────────────────
class TenantCreateRequest(BaseModel):
    """Create a new tenant."""
    name: str = Field(..., description="Tenant name")


class TenantResponse(BaseModel):
    """Tenant detail."""
    tenant_id: str
    name: str
    api_key: str
    is_active: bool
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


class HealthResponse(BaseModel):
    """System health status."""
    status: str
    app: str
    version: str
