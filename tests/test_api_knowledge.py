"""Knowledge base endpoint tests — upload, import-url, search, stats, CRUD."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient

from src.db.models import KnowledgeDocument, KnowledgeChunk, Persona


# ── Helpers ────────────────────────────────────────────────

async def _create_test_persona(db_session, tenant):
    """Create a test persona for knowledge association tests."""
    import uuid
    p = Persona(
        tenant_id=tenant.id,
        persona_id=f"p_{uuid.uuid4().hex[:8]}",
        name="Test Persona",
        slug="test-persona",
        persona_md="# Test",
        memories_md="",
        meta_json={},
    )
    db_session.add(p)
    await db_session.commit()
    await db_session.refresh(p)
    return p


async def _create_test_document(db_session, tenant, filename="test.txt", chunks=3, persona_id=None):
    """Create a test document with chunks for testing list/detail/stats endpoints."""
    doc = KnowledgeDocument(
        tenant_id=tenant.id,
        persona_id=persona_id,
        filename=filename,
        chunk_count=chunks,
    )
    db_session.add(doc)
    await db_session.flush()

    for i in range(chunks):
        chunk = KnowledgeChunk(
            document_id=doc.id,
            chunk_index=i,
            content=f"This is chunk {i} of {filename}.",
            metadata_json={"chunk_index": i, "chunk_count": chunks},
        )
        db_session.add(chunk)
    await db_session.commit()
    await db_session.refresh(doc)
    return doc


# ── Fixtures ────────────────────────────────────────────────

@pytest.fixture
def mock_rag():
    """Mock all RAG operations to avoid loading ChromaDB / sentence-transformers."""
    with patch(
        "src.api.routes.knowledge.add_to_knowledge_base", new_callable=AsyncMock
    ) as mock_add, patch(
        "src.api.routes.knowledge.delete_from_knowledge_base", new_callable=AsyncMock
    ) as mock_delete, patch(
        "src.api.routes.knowledge.search_knowledge_base", new_callable=AsyncMock
    ) as mock_search:
        mock_add.return_value = None
        mock_delete.return_value = None
        mock_search.return_value = ""
        yield {"add": mock_add, "delete": mock_delete, "search": mock_search}


# ═══════════════════════════════════════════════════════════
# Upload
# ═══════════════════════════════════════════════════════════

class TestUploadKnowledge:
    """POST /api/v1/knowledge/upload"""

    async def test_upload_valid_txt(self, test_client: tuple[AsyncClient, object], mock_rag):
        client, tenant = test_client
        content = b"Hello world, this is a test document for the knowledge base."
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("test.txt", io.BytesIO(content), "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "test.txt"
        assert data["chunk_count"] >= 1
        assert data["document_id"] > 0
        mock_rag["add"].assert_called_once()

    async def test_upload_empty_file(self, test_client: tuple[AsyncClient, object], mock_rag):
        client, tenant = test_client
        content = b"   \n  \n  "  # whitespace only
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("empty.txt", io.BytesIO(content), "text/plain")},
        )
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    async def test_upload_utf8_chinese(self, test_client: tuple[AsyncClient, object], mock_rag):
        client, tenant = test_client
        content = "这是一段中文测试内容。包含中文标点符号。".encode("utf-8")
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("chinese.txt", io.BytesIO(content), "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "chinese.txt"
        assert data["chunk_count"] >= 1

    async def test_upload_with_persona(
        self, test_client: tuple[AsyncClient, object], db_session, tenant, mock_rag
    ):
        client, _ = test_client
        persona = await _create_test_persona(db_session, tenant)

        content = b"Knowledge for a specific persona."
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("persona_kb.txt", io.BytesIO(content), "text/plain")},
            data={"persona_id": persona.persona_id},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["document_id"] > 0

    async def test_upload_persona_not_found(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        content = b"Knowledge for a nonexistent persona."
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("bad_persona.txt", io.BytesIO(content), "text/plain")},
            data={"persona_id": "nonexistent_persona_999"},
        )
        assert resp.status_code == 404

    async def test_upload_with_custom_chunk_size(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        # Long content that would normally produce more chunks
        content = ("This is a longer test. " * 50).encode("utf-8")
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("long.txt", io.BytesIO(content), "text/plain")},
            data={"chunk_size": "200", "chunk_overlap": "20"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["chunk_count"] >= 1

    async def test_upload_markdown(self, test_client: tuple[AsyncClient, object], mock_rag):
        client, tenant = test_client
        content = b"# Heading\n\nThis is **markdown** content.\n\n- item 1\n- item 2"
        resp = await client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("doc.md", io.BytesIO(content), "text/markdown")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "doc.md"


# ═══════════════════════════════════════════════════════════
# Import URL
# ═══════════════════════════════════════════════════════════

class TestImportUrl:
    """POST /api/v1/knowledge/import-url"""

    async def test_import_url_invalid_scheme(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        resp = await client.post(
            "/api/v1/knowledge/import-url",
            json={"url": "ftp://invalid.example.com"},
        )
        assert resp.status_code == 400
        assert "http" in resp.json()["detail"].lower()

    async def test_import_url_missing_scheme(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        resp = await client.post(
            "/api/v1/knowledge/import-url",
            json={"url": "not-a-url"},
        )
        assert resp.status_code == 400

    async def test_import_url_with_persona_not_found(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        resp = await client.post(
            "/api/v1/knowledge/import-url",
            json={
                "url": "https://example.com",
                "persona_id": "nonexistent_persona_999",
            },
        )
        assert resp.status_code == 404

    async def test_import_url_with_custom_chunk_params(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        """Test that custom chunk params are accepted. Real HTTP fetch will fail."""
        client, tenant = test_client
        resp = await client.post(
            "/api/v1/knowledge/import-url",
            json={
                "url": "https://httpstat.us/404",
                "chunk_size": 300,
                "chunk_overlap": 30,
            },
        )
        # Will fail with HTTP error (not a real page), but params validated
        assert resp.status_code in (400, 422)


# ═══════════════════════════════════════════════════════════
# Search
# ═══════════════════════════════════════════════════════════

class TestSearchKnowledge:
    """POST /api/v1/knowledge/search"""

    async def test_search_empty_results(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        mock_rag["search"].return_value = ""
        resp = await client.post(
            "/api/v1/knowledge/search",
            json={"query": "nothing matches this query"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "nothing matches this query"
        assert data["results"] == []
        assert data["total_found"] == 0

    async def test_search_with_results(
        self, test_client: tuple[AsyncClient, object], db_session, tenant, mock_rag
    ):
        client, _ = test_client
        # Create a document with chunks so the DB lookup can find metadata
        doc = await _create_test_document(db_session, tenant, filename="search_test.txt")
        # The mock returns a formatted result that will be parsed
        mock_rag["search"].return_value = "[相关度: 85%] This is chunk 0 of search_test.txt."
        resp = await client.post(
            "/api/v1/knowledge/search",
            json={"query": "test query", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "test query"
        assert len(data["results"]) >= 1

    async def test_search_with_persona_filter(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        mock_rag["search"].return_value = ""
        resp = await client.post(
            "/api/v1/knowledge/search",
            json={"query": "test", "persona_id": "some_persona"},
        )
        assert resp.status_code == 200
        # Verify the persona_id was passed to the search function
        mock_rag["search"].assert_called_once()
        call_kwargs = mock_rag["search"].call_args.kwargs
        assert call_kwargs.get("persona_id") == "some_persona"

    async def test_search_default_top_k(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        mock_rag["search"].return_value = ""
        resp = await client.post(
            "/api/v1/knowledge/search",
            json={"query": "test"},
        )
        assert resp.status_code == 200
        mock_rag["search"].assert_called_once()
        call_kwargs = mock_rag["search"].call_args.kwargs
        assert call_kwargs.get("top_k") == 5  # default

    async def test_search_custom_top_k(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        mock_rag["search"].return_value = ""
        resp = await client.post(
            "/api/v1/knowledge/search",
            json={"query": "test", "top_k": 10},
        )
        assert resp.status_code == 200
        mock_rag["search"].assert_called_once()
        call_kwargs = mock_rag["search"].call_args.kwargs
        assert call_kwargs.get("top_k") == 10


# ═══════════════════════════════════════════════════════════
# Stats
# ═══════════════════════════════════════════════════════════

class TestKnowledgeStats:
    """GET /api/v1/knowledge/stats"""

    async def test_stats_empty(self, test_client: tuple[AsyncClient, object]):
        client, tenant = test_client
        resp = await client.get("/api/v1/knowledge/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_documents"] == 0
        assert data["total_chunks"] == 0
        assert data["total_characters"] == 0

    async def test_stats_with_documents(
        self, test_client: tuple[AsyncClient, object], db_session, tenant
    ):
        client, _ = test_client
        await _create_test_document(db_session, tenant, filename="doc1.txt", chunks=3)
        await _create_test_document(db_session, tenant, filename="doc2.txt", chunks=2)

        resp = await client.get("/api/v1/knowledge/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_documents"] == 2
        assert data["total_chunks"] == 5
        assert data["total_characters"] > 0

    async def test_stats_with_persona_filter(
        self, test_client: tuple[AsyncClient, object], db_session, tenant
    ):
        client, _ = test_client
        persona = await _create_test_persona(db_session, tenant)
        await _create_test_document(db_session, tenant, filename="p_doc.txt", chunks=2, persona_id=persona.id)

        resp = await client.get(f"/api/v1/knowledge/stats?persona_id={persona.persona_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_documents"] == 1
        assert data["total_chunks"] == 2

    async def test_stats_includes_docs_by_persona(
        self, test_client: tuple[AsyncClient, object], db_session, tenant
    ):
        client, _ = test_client
        persona = await _create_test_persona(db_session, tenant)
        await _create_test_document(db_session, tenant, filename="p_doc.txt", chunks=1, persona_id=persona.id)

        resp = await client.get("/api/v1/knowledge/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["docs_by_persona"]) >= 1
        persona_entry = next(
            (d for d in data["docs_by_persona"] if d["persona_id"] == persona.persona_id),
            None,
        )
        assert persona_entry is not None
        assert persona_entry["doc_count"] >= 1


# ═══════════════════════════════════════════════════════════
# List
# ═══════════════════════════════════════════════════════════

class TestListKnowledge:
    """GET /api/v1/knowledge"""

    async def test_list_empty(self, test_client: tuple[AsyncClient, object]):
        client, tenant = test_client
        resp = await client.get("/api/v1/knowledge")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_list_with_documents(
        self, test_client: tuple[AsyncClient, object], db_session, tenant
    ):
        client, _ = test_client
        await _create_test_document(db_session, tenant, filename="a.txt", chunks=2)
        await _create_test_document(db_session, tenant, filename="b.txt", chunks=1)

        resp = await client.get("/api/v1/knowledge")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["filename"] in ("a.txt", "b.txt")


# ═══════════════════════════════════════════════════════════
# Detail
# ═══════════════════════════════════════════════════════════

class TestGetKnowledge:
    """GET /api/v1/knowledge/{document_id}"""

    async def test_get_existing(
        self, test_client: tuple[AsyncClient, object], db_session, tenant
    ):
        client, _ = test_client
        doc = await _create_test_document(db_session, tenant, filename="detail.txt", chunks=3)

        resp = await client.get(f"/api/v1/knowledge/{doc.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "detail.txt"
        assert data["chunk_count"] == 3
        assert len(data["chunks"]) == 3
        assert data["chunks"][0]["chunk_index"] == 0

    async def test_get_nonexistent(self, test_client: tuple[AsyncClient, object]):
        client, tenant = test_client
        resp = await client.get("/api/v1/knowledge/99999")
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════════
# Delete
# ═══════════════════════════════════════════════════════════

class TestDeleteKnowledge:
    """DELETE /api/v1/knowledge/{document_id}"""

    async def test_delete_existing(
        self, test_client: tuple[AsyncClient, object], db_session, tenant, mock_rag
    ):
        client, _ = test_client
        doc = await _create_test_document(db_session, tenant, filename="delete_me.txt")

        resp = await client.delete(f"/api/v1/knowledge/{doc.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "deleted"
        assert data["document_id"] == doc.id
        mock_rag["delete"].assert_called_once()

    async def test_delete_nonexistent(
        self, test_client: tuple[AsyncClient, object], mock_rag
    ):
        client, tenant = test_client
        resp = await client.delete("/api/v1/knowledge/99999")
        assert resp.status_code == 404

    async def test_delete_then_list(
        self, test_client: tuple[AsyncClient, object], db_session, tenant, mock_rag
    ):
        client, _ = test_client
        doc = await _create_test_document(db_session, tenant, filename="gone.txt")

        await client.delete(f"/api/v1/knowledge/{doc.id}")
        resp = await client.get("/api/v1/knowledge")
        assert resp.status_code == 200
        data = resp.json()
        assert len([d for d in data if d["document_id"] == doc.id]) == 0
