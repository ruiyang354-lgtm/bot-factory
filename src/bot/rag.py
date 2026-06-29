"""RAG (Retrieval-Augmented Generation) pipeline.

Upload customer documents → chunk → embed → store in ChromaDB.
Query: user question → embed → search → inject top-K chunks into system prompt.

Performance notes for "秒答" target (<1s):
  - ChromaDB PersistentClient is a module-level singleton (init costs 200-500ms)
  - Embedding model preloaded at import time (first load costs 1-3s)
  - DeepSeek API does NOT support embeddings → skip API attempt for DeepSeek
  - API-based embedding only attempted for providers that support it
"""

from __future__ import annotations

import time
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src.config import settings

# ── Text Splitter ────────────────────────────────────
_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    length_function=len,
)


def _get_splitter(chunk_size: int = 500, chunk_overlap: int = 50) -> RecursiveCharacterTextSplitter:
    """Get a text splitter — reuses the default if params match, else creates a new one."""
    if chunk_size == 500 and chunk_overlap == 50:
        return _text_splitter
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        length_function=len,
    )


def chunk_text(text: str, metadata: dict | None = None,
               chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    """Split a document into overlapping chunks.

    Args:
        text: Raw document text
        metadata: Optional metadata to attach to each chunk
        chunk_size: Max characters per chunk
        chunk_overlap: Overlap between adjacent chunks

    Returns:
        List of {content, metadata, chunk_index}
    """
    splitter = _get_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_text(text)
    meta = metadata or {}
    return [
        {
            "content": chunk,
            "metadata": {**meta, "chunk_index": i, "chunk_count": len(chunks)},
            "chunk_index": i,
        }
        for i, chunk in enumerate(chunks)
    ]


# ── Embedding ────────────────────────────────────────
# ── Providers that actually support /v1/embeddings ─────
# DeepSeek does NOT have an embedding endpoint — skip API for it.
_EMBEDDING_PROVIDERS = {"openai", "qwen"}  # dashscope supports it; openai does too


def _should_try_api_embedding() -> bool:
    """Only attempt API embedding for providers that support it."""
    provider = settings.default_llm.lower()
    if provider not in _EMBEDDING_PROVIDERS:
        return False
    if provider == "openai" and not settings.openai_api_key:
        return False
    if provider == "qwen" and not settings.dashscope_api_key:
        return False
    return True


# ── Local embedding model (preload at import time) ─────
# This is the biggest single optimization: eliminates 1-3s first-call penalty.
_embed_model = None


def _get_embed_model():
    """Return the preloaded sentence-transformers model (loads on first call)."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = settings.embedding_model
        device = settings.embedding_device
        t0 = time.perf_counter()
        logger.info(f"[rag] Loading embedding model: {model_name} on {device}")
        _embed_model = SentenceTransformer(model_name, device=device)
        logger.info(f"[rag] Embedding model loaded in {(time.perf_counter()-t0)*1000:.0f}ms")
    return _embed_model


def preload_embedding_model():
    """Preload the embedding model (call at startup)."""
    _get_embed_model()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts.

    Fast path: uses local sentence-transformers directly (avoids API round-trip).
    API path (OpenAI/Qwen only): tries remote embedding first, falls back to local.
    """
    # ── Fast path: skip API for providers that don't support embeddings ──
    if not _should_try_api_embedding():
        return await _embed_local(texts)

    # ── Try API-based embedding (OpenAI / DashScope only) ──
    try:
        from openai import AsyncOpenAI

        if settings.openai_api_key:
            client = AsyncOpenAI(api_key=settings.openai_api_key)
        elif settings.dashscope_api_key:
            client = AsyncOpenAI(
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
            )
        else:
            raise ValueError("No embedding API key configured")

        resp = await client.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        logger.debug(f"[rag] API embedding OK ({len(resp.data)} vectors)")
        return [d.embedding for d in resp.data]

    except Exception as e:
        logger.warning(f"[rag] Embedding API failed ({e}), using local model")

    return await _embed_local(texts)


async def _embed_local(texts: list[str]) -> list[list[float]]:
    """Generate embeddings via local sentence-transformers model."""
    model = _get_embed_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return [emb.tolist() for emb in embeddings]


# ── ChromaDB Backend (singleton) ──────────────────
# Creating a PersistentClient is expensive (~200-500ms) because it initializes
# DuckDB and reads parquet metadata. Keep ONE instance for the process lifetime.
_chroma_client = None


def _get_chroma_client():
    """Return the singleton ChromaDB PersistentClient."""
    global _chroma_client
    if _chroma_client is None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        persist_dir = settings.chroma_persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        _chroma_client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info(
            f"[rag] ChromaDB client initialized in {(time.perf_counter()-t0)*1000:.0f}ms"
        )
    return _chroma_client


def _get_chroma_collection(collection_name: str = "bot_factory_knowledge"):
    """Get or create a ChromaDB collection (uses singleton client)."""
    client = _get_chroma_client()
    return client.get_or_create_collection(name=collection_name)


async def add_to_knowledge_base(
    document_id: int,
    chunks: list[dict],
    collection_name: str = "bot_factory_knowledge",
    extra_metadata: dict | None = None,
):
    """Add document chunks to the vector store.

    Args:
        document_id: DB document ID for tracking
        chunks: List of {content, metadata, chunk_index}
        collection_name: ChromaDB collection name
        extra_metadata: Extra metadata to merge into every chunk (e.g. persona_id)
    """
    if not chunks:
        return

    collection = _get_chroma_collection(collection_name)

    texts = [c["content"] for c in chunks]
    embeddings = await embed_texts(texts)

    ids = [f"doc_{document_id}_chunk_{c['chunk_index']}" for c in chunks]
    base_meta = {"document_id": document_id}
    if extra_metadata:
        base_meta.update(extra_metadata)
    metadatas = [{**c["metadata"], **base_meta} for c in chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    logger.info(f"[rag] Added {len(chunks)} chunks from document {document_id} to knowledge base")


async def search_knowledge_base(
    query: str,
    top_k: int = 5,
    persona_id: str | None = None,
    collection_name: str = "bot_factory_knowledge",
) -> str:
    """Search the knowledge base for relevant content.

    Args:
        query: User's question/message
        top_k: Number of chunks to retrieve
        persona_id: Optional filter by persona
        collection_name: ChromaDB collection name

    Returns:
        Formatted string of retrieved chunks for injection into system prompt.
        Returns empty string if collection is empty or search fails.
    """
    t0 = time.perf_counter()
    try:
        collection = _get_chroma_collection(collection_name)

        # Fast-path: skip embedding if collection is empty
        if collection.count() == 0:
            logger.debug(f"[rag] Collection empty, skipping search ({(time.perf_counter()-t0)*1000:.0f}ms)")
            return ""

        # Generate query embedding
        query_embedding = await embed_texts([query])

        # Build where filter
        where_filter = None
        if persona_id:
            where_filter = {"persona_id": persona_id}

        try:
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=top_k,
                where=where_filter,
            )
        except Exception as query_err:
            # Dimension mismatch or corrupt collection — clear and recreate
            logger.warning(
                f"[rag] Query failed (dimension mismatch?), clearing collection: {query_err}"
            )
            client = _get_chroma_client()
            try:
                client.delete_collection(collection_name)
            except Exception:
                pass
            return ""

        if not results["documents"] or not results["documents"][0]:
            return ""

        chunks = []
        for doc, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            relevance = max(0, 1 - distance) if distance else 1.0
            chunks.append(f"[相关度: {relevance:.0%}] {doc}")

        logger.debug(
            f"[rag] Search found {len(chunks)} chunks in "
            f"{(time.perf_counter()-t0)*1000:.0f}ms"
        )
        return "\n\n".join(chunks)

    except Exception as e:
        logger.warning(f"[rag] Search failed in {(time.perf_counter()-t0)*1000:.0f}ms: {e}")
        return ""


async def delete_from_knowledge_base(
    document_id: int,
    collection_name: str = "bot_factory_knowledge",
):
    """Remove all chunks for a document from the vector store."""
    try:
        collection = _get_chroma_collection(collection_name)
        collection.delete(where={"document_id": document_id})
        logger.info(f"[rag] Deleted chunks for document {document_id}")
    except Exception as e:
        logger.warning(f"[rag] Delete failed for document {document_id}: {e}")


# ── Startup preload ──────────────────────────────────
def preload_rag():
    """Preload embedding model + ChromaDB client at process startup.

    Call from lifespan() so the first chat request doesn't pay:
      - 1-3s for sentence-transformers model load
      - 200-500ms for ChromaDB PersistentClient init
    """
    _get_embed_model()
    _get_chroma_client()
    logger.info("[rag] RAG subsystem ready (embedding model + ChromaDB warmed up)")
