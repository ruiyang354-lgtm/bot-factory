# 🤖 Bot Factory — AI Personality Factory

**Build an AI chatbot that thinks, talks, and acts like a specific person.**

Built on the [create-ex](https://github.com) framework — distill anyone into an AI persona using their chat logs, photos, and social media. Then chat with them via streaming API.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Bot Factory API v1                      │
│                   (FastAPI + Python)                      │
├─────────────────────────────────────────────────────────┤
│  POST /api/v1/personas     Create persona from intake     │
│  GET  /api/v1/personas     List all personas              │
│  PUT  /api/v1/personas/:id Evolve / correct a persona     │
│  POST /api/v1/chat/:id     Chat with a persona (SSE)      │
│  GET  /api/v1/chat/:id/history  Conversation history      │
│  GET  /api/v1/widget/chat  Web chat widget                │
│  POST /api/v1/channels/wechat-mp  WeChat MP callback      │
│  POST /api/v1/channels/feishu    Feishu event callback    │
├─────────────────────────────────────────────────────────┤
│  parsers/       llm/            db/           bot/        │
│  wechat         router        models        context       │
│  imessage       analyzer      migrations    session        │
│  sms            builder                     memory         │
│  photo          stream                      rag            │
│  social                                     channels       │
│                                             safety         │
├─────────────────────────────────────────────────────────┤
│  PostgreSQL + pgvector  │     ChromaDB       │  Disk   │
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites
- Python 3.11+
- Docker (for PostgreSQL)

### 1. Clone & Setup

```bash
git clone <repo-url> bot-factory
cd bot-factory

# Create .env from template
cp .env.example .env
# Edit .env — add at least one LLM API key (ANTHROPIC_API_KEY, etc.)

# Install dependencies
pip install -e ".[dev]"
```

### 2. Start Infrastructure

```bash
docker compose up -d db
```

### 3. Run API

```bash
python -m src.main
# → http://localhost:8000
# → Swagger UI: http://localhost:8000/docs
```

### 4. Create a Persona

```bash
# Step 1: Create a tenant (get your API key)
curl -X POST http://localhost:8000/api/v1/admin/tenants \
  -H "Content-Type: application/json" \
  -d '{"name": "my-first-bot"}'

# Step 2: Create a persona
curl -X POST http://localhost:8000/api/v1/personas \
  -H "Content-Type: application/json" \
  -H "X-API-Key: bf_YOUR_KEY_HERE" \
  -d '{
    "name": "小美",
    "basic_info": "24岁，上海人，产品经理",
    "personality_profile": "温柔细心，喜欢用emoji，偶尔毒舌"
  }'

# Step 3: Chat!
curl -X POST http://localhost:8000/api/v1/chat/p_YOUR_PERSONA_ID \
  -H "Content-Type: application/json" \
  -H "X-API-Key: bf_YOUR_KEY_HERE" \
  -d '{
    "persona_id": "p_YOUR_PERSONA_ID",
    "message": "今天过得怎么样？"
  }'
```

## Project Structure

```
bot-factory/
├── pyproject.toml              # Dependencies & build config
├── .env.example                # Configuration template
├── Dockerfile                  # Container build
├── docker-compose.yml          # PostgreSQL + API
├── README.md                   # ← This file
│
├── src/
│   ├── main.py                 # FastAPI app entry point
│   ├── config.py               # Settings (from .env)
│   │
│   ├── parsers/                # Data import (from create-ex)
│   │   ├── wechat_parser.py    #   WeChat chat logs
│   │   ├── imessage_parser.py  #   iMessage (macOS chat.db)
│   │   ├── sms_parser.py       #   Android SMS Backup
│   │   ├── photo_analyzer.py   #   Photo EXIF metadata
│   │   ├── social_media_parser.py  # Weibo/Douban/小红书/Instagram
│   │   ├── skill_writer.py     #   Persona file writer
│   │   └── version_manager.py  #   Version backup/rollback
│   │
│   ├── prompts/                # LLM prompt templates (from create-ex)
│   │   ├── intake.md           #   3-question intake
│   │   ├── persona_analyzer.md #   Material → personality analysis
│   │   ├── persona_builder.md  #   Analysis → persona.md
│   │   ├── memories_analyzer.md#   Material → memory extraction
│   │   ├── memories_builder.md #   Analysis → memories.md
│   │   ├── merger.md           #   Incremental update logic
│   │   └── correction_handler.md   # User correction handling
│   │
│   ├── llm/                    # LLM orchestration (Phase 1)
│   │   ├── router.py           #   Claude/Qwen/DeepSeek routing
│   │   ├── analyzer.py         #   Material analysis pipeline
│   │   ├── builder.py          #   Persona generation pipeline
│   │   └── stream.py           #   Streaming response wrapper
│   │
│   ├── api/                    # REST API (Phase 2)
│   │   ├── schemas.py          #   Pydantic request/response models
│   │   ├── dependencies.py     #   Auth (X-API-Key) dependency
│   │   └── routes/
│   │       ├── personas.py     #   Persona CRUD endpoints
│   │       ├── chat.py         #   Chat + conversation endpoints
│   │       ├── knowledge.py    #   Knowledge base (upload/search/import/stats)
│   │       ├── channels.py     #   WeChat MP + Feishu webhooks
│   │       └── admin.py        #   Tenant management + dashboard
│   │
│   ├── db/                     # Database (Phase 2)
│   │   ├── database.py         #   Async SQLAlchemy engine
│   │   ├── models.py           #   ORM models (Persona, Conversation, etc.)
│   │   └── migrations/         #   Alembic migrations
│   │
│   ├── bot/                    # Bot runtime (Phase 3)
│   │   ├── context.py          #   System prompt builder
│   │   ├── session.py          #   Conversation session manager
│   │   ├── memory.py           #   Sliding window + summary memory
│   │   ├── rag.py              #   Document RAG + embeddings
│   │   ├── chat_pipeline.py    #   Shared chat pipeline (HTTP + channels)
│   │   ├── safety.py           #   Content safety + rate limiting
│   │   └── channels/           #   Messaging platform adapters
│   │       ├── wechat_mp.py    #     WeChat Official Account
│   │       ├── feishu.py       #     Feishu / Lark
│   │       └── web_widget.py   #     Embeddable web chat widget
│   │
│   └── storage/                # Storage abstraction
│       ├── file_storage.py     #   File-based (exes/ directory)
│       └── db_storage.py       #   Database-backed storage
│
├── tests/                      # Test suite
├── exes/                       # Persona outputs (compat with create-ex)
├── data/                       # Uploaded materials
└── chroma_data/                # ChromaDB persistent data
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/admin/tenants` | Create tenant (get API key) |
| `GET` | `/api/v1/admin/tenants/me` | Get my tenant info |
| `GET` | `/api/v1/admin/stats` | Usage stats |
| `POST` | `/api/v1/personas` | Create persona |
| `GET` | `/api/v1/personas` | List personas |
| `GET` | `/api/v1/personas/:id` | Get persona detail |
| `PUT` | `/api/v1/personas/:id` | Update/evolve persona |
| `DELETE` | `/api/v1/personas/:id` | Delete persona |
| `GET` | `/api/v1/personas/:id/corrections` | Evolution history |
| `POST` | `/api/v1/chat/:persona_id` | Chat with persona |
| `GET` | `/api/v1/chat/:persona_id/history` | Conversation list |
| `GET` | `/api/v1/chat/:persona_id/history/:conv_id` | Conversation detail |
| `POST` | `/api/v1/knowledge/upload` | Upload document (txt/md/pdf) |
| `POST` | `/api/v1/knowledge/import-url` | Import knowledge from URL |
| `POST` | `/api/v1/knowledge/search` | Search knowledge base |
| `GET` | `/api/v1/knowledge/stats` | Knowledge base statistics |
| `GET` | `/api/v1/knowledge` | List documents |
| `GET` | `/api/v1/knowledge/:id` | Get document with chunks |
| `DELETE` | `/api/v1/knowledge/:id` | Delete document |
| `GET` | `/api/v1/widget/chat` | Web chat widget (HTML) |
| `GET` | `/api/v1/widget/embed` | Embeddable chat widget (JS) |
| `GET` | `/api/v1/channels/wechat-mp` | WeChat MP URL verification |
| `POST` | `/api/v1/channels/wechat-mp` | WeChat MP message callback |
| `POST` | `/api/v1/channels/feishu` | Feishu event subscription |

## Phases

| Phase | Status | Description |
|-------|--------|-------------|
| **0** | 🟢 Done | Project skeleton, parser migration, DB models, Docker, config |
| **1** | 🟢 Done | LLM orchestration (router, analyzer, builder, streaming) |
| **2** | 🟢 Done | Full API + auth + multi-tenancy + RAG + knowledge base |
| **3** | 🟢 Done | Bot runtime (context, session, memory, safety, corrections) |
| **4** | 🟢 Done | Channels (WeChat MP, Feishu) + Web widget + Alembic migrations |
| **5** | ⬜ Planned | Demo persona + deployment guides |

## License

MIT
