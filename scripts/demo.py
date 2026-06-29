#!/usr/bin/env python3
"""Bot Factory — One-Click Demo Bootstrap

Seeds a demo tenant + 小C (ecommerce assistant) persona with sample
conversations, then starts the API server.

Usage:
    python scripts/demo.py
    python scripts/demo.py --port 8080
    python scripts/demo.py --no-browser

After startup, visit:
    http://localhost:8000/demo       — Branded demo page
    http://localhost:8000/docs       — API documentation
    http://localhost:8000/api/v1/widget/chat — Chat widget
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

DEMO_TENANT_ID = "demo_tenant_001"
DEMO_TENANT_NAME = "Demo Store (小C品牌 demo)"
DEMO_API_KEY = "bf_demo_ecommerce_c_2024"
DEMO_PERSONA_ID = "demo_ecommerce_c"
DEMO_PERSONA_SLUG = "demo_ecommerce_c"

# Set env so the running app uses the demo DB
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./data/bot_factory.db")
os.environ.setdefault("DEBUG", "true")

DATA_DIR = PROJECT_ROOT / "data"
EXES_DIR = PROJECT_ROOT / "exes"


# ═══════════════════════════════════════════════════════════════
# Seed logic (direct DB — no API dependency)
# ═══════════════════════════════════════════════════════════════

async def seed_demo_data():
    """Insert demo tenant + 小C persona + sample conversations directly into DB."""
    from src.db.database import async_session, init_db

    await init_db()

    import sqlalchemy as sa

    from src.db.models import (
        Conversation,
        Message,
        Persona,
        Tenant,
    )

    async with async_session() as db:
        # ── Check if already seeded ─────────────────
        result = await db.execute(
            sa.select(Tenant).where(Tenant.tenant_id == DEMO_TENANT_ID)
        )
        if result.scalar_one_or_none():
            print("  [skip] Demo data already seeded -- skipping")
            return

        # ── 1. Tenant ────────────────────────────────
        tenant = Tenant(
            tenant_id=DEMO_TENANT_ID,
            name=DEMO_TENANT_NAME,
            api_key=DEMO_API_KEY,
        )
        db.add(tenant)
        await db.flush()

        # ── 2. Persona (小C) ─────────────────────────
        persona_dir = EXES_DIR / "ecommerce_assistant"
        persona_md = (persona_dir / "persona.md").read_text(encoding="utf-8")
        memories_md = (persona_dir / "memories.md").read_text(encoding="utf-8")
        meta_json = json.loads((persona_dir / "meta.json").read_text(encoding="utf-8"))

        persona = Persona(
            tenant_id=tenant.id,
            persona_id=DEMO_PERSONA_ID,
            name="小C",
            slug=DEMO_PERSONA_SLUG,
            persona_md=persona_md,
            memories_md=memories_md,
            meta_json=meta_json,
            is_active=True,
        )
        db.add(persona)
        await db.flush()

        # ── 3. Sample conversations ──────────────────
        samples_path = persona_dir / "sample_conversations.json"
        if samples_path.exists():
            samples = json.loads(samples_path.read_text(encoding="utf-8"))
        else:
            samples = _default_samples()

        for conv_data in samples:
            conv = Conversation(
                tenant_id=tenant.id,
                persona_id=persona.id,
                conversation_id=conv_data["conversation_id"],
                title=conv_data.get("title", "未命名对话"),
            )
            db.add(conv)
            await db.flush()

            for msg_data in conv_data["messages"]:
                msg = Message(
                    conversation_id=conv.id,
                    role=msg_data["role"],
                    content=msg_data["content"],
                    tokens_used=msg_data.get("tokens_used", 0),
                )
                db.add(msg)

        await db.commit()

    n_convs = len(json.loads(samples_path.read_text(encoding="utf-8")) if samples_path.exists() else _default_samples())
    print(f"  [OK] Seeded: 1 tenant + 1 persona (xiao C) + {n_convs} sample conversations")


def _default_samples() -> list[dict]:
    """Fallback sample conversations if JSON file is missing."""
    return [
        {
            "conversation_id": "demo_conv_001",
            "title": "退换货咨询",
            "messages": [
                {"role": "user", "content": "你好，我上周买了一个香薰蜡烛，收到发现有点瑕疵，能退吗？", "tokens_used": 0},
                {"role": "assistant", "content": "亲，可以的哦～ 7天内无理由退换，小C帮您安排 😊\n\n方便拍一下瑕疵位置给小C看看吗？这样我们能更快帮您处理，也让仓库那边注意质检～", "tokens_used": 0},
                {"role": "user", "content": "好的，我拍一下。顺便问下运费险包含的吧？"},
                {"role": "assistant", "content": "亲放心，咱家运费险是包含的，退换货运费由我们承担～\n\n您把照片发给小C，我马上帮您提交售后工单 👌"},
            ],
        },
        {
            "conversation_id": "demo_conv_002",
            "title": "促销活动咨询",
            "messages": [
                {"role": "user", "content": "小C你好，我看到你们家有个满减活动，能介绍一下吗？"},
                {"role": "assistant", "content": "亲好呀！小C帮您梳理一下最近的优惠哈～ ✨\n\n🛍️ 目前有这些活动：\n• 新人首单减20\n• 满199减30，满399减80\n• 好友拼团3人成团享8折\n• 每月18号会员日，全场9折！\n\n亲想买什么类型的呢？小C帮您算算怎么凑单最划算～"},
                {"role": "user", "content": "我想买点护肤品和茶，预算大概300左右"},
                {"role": "assistant", "content": "好的呢！300的预算刚好可以凑满399减80哦～ 小C帮您算算：\n\n假设挑到400的东西，减80后只要320，相当于打8折！比单买划算很多 😊\n\n亲想看看我们家的护肤套装还是花茶礼盒？小C可以帮您精准推荐～"},
            ],
        },
        {
            "conversation_id": "demo_conv_003",
            "title": "物流查询",
            "messages": [
                {"role": "user", "content": "小C帮我查一下物流，订单号是 DD20240615001"},
                {"role": "assistant", "content": "亲稍等哈，小C帮您查一下物流～ 🔍"},
                {"role": "user", "content": "好的"},
                {"role": "assistant", "content": "亲久等了！小C查到您的订单 DD20240615001 目前状态：\n\n📦 已发货 — 顺丰快递\n🚚 当前在【上海分拣中心】\n📅 预计6月17日送达\n\n快递单号：SF1234567890\n\n一般48小时内就能到，亲再耐心等等哈～ 有其他问题随时找小C 💪"},
                {"role": "user", "content": "好的谢谢！"},
                {"role": "assistant", "content": "不客气哒～ 祝亲收到满意的宝贝！还有其他小C可以帮您的吗？🌸"},
            ],
        },
    ]


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Bot Factory — One-Click Demo")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser")
    parser.add_argument("--seed-only", action="store_true", help="Only seed DB, don't start server")
    args = parser.parse_args()

    os.environ.setdefault("PORT", str(args.port))

    print()
    print("=" * 60)
    print("  [Bot Factory]  Demo Mode")
    print("=" * 60)
    print()

    # ── Seed ──────────────────────────────────────
    print("[*] Seeding demo data...")
    asyncio.run(seed_demo_data())
    print()

    if args.seed_only:
        print("[OK] Seed complete. Run `python -m src.main` to start.")
        return

    # ── Print access info ─────────────────────────
    url = f"http://localhost:{args.port}"
    print("-" * 60)
    print("  >>> Starting server...")
    print()
    print("  Demo Page:     " + url + "/demo")
    print("  API Docs:      " + url + "/docs")
    print("  Chat Widget:   " + url + "/api/v1/widget/chat")
    print()
    print("  Demo API Key:  " + DEMO_API_KEY)
    print("  Demo Persona:  " + DEMO_PERSONA_ID + " (xiao C - ecommerce)")
    print()
    print("  Connect to the chat widget with:")
    print(f"    {url}/api/v1/widget/chat?api_url={url}/api/v1&api_key={DEMO_API_KEY}&persona_id={DEMO_PERSONA_ID}")
    print("-" * 60)
    print()

    # ── Open browser ───────────────────────────────
    if not args.no_browser:
        import webbrowser
        time.sleep(1.5)
        print("[*] Opening demo page in browser...")
        webbrowser.open(f"{url}/demo")

    # ── Start server ───────────────────────────────
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
