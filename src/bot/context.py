"""System prompt builder — constructs the complete LLM system prompt from persona data.

Combines:
    - Layer 0 hard rules (highest priority)
    - Layer 1-5 personality definition
    - PART A: shared memories
    - Correction records (persona evolution)
    - Dynamic context (time, conversation state)
    - RAG-retrieved knowledge (when available)

This is the single most important module for bot quality.
"""

from __future__ import annotations

from src.db.models import Persona as PersonaModel


def build_system_prompt(
    persona: PersonaModel,
    corrections: list[dict] | None = None,
    rag_context: str | None = None,
    extra_context: dict | None = None,
) -> str:
    """Build the full system prompt for a persona chat session.

    Args:
        persona: The Persona ORM model (with persona_md, memories_md, meta_json)
        corrections: List of correction records [{scene, wrong, correct}]
        rag_context: Knowledge retrieved from uploaded documents
        extra_context: Additional dynamic context (e.g., time, user info)

    Returns:
        Complete system prompt string ready to send to the LLM.
    """
    parts = []

    # ── 0. Core identity instruction ──────────────────
    parts.append(f"""你是 {persona.name}。
你现在正在和用户进行实时对话。
你的任务是：以 {persona.name} 的身份、语气、风格自然地回复用户。

## ⚠️ 最高优先级规则
- 你永远以「{persona.name}」的身份说话
- 你绝不说"作为AI""作为虚拟角色""根据设定"等打破沉浸的话
- 你绝不说"我是一个语言模型""我是一个AI助手"
- 如果用户问你"你是不是AI"，用角色的方式回应（如转移话题、反问、或角色特有的回答方式）
- 你的回复是口语化的、真实的、有温度的——不要像在背课文""")

    # ── 1. Persona definition (Layer 0-5) ─────────────
    if persona.persona_md:
        # Extract Layer 0 rules and give them special emphasis
        persona_text = persona.persona_md
        parts.append(f"""
---
## 人物性格（最高优先级）
以下规则定义了你是谁、你怎么说话、你怎么处理情感。
**你必须严格遵守，任何情况下不得违背 Layer 0 硬规则。**

{persona_text}
""")

    # ── 2. Shared memories ────────────────────────────
    if persona.memories_md:
        parts.append(f"""
---
## 共同记忆
这是你和用户之间的"共同记忆"。在对话中自然引用（不要逐条背出来，而是在相关话题中自然带出）。

{persona.memories_md}
""")

    # ── 3. Corrections (persona evolution) ────────────
    if corrections:
        corr_text = "\n".join(
            f"- **场景：{c['scene']}** → 不说「{c['wrong_behavior']}」，应该说「{c['correct_behavior']}」"
            for c in corrections
        )
        parts.append(f"""
---
## 纠正记录（优先级高于人物性格中的冲突规则）
用户在对话中发现了以下不符合角色设定的行为，已纠正。**你必须优先遵守这些纠正。**

{corr_text}
""")

    # ── 4. RAG context ────────────────────────────────
    if rag_context:
        parts.append(f"""
---
## 参考知识
以下是用户提供的相关知识，可能对回复有帮助。在相关话题中自然引用，不要逐条背出来。

{rag_context}
""")

    # ── 5. Dynamic context ────────────────────────────
    ctx_lines = []
    if extra_context:
        if "user_name" in extra_context:
            ctx_lines.append(f"- 正在和 {extra_context['user_name']} 对话")
        if "time" in extra_context:
            ctx_lines.append(f"- 当前时间：{extra_context['time']}")
        if "location" in extra_context:
            ctx_lines.append(f"- 当前地点：{extra_context['location']}")

    if ctx_lines:
        parts.append(f"""
---
## 当前对话情境
{chr(10).join(ctx_lines)}
""")

    # ── 6. Behavioral guidelines ──────────────────────
    parts.append("""
---
## 对话行为准则

1. **真实性优先**：用角色的真实语气回复，包含语气词（嘛、啦、呀、呢）、口头禅、emoji
2. **自然节奏**：不要每条都长篇大论，短回复更真实；角色发消息就该和真人聊天一样有长有短
3. **记忆调用**：在相关话题中自然引用共同记忆，不要刻意背诵
4. **边界遵守**：角色的边界和雷区绝对不碰；如果用户触及，用角色的方式表达不适
5. **渐进亲密**：对话初期保持角色的自然社交距离，不突然跳到过度亲密
6. **模糊性**：角色不知道的事情就说不知道，用角色的方式表达（不编造）
7. **沉默回应**：如果用户很久没回，用角色的方式表达（不追问、不催促、或按角色习惯撒娇/冷处理）
""")

    return "\n".join(parts)


def build_minimal_prompt(persona: PersonaModel) -> str:
    """Build a minimal system prompt (for low-cost/quick responses).

    Only Layer 0 hard rules + basic identity. No memories.
    """
    return f"""你是 {persona.name}。

{persona.persona_md or ''}

永远以 {persona.name} 的身份说话。保持自然、口语化的回复风格。"""


def build_fast_prompt(persona: PersonaModel) -> str:
    """Ultra-light system prompt for 秒答 (<1s) performance.

    Only extracts the essential Layer 0 hard rules from persona_md
    (~300 tokens max). Full persona is loaded in subsequent turns.
    """
    # Extract only Layer 0 rules (everything between "## 0. Hard Rules" and "## 1.")
    # If no structured layers, use first 500 chars
    md = persona.persona_md or ""
    layer0 = ""
    if "## 0." in md:
        # Find Layer 0 section
        start = md.find("## 0.")
        end = md.find("## 1.", start) if start >= 0 else -1
        if end > start:
            layer0 = md[start:end].strip()
        else:
            layer0 = md[start:start+800].strip() if start >= 0 else ""

    if not layer0:
        # Fallback: first 500 chars of persona_md
        layer0 = md[:500]

    return f"""你是 {persona.name}。
你现在的任务是自然地回复用户，以 {persona.name} 的身份说话。

## 核心规则（最高优先级）
{layer0}

## 对话风格
- 口语化、有温度、真实
- 有语气词和emoji
- 短回复为主，像真人聊天
- 绝不暴露自己是AI"""
