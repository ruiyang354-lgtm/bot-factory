"""Content safety — sensitive word filtering and content moderation.

Provides:
- Sensitive word matching (exact + fuzzy)
- Message length / rate validation
- Pluggable content moderation pipeline
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from loguru import logger

# ── Default sensitive words (Chinese/English) ───────────
# In production, load from a file or database per tenant.
DEFAULT_SENSITIVE_PATTERNS: list[tuple[str, str]] = [
    # (pattern, description)
    # Profanity / abuse
    (r"(?:fuck|shit|damn|asshole|bitch|bastard)", "英文脏话"),
    (r"(?:操|艹|草泥马|他妈|你妈|特么|傻逼|傻叉|脑残|智障|废物|垃圾人|贱人|婊|滚蛋|去死)", "中文脏话/辱骂"),
    # Violence / threats
    (r"(?:杀|砍死|弄死|灭了你|炸了|恐怖袭击|炸弹)", "暴力/威胁"),
    # Sexual content
    (r"(?:性交|做爱|裸体|色情|淫|黄片|AV|porn|sex)", "色情内容"),
    # Gambling
    (r"(?:赌博|赌场|博彩|彩票|六合彩|casino|gambling)", "赌博内容"),
    # Fraud / scams
    (r"(?:转账|汇款|打钱|投资理财|稳赚|暴利|日赚|网赚|刷单|兼职日结)", "疑似诈骗"),
    # Personal info leakage — use (?<!\d)/(?!\d) instead of \b for Chinese compatibility
    (r"(?<!\d)1[3-9]\d{9}(?!\d)", "手机号泄露"),
    (r"(?<!\d)\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)", "身份证号泄露"),
]

# Pre-compiled patterns
_COMPILED: list[tuple[re.Pattern, str]] = [
    (re.compile(p, re.IGNORECASE), desc)
    for p, desc in DEFAULT_SENSITIVE_PATTERNS
]

# ── Message length limits ─────────────────────────────
MAX_MESSAGE_LENGTH = 4000   # Characters
MIN_MESSAGE_LENGTH = 1

# ── Rate config (cooldown between messages per session) ──
MIN_MESSAGE_INTERVAL_MS = 500  # Minimum ms between messages from same session


@dataclass
class SafetyResult:
    """Result of a content safety check."""
    is_safe: bool = True
    blocked_reason: str | None = None
    matched_patterns: list[str] = field(default_factory=list)
    sanitized_text: str | None = None


def check_sensitive_words(text: str) -> SafetyResult:
    """Check text against sensitive word patterns.

    Returns a SafetyResult with matched patterns if any are found.
    """
    matched = []
    for pattern, desc in _COMPILED:
        if pattern.search(text):
            matched.append(desc)

    if matched:
        return SafetyResult(
            is_safe=False,
            blocked_reason=f"内容包含敏感信息: {', '.join(matched)}",
            matched_patterns=matched,
        )

    return SafetyResult(is_safe=True)


def check_message_length(text: str) -> str | None:
    """Validate message length. Returns error message if invalid."""
    if len(text.strip()) < MIN_MESSAGE_LENGTH:
        return "消息不能为空"
    if len(text) > MAX_MESSAGE_LENGTH:
        return f"消息过长 ({len(text)}/{MAX_MESSAGE_LENGTH} 字符)"
    return None


def sanitize_text(text: str) -> str:
    """Remove/replace sensitive content from text (best-effort)."""
    sanitized = text
    for p, _desc in _COMPILED:
        # Replace matched content with ***
        sanitized = p.sub("***", sanitized)
    return sanitized


async def moderate_message(
    text: str,
    tenant_id: str | None = None,
    persona_id: str | None = None,
    check_length: bool = True,
    block_sensitive: bool = True,
) -> SafetyResult:
    """Full content moderation pipeline.

    Args:
        text: The user message to moderate.
        tenant_id: Optional tenant context (for tenant-specific rules).
        persona_id: Optional persona context.
        check_length: Whether to enforce message length limits.
        block_sensitive: If True, block messages with sensitive words.
                        If False, sanitize instead.

    Returns:
        SafetyResult indicating whether the message is safe to process.
    """
    # ── Step 1: Length check ─────────────────────────
    if check_length:
        err = check_message_length(text)
        if err:
            logger.info(f"[safety] Message blocked (length): tenant={tenant_id} reason={err}")
            return SafetyResult(is_safe=False, blocked_reason=err)

    # ── Step 2: Sensitive word check ─────────────────
    result = check_sensitive_words(text)
    if not result.is_safe:
        logger.info(
            f"[safety] Message blocked (sensitive): tenant={tenant_id} "
            f"patterns={result.matched_patterns} text_preview={text[:80]}"
        )
        if block_sensitive:
            return result
        else:
            # Sanitize instead of blocking
            sanitized = sanitize_text(text)
            result.sanitized_text = sanitized
            result.is_safe = True
            return result

    return SafetyResult(is_safe=True)


# ── Simple rate limiter (in-memory, per "session") ──────
import threading

_last_message_time: dict[str, float] = {}
_last_message_time_lock = threading.Lock()


def check_message_cooldown(
    session_key: str,
    min_interval_ms: int = MIN_MESSAGE_INTERVAL_MS,
) -> str | None:
    """Check if a session sent messages too fast. Returns cooldown msg if so."""
    import time
    now = time.time() * 1000
    with _last_message_time_lock:
        last = _last_message_time.get(session_key, 0)
        elapsed = now - last
        if elapsed < min_interval_ms:
            return f"发送太快，请等待 {int((min_interval_ms - elapsed) / 1000)} 秒"
        _last_message_time[session_key] = now
    return None
