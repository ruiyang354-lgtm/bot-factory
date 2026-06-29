"""Tests for content safety module — sensitive word filtering, length/rate validation."""

import pytest
from src.bot.safety import (
    check_sensitive_words,
    check_message_length,
    sanitize_text,
    moderate_message,
    check_message_cooldown,
    SafetyResult,
    _last_message_time,
    MAX_MESSAGE_LENGTH,
    MIN_MESSAGE_LENGTH,
)


class TestSensitiveWords:
    """Sensitive word pattern matching."""

    def test_normal_message_passes(self):
        result = check_sensitive_words("你好，请问有什么可以帮助的？")
        assert result.is_safe is True
        assert result.blocked_reason is None
        assert result.matched_patterns == []

    def test_normal_english_passes(self):
        result = check_sensitive_words("Hello, how are you doing today?")
        assert result.is_safe is True

    def test_chinese_profanity_blocked(self):
        result = check_sensitive_words("你是傻逼吗？滚蛋！")
        assert result.is_safe is False
        assert "中文脏话" in result.blocked_reason
        assert "中文脏话/辱骂" in result.matched_patterns

    def test_english_profanity_blocked(self):
        result = check_sensitive_words("What the fuck is this shit?")
        assert result.is_safe is False
        assert any("英文" in p for p in result.matched_patterns)

    def test_violence_threat_blocked(self):
        result = check_sensitive_words("我要杀了你炸了这里")
        assert result.is_safe is False
        assert any("暴力" in p for p in result.matched_patterns)

    def test_gambling_blocked(self):
        result = check_sensitive_words("来我们赌场玩六合彩吧")
        assert result.is_safe is False
        assert any("赌博" in p for p in result.matched_patterns)

    def test_fraud_patterns_blocked(self):
        result = check_sensitive_words("日赚1000元刷单兼职日结稳赚不赔")
        assert result.is_safe is False
        assert any("诈骗" in p for p in result.matched_patterns)

    def test_phone_number_detected(self):
        result = check_sensitive_words("我的电话是13812345678")
        assert result.is_safe is False
        assert "手机号泄露" in result.matched_patterns

    def test_id_card_detected(self):
        result = check_sensitive_words("身份证号是110101199003074519")
        assert result.is_safe is False
        assert "身份证号泄露" in result.matched_patterns

    def test_multiple_patterns_reported(self):
        result = check_sensitive_words("傻逼去死吧 fuck 13800001111")
        assert result.is_safe is False
        assert len(result.matched_patterns) >= 2

    def test_empty_string_passes(self):
        result = check_sensitive_words("")
        assert result.is_safe is True

    def test_case_insensitive_english(self):
        result = check_sensitive_words("FUCK ShIt")
        assert result.is_safe is False


class TestMessageLength:
    """Message length validation."""

    def test_empty_message_rejected(self):
        err = check_message_length("")
        assert err is not None
        assert "不能为空" in err

    def test_whitespace_only_rejected(self):
        err = check_message_length("   \n  \t  ")
        assert err is not None
        assert "不能为空" in err

    def test_valid_message_accepted(self):
        err = check_message_length("你好世界")
        assert err is None

    def test_too_long_message_rejected(self):
        long_msg = "x" * (MAX_MESSAGE_LENGTH + 1)
        err = check_message_length(long_msg)
        assert err is not None
        assert str(MAX_MESSAGE_LENGTH) in err

    def test_boundary_length_accepted(self):
        msg = "你好" * (MAX_MESSAGE_LENGTH // 2)
        if len(msg) > MAX_MESSAGE_LENGTH:
            msg = msg[:MAX_MESSAGE_LENGTH]
        err = check_message_length(msg)
        assert err is None

    def test_single_char_accepted(self):
        err = check_message_length("好")
        assert err is None


class TestSanitize:
    """Text sanitization."""

    def test_sanitize_replaces_sensitive_words(self):
        cleaned = sanitize_text("傻逼滚蛋")
        assert "***" in cleaned

    def test_sanitize_preserves_safe_text(self):
        original = "今天天气真好"
        cleaned = sanitize_text(original)
        assert cleaned == original

    def test_sanitize_mixed_content(self):
        cleaned = sanitize_text("你好，傻逼是你吗")
        assert "你好" in cleaned
        assert "***" in cleaned
        assert "傻逼" not in cleaned

    def test_sanitize_phone_number(self):
        cleaned = sanitize_text("联系13812345678我")
        assert "13812345678" not in cleaned


class TestModerateMessage:
    """Full moderation pipeline."""

    @pytest.mark.asyncio
    async def test_normal_message_safe(self):
        result = await moderate_message("你好啊")
        assert result.is_safe is True

    @pytest.mark.asyncio
    async def test_empty_message_blocked(self):
        result = await moderate_message("")
        assert result.is_safe is False

    @pytest.mark.asyncio
    async def test_sensitive_message_blocked(self):
        result = await moderate_message("你是傻逼")
        assert result.is_safe is False

    @pytest.mark.asyncio
    async def test_sanitize_mode_returns_safe(self):
        result = await moderate_message("你是傻逼吗", block_sensitive=False)
        assert result.is_safe is True
        assert result.sanitized_text is not None
        assert "***" in result.sanitized_text

    @pytest.mark.asyncio
    async def test_sanitize_preserves_safe_parts(self):
        result = await moderate_message("你好傻逼再见", block_sensitive=False)
        assert result.is_safe is True
        assert "你好" in result.sanitized_text
        assert "再见" in result.sanitized_text

    @pytest.mark.asyncio
    async def test_skip_length_check(self):
        result = await moderate_message("", check_length=False, block_sensitive=False)
        # Empty passes when length check is skipped
        assert result.is_safe is True


class TestMessageCooldown:
    """Message rate limiting (cooldown)."""

    def setup_method(self):
        _last_message_time.clear()

    def test_first_message_passes(self):
        err = check_message_cooldown("session-1")
        assert err is None

    def test_immediate_second_message_blocked(self):
        check_message_cooldown("session-2")
        err = check_message_cooldown("session-2")
        assert err is not None
        assert "等待" in err

    def test_different_sessions_independent(self):
        check_message_cooldown("user-a")
        err = check_message_cooldown("user-b")
        assert err is None

    def test_custom_interval_respected(self):
        check_message_cooldown("s3", min_interval_ms=200)
        err = check_message_cooldown("s3", min_interval_ms=200)
        assert err is not None
