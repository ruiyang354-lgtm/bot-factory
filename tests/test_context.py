"""Tests for system prompt builder — constructs LLM system prompts from persona data."""

import pytest
from datetime import datetime, timezone

from src.bot.context import build_system_prompt, build_minimal_prompt


class MockPersona:
    """A plain object mimicking the Persona ORM model for tests."""
    def __init__(self, name="测试角色", persona_md="", memories_md="", meta_json=None):
        self.name = name
        self.slug = "test-role"
        self.persona_md = persona_md
        self.memories_md = memories_md
        self.meta_json = meta_json or {}
        self.persona_id = "p_test"
        self.version = 1
        self.is_active = True


def _make_persona(name="测试角色", persona_md="", memories_md="", meta_json=None):
    """Create a mock persona object with plain attributes (no MagicMock)."""
    return MockPersona(name=name, persona_md=persona_md, memories_md=memories_md, meta_json=meta_json)


class TestBuildSystemPrompt:
    """Full system prompt construction."""

    def test_includes_persona_name(self):
        persona = _make_persona(name="小美")
        prompt = build_system_prompt(persona)
        assert "小美" in prompt

    def test_includes_hard_rules(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona)
        assert "最高优先级规则" in prompt
        assert "语言模型" in prompt
        assert "AI助手" in prompt

    def test_includes_persona_definition(self):
        persona = _make_persona(
            name="茉莉",
            persona_md="## Layer 0\n你是一个时尚顾问，说话温柔。",
        )
        prompt = build_system_prompt(persona)
        assert "Layer 0" in prompt
        assert "时尚顾问" in prompt
        assert "人物性格" in prompt

    def test_includes_memories(self):
        persona = _make_persona(
            name="阿强",
            memories_md="用户喜欢喝咖啡，尤其是美式。",
        )
        prompt = build_system_prompt(persona)
        assert "## 共同记忆" in prompt
        assert "美式" in prompt

    def test_includes_corrections(self):
        persona = _make_persona()
        corrections = [
            {
                "scene": "用户说难过",
                "wrong_behavior": "说「别难过了」",
                "correct_behavior": "说「我在呢，想聊聊吗？」",
            },
        ]
        prompt = build_system_prompt(persona, corrections=corrections)
        assert "纠正记录" in prompt
        assert "别难过了" in prompt
        assert "我在呢" in prompt

    def test_includes_rag_context(self):
        persona = _make_persona()
        rag = "退款政策: 7天内无条件退款。退货流程: 联系客服→填写申请表→寄回商品。"
        prompt = build_system_prompt(persona, rag_context=rag)
        assert "参考知识" in prompt
        assert "退款政策" in prompt
        assert "退货流程" in prompt

    def test_includes_dynamic_context(self):
        persona = _make_persona()
        extra = {"user_name": "张三", "time": "2025-01-15 14:30", "location": "上海"}
        prompt = build_system_prompt(persona, extra_context=extra)
        assert "对话情境" in prompt
        assert "张三" in prompt
        assert "2025-01-15" in prompt
        assert "上海" in prompt

    def test_includes_behavioral_guidelines(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona)
        assert "对话行为准则" in prompt
        assert "真实性优先" in prompt
        assert "记忆调用" in prompt

    def test_no_memories_section_when_empty(self):
        persona = _make_persona(memories_md="")
        prompt = build_system_prompt(persona)
        # "共同记忆" appears in behavioral guidelines, not as section header
        assert "## 共同记忆" not in prompt

    def test_no_corrections_section_when_none(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona, corrections=None)
        assert "纠正记录" not in prompt

    def test_no_corrections_section_when_empty_list(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona, corrections=[])
        assert "纠正记录" not in prompt

    def test_no_rag_section_when_none(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona, rag_context=None)
        assert "参考知识" not in prompt

    def test_no_dynamic_context_when_none(self):
        persona = _make_persona()
        prompt = build_system_prompt(persona, extra_context=None)
        assert "对话情境" not in prompt

    def test_all_sections_combined(self):
        persona = _make_persona(
            name="全能助手",
            persona_md="# 全能\n性格开朗",
            memories_md="用户是程序员",
        )
        corrections = [{"scene": "bug", "wrong_behavior": "慌", "correct_behavior": "冷静"}]
        prompt = build_system_prompt(
            persona,
            corrections=corrections,
            rag_context="HTTP 502 通常由反向代理引起",
            extra_context={"user_name": "李四"},
        )
        assert "全能助手" in prompt
        assert "性格开朗" in prompt
        assert "程序员" in prompt
        assert "慌" in prompt
        assert "502" in prompt
        assert "李四" in prompt


class TestBuildMinimalPrompt:
    """Minimal prompt building."""

    def test_includes_name(self):
        persona = _make_persona(name="小助手")
        prompt = build_minimal_prompt(persona)
        assert "小助手" in prompt

    def test_includes_persona_md(self):
        persona = _make_persona(persona_md="你是一个客服。")
        prompt = build_minimal_prompt(persona)
        assert "客服" in prompt

    def test_no_crash_with_empty_persona(self):
        persona = _make_persona()
        prompt = build_minimal_prompt(persona)
        assert isinstance(prompt, str)
        assert len(prompt) > 0
