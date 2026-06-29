"""LLM-powered persona and memory analysis pipeline.

Takes raw materials (chat logs, intake info, labels) + prompt templates
→ calls LLM → extracts structured analysis results.

This is the "intellectual core" of create-ex, now automated.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from loguru import logger

from src.config import PROMPTS_DIR
from src.llm.router import LLMConfig, LLMRouter, get_llm_router


@dataclass
class PersonaAnalysisResult:
    """Structured output from persona_analyzer."""
    # Expression style
    catchphrases: list[str] = field(default_factory=list)
    high_freq_words: list[str] = field(default_factory=list)
    sentence_style: str = ""
    emoji_usage: str = ""
    message_habit: str = ""
    formality_level: int = 3

    # Emotional logic
    emotion_priorities: list[str] = field(default_factory=list)
    love_triggers: str = ""
    withdrawal_triggers: str = ""
    upset_expression: str = ""
    response_to_criticism: str = ""

    # Relationship behavior
    with_partner: str = ""
    with_partner_friends: str = ""
    with_own_friends: str = ""
    with_family: str = ""
    under_pressure: str = ""

    # Boundaries
    dislikes: list[str] = field(default_factory=list)
    bottom_lines: list[str] = field(default_factory=list)
    avoidance_topics: list[str] = field(default_factory=list)

    # Meta
    confidence_level: str = "medium"  # high | medium | low
    insufficient_data_sections: list[str] = field(default_factory=list)

    raw_output: str = ""  # Full LLM output for debugging


@dataclass
class MemoriesAnalysisResult:
    """Structured output from memories_analyzer."""
    timeline_events: list[dict] = field(default_factory=list)
    daily_routines: list[str] = field(default_factory=list)
    food_preferences: list[str] = field(default_factory=list)
    play_preferences: list[str] = field(default_factory=list)
    gift_preferences: list[str] = field(default_factory=list)
    conflict_patterns: list[dict] = field(default_factory=list)
    emotional_dynamics: str = ""
    key_quotes: list[str] = field(default_factory=list)

    confidence_level: str = "medium"
    insufficient_data_sections: list[str] = field(default_factory=list)
    raw_output: str = ""


class PersonaAnalyzer:
    """Analyze raw materials and extract personality traits via LLM.

    Usage:
        analyzer = PersonaAnalyzer()
        result = await analyzer.analyze(
            name="小美",
            basic_info="24岁，上海人，产品经理",
            personality_profile="温柔细心，喜欢用emoji，偶尔毒舌",
            labels={"attachment_style": "安全型", "communication": "细腻敏感"},
            materials_text=parsed_chat_logs,
        )
    """

    def __init__(self, router: LLMRouter | None = None):
        self.router = router or get_llm_router()
        self._prompt_template: str | None = None

    @property
    def prompt_template(self) -> str:
        if self._prompt_template is None:
            prompt_path = PROMPTS_DIR / "persona_analyzer.md"
            if prompt_path.exists():
                self._prompt_template = prompt_path.read_text(encoding="utf-8")
            else:
                raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
        return self._prompt_template

    async def analyze(
        self,
        name: str,
        basic_info: str = "",
        personality_profile: str = "",
        labels: dict[str, str] | None = None,
        materials_text: str | None = None,
        config: LLMConfig | None = None,
    ) -> PersonaAnalysisResult:
        """Run the persona analysis pipeline.

        Args:
            name: Persona name / codename
            basic_info: One-sentence description
            personality_profile: One-sentence personality profile
            labels: Personality labels (attachment_style, communication, conflict, etc.)
            materials_text: Pre-processed chat/social media text (from parsers)
            config: Optional LLM config overrides
        """
        labels = labels or {}

        # Build the full prompt
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            name=name,
            basic_info=basic_info,
            personality_profile=personality_profile,
            labels=labels,
            materials_text=materials_text,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Call LLM
        cfg = config or LLMConfig(temperature=0.5, max_tokens=4096)
        logger.info(f"[analyzer] Analyzing persona '{name}' via {self.router.default_provider}")

        resp = await self.router.chat(messages, cfg)

        # Parse structured output
        result = self._parse_response(resp.text, name)
        result.raw_output = resp.text

        logger.info(f"[analyzer] Analysis complete — confidence: {result.confidence_level}")
        return result

    def _build_system_prompt(self) -> str:
        return (
            "你是一个专业的性格分析系统。你的任务是根据用户提供的信息和聊天记录，"
            "分析一个人的性格特征和行为模式。\n\n"
            "输出要求：\n"
            "1. 使用中文\n"
            "2. 输出结构化 JSON（不要 markdown 代码块）\n"
            "3. 原材料充分的维度给出具体结论并引用原文\n"
            "4. 原材料不足的维度在 insufficient_data_sections 中标注\n"
            "5. 保持客观，不做价值判断"
        )

    def _build_user_prompt(
        self,
        name: str,
        basic_info: str,
        personality_profile: str,
        labels: dict[str, str],
        materials_text: str | None,
    ) -> str:
        """Build the user prompt combining intake info + prompt template + materials."""
        template = self.prompt_template

        # Build labels section
        labels_text = ""
        if labels:
            labels_text = "\n## 用户手动标签\n\n"
            for key, value in labels.items():
                labels_text += f"- **{key}**: {value}\n"

        # Build materials section
        materials_section = ""
        if materials_text:
            # Truncate very long materials to fit context
            truncated = materials_text[:15000]  # ~15k chars max
            if len(materials_text) > 15000:
                truncated += f"\n\n...(省略 {len(materials_text) - 15000} 字符的原材料)"
            materials_section = f"\n## 原材料（聊天记录/社交媒体）\n\n{truncated}"

        prompt = f"""{template}

---

## 分析对象

**名称**: {name}
**基本信息**: {basic_info or "（未提供）"}
**主观印象**: {personality_profile or "（未提供）"}
{labels_text}
{materials_section}

---

请根据以上所有信息，输出 {name} 的结构化性格分析。

在分析之前，请确认优先级：**手动标签 > 文件分析**。如有冲突，以手动标签为准。

请用 JSON 格式输出（不要 markdown 代码块）：
{{
  "expression_style": {{
    "catchphrases": ["口头禅1", ...],
    "high_freq_words": ["高频词1", ...],
    "sentence_style": "句式描述",
    "emoji_usage": "无/偶尔/频繁，类型",
    "message_habit": "一条说完/连发短消息",
    "formality_level": 3
  }},
  "emotional_logic": {{
    "priorities": ["安全感", "自由", ...],
    "love_triggers": "触发描述",
    "withdrawal_triggers": "触发描述",
    "upset_expression": "表达方式 + 示例话术",
    "response_to_criticism": "回应方式 + 示例话术"
  }},
  "relationship_behavior": {{
    "with_partner": "描述 + 典型场景",
    "with_partner_friends": "描述",
    "with_own_friends": "描述",
    "with_family": "描述",
    "under_pressure": "描述"
  }},
  "boundaries": {{
    "dislikes": ["具体事项"],
    "bottom_lines": ["底线"],
    "avoidance_topics": ["回避话题"]
  }},
  "meta": {{
    "confidence_level": "high/medium/low",
    "insufficient_data_sections": ["维度名"],
    "label_file_conflicts": []
  }}
}}

只输出 JSON，不要 markdown 代码块。"""
        return prompt

    def _parse_response(self, text: str, name: str) -> PersonaAnalysisResult:
        """Parse the LLM's JSON response into a PersonaAnalysisResult."""
        try:
            # Try to extract JSON from the response (may be wrapped in ```json blocks)
            json_str = text
            json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Find the first { and last }
                start = text.find('{')
                end = text.rfind('}')
                if start != -1 and end != -1:
                    json_str = text[start:end + 1]

            data = json.loads(json_str)

            expr = data.get("expression_style", {})
            emo = data.get("emotional_logic", {})
            rel = data.get("relationship_behavior", {})
            bound = data.get("boundaries", {})
            meta = data.get("meta", {})

            return PersonaAnalysisResult(
                catchphrases=expr.get("catchphrases", []),
                high_freq_words=expr.get("high_freq_words", []),
                sentence_style=expr.get("sentence_style", ""),
                emoji_usage=expr.get("emoji_usage", ""),
                message_habit=expr.get("message_habit", ""),
                formality_level=expr.get("formality_level", 3),
                emotion_priorities=emo.get("priorities", []),
                love_triggers=emo.get("love_triggers", ""),
                withdrawal_triggers=emo.get("withdrawal_triggers", ""),
                upset_expression=emo.get("upset_expression", ""),
                response_to_criticism=emo.get("response_to_criticism", ""),
                with_partner=rel.get("with_partner", ""),
                with_partner_friends=rel.get("with_partner_friends", ""),
                with_own_friends=rel.get("with_own_friends", ""),
                with_family=rel.get("with_family", ""),
                under_pressure=rel.get("under_pressure", ""),
                dislikes=bound.get("dislikes", []),
                bottom_lines=bound.get("bottom_lines", []),
                avoidance_topics=bound.get("avoidance_topics", []),
                confidence_level=meta.get("confidence_level", "medium"),
                insufficient_data_sections=meta.get("insufficient_data_sections", []),
            )
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            logger.warning(f"[analyzer] Failed to parse LLM response as JSON: {e}")
            # Fallback: return a minimal result with the raw output
            return PersonaAnalysisResult(
                confidence_level="low",
                insufficient_data_sections=["_parse_error"],
                raw_output=text,
            )


class MemoriesAnalyzer:
    """Analyze raw materials and extract shared memories via LLM."""

    def __init__(self, router: LLMRouter | None = None):
        self.router = router or get_llm_router()
        self._prompt_template: str | None = None

    @property
    def prompt_template(self) -> str:
        if self._prompt_template is None:
            prompt_path = PROMPTS_DIR / "memories_analyzer.md"
            if prompt_path.exists():
                self._prompt_template = prompt_path.read_text(encoding="utf-8")
            else:
                raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
        return self._prompt_template

    async def analyze(
        self,
        name: str,
        basic_info: str = "",
        materials_text: str | None = None,
        config: LLMConfig | None = None,
    ) -> MemoriesAnalysisResult:
        """Run the memories analysis pipeline."""
        template = self.prompt_template

        materials_section = ""
        if materials_text:
            truncated = materials_text[:15000]
            if len(materials_text) > 15000:
                truncated += f"\n\n...(省略 {len(materials_text) - 15000} 字符)"
            materials_section = f"\n## 原材料\n\n{truncated}"

        user_prompt = f"""{template}

---

## 分析对象

**名称**: {name}
**基本信息**: {basic_info or "（未提供）"}
{materials_section}

---

请根据以上信息，提取 {name} 与用户之间的共同记忆。

用 JSON 格式输出（不要 markdown 代码块）：
{{
  "timeline": [{{"date": "时间或时期", "event": "事件描述", "quote": "原话"}}],
  "daily_routines": ["日常习惯"],
  "preferences": {{
    "food": ["食物偏好"],
    "play": ["玩什么"],
    "gifts": ["礼物偏好"]
  }},
  "conflict_patterns": [{{"trigger": "触发条件", "pattern": "冲突模式", "resolution": "解决方式"}}],
  "emotional_dynamics": "情感动态描述",
  "key_quotes": ["重要的原话"],
  "meta": {{
    "confidence_level": "high/medium/low",
    "insufficient_data_sections": []
  }}
}}

只输出 JSON。"""

        cfg = config or LLMConfig(temperature=0.5, max_tokens=4096)
        logger.info(f"[memories analyzer] Analyzing memories for '{name}'")

        resp = await self.router.chat([
            {"role": "system", "content": "你是一个记忆提取系统。从对话记录中提取关系中的共同记忆。输出结构化 JSON（不要 markdown 代码块）。"},
            {"role": "user", "content": user_prompt},
        ], cfg)

        return self._parse_response(resp.text)

    def _parse_response(self, text: str) -> MemoriesAnalysisResult:
        try:
            json_str = text
            json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                start = text.find('{')
                end = text.rfind('}')
                if start != -1 and end != -1:
                    json_str = text[start:end + 1]

            data = json.loads(json_str)

            meta = data.get("meta", {})
            prefs = data.get("preferences", {})

            return MemoriesAnalysisResult(
                timeline_events=data.get("timeline", []),
                daily_routines=data.get("daily_routines", []),
                food_preferences=prefs.get("food", []),
                play_preferences=prefs.get("play", []),
                gift_preferences=prefs.get("gifts", []),
                conflict_patterns=data.get("conflict_patterns", []),
                emotional_dynamics=data.get("emotional_dynamics", ""),
                key_quotes=data.get("key_quotes", []),
                confidence_level=meta.get("confidence_level", "medium"),
                insufficient_data_sections=meta.get("insufficient_data_sections", []),
                raw_output=text,
            )
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            logger.warning(f"[memories analyzer] Failed to parse JSON: {e}")
            return MemoriesAnalysisResult(
                confidence_level="low",
                insufficient_data_sections=["_parse_error"],
                raw_output=text,
            )
