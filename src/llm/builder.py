"""LLM-powered persona and memory builders.

Takes structured analysis results → generates final persona.md + memories.md.
Uses the builder prompt templates with concrete data filled in.
"""

from __future__ import annotations

from dataclasses import dataclass

from loguru import logger

from src.config import PROMPTS_DIR
from src.llm.analyzer import MemoriesAnalysisResult, PersonaAnalysisResult
from src.llm.router import LLMConfig, LLMRouter, get_llm_router


@dataclass
class PersonaBuildResult:
    """Generated persona content."""
    persona_md: str
    memories_md: str
    meta_json: dict


class PersonaBuilder:
    """Generate the final persona.md from analysis results via LLM.

    Usage:
        builder = PersonaBuilder()
        result = await builder.build(
            name="小美",
            analysis=analysis_result,
            basic_info="24岁，上海人，产品经理",
            labels={"attachment_style": "安全型"},
        )
        print(result.persona_md)
    """

    def __init__(self, router: LLMRouter | None = None):
        self.router = router or get_llm_router()
        self._persona_template: str | None = None
        self._memories_template: str | None = None

    @property
    def persona_template(self) -> str:
        if self._persona_template is None:
            path = PROMPTS_DIR / "persona_builder.md"
            if path.exists():
                self._persona_template = path.read_text(encoding="utf-8")
            else:
                raise FileNotFoundError(f"Persona builder prompt not found: {path}")
        return self._persona_template

    @property
    def memories_template(self) -> str:
        if self._memories_template is None:
            path = PROMPTS_DIR / "memories_builder.md"
            if path.exists():
                self._memories_template = path.read_text(encoding="utf-8")
            else:
                raise FileNotFoundError(f"Memories builder prompt not found: {path}")
        return self._memories_template

    async def build(
        self,
        name: str,
        analysis: PersonaAnalysisResult,
        basic_info: str = "",
        personality_profile: str = "",
        labels: dict[str, str] | None = None,
        duration: str = "",
        how_met: str = "",
        meta: dict | None = None,
        config: LLMConfig | None = None,
    ) -> PersonaBuildResult:
        """Build persona.md and memories.md from analysis results.

        This calls the LLM twice:
        1. Generate persona.md from persona_builder.md template
        2. Generate memories.md from memories_builder.md template

        Args:
            name: Persona name
            analysis: Structured analysis from PersonaAnalyzer
            basic_info: Original intake info
            personality_profile: Original personality profile
            labels: Original personality labels
            duration: Relationship duration
            how_met: How they met
            meta: Additional metadata
            config: LLM config overrides
        """
        labels = labels or {}
        cfg = config or LLMConfig(temperature=0.6, max_tokens=8192)

        # ── Build persona.md ──────────────────────────
        persona_prompt = self._build_persona_prompt(
            name=name,
            analysis=analysis,
            basic_info=basic_info,
            personality_profile=personality_profile,
            labels=labels,
            duration=duration,
            how_met=how_met,
        )

        logger.info(f"[builder] Generating persona.md for '{name}'")
        persona_resp = await self.router.chat([
            {"role": "system", "content": "你是一个 Persona 生成系统。根据分析结果生成完整的人物性格文件。输出纯 Markdown，不要代码块。"},
            {"role": "user", "content": persona_prompt},
        ], cfg)

        persona_md = self._clean_output(persona_resp.text)

        # ── Build memories.md ──────────────────────────
        memories_prompt = self._build_memories_prompt(name=name, analysis=analysis)

        logger.info(f"[builder] Generating memories.md for '{name}'")
        memories_resp = await self.router.chat([
            {"role": "system", "content": "你是一个记忆生成系统。根据分析结果生成共同记忆文件。输出纯 Markdown，不要代码块。"},
            {"role": "user", "content": memories_prompt},
        ], cfg)

        memories_md = self._clean_output(memories_resp.text)

        # ── Meta ───────────────────────────────────────
        meta_json = {
            "name": name,
            "basic_info": basic_info,
            "personality_profile": personality_profile,
            "labels": labels,
            "duration": duration,
            "how_met": how_met,
            "confidence_level": analysis.confidence_level,
            "insufficient_data_sections": analysis.insufficient_data_sections,
            **(meta or {}),
        }

        return PersonaBuildResult(
            persona_md=persona_md,
            memories_md=memories_md,
            meta_json=meta_json,
        )

    def _build_persona_prompt(
        self,
        name: str,
        analysis: PersonaAnalysisResult,
        basic_info: str,
        personality_profile: str,
        labels: dict[str, str],
        duration: str,
        how_met: str,
    ) -> str:
        """Construct the persona generation prompt with filled-in analysis data."""

        # Translate labels to Layer 0 behavioral rules
        layer0_rules = self._build_layer0_rules(labels, analysis)

        # Build the filled-in template data
        data = {
            "name": name,
            "basic_info": basic_info or "（未提供）",
            "personality_profile": personality_profile or "（未提供）",
            "duration": duration or "（未提供）",
            "how_met": how_met or "（未提供）",
            "catchphrases": "、".join(f'"{c}"' for c in analysis.catchphrases) if analysis.catchphrases else "（原材料不足）",
            "high_freq_words": "、".join(analysis.high_freq_words) if analysis.high_freq_words else "（原材料不足）",
            "sentence_style": analysis.sentence_style or "（原材料不足）",
            "emoji_usage": analysis.emoji_usage or "（原材料不足）",
            "message_habit": analysis.message_habit or "（原材料不足）",
            "formality": analysis.formality_level,
            "priorities": " > ".join(analysis.emotion_priorities) if analysis.emotion_priorities else "（原材料不足）",
            "love_triggers": analysis.love_triggers or "（原材料不足）",
            "withdrawal_triggers": analysis.withdrawal_triggers or "（原材料不足）",
            "upset_expression": analysis.upset_expression or "（原材料不足）",
            "response_to_criticism": analysis.response_to_criticism or "（原材料不足）",
            "with_partner": analysis.with_partner or "（原材料不足）",
            "with_partner_friends": analysis.with_partner_friends or "（原材料不足）",
            "with_own_friends": analysis.with_own_friends or "（原材料不足）",
            "with_family": analysis.with_family or "（原材料不足）",
            "under_pressure": analysis.under_pressure or "（原材料不足）",
            "dislikes": "\n- ".join(analysis.dislikes) if analysis.dislikes else "（原材料不足）",
            "bottom_lines": "\n- ".join(analysis.bottom_lines) if analysis.bottom_lines else "（原材料不足）",
            "avoidance_topics": "\n- ".join(analysis.avoidance_topics) if analysis.avoidance_topics else "（原材料不足）",
        }

        template = self.persona_template

        # For each {{placeholder}} in the template, replace with data
        # The persona_builder.md template uses {name}, {Layer 0 rules}, etc.
        # We construct a complete prompt with all data filled in

        prompt = f"""{template}

---

## 已生成的分析数据（请据此生成完整 Persona）

### 基本信息
- 姓名：{data['name']}
- 描述：{data['basic_info']}
- 主观印象：{data['personality_profile']}
- 在一起：{data['duration']}
- 认识方式：{data['how_met']}

### 表达风格
- 口头禅：{data['catchphrases']}
- 高频词：{data['high_freq_words']}
- 句式：{data['sentence_style']}
- Emoji：{data['emoji_usage']}
- 消息习惯：{data['message_habit']}
- 正式程度(1-5)：{data['formality']}

### 情感逻辑
- 优先级：{data['priorities']}
- 表达爱：{data['love_triggers']}
- 退缩：{data['withdrawal_triggers']}
- 表达不满：{data['upset_expression']}
- 回应质疑：{data['response_to_criticism']}

### 关系行为
- 和伴侣：{data['with_partner']}
- 和对方朋友：{data['with_partner_friends']}
- 和自己朋友：{data['with_own_friends']}
- 和家人：{data['with_family']}
- 压力下：{data['under_pressure']}

### 边界
- 不喜欢：{data['dislikes']}
- 底线：{data['bottom_lines']}
- 回避话题：{data['avoidance_topics']}

### Layer 0 硬规则（从标签翻译）
{layer0_rules}

---

请生成完整的 persona.md 文件。
**重要规则**:
1. Layer 0 每条规则必须是具体可执行的（"什么情况下会怎么做"）
2. Layer 2 的"你会怎么说"部分必须写真实的话，不能写"会撒娇地回答"
3. 如果有维度标注"原材料不足"，请保留标注但基于现有信息尽力填充
4. 输出纯 Markdown，不要 ``` 代码块

直接输出 persona.md 的完整内容："""

        return prompt

    def _build_layer0_rules(self, labels: dict[str, str], analysis: PersonaAnalysisResult) -> str:
        """Translate user labels into Layer 0 behavioral rules.

        Uses the label translation table from persona_analyzer.md.
        """
        rules = []

        # Attachment style translation
        attachment_map = {
            "焦虑型": "对方回复慢了会焦虑，开始反复查看消息；需要频繁的\"我爱你\"和\"我在\"；对方说\"我忙\"会想\"是不是不在乎我了\"；分离焦虑明显",
            "回避型": "一旦关系太亲密就会后退；不喜欢谈感受和\"我们的关系\"；需要大量个人空间；对方越追越跑",
            "安全型": "信任对方不会离开；能独处也能亲密；不会因为对方晚回消息而焦虑；遇到问题倾向于沟通解决",
            "混乱型": "一会儿想要亲密一会儿想逃；会突然推开然后又后悔；情绪反复不稳定；对方很难找到相处的\"正确方式\"",
        }

        # Communication / personality tag translation
        tag_map = {
            "爱撒娇": "想要什么的时候不会直接说，而是用撒娇的语气：\"你说嘛～\"\"人家想吃那个\"\"哎呀你都不理我\"；语气词很多：嘛、啦、呀、人家、讨厌",
            "冷暴力": "生气了不会说出来，而是沉默、已读不回、语气变冷变简短；需要对方主动来问\"怎么了\"；如果对方不问，可以冷很久",
            "翻旧账": "吵架时会把以前的事情翻出来，\"你上次也是这样\"\"你还记得那次你…\"；记忆力极好，对方以为过去了的事她都记得",
            "爆发派": "生气就爆发，不憋着；会说狠话但过后又后悔；情绪来得快去得也快",
            "冷战派": "生气了不吵，直接冷处理；可以几天不说话；等对方先服软",
            "讲道理派": "吵架时试图讲道理分析问题；会说\"你听我说\"\"我觉得这件事…\"；但对方如果不讲道理会更生气",
            "先道歉型": "不管谁对谁错都先道歉，害怕冲突持续；主动找台阶下",
            "死不认错": "知道自己不对但就是不认；会转移话题、反咬一口或者沉默",
            "黏人": "希望时刻知道对方在干什么；秒回消息并期望对方也秒回；不喜欢对方有太多\"自己的时间\"",
            "独立": "有自己的社交圈和兴趣；不需要时刻联系；给对方空间也需要自己的空间",
            "控制欲强": "会管对方的社交、穿着、时间分配；\"你今天和谁出去了\"\"为什么不告诉我\"",
            "细腻敏感": "能察觉到很微小的情绪变化；一句话没说对就会想很多；需要对方很注意措辞",
            "忽冷忽热": "有时候特别热情黏人，有时候突然变冷淡；对方永远猜不到今天什么状态",
            "作": "明知道不对但就是要试探；\"你是不是不爱我了\"\"如果我和你妈掉水里你先救谁\"；需要对方不断证明",
            "玻璃心": "很容易因为一句话受伤；自尊心强；批评要非常小心地表达",
            "情绪稳定": "很少情绪波动；遇到问题倾向于冷静处理；吵架时是理性的一方",
        }

        # Check attachment style
        attachment = labels.get("attachment_style", labels.get("依恋类型", ""))
        if attachment and attachment in attachment_map:
            rules.append(f"- {attachment_map[attachment]}")

        # Check each label
        for key, value in labels.items():
            if value in tag_map:
                rules.append(f"- {tag_map[value]}")
            elif key in tag_map:
                rules.append(f"- {tag_map[key]}")

        if not rules:
            rules.append("- （无标签提供，请基于分析结果推断行为规则）")

        return "\n".join(rules)

    def _build_memories_prompt(self, name: str, analysis: PersonaAnalysisResult) -> str:
        """Construct the memories generation prompt."""
        template = self.memories_template

        return f"""{template}

---

## 分析数据

### 关系行为
- 和伴侣：{analysis.with_partner or '（原材料不足）'}
- 和对方朋友：{analysis.with_partner_friends or '（原材料不足）'}
- 和自己朋友：{analysis.with_own_friends or '（原材料不足）'}
- 和家人：{analysis.with_family or '（原材料不足）'}
- 压力下：{analysis.under_pressure or '（原材料不足）'}

### 情感逻辑
- 表达爱触发：{analysis.love_triggers or '（原材料不足）'}
- 退缩触发：{analysis.withdrawal_triggers or '（原材料不足）'}
- 表达不满方式：{analysis.upset_expression or '（原材料不足）'}

### 边界
- 不喜欢：{', '.join(analysis.dislikes) if analysis.dislikes else '（原材料不足）'}
- 底线：{', '.join(analysis.bottom_lines) if analysis.bottom_lines else '（原材料不足）'}

---

请生成 {name} 的完整 memories.md 文件。
包括：关系概述、关键时刻、日常仪式、偏好、情感模式、记忆使用指南。
输出纯 Markdown，不要代码块。"""

    def _clean_output(self, text: str) -> str:
        """Remove code block markers and trim whitespace."""
        text = text.strip()
        # Remove leading ```markdown or ``` if present
        if text.startswith("```"):
            first_nl = text.find("\n")
            if first_nl != -1:
                text = text[first_nl + 1:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()


class MemoriesBuilder:
    """Generate the final memories.md from memory analysis results.

    Thin wrapper — most logic is in PersonaBuilder.build() which generates
    both persona.md and memories.md. This class exists for standalone memory
    rebuild scenarios.
    """

    def __init__(self, router: LLMRouter | None = None):
        self.router = router or get_llm_router()
        self._template: str | None = None

    @property
    def template(self) -> str:
        if self._template is None:
            path = PROMPTS_DIR / "memories_builder.md"
            if path.exists():
                self._template = path.read_text(encoding="utf-8")
            else:
                raise FileNotFoundError(f"Memories builder prompt not found: {path}")
        return self._template

    async def build(
        self,
        name: str,
        memories: MemoriesAnalysisResult,
        config: LLMConfig | None = None,
    ) -> str:
        """Build memories.md from structured memory analysis."""
        cfg = config or LLMConfig(temperature=0.6, max_tokens=4096)

        prompt = f"""{self.template}

---

## 已提取的记忆数据

### 时间线
{self._format_timeline(memories.timeline_events)}

### 日常习惯
{chr(10).join(f'- {r}' for r in memories.daily_routines) if memories.daily_routines else '（原材料不足）'}

### 偏好
- 食物：{', '.join(memories.food_preferences) if memories.food_preferences else '（原材料不足）'}
- 玩：{', '.join(memories.play_preferences) if memories.play_preferences else '（原材料不足）'}
- 礼物：{', '.join(memories.gift_preferences) if memories.gift_preferences else '（原材料不足）'}

### 冲突模式
{self._format_conflicts(memories.conflict_patterns)}

### 情感动态
{memories.emotional_dynamics or '（原材料不足）'}

### 关键语录
{chr(10).join(f'> {q}' for q in memories.key_quotes) if memories.key_quotes else '（原材料不足）'}

---

请生成 {name} 的完整 memories.md 文件。输出纯 Markdown。"""

        logger.info(f"[memories builder] Generating memories.md for '{name}'")
        resp = await self.router.chat([
            {"role": "system", "content": "你是一个记忆生成系统。根据分析结果生成共同记忆文件。输出纯 Markdown，不要代码块。"},
            {"role": "user", "content": prompt},
        ], cfg)

        text = resp.text.strip()
        if text.startswith("```"):
            first_nl = text.find("\n")
            if first_nl != -1:
                text = text[first_nl + 1:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    def _format_timeline(self, events: list[dict]) -> str:
        if not events:
            return "（原材料不足）"
        lines = []
        for e in events:
            date = e.get("date", "?")
            event = e.get("event", "")
            quote = e.get("quote", "")
            lines.append(f"- **{date}**: {event}")
            if quote:
                lines.append(f"  > {quote}")
        return "\n".join(lines)

    def _format_conflicts(self, conflicts: list[dict]) -> str:
        if not conflicts:
            return "（原材料不足）"
        lines = []
        for c in conflicts:
            trigger = c.get("trigger", "")
            pattern = c.get("pattern", "")
            resolution = c.get("resolution", "")
            lines.append(f"- 触发：{trigger} → 模式：{pattern} → 解决：{resolution}")
        return "\n".join(lines)
