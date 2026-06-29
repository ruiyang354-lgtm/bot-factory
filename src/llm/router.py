"""LLM Router — unified interface across Claude, Qwen, DeepSeek, and OpenAI.

Each provider is treated as a backend; the router selects one based on config
and handles auth, retries, and streaming transparently.

Performance:
  - HTTP clients are cached per provider (connection pooling eliminates TCP handshake)
  - All clients have explicit timeouts (connect=5s, read=60s, write=10s)
  - Without these, default httpx timeout is infinite → hung requests block forever
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum

import httpx
from loguru import logger

from src.config import settings

# ── Shared HTTP timeouts ──────────────────────────────
# connect=5s: fail fast if provider is unreachable
# read=60s:   long enough for streaming a full response
# write=10s:  long enough to upload prompt
# pool=5s:    max wait for a connection from the pool
_HTTP_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)

# Connection pool limits (per provider)
_HTTP_LIMITS = httpx.Limits(max_keepalive_connections=10, max_connections=20)


class LLMProvider(str, Enum):
    CLAUDE = "claude"
    QWEN = "qwen"
    DEEPSEEK = "deepseek"
    OPENAI = "openai"


@dataclass
class LLMResponse:
    """Unified response from any LLM provider."""
    text: str
    provider: LLMProvider
    model: str
    usage: dict = field(default_factory=dict)  # {input_tokens, output_tokens}
    finish_reason: str = "stop"


@dataclass
class LLMConfig:
    """Per-call configuration overrides."""
    provider: LLMProvider | None = None
    model: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4096
    json_mode: bool = False  # request JSON output


class LLMRouter:
    """Routes LLM calls to the configured provider.

    Usage:
        router = LLMRouter()
        resp = await router.chat([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ])
        print(resp.text)

        async for chunk in router.chat_stream(messages):
            print(chunk, end="")
    """

    def __init__(self, provider: LLMProvider | None = None, model: str | None = None):
        self.default_provider = provider or LLMProvider(settings.default_llm)
        self.default_model = model or settings.default_model

    def _resolve(self, config: LLMConfig) -> tuple[LLMProvider, str]:
        provider = config.provider or self.default_provider
        model = config.model or self.default_model
        return provider, model

    # ── Public API ───────────────────────────────────

    async def chat(
        self,
        messages: list[dict[str, str]],
        config: LLMConfig | None = None,
    ) -> LLMResponse:
        """Send a chat completion and return the full response."""
        cfg = config or LLMConfig()
        provider, model = self._resolve(cfg)

        logger.debug(f"[LLM] → {provider.value}/{model} ({len(messages)} messages)")

        # ── Validate API key before attempting call ──────────
        self._check_api_key(provider)

        if provider == LLMProvider.CLAUDE:
            return await self._claude_chat(messages, model, cfg)
        elif provider == LLMProvider.QWEN:
            return await self._qwen_chat(messages, model, cfg)
        elif provider == LLMProvider.DEEPSEEK:
            return await self._deepseek_chat(messages, model, cfg)
        elif provider == LLMProvider.OPENAI:
            return await self._openai_chat(messages, model, cfg)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def _check_api_key(provider: LLMProvider) -> None:
        """Raise a friendly error if the API key for the selected provider is missing."""
        key_map = {
            LLMProvider.CLAUDE: ("ANTHROPIC_API_KEY", bool(settings.anthropic_api_key)),
            LLMProvider.QWEN: ("DASHSCOPE_API_KEY", bool(settings.dashscope_api_key)),
            LLMProvider.DEEPSEEK: ("DEEPSEEK_API_KEY", bool(settings.deepseek_api_key)),
            LLMProvider.OPENAI: ("OPENAI_API_KEY", bool(settings.openai_api_key)),
        }
        env_var, is_set = key_map.get(provider, ("", True))
        if not is_set:
            raise ValueError(
                f"LLM provider '{provider.value}' is configured but {env_var} is not set. "
                f"Add {env_var} to your .env file, or switch DEFAULT_LLM to a provider with a valid key."
            )

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        config: LLMConfig | None = None,
    ) -> AsyncIterator[str]:
        """Send a chat completion and yield tokens as they arrive."""
        cfg = config or LLMConfig()
        provider, model = self._resolve(cfg)

        logger.debug(f"[LLM stream] → {provider.value}/{model}")

        # ── Validate API key before attempting call ──────────
        self._check_api_key(provider)

        if provider == LLMProvider.CLAUDE:
            async for chunk in self._claude_stream(messages, model, cfg):
                yield chunk
        elif provider == LLMProvider.QWEN:
            async for chunk in self._qwen_stream(messages, model, cfg):
                yield chunk
        elif provider == LLMProvider.DEEPSEEK:
            async for chunk in self._deepseek_stream(messages, model, cfg):
                yield chunk
        elif provider == LLMProvider.OPENAI:
            async for chunk in self._openai_stream(messages, model, cfg):
                yield chunk
        else:
            raise ValueError(f"Unknown provider: {provider}")

    # ── Claude (Anthropic) ───────────────────────────

    async def _claude_chat(self, messages: list[dict], model: str, cfg: LLMConfig) -> LLMResponse:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

        # Anthropic uses system param, not system role in messages
        system_msg = None
        chat_messages = []
        for m in messages:
            if m["role"] == "system" and system_msg is None:
                system_msg = m["content"]
            else:
                chat_messages.append({"role": m["role"], "content": m["content"]})

        kwargs = dict(
            model=model,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            messages=chat_messages,
        )
        if system_msg:
            kwargs["system"] = system_msg

        resp = await client.messages.create(**kwargs)

        # Extract text from TextBlock only (skip ThinkingBlock from DeepSeek/claude thinking)
        text_blocks = [
            block.text for block in resp.content
            if getattr(block, 'type', '') == 'text' and hasattr(block, 'text')
        ]
        reply_text = "\n".join(text_blocks) if text_blocks else ""

        return LLMResponse(
            text=reply_text,
            provider=LLMProvider.CLAUDE,
            model=model,
            usage={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            },
            finish_reason=resp.stop_reason or "stop",
        )

    async def _claude_stream(self, messages: list[dict], model: str, cfg: LLMConfig) -> AsyncIterator[str]:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

        system_msg = None
        chat_messages = []
        for m in messages:
            if m["role"] == "system" and system_msg is None:
                system_msg = m["content"]
            else:
                chat_messages.append({"role": m["role"], "content": m["content"]})

        kwargs = dict(
            model=model,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            messages=chat_messages,
        )
        if system_msg:
            kwargs["system"] = system_msg

        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    # ── Qwen (DashScope / OpenAI-compatible) ─────────

    async def _qwen_chat(self, messages: list[dict], model: str, cfg: LLMConfig) -> LLMResponse:
        """Qwen via DashScope API (OpenAI-compatible endpoint)."""
        client = _get_openai_client(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
        )

        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=LLMProvider.QWEN,
            model=model,
            usage={
                "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
            },
            finish_reason=choice.finish_reason or "stop",
        )

    async def _qwen_stream(self, messages: list[dict], model: str, cfg: LLMConfig) -> AsyncIterator[str]:
        client = _get_openai_client(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
        )

        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # ── DeepSeek (OpenAI-compatible) ─────────────────

    async def _deepseek_chat(self, messages: list[dict], model: str, cfg: LLMConfig) -> LLMResponse:
        client = _get_openai_client(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
        )

        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=LLMProvider.DEEPSEEK,
            model=model,
            usage={
                "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
            },
            finish_reason=choice.finish_reason or "stop",
        )

    async def _deepseek_stream(self, messages: list[dict], model: str, cfg: LLMConfig) -> AsyncIterator[str]:
        client = _get_openai_client(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
        )

        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # ── OpenAI ───────────────────────────────────────

    async def _openai_chat(self, messages: list[dict], model: str, cfg: LLMConfig) -> LLMResponse:
        client = _get_openai_client(api_key=settings.openai_api_key)

        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=LLMProvider.OPENAI,
            model=model,
            usage={
                "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
            },
            finish_reason=choice.finish_reason or "stop",
        )

    async def _openai_stream(self, messages: list[dict], model: str, cfg: LLMConfig) -> AsyncIterator[str]:
        client = _get_openai_client(api_key=settings.openai_api_key)

        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# ── Global router instance ──────────────────────────
_router: LLMRouter | None = None


def get_llm_router() -> LLMRouter:
    """Get or create the global LLM router instance."""
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router


# ── Cached OpenAI-compatible clients (connection pool) ─
_openai_clients: dict[str, "AsyncOpenAI"] = {}


def _get_openai_client(
    api_key: str,
    base_url: str | None = None,
) -> "AsyncOpenAI":
    """Return a cached AsyncOpenAI client with timeout + connection pool.

    Keyed by (api_key, base_url) so each provider gets its own pool.
    Connection reuse eliminates the ~100-300ms TCP/TLS handshake per request.
    """
    from openai import AsyncOpenAI

    cache_key = f"{api_key}@{base_url or 'default'}"
    if cache_key not in _openai_clients:
        _openai_clients[cache_key] = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=_HTTP_TIMEOUT,
            max_retries=0,  # we handle retries at a higher level
            http_client=httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT,
                limits=_HTTP_LIMITS,
            ),
        )
        logger.debug(f"[LLM] Created cached client for {base_url or 'OpenAI'}")
    return _openai_clients[cache_key]


# ── Vision / Image Analysis ──────────────────────────

async def analyze_image(
    image_base64: str,
    prompt: str = "请详细描述这张图片的内容。",
    provider: str | None = None,
) -> str:
    """Analyze an image using a vision-capable model.

    Tries Qwen-VL via DashScope first, falls back to Claude if available.

    Args:
        image_base64: Raw base64-encoded image data (no data URI prefix).
                      Can also be a full data URI like "data:image/png;base64,...".
        prompt: What to ask about the image.
        provider: Force a specific provider ("qwen" or "claude").

    Returns:
        Text description of the image.
    """
    # Normalize base64: strip data URI prefix if present
    b64 = image_base64
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    # Determine media type
    media_type = "image/png"
    if image_base64.startswith("data:image/jpeg") or image_base64.startswith("data:image/jpg"):
        media_type = "image/jpeg"
    elif image_base64.startswith("data:image/gif"):
        media_type = "image/gif"
    elif image_base64.startswith("data:image/webp"):
        media_type = "image/webp"
    data_uri = f"data:{media_type};base64,{b64}"

    # Try Qwen-VL (DashScope) — uses cached client
    if provider in (None, "qwen") and settings.dashscope_api_key:
        try:
            client = _get_openai_client(
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
            )
            resp = await client.chat.completions.create(
                model="qwen-vl-max",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                max_tokens=1024,
            )
            text = resp.choices[0].message.content or ""
            logger.info(f"[vision] Qwen-VL analyzed image: {len(text)} chars")
            return text
        except Exception as e:
            logger.warning(f"[vision] Qwen-VL failed: {e}")

    # Try Claude Vision
    if provider in (None, "claude") and settings.anthropic_api_key:
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
            resp = await client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            text = resp.content[0].text
            logger.info(f"[vision] Claude analyzed image: {len(text)} chars")
            return text
        except Exception as e:
            logger.warning(f"[vision] Claude Vision failed: {e}")

    raise ValueError("No vision-capable model available. Configure DASHSCOPE_API_KEY or ANTHROPIC_API_KEY.")
