"""LLM resilience and observability helpers.

Two cross-cutting concerns live here so they stay out of the agent core:

1. **Prompt caching.** Anthropic (direct, behind the GRIP proxy in Anthropic
   schema, and Claude 3.5+/4+ on Amazon Bedrock) bills cached input tokens at
   a steep discount. For Biomni the system prompt is hundreds of lines and the
   ReAct transcript grows across turns, so ``prepare_messages_for_cache``
   places up to two ephemeral cache breakpoints (never exceeding the provider's
   4-breakpoint cap):
   - **BP1** on the leading ``SystemMessage`` (system prompt, tools, know-how,
     or static API/retrieval schemas).
   - **BP2** (rolling) on the latest non-empty text block of the conversation
     tail (``HumanMessage`` / ``AIMessage`` only - never ``ToolMessage``) once
     multiple turns accumulate, stripping any stale breakpoints from earlier
     conversation messages so prefix tokens remain byte-identical turn over turn.

2. **Per-run usage telemetry.** ``LLMUsageTracker.record`` extracts token counts
   across Anthropic, OpenAI (Chat Completions & Responses API), Gemini, and
   Bedrock shapes - preferring LangChain's ``usage_metadata`` and normalizing
   ``input_tokens`` to total input tokens (including cached tokens) across all
   providers so ``cache_hit_ratio`` and ``total_tokens`` stay consistent.

Both helpers are safe no-ops for unsupported providers or responses without
usage metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

# Sources for which Anthropic-style ``cache_control`` markers are honored
# unconditionally (without inspecting the model id).
_CACHE_SUPPORTED_SOURCES = frozenset({"Anthropic"})

# Anthropic and Bedrock Claude enforce a strict maximum of 4 cache_control blocks.
_MAX_CACHE_BREAKPOINTS = 4

# Bedrock Claude models that support Anthropic-style prompt caching (3.5+, 3.7+, 4+).
# Legacy Claude 2 / Instant / 3.0 models reject cache_control with ValidationException.
_BEDROCK_CACHED_CLAUDE_RE = re.compile(
    r"claude-(?:3[.-][57]|sonnet-4|opus-4|haiku-4|4(?:[.-]|$))",
    re.IGNORECASE,
)


def supports_prompt_caching(source: str | None, model: str | None = None) -> bool:
    """Return True if ``(source, model)`` honors Anthropic-style ``cache_control``.

    Supports:
    - Direct ``Anthropic`` (and Azure Anthropic deployments routed through it).
    - ``Bedrock`` when ``model`` names a Claude 3.5+ / 3.7+ / 4+ deployment
      (``ChatBedrock`` forwards ``cache_control``; legacy Claude 2/3.0 and
      non-Claude Bedrock models reject it).
    - ``LLMProxy`` when its configured schema (or per-model auto schema) speaks
      the Anthropic Messages API.
    """
    if source == "LLMProxy":
        from biomni.llm_proxy import llm_proxy_settings

        try:
            proxy = llm_proxy_settings()
        except ValueError:
            return False
        if proxy is None:
            return False
        if hasattr(proxy, "schema_for_model") and model:
            return proxy.schema_for_model(model) == "anthropic"
        return proxy.schema == "anthropic"
    if source == "Bedrock":
        return bool(model and _BEDROCK_CACHED_CLAUDE_RE.search(model))
    return source in _CACHE_SUPPORTED_SOURCES


def strip_cache_control(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return a message list with any ``cache_control`` markers stripped.

    Input messages and content dicts are never mutated. Messages without
    ``cache_control`` markers are reused directly. Useful both for clearing
    stale rolling breakpoints and for adapting messages when failing over from
    Anthropic to a provider that rejects unknown block keys.
    """
    if not messages:
        return messages
    changed = False
    out: list[BaseMessage] = []
    for msg in messages:
        cleaned = _strip_message_cache_control(msg)
        if cleaned is not msg:
            changed = True
        out.append(cleaned)
    return out if changed else messages


def _strip_blocks_cache_control(content: list[Any]) -> tuple[list[str | dict[Any, Any]], bool]:
    changed = False
    cleaned: list[str | dict[Any, Any]] = []
    for block in content:
        if isinstance(block, dict) and "cache_control" in block:
            changed = True
            cleaned.append({k: v for k, v in block.items() if k != "cache_control"})
        else:
            cleaned.append(block)
    return cleaned, changed


def _strip_message_cache_control(msg: BaseMessage) -> BaseMessage:
    content = msg.content
    if not isinstance(content, list):
        return msg
    cleaned, changed = _strip_blocks_cache_control(content)
    if not changed:
        return msg
    return msg.model_copy(update={"content": cleaned})


def _count_content_breakpoints(content: Any) -> int:
    if not isinstance(content, list):
        return 0
    return sum(1 for b in content if isinstance(b, dict) and b.get("cache_control"))


def prepare_messages_for_cache(
    messages: list[BaseMessage],
    source: str | None,
    *,
    model: str | None = None,
    enabled: bool = True,
    rolling_prefix: bool = True,
) -> list[BaseMessage]:
    """Annotate messages with up to two ephemeral cache breakpoints (BP1 + BP2).

    Returns a new list when any breakpoint is added or updated; caller inputs
    are never mutated. Non-Anthropic providers pass through unchanged.

    - **BP1** marks the leading ``SystemMessage`` (respecting caller-supplied
      ``cache_control`` blocks when already present).
    - **BP2** (when ``rolling_prefix=True`` and ``len(messages) >= 3``) marks
      the latest non-empty text block on a ``HumanMessage`` or ``AIMessage`` in
      the conversation tail (skipping ``ToolMessage`` since Anthropic rejects
      ``cache_control`` inside ``tool_result.content``), while stripping stale
      ``cache_control`` markers from earlier conversation messages and never
      exceeding the 4-breakpoint provider limit.
    """
    if not enabled or not supports_prompt_caching(source, model=model) or not messages:
        return messages

    has_system = isinstance(messages[0], SystemMessage)
    if not has_system and (not rolling_prefix or len(messages) < 3):
        return messages

    result: list[BaseMessage] = list(messages)
    changed = False
    system_breakpoints = 0

    # BP1: SystemMessage (preserving all metadata via model_copy).
    if has_system:
        head = messages[0]
        cached_head = _to_cached_text_blocks(head.content, preserve_existing=True)
        if cached_head is not None:
            result[0] = head.model_copy(update={"content": cached_head})
            system_breakpoints = _count_content_breakpoints(cached_head)
            changed = True
        else:
            system_breakpoints = _count_content_breakpoints(head.content)

    # BP2: Rolling conversation tail breakpoint once multi-turn history exists.
    conv_start = 1 if has_system else 0
    if rolling_prefix and len(messages) >= 3:
        # Clear any stale cache_control markers on non-system messages first so
        # re-preparing a transcript never accumulates stale breakpoints.
        for idx in range(conv_start, len(result)):
            stripped = _strip_message_cache_control(result[idx])
            if stripped is not result[idx]:
                result[idx] = stripped
                changed = True

        # Only place BP2 when total breakpoints stay within Anthropic's 4-block cap.
        if system_breakpoints < _MAX_CACHE_BREAKPOINTS:
            # Restrict BP2 to HumanMessage / AIMessage (never ToolMessage, where
            # Anthropic rejects cache_control inside tool_result.content with HTTP 400)
            # and target the last non-empty text block (never image_url).
            for idx in range(len(result) - 1, conv_start - 1, -1):
                msg = result[idx]
                if not isinstance(msg, HumanMessage | AIMessage):
                    continue
                cached_tail = _to_cached_text_blocks(msg.content, preserve_existing=False)
                if cached_tail is not None:
                    result[idx] = msg.model_copy(update={"content": cached_tail})
                    changed = True
                    break

    return result if changed else messages


def _copy_block_without_null_cache_control(block: Any) -> Any:
    if not isinstance(block, dict):
        return block
    if "cache_control" in block and block["cache_control"] is None:
        return {k: v for k, v in block.items() if k != "cache_control"}
    return dict(block)


def _to_cached_text_blocks(
    content: Any,
    *,
    preserve_existing: bool = True,
) -> list[str | dict[Any, Any]] | None:
    """Coerce message content into blocks with ``cache_control`` on the last non-empty text block.

    Returns ``None`` if no non-empty text block exists (0-byte or whitespace-only
    cache blocks trigger provider errors).
    """
    if isinstance(content, str):
        if not content.strip():
            return None
        return [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]

    if isinstance(content, list):
        if preserve_existing and any(isinstance(b, dict) and b.get("cache_control") for b in content):
            return [_copy_block_without_null_cache_control(b) for b in content]

        # Find the last non-empty text block (skipping image_url / empty text blocks).
        last_text_idx: int | None = None
        for i, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "text":
                text_val = block.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    last_text_idx = i
            elif isinstance(block, str) and block.strip():
                last_text_idx = i

        if last_text_idx is None:
            return None

        marked: list[str | dict[Any, Any]] = []
        for i, block in enumerate(content):
            if i == last_text_idx:
                if isinstance(block, dict):
                    clean_block = _copy_block_without_null_cache_control(block)
                    marked.append({**clean_block, "cache_control": {"type": "ephemeral"}})
                else:
                    marked.append({"type": "text", "text": block, "cache_control": {"type": "ephemeral"}})
            else:
                marked.append(_copy_block_without_null_cache_control(block))
        return marked

    return None


@dataclass
class LLMUsage:
    """Token counts for a single LLM response.

    ``input_tokens`` is normalized across all providers to represent **total**
    input tokens (including ``cache_read_tokens`` and ``cache_creation_tokens``),
    matching LangChain >= 0.3 ``UsageMetadata``.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
        )


@dataclass
class LLMUsageTracker:
    """Aggregates token usage across an agent run.

    Designed to be passed a LangChain chat-model response object via
    :meth:`record`; pulls ``usage_metadata`` (LC >= 0.3 standard attribute)
    and accumulates totals. Falls back to ``response_metadata`` shapes across
    Anthropic, OpenAI, Gemini, and Bedrock.
    """

    total: LLMUsage = field(default_factory=LLMUsage)
    calls: int = 0

    def record(self, response: Any) -> LLMUsage:
        """Record one response. Returns the parsed per-call usage."""
        usage = extract_usage(response)
        self.total = self.total + usage
        self.calls += 1
        return usage

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of total input tokens served from cache. 0.0 when no input seen."""
        total_in = max(self.total.input_tokens, self.total.cache_read_tokens)
        if total_in <= 0:
            return 0.0
        return min(1.0, self.total.cache_read_tokens / total_in)

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.total.input_tokens,
            "output_tokens": self.total.output_tokens,
            "cache_read_tokens": self.total.cache_read_tokens,
            "cache_creation_tokens": self.total.cache_creation_tokens,
            "total_tokens": self.total.total_tokens,
            "cache_hit_ratio": round(self.cache_hit_ratio, 4),
        }


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _extract_raw_cache_counts(raw: dict[str, Any]) -> tuple[int, int]:
    """Extract (cache_read, cache_creation) from provider-specific raw usage dicts."""
    # Direct keys across Anthropic, Bedrock Converse, and Gemini.
    cache_read = (
        _safe_int(raw.get("cache_read_input_tokens"))
        or _safe_int(raw.get("cacheReadInputTokens"))
        or _safe_int(raw.get("cached_content_token_count"))
        or _safe_int(raw.get("cachedContentTokenCount"))
    )
    if not cache_read:
        # OpenAI Chat Completions (prompt_tokens_details.cached_tokens) and
        # Responses API (input_tokens_details.cached_tokens).
        for detail_key in ("prompt_tokens_details", "input_tokens_details"):
            details = raw.get(detail_key)
            if isinstance(details, dict):
                cached = _safe_int(details.get("cached_tokens"))
                if cached:
                    cache_read = cached
                    break

    cache_creation = (
        _safe_int(raw.get("cache_creation_input_tokens"))
        or _safe_int(raw.get("cacheWriteInputTokens"))
        or _safe_int(raw.get("cache_write_input_tokens"))
    )
    if not cache_creation:
        tiered = raw.get("cache_creation")
        if isinstance(tiered, dict):
            cache_creation = _safe_int(tiered.get("ephemeral_5m_input_tokens")) + _safe_int(
                tiered.get("ephemeral_1h_input_tokens")
            )
    return cache_read, cache_creation


def _raw_excludes_cached_from_input(raw: dict[str, Any]) -> bool:
    """Return True for raw provider usage payloads whose input count excludes cached tokens.

    Anthropic Messages API (``cache_read_input_tokens`` / ``cache_creation_input_tokens``)
    and Bedrock Converse (``cacheReadInputTokens`` / ``cacheWriteInputTokens``) report
    only uncached input tokens in ``input_tokens`` / ``inputTokens``. By contrast,
    OpenAI Chat Completions (``prompt_tokens``), OpenAI Responses API
    (``input_tokens`` + ``input_tokens_details``), and Gemini (``prompt_token_count``)
    already report total input tokens including cached tokens.
    """
    return isinstance(raw.get("cache_creation"), dict) or any(
        k in raw
        for k in (
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "cacheReadInputTokens",
            "cacheWriteInputTokens",
            "cache_write_input_tokens",
        )
    )


def _find_raw_usage_dict(response_meta: Any) -> dict[str, Any]:
    if not isinstance(response_meta, dict):
        return {}
    for key in ("usage", "token_usage", "usage_metadata", "amazon-bedrock-invocationMetrics"):
        candidate = response_meta.get(key)
        if isinstance(candidate, dict) and candidate:
            return candidate
    return {}


def extract_usage(response: Any) -> LLMUsage:
    """Pull normalized token counts from a LangChain chat-model response.

    Looks at ``usage_metadata`` first (LangChain standard since 0.3, where
    ``input_tokens`` is total input tokens including cached tokens) and
    supplements or falls back to provider-specific ``response_metadata`` shapes
    (Anthropic, OpenAI Chat Completions & Responses API, Gemini, and Bedrock),
    normalizing raw Anthropic/Bedrock uncached-only counts to total input tokens.
    Unknown shapes return a zero usage object rather than raising.
    """
    if response is None:
        return LLMUsage()

    response_meta = getattr(response, "response_metadata", None) or {}
    raw = _find_raw_usage_dict(response_meta)

    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        input_tokens = _safe_int(usage_meta.get("input_tokens"))
        output_tokens = _safe_int(usage_meta.get("output_tokens"))
        details = usage_meta.get("input_token_details")
        details_dict = details if isinstance(details, dict) else {}
        cache_read = _safe_int(details_dict.get("cache_read"))
        cache_creation = _safe_int(details_dict.get("cache_creation"))
        if cache_creation == 0:
            cache_creation = _safe_int(details_dict.get("ephemeral_5m_input_tokens")) + _safe_int(
                details_dict.get("ephemeral_1h_input_tokens")
            )
        if (cache_read == 0 or cache_creation == 0) and raw:
            raw_read, raw_create = _extract_raw_cache_counts(raw)
            if cache_read == 0:
                cache_read = raw_read
            if cache_creation == 0:
                cache_creation = raw_create
        return LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
        )

    if raw:
        input_tokens = (
            _safe_int(raw.get("input_tokens"))
            or _safe_int(raw.get("prompt_tokens"))
            or _safe_int(raw.get("prompt_token_count"))
            or _safe_int(raw.get("inputTokens"))
            or _safe_int(raw.get("inputTokenCount"))
        )
        output_tokens = (
            _safe_int(raw.get("output_tokens"))
            or _safe_int(raw.get("completion_tokens"))
            or _safe_int(raw.get("candidates_token_count"))
            or _safe_int(raw.get("outputTokens"))
            or _safe_int(raw.get("outputTokenCount"))
        )
        cache_read, cache_creation = _extract_raw_cache_counts(raw)
        if _raw_excludes_cached_from_input(raw):
            input_tokens += cache_read + cache_creation
        return LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
        )

    return LLMUsage()


__all__ = [
    "LLMUsage",
    "LLMUsageTracker",
    "extract_usage",
    "prepare_messages_for_cache",
    "strip_cache_control",
    "supports_prompt_caching",
]
