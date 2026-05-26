"""Standardised streaming chunks that all providers convert to."""

from dataclasses import dataclass
from typing import Optional, Dict


# Canonical sentinel for "response truncated by output-token budget".
# Anthropic emits lowercase `max_tokens`, OpenAI-compat emits `length`,
# Gemini emits `MAX_TOKENS` natively — providers normalise to this.
FINISH_MAX_TOKENS = "MAX_TOKENS"


@dataclass
class StreamChunk:
    """Marker base for all stream chunks emitted by providers."""


@dataclass
class TextChunk(StreamChunk):
    text: str = ""
    # Chunks sharing a block_index belong to the same logical block.
    # None when the provider doesn't expose positional info.
    block_index: Optional[int] = None
    # Gemini 3.x routinely attaches `thoughtSignature` to a trailing
    # empty-text part; capture it here so the builder can preserve it.
    signature: Optional[str] = None


@dataclass
class ThinkingChunk(StreamChunk):
    """Reasoning content. `signature` must round-trip to keep thinking context."""
    reasoning: str = ""
    signature: Optional[str] = None
    block_index: Optional[int] = None


@dataclass
class ToolCallChunk(StreamChunk):
    """Tool call delta — may arrive incrementally and must be accumulated."""
    tool_id: str = ""
    tool_name: str = ""
    arguments: str = ""
    signature: Optional[str] = None
    block_index: Optional[int] = None


@dataclass
class UsageChunk(StreamChunk):
    """Token usage and cost — typically arrives at the end of streaming.

    Token-field contract every provider must conform to:
        input_tokens       — uncached input, billed at standard rate
        cache_read_tokens  — additional input read from cache
        cache_write_tokens — additional input written to cache

    These three are mutually exclusive; their sum equals the total
    prompt the model processed this turn. Consumers can rely on this
    regardless of provider.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thoughts_token_count: int = 0
    total_cost: float = 0.0
    finish_reason: str = ""

    def total_tokens(self) -> int:
        return (
            (self.input_tokens or 0)
            + (self.output_tokens or 0)
            + (self.cache_read_tokens or 0)
            + (self.cache_write_tokens or 0)
            + (self.thoughts_token_count or 0)
        )
