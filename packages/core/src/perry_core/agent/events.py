"""Structured events yielded by Agent.process_message()."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Union


@dataclass
class ThinkingEvent:
    text: str


@dataclass
class ToolStartEvent:
    tool_id: str
    tool_name: str
    arguments: dict


@dataclass
class ToolEndEvent:
    tool_id: str
    tool_name: str
    success: bool
    error: Optional[str] = None


@dataclass
class ToolProgressEvent:
    """Progress update from a long-running tool.

    `total` may be None when the server reports completed work without
    a known endpoint (per MCP `notifications/progress`).
    """
    tool_id: str
    tool_name: str
    progress: float
    total: Optional[float] = None
    message: Optional[str] = None


@dataclass
class TextChunkEvent:
    text: str


@dataclass
class TextEvent:
    """Full accumulated text for the current turn (emitted once after streaming)."""
    text: str


@dataclass
class UsageEvent:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_cost: float = 0.0
    model_id: str = ""


@dataclass
class ErrorEvent:
    message: str


@dataclass
class ContextWarningEvent:
    """Context window utilisation crossed a warning threshold."""
    used_tokens: int
    context_window: int
    effective_budget: int
    pct: float
    level: str


@dataclass
class TaskListEvent:
    tasks: list


@dataclass
class IterationEndEvent:
    """One LLM iteration has finished and its content has been flushed.

    `has_more` is True when another iteration is about to start, False
    when this was the final one.
    """
    has_more: bool


AgentEvent = Union[
    ThinkingEvent, TextChunkEvent, ToolStartEvent, ToolEndEvent,
    ToolProgressEvent, TextEvent, UsageEvent, ErrorEvent, ContextWarningEvent,
    TaskListEvent, IterationEndEvent,
]
