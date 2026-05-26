"""Assemble streaming chunks into ordered content blocks for history.

The shape persisted to history must match what the model emitted —
same order, same block boundaries, each thinking block keeping its
signature. Chunks sharing a `block_index` belong to the same block.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict, Union

from perry_core.providers.chunks import TextChunk, ThinkingChunk, ToolCallChunk

logger = logging.getLogger(__name__)


BlockKind = Literal["text", "thinking", "tool_call"]


class TextBlock(TypedDict, total=False):
    type: Literal["text"]
    text: str
    signature: Optional[str]


class ThinkingBlock(TypedDict, total=False):
    type: Literal["thinking"]
    reasoning: str
    signature: Optional[str]


class ToolCallBlock(TypedDict, total=False):
    type: Literal["tool_call"]
    tool_id: str
    tool_name: str
    arguments: str
    signature: Optional[str]


Block = Union[TextBlock, ThinkingBlock, ToolCallBlock]
BlockKey = Tuple[str, Union[int, str]]


class ToolCallReady(TypedDict):
    """Tool call ready for execution, with parsed `arguments`."""
    tool_id: str
    tool_name: str
    arguments: Dict[str, Any]
    signature: Optional[str]


class OrderedBlockBuilder:
    """Group streaming chunks into ordered content blocks."""

    def __init__(self) -> None:
        self._blocks: List[Block] = []
        self._by_key: Dict[BlockKey, Block] = {}

    @staticmethod
    def _key(kind: BlockKind, block_index: Optional[int], tool_id: str = "") -> BlockKey:
        # Providers that stamp `block_index` group exactly; those that
        # don't fall back to per-kind grouping, with tool calls keyed
        # separately by tool_id.
        if block_index is not None:
            return ("idx", block_index)
        if kind == "tool_call" and tool_id:
            return ("tool", tool_id)
        return ("kind", kind)

    def add_text(self, chunk: TextChunk) -> None:
        key = self._key("text", chunk.block_index)
        block = self._by_key.get(key)
        if block is None:
            block = TextBlock(type="text", text="", signature=None)
            self._blocks.append(block)
            self._by_key[key] = block
        if chunk.text:
            block["text"] = block.get("text", "") + chunk.text
        if chunk.signature:
            block["signature"] = chunk.signature

    def add_thinking(self, chunk: ThinkingChunk) -> None:
        key = self._key("thinking", chunk.block_index)
        block = self._by_key.get(key)
        if block is None:
            block = ThinkingBlock(type="thinking", reasoning="", signature=None)
            self._blocks.append(block)
            self._by_key[key] = block
        if chunk.reasoning:
            block["reasoning"] = block.get("reasoning", "") + chunk.reasoning
        if chunk.signature:
            block["signature"] = chunk.signature

    def add_tool_call(self, chunk: ToolCallChunk) -> None:
        key = self._key("tool_call", chunk.block_index, chunk.tool_id)
        block = self._by_key.get(key)
        if block is None:
            block = ToolCallBlock(
                type="tool_call", tool_id="", tool_name="",
                arguments="", signature=None,
            )
            self._blocks.append(block)
            self._by_key[key] = block
        if chunk.tool_id and not block.get("tool_id"):
            block["tool_id"] = chunk.tool_id
        if chunk.tool_name:
            block["tool_name"] = chunk.tool_name
        if chunk.arguments:
            block["arguments"] = block.get("arguments", "") + chunk.arguments
        if chunk.signature:
            block["signature"] = chunk.signature

    def finalize(self) -> Tuple[List[Block], List[ToolCallReady]]:
        """Return (assistant_content, executable_tool_calls) in one pass.

        `arguments` stays a JSON string in `assistant_content`; the
        provider parses it back when serialising for the wire.
        """
        history_blocks: List[Block] = []
        tool_calls: List[ToolCallReady] = []

        for block in self._blocks:
            kind = block["type"]

            if kind == "text":
                if not block.get("text") and not block.get("signature"):
                    continue
                history_blocks.append(block)

            elif kind == "thinking":
                if not block.get("reasoning") and not block.get("signature"):
                    continue
                history_blocks.append(block)

            elif kind == "tool_call":
                tool_id = block.get("tool_id", "")
                tool_name = block.get("tool_name", "")
                if not tool_id or not tool_name:
                    continue
                history_blocks.append(block)
                raw = block.get("arguments", "")
                try:
                    parsed = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    logger.warning(
                        f"Tool call {tool_name} had malformed JSON args; defaulting to {{}}"
                    )
                    parsed = {}
                logger.info(f"Tool call complete: {tool_name}")
                tool_calls.append(ToolCallReady(
                    tool_id=tool_id,
                    tool_name=tool_name,
                    arguments=parsed,
                    signature=block.get("signature"),
                ))

        return history_blocks, tool_calls
