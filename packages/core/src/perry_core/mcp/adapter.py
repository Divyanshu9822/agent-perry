"""Wrap MCP server tools as entries in the agent's tool registry.

Naming convention: `mcp__<server>__<tool>` so sub-agent allowlists can
target individual MCP tools without ambiguity.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from perry_core.tools.base import DeclarativeTool, ToolInvocation
from perry_core.tools.types import (
    InfoConfirmation,
    ToolConfirmationDetails,
    ToolError,
    ToolErrorType,
    ToolKind,
    ToolResult,
)

from .client import McpClient
from .errors import McpToolCallError

logger = logging.getLogger(__name__)

# JSON-schema features that current LLM tool-call APIs (Gemini in
# particular) reject. Tools using these are skipped at registration time.
_UNSUPPORTED_KEYWORDS = {"$ref", "oneOf", "anyOf", "allOf", "not"}


class _McpParams(BaseModel):
    """Passthrough params — MCP servers supply their own JSON schema."""

    model_config = ConfigDict(extra="allow")


def _schema_has_unsupported(schema: dict[str, Any]) -> str | None:
    """Return the first unsupported JSON-schema keyword found, or None."""
    if not isinstance(schema, dict):
        return None
    for key in _UNSUPPORTED_KEYWORDS:
        if key in schema:
            return key
    for val in schema.values():
        if isinstance(val, dict):
            found = _schema_has_unsupported(val)
            if found:
                return found
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    found = _schema_has_unsupported(item)
                    if found:
                        return found
    return None


def _kind_from_annotations(annotations: Any) -> ToolKind:
    """Map MCP tool annotation hints to internal ToolKind."""
    if annotations is None:
        return ToolKind.OTHER
    if getattr(annotations, "readOnlyHint", False):
        return ToolKind.READ
    if getattr(annotations, "destructiveHint", False):
        return ToolKind.EDIT
    return ToolKind.OTHER


def _make_progress_adapter(emit: Any) -> Any:
    """Wrap a sync emitter into the SDK's async ProgressFnT shape."""
    async def _adapter(
        progress: float,
        total: float | None,
        message: str | None,
    ) -> None:
        try:
            emit(progress, total, message)
        except Exception as ex:
            logger.debug(f"progress emitter raised: {ex}")
    return _adapter


def _flatten_content(content: list[Any]) -> str:
    """Concatenate MCP content blocks into one string for the LLM.

    Most LLM tool-result channels only accept text, so image and
    resource blocks are replaced with short placeholders rather than
    silently dropped.
    """
    parts: list[str] = []
    for block in content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            parts.append(getattr(block, "text", "") or "")
        elif block_type == "image":
            mime = getattr(block, "mimeType", "image/*")
            parts.append(f"[image: {mime}]")
        elif block_type == "resource":
            resource = getattr(block, "resource", None)
            uri = getattr(resource, "uri", "?") if resource else "?"
            parts.append(f"[resource: {uri}]")
        elif block_type == "resource_link":
            uri = getattr(block, "uri", "?")
            parts.append(f"[resource_link: {uri}]")
        else:
            parts.append(f"[{block_type or 'unknown'} content]")
    return "\n".join(p for p in parts if p)


class McpToolInvocation(ToolInvocation[_McpParams, ToolResult]):

    def __init__(
        self,
        params: _McpParams,
        raw_args: dict[str, Any],
        client: McpClient,
        tool_name: str,
        display_name: str,
        requires_confirmation: bool,
    ) -> None:
        super().__init__(params)
        self._raw_args = raw_args
        self._client = client
        self._tool_name = tool_name
        self._display_name = display_name
        self._requires_confirmation = requires_confirmation
        # Set by the Agent loop to wire `notifications/progress` into
        # the UI. If unset, progress events are dropped.
        self._progress_emitter: Any | None = None

    def set_progress_emitter(
        self,
        emit: Any,
    ) -> None:
        self._progress_emitter = emit

    def get_description(self) -> str:
        try:
            preview = json.dumps(self._raw_args, ensure_ascii=False)
        except (TypeError, ValueError):
            preview = repr(self._raw_args)
        if len(preview) > 200:
            preview = preview[:197] + "..."
        return f"{self._display_name} {preview}"

    async def should_confirm_execute(self) -> ToolConfirmationDetails | None:
        if not self._requires_confirmation:
            return None
        return InfoConfirmation(
            title=f"Run MCP tool: {self._display_name}",
            description=self.get_description(),
            requires_approval=True,
        )

    async def execute(self) -> ToolResult:
        progress_cb = (
            _make_progress_adapter(self._progress_emitter)
            if self._progress_emitter is not None
            else None
        )

        try:
            result = await self._client.call_tool(
                self._tool_name, self._raw_args, progress_callback=progress_cb,
            )
        except McpToolCallError as e:
            return ToolResult(
                llm_content=f"Error: {e}",
                return_display=str(e),
                error=ToolError(message=str(e), type=ToolErrorType.EXECUTION_FAILED),
            )

        text = _flatten_content(getattr(result, "content", []) or [])

        # structuredContent is richer; append JSON so the model can
        # inspect typed fields when the text rendering is lossy.
        structured = getattr(result, "structuredContent", None)
        if structured:
            try:
                text = (text + "\n\n" if text else "") + (
                    "Structured content:\n" + json.dumps(structured, indent=2)
                )
            except (TypeError, ValueError):
                pass

        if getattr(result, "isError", False):
            err_msg = text or "MCP tool returned an error with no content"
            return ToolResult(
                llm_content=f"Error: {err_msg}",
                return_display=err_msg,
                error=ToolError(message=err_msg, type=ToolErrorType.EXECUTION_FAILED),
            )

        if not text:
            text = "(no content returned)"

        return ToolResult(llm_content=text, return_display=text)


class McpTool(DeclarativeTool[_McpParams, ToolResult]):
    """Exposes a single MCP server tool as a ToolBuilder."""

    @classmethod
    def from_spec(
        cls,
        client: McpClient,
        tool_spec: Any,
    ) -> "McpTool | None":
        """Build a wrapper from an SDK Tool; return None when the schema is unusable."""
        schema = dict(getattr(tool_spec, "inputSchema", {}) or {})
        if not schema:
            schema = {"type": "object", "properties": {}}

        bad = _schema_has_unsupported(schema)
        if bad:
            logger.warning(
                f"Skipping MCP tool '{client.name}:{tool_spec.name}' — "
                f"schema uses unsupported JSON-schema feature '{bad}'"
            )
            return None

        tool_name = tool_spec.name
        wrapped_name = f"mcp__{client.name}__{tool_name}"
        server_title = client.name
        tool_title = getattr(tool_spec, "title", None) or tool_name
        display_name = f"{server_title}: {tool_title}"

        description = (
            getattr(tool_spec, "description", "")
            or f"Tool exposed by MCP server '{server_title}'"
        )
        description = f"[via MCP server '{server_title}'] {description}"

        kind = _kind_from_annotations(getattr(tool_spec, "annotations", None))
        requires_confirmation = tool_name not in (client.cfg.auto_approve or [])

        return cls(
            client=client,
            mcp_tool_name=tool_name,
            wrapped_name=wrapped_name,
            display_name=display_name,
            description=description,
            kind=kind,
            schema=schema,
            requires_confirmation=requires_confirmation,
        )

    def __init__(
        self,
        client: McpClient,
        mcp_tool_name: str,
        wrapped_name: str,
        display_name: str,
        description: str,
        kind: ToolKind,
        schema: dict[str, Any],
        requires_confirmation: bool,
    ) -> None:
        super().__init__(
            name=wrapped_name,
            display_name=display_name,
            description=description,
            kind=kind,
            parameter_schema=schema,
            params_model=_McpParams,
        )
        self._client = client
        self._mcp_tool_name = mcp_tool_name
        self._requires_confirmation = requires_confirmation

    def build(self, params: dict[str, Any]) -> McpToolInvocation:
        # MCP tools accept raw dicts; validate against the server's
        # schema but skip the synthesised-Pydantic-model step.
        if not isinstance(params, dict):
            try:
                params = json.loads(params) if isinstance(params, str) else dict(params)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid params for MCP tool: {e}")

        error = self.validate_params(params)
        if error:
            raise ValueError(error)

        return McpToolInvocation(
            params=_McpParams(**params),
            raw_args=params,
            client=self._client,
            tool_name=self._mcp_tool_name,
            display_name=self._display_name,
            requires_confirmation=self._requires_confirmation,
        )
