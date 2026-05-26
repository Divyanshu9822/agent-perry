"""Global tools for browsing and reading MCP resources across all servers."""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from perry_core.tools.base import DeclarativeTool, ToolInvocation
from perry_core.tools.types import (
    ToolError,
    ToolErrorType,
    ToolKind,
    ToolResult,
)

if TYPE_CHECKING:
    from .manager import McpManager

logger = logging.getLogger(__name__)


class _ListResourcesParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    server: str | None = Field(
        default=None,
        description="Optional MCP server name. Omit to list resources from every connected server.",
    )


class _ListResourcesInvocation(ToolInvocation[_ListResourcesParams, ToolResult]):
    def __init__(self, params: _ListResourcesParams, manager: McpManager) -> None:
        super().__init__(params)
        self._manager = manager

    def get_description(self) -> str:
        target = self.params.server or "all servers"
        return f"List MCP resources from {target}"

    async def execute(self) -> ToolResult:
        targets = self._manager.connected_server_names(only=self.params.server)
        if not targets:
            msg = (
                f"No connected MCP server named '{self.params.server}'."
                if self.params.server
                else "No MCP servers connected."
            )
            return ToolResult(
                llm_content=msg, return_display=msg,
                error=ToolError(message=msg, type=ToolErrorType.INVALID_PARAMS),
            )

        lines: list[str] = []
        for name in targets:
            client = self._manager.get_client(name)
            if client is None:
                continue
            resources = await client.list_resources()
            if not resources:
                lines.append(f"## {name}\n_(no resources)_")
                continue
            lines.append(f"## {name}")
            for r in resources:
                uri = str(getattr(r, "uri", "")) or "(no uri)"
                title = getattr(r, "title", None) or getattr(r, "name", "")
                desc = getattr(r, "description", "") or ""
                mime = getattr(r, "mimeType", "") or ""
                bits = [f"- `{uri}`"]
                if title:
                    bits.append(f"**{title}**")
                if mime:
                    bits.append(f"_({mime})_")
                if desc:
                    bits.append(f"— {desc}")
                lines.append(" ".join(bits))

        body = "\n".join(lines) if lines else "(no resources discovered)"
        return ToolResult(llm_content=body, return_display=body)


class MCPListResourcesTool(DeclarativeTool[_ListResourcesParams, ToolResult]):
    """Discover resources across one or all MCP servers."""

    def __init__(self, manager: McpManager) -> None:
        super().__init__(
            name="mcp_list_resources",
            display_name="MCP: list resources",
            description=(
                "List addressable data resources exposed by configured MCP servers. "
                "Returns each resource's URI, title, mime type, and description. "
                "Use this before mcp_read_resource to discover what's available."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "server": {
                        "type": "string",
                        "description": "Optional MCP server name (e.g. 'gitlab'). Omit for all servers.",
                    },
                },
                "required": [],
            },
            params_model=_ListResourcesParams,
        )
        self._manager = manager

    def build(self, params: dict[str, Any]) -> _ListResourcesInvocation:
        error = self.validate_params(params)
        if error:
            raise ValueError(error)
        return _ListResourcesInvocation(_ListResourcesParams(**params), self._manager)


class _ReadResourceParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    server: str = Field(description="Name of the MCP server that exposes this resource.")
    uri: str = Field(description="Resource URI to read, e.g. 'gitlab://issues/123'.")


class _ReadResourceInvocation(ToolInvocation[_ReadResourceParams, ToolResult]):
    def __init__(self, params: _ReadResourceParams, manager: McpManager) -> None:
        super().__init__(params)
        self._manager = manager

    def get_description(self) -> str:
        return f"Read MCP resource {self.params.server}:{self.params.uri}"

    async def execute(self) -> ToolResult:
        client = self._manager.get_client(self.params.server)
        if client is None or client.degraded:
            msg = f"MCP server '{self.params.server}' is not connected"
            return ToolResult(
                llm_content=msg, return_display=msg,
                error=ToolError(message=msg, type=ToolErrorType.EXECUTION_FAILED),
            )

        try:
            result = await client.read_resource(self.params.uri)
        except Exception as e:
            return ToolResult(
                llm_content=f"Error: {e}", return_display=str(e),
                error=ToolError(message=str(e), type=ToolErrorType.EXECUTION_FAILED),
            )

        # `contents` is a list of Text- or BlobResourceContents.
        out_parts: list[str] = []
        for c in getattr(result, "contents", []) or []:
            text = getattr(c, "text", None)
            if text is not None:
                out_parts.append(text)
                continue
            blob = getattr(c, "blob", None)
            mime = getattr(c, "mimeType", "application/octet-stream")
            if blob is not None:
                out_parts.append(f"[binary content: {mime}, {len(blob)} bytes base64]")
            else:
                out_parts.append(f"[unrecognized content: {mime}]")

        body = "\n".join(out_parts) or "(empty resource)"
        return ToolResult(llm_content=body, return_display=body)


class MCPReadResourceTool(DeclarativeTool[_ReadResourceParams, ToolResult]):
    """Fetch the contents of a specific MCP resource by URI."""

    def __init__(self, manager: McpManager) -> None:
        super().__init__(
            name="mcp_read_resource",
            display_name="MCP: read resource",
            description=(
                "Read the contents of a specific resource exposed by an MCP server. "
                "Use mcp_list_resources first to discover available URIs. "
                "Returns text content inline; binary contents are summarized."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "server": {
                        "type": "string",
                        "description": "Name of the MCP server (e.g. 'gitlab').",
                    },
                    "uri": {
                        "type": "string",
                        "description": "Resource URI to read.",
                    },
                },
                "required": ["server", "uri"],
            },
            params_model=_ReadResourceParams,
        )
        self._manager = manager

    def build(self, params: dict[str, Any]) -> _ReadResourceInvocation:
        # Accept stringified dicts — some providers stringify args.
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid params: {e}")

        error = self.validate_params(params)
        if error:
            raise ValueError(error)
        return _ReadResourceInvocation(_ReadResourceParams(**params), self._manager)
