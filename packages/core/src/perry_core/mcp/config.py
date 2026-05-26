"""Loader for the Claude-Desktop-compatible `mcp.json` server config."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import McpConfigError

logger = logging.getLogger(__name__)

_USER_CONFIG = Path.home() / ".perry" / "mcp.json"
_PLACEHOLDER = re.compile(r"\$\{([A-Z0-9_]+)\}")


@dataclass
class MCPServerConfig:
    """One server's resolved config after placeholder substitution."""

    name: str
    transport: str

    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)

    enabled: bool = True
    auto_approve: list[str] = field(default_factory=list)
    timeout: float = 60.0

    # "oauth" triggers the SDK's OAuth flow on first connect; tokens
    # persist under ~/.perry/mcp-tokens. None falls back to bearer
    # auth via `headers`.
    auth: str | None = None

    def validate(self) -> None:
        if self.transport == "stdio":
            if not self.command:
                raise McpConfigError(
                    f"Server '{self.name}': stdio transport requires 'command'"
                )
            if self.auth:
                raise McpConfigError(
                    f"Server '{self.name}': 'auth' is only valid for http/sse transport"
                )
        elif self.transport in ("http", "sse"):
            if not self.url:
                raise McpConfigError(
                    f"Server '{self.name}': {self.transport} transport requires 'url'"
                )
            if self.auth is not None and self.auth != "oauth":
                raise McpConfigError(
                    f"Server '{self.name}': unknown auth mode '{self.auth}' "
                    f"(expected 'oauth' or omit)"
                )
        else:
            raise McpConfigError(
                f"Server '{self.name}': unknown transport '{self.transport}' "
                f"(expected 'stdio', 'http', or 'sse')"
            )


def _substitute(value: Any, variables: dict[str, str]) -> Any:
    """Recursively expand ${VAR} placeholders inside strings/lists/dicts."""
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            key = match.group(1)
            if key in variables:
                return variables[key]
            logger.warning(f"MCP config: unresolved placeholder ${{{key}}}")
            return match.group(0)

        return _PLACEHOLDER.sub(_replace, value)

    if isinstance(value, list):
        return [_substitute(v, variables) for v in value]

    if isinstance(value, dict):
        return {k: _substitute(v, variables) for k, v in value.items()}

    return value


def _build_variables(workspace_dir: str | None) -> dict[str, str]:
    vars_: dict[str, str] = dict(os.environ)
    if workspace_dir:
        vars_["WORKSPACE"] = str(Path(workspace_dir).resolve())
    return vars_


def _resolve_path(mcp_config_path: str | None) -> Path | None:
    if mcp_config_path:
        p = Path(mcp_config_path).expanduser()
        if not p.exists():
            raise McpConfigError(f"MCP config not found: {p}")
        return p
    if _USER_CONFIG.exists():
        return _USER_CONFIG
    return None


def _parse_server(name: str, raw: dict[str, Any]) -> MCPServerConfig:
    if not isinstance(raw, dict):
        raise McpConfigError(f"Server '{name}': entry must be an object")

    # URLs ending in /sse are the common convention for legacy SSE
    # servers (atlassian, linear) — auto-detect to spare users from
    # spelling out `transport: sse`.
    transport = raw.get("transport")
    if transport is None:
        if "url" in raw:
            url_str = str(raw.get("url") or "")
            transport = "sse" if url_str.rstrip("/").endswith("/sse") else "http"
        else:
            transport = "stdio"

    cfg = MCPServerConfig(
        name=name,
        transport=transport,
        command=raw.get("command"),
        args=list(raw.get("args", []) or []),
        env=dict(raw.get("env", {}) or {}),
        url=raw.get("url"),
        headers=dict(raw.get("headers", {}) or {}),
        enabled=bool(raw.get("enabled", True)),
        auto_approve=list(raw.get("autoApprove", []) or []),
        timeout=float(raw.get("timeout", 60.0)),
        auth=raw.get("auth"),
    )
    cfg.validate()
    return cfg


def load_mcp_config(
    mcp_config_path: str | None = None,
    workspace_dir: str | None = None,
) -> list[MCPServerConfig]:
    """Load and resolve enabled MCP servers; returns [] when no config exists."""
    path = _resolve_path(mcp_config_path)
    if path is None:
        logger.info("No MCP config found — MCP integration disabled")
        return []

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise McpConfigError(f"Invalid JSON in {path}: {e}")
    except OSError as e:
        raise McpConfigError(f"Cannot read {path}: {e}")

    if not isinstance(raw, dict):
        raise McpConfigError(f"{path}: top level must be an object")

    servers_block = raw.get("mcpServers", {})
    if not isinstance(servers_block, dict):
        raise McpConfigError(f"{path}: 'mcpServers' must be an object")

    variables = _build_variables(workspace_dir)
    resolved: list[MCPServerConfig] = []

    for name, raw_entry in servers_block.items():
        try:
            substituted = _substitute(raw_entry, variables)
            cfg = _parse_server(name, substituted)
        except McpConfigError as e:
            logger.error(f"Skipping MCP server '{name}': {e}")
            continue

        if not cfg.enabled:
            logger.info(f"MCP server '{name}' is disabled — skipping")
            continue
        resolved.append(cfg)

    logger.info(f"Loaded {len(resolved)} MCP server(s) from {path}")
    return resolved
