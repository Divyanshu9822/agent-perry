"""McpManager — owns all MCP clients for one Agent and isolates per-server failures."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .client import McpClient
from .config import MCPServerConfig, load_mcp_config
from .errors import McpConfigError, McpServerStartError
from .oauth import TOKEN_DIR
from .resource_tools import MCPListResourcesTool, MCPReadResourceTool
from .adapter import McpTool

logger = logging.getLogger(__name__)


class McpManager:
    """Owns MCP client connections and their discovered tools."""

    def __init__(
        self,
        mcp_config_path: str | None = None,
        workspace_dir: str | None = None,
    ) -> None:
        self._mcp_config_path = mcp_config_path
        self._workspace_dir = workspace_dir
        self._servers: list[MCPServerConfig] = []
        self._clients: dict[str, McpClient] = {}
        self._tools_by_server: dict[str, list[McpTool]] = {}
        self._started = False

    @property
    def has_servers(self) -> bool:
        return bool(self._servers)

    async def start(self) -> None:
        """Load config and connect every enabled server in parallel. Idempotent."""
        if self._started:
            return
        self._started = True

        try:
            self._servers = load_mcp_config(
                self._mcp_config_path, self._workspace_dir
            )
        except McpConfigError as e:
            logger.error(f"MCP config invalid — feature disabled: {e}")
            self._servers = []
            return

        if not self._servers:
            return

        # Parallel connect: the slowest server gates first-message
        # latency, and npx cold-starts are routinely 2–3s each.
        async def _bootstrap(cfg: MCPServerConfig) -> None:
            client = McpClient(cfg)
            try:
                await client.connect()
                tool_specs = await client.list_tools()
            except McpServerStartError as e:
                logger.error(f"MCP server '{cfg.name}' unavailable: {e}")
                await client.aclose()
                return
            except Exception as e:
                logger.exception(f"MCP server '{cfg.name}' unexpected failure: {e}")
                await client.aclose()
                return

            wrapped: list[McpTool] = []
            for spec in tool_specs:
                tool = McpTool.from_spec(client, spec)
                if tool is not None:
                    wrapped.append(tool)

            self._clients[cfg.name] = client
            self._tools_by_server[cfg.name] = wrapped
            logger.info(
                f"MCP server '{cfg.name}': registered "
                f"{len(wrapped)}/{len(tool_specs)} tool(s)"
            )

        await asyncio.gather(
            *(_bootstrap(s) for s in self._servers), return_exceptions=False
        )

    def all_tools(self) -> list[McpTool]:
        out: list[McpTool] = []
        for tools in self._tools_by_server.values():
            out.extend(tools)
        return out

    def resource_tools(self) -> list[Any]:
        """Return the global resource tools only when at least one server is up."""
        if not self._clients:
            return []
        return [MCPListResourcesTool(self), MCPReadResourceTool(self)]

    def get_client(self, name: str) -> McpClient | None:
        return self._clients.get(name)

    def connected_server_names(self, only: str | None = None) -> list[str]:
        if only is not None:
            return [only] if only in self._clients else []
        return list(self._clients.keys())

    def server_status(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cfg in self._servers:
            client = self._clients.get(cfg.name)
            tools = self._tools_by_server.get(cfg.name, [])
            out.append({
                "name": cfg.name,
                "transport": cfg.transport,
                "connected": client is not None and not client.degraded,
                "tool_count": len(tools),
            })
        return out

    async def test_server(self, name: str) -> dict[str, Any]:
        """Probe a server with list_tools and report latency + tool count."""
        cfg = next((s for s in self._servers if s.name == name), None)
        if cfg is None:
            return {"ok": False, "name": name, "error": "not in config"}

        client = self._clients.get(name)
        if client is None:
            return {
                "ok": False, "name": name, "transport": cfg.transport,
                "error": "not connected (server didn't come up at startup)",
            }

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        try:
            tools = await client.list_tools()
        except Exception as e:
            return {
                "ok": False, "name": name, "transport": cfg.transport,
                "error": str(e),
            }
        latency_ms = int((loop.time() - t0) * 1000)
        return {
            "ok": True,
            "name": name,
            "transport": cfg.transport,
            "tool_count": len(tools),
            "latency_ms": latency_ms,
        }

    async def login(self, name: str) -> dict[str, Any]:
        """Force re-authentication for an OAuth server."""
        cfg = next((s for s in self._servers if s.name == name), None)
        if cfg is None:
            return {"ok": False, "error": f"unknown server '{name}'"}
        if cfg.auth != "oauth":
            return {
                "ok": False,
                "error": f"server '{name}' is not configured for OAuth",
            }

        # Wipe tokens but keep client_info so RFC 7591 re-registration
        # isn't triggered on every login.
        tokens_path = TOKEN_DIR / f"{name}.tokens.json"
        try:
            tokens_path.unlink(missing_ok=True)
        except OSError as e:
            return {"ok": False, "error": f"could not delete tokens: {e}"}

        old = self._clients.pop(name, None)
        self._tools_by_server.pop(name, None)
        if old is not None:
            try:
                await old.aclose()
            except Exception as e:
                logger.warning(f"Error closing '{name}' for re-auth: {e}")

        new_client = McpClient(cfg)
        try:
            await new_client.connect()
            tool_specs = await new_client.list_tools()
        except Exception as e:
            await new_client.aclose()
            return {"ok": False, "error": str(e)}

        wrapped = [t for t in (McpTool.from_spec(new_client, s) for s in tool_specs) if t]
        self._clients[name] = new_client
        self._tools_by_server[name] = wrapped
        return {"ok": True, "tool_count": len(wrapped)}

    async def logout(self, name: str) -> dict[str, Any]:
        """Clear stored OAuth credentials and tear down the client."""
        cfg = next((s for s in self._servers if s.name == name), None)
        if cfg is None:
            return {"ok": False, "error": f"unknown server '{name}'"}
        if cfg.auth != "oauth":
            return {
                "ok": False,
                "error": f"server '{name}' has no stored credentials to clear",
            }

        removed = []
        for suffix in ("tokens.json", "client.json"):
            p = TOKEN_DIR / f"{name}.{suffix}"
            if p.exists():
                try:
                    p.unlink()
                    removed.append(p.name)
                except OSError as e:
                    return {"ok": False, "error": f"could not delete {p}: {e}"}

        client = self._clients.pop(name, None)
        self._tools_by_server.pop(name, None)
        if client is not None:
            try:
                await client.aclose()
            except Exception as e:
                logger.warning(f"Error closing '{name}' on logout: {e}")

        return {"ok": True, "removed": removed}

    async def reload(self) -> dict[str, int]:
        """Re-read config and restart only servers whose config changed.

        Each MCP server defines its own startup behavior (env, args), so
        a clean restart is the only safe contract — no in-place updates.
        """
        summary = {"added": 0, "removed": 0, "restarted": 0, "unchanged": 0}

        try:
            new_servers = load_mcp_config(self._mcp_config_path, self._workspace_dir)
        except McpConfigError as e:
            logger.error(f"MCP config reload failed: {e}")
            raise

        old_by_name = {s.name: s for s in self._servers}
        new_by_name = {s.name: s for s in new_servers}

        for name in list(old_by_name.keys()):
            if name not in new_by_name:
                client = self._clients.pop(name, None)
                self._tools_by_server.pop(name, None)
                if client is not None:
                    try:
                        await client.aclose()
                    except Exception as e:
                        logger.warning(f"Error closing removed server '{name}': {e}")
                summary["removed"] += 1

        async def _bootstrap_one(cfg: MCPServerConfig) -> None:
            client = McpClient(cfg)
            try:
                await client.connect()
                tool_specs = await client.list_tools()
            except McpServerStartError as e:
                logger.error(f"MCP server '{cfg.name}' unavailable: {e}")
                await client.aclose()
                return
            wrapped: list[McpTool] = []
            for spec in tool_specs:
                tool = McpTool.from_spec(client, spec)
                if tool is not None:
                    wrapped.append(tool)
            self._clients[cfg.name] = client
            self._tools_by_server[cfg.name] = wrapped

        changed: list[MCPServerConfig] = []
        for name, new_cfg in new_by_name.items():
            old_cfg = old_by_name.get(name)
            if old_cfg is None:
                changed.append(new_cfg)
                summary["added"] += 1
            elif old_cfg != new_cfg:
                old_client = self._clients.pop(name, None)
                self._tools_by_server.pop(name, None)
                if old_client is not None:
                    try:
                        await old_client.aclose()
                    except Exception as e:
                        logger.warning(f"Error closing changed server '{name}': {e}")
                changed.append(new_cfg)
                summary["restarted"] += 1
            else:
                summary["unchanged"] += 1

        if changed:
            await asyncio.gather(*(_bootstrap_one(c) for c in changed))

        self._servers = new_servers
        return summary

    async def aclose(self) -> None:
        """Tear down every client. Idempotent + best-effort."""
        clients = list(self._clients.values())
        self._clients.clear()
        self._tools_by_server.clear()
        # Sequential close — anyio prefers same-task teardown.
        for client in clients:
            try:
                await client.aclose()
            except Exception as e:
                logger.warning(f"Error closing MCP server '{client.name}': {e}")
