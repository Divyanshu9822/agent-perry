"""MCP integration. Namespaced as `perry_core.mcp` to avoid shadowing the upstream `mcp` SDK."""

from .config import MCPServerConfig, load_mcp_config
from .client import McpClient
from .manager import McpManager
from .adapter import McpTool
from .errors import McpServerStartError, McpToolCallError

__all__ = [
    "MCPServerConfig",
    "load_mcp_config",
    "McpClient",
    "McpManager",
    "McpTool",
    "McpServerStartError",
    "McpToolCallError",
]
