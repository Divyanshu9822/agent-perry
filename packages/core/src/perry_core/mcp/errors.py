"""Typed errors for the MCP runtime."""


class McpError(Exception):
    pass


class McpConfigError(McpError):
    pass


class McpServerStartError(McpError):

    def __init__(self, server_name: str, cause: Exception | str):
        self.server_name = server_name
        self.cause = cause
        super().__init__(f"MCP server '{server_name}' failed to start: {cause}")


class McpToolCallError(McpError):

    def __init__(self, server_name: str, tool_name: str, cause: Exception | str):
        self.server_name = server_name
        self.tool_name = tool_name
        self.cause = cause
        super().__init__(
            f"MCP tool {server_name}:{tool_name} failed: {cause}"
        )
