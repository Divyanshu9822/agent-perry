"""Tool registry and dispatch."""

from typing import Dict, List, Optional

from perry_core.tools.base import BaseDeclarativeTool, ToolBuilder, ToolResult
from perry_core.tools.types import ToolError, ToolErrorType, ToolKind


class ToolFactory:
    """Registry of tool builders keyed by name."""

    def __init__(self):
        self._tools: Dict[str, ToolBuilder] = {}

    def register(self, tool: ToolBuilder) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[ToolBuilder]:
        return self._tools.get(name)

    def get_all_tools(self) -> List[ToolBuilder]:
        return list(self._tools.values())

    def get_tools_by_kind(self, kind: ToolKind) -> List[ToolBuilder]:
        return [
            tool for tool in self._tools.values()
            if tool.kind == kind
        ]

    def get_function_declarations(self) -> List[Dict]:
        """Schema dicts for every registered tool, ready to send to the LLM."""
        return [
            tool.schema.model_dump(by_alias=True)
            for tool in self._tools.values()
        ]

    async def execute_tool(
        self,
        name: str,
        params: Dict,
    ) -> ToolResult:
        """Look up, build, and execute a tool by name; never raises."""
        tool = self.get_tool(name)

        if not tool:
            return ToolResult(
                llm_content=f"Error: Tool '{name}' not found",
                return_display=f"Tool '{name}' not found",
                error=ToolError(
                    message=f"Tool '{name}' not found",
                    type=ToolErrorType.UNKNOWN,
                ),
            )

        if isinstance(tool, BaseDeclarativeTool):
            return await tool.validate_build_and_execute(params)

        try:
            return await tool.build_and_execute(params)
        except Exception as e:
            return ToolResult(
                llm_content=f"Error executing tool: {str(e)}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )
