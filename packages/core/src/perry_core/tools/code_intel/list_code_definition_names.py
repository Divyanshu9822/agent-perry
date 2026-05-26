"""List code definition names tool - uses tree-sitter to extract code structure."""

from pathlib import Path
from pydantic import BaseModel, Field
from typing import Optional

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
)
from perry_core.tools.types import (
    ToolKind,
    ToolResult,
    ToolLocation,
    ToolError,
    ToolErrorType,
)
from perry_core.tools.code_intel._analysis import parse_source_code_for_definitions


class ListCodeDefinitionNamesParams(BaseModel):
    """Parameters for ListCodeDefinitionNames tool."""
    path: str = Field(description="Absolute path to the directory to analyze")
    no_ignore: bool = Field(
        default=False,
        description=(
            "If true, also parse files inside .git/.venv/node_modules/"
            "__pycache__/etc. Default: false."
        ),
    )

    class Config:
        """Pydantic config."""
        frozen = True


class ListCodeDefinitionNamesInvocation(ToolInvocation[ListCodeDefinitionNamesParams, ToolResult]):

    def get_description(self) -> str:
        return f"List code definitions in: {self.params.path}"

    def tool_locations(self) -> list[ToolLocation]:
        return [ToolLocation(path=self.params.path)]

    async def execute(self) -> ToolResult:
        dir_path = Path(self.params.path)

        if not dir_path.exists():
            return ToolResult(
                llm_content=f"Error: Directory not found: {dir_path}",
                return_display=f"Directory not found: {dir_path}",
                error=ToolError(
                    message=f"Directory not found: {dir_path}",
                    type=ToolErrorType.FILE_NOT_FOUND,
                ),
            )

        if not dir_path.is_dir():
            return ToolResult(
                llm_content=f"Error: Path is not a directory: {dir_path}",
                return_display=f"Not a directory: {dir_path}",
                error=ToolError(
                    message=f"Path is not a directory: {dir_path}",
                    type=ToolErrorType.INVALID_PARAMS,
                ),
            )
        
        try:
            result = parse_source_code_for_definitions(
                str(dir_path), no_ignore=self.params.no_ignore,
            )

            if result.startswith("Error") or result.startswith("No source") or result.startswith("This directory"):
                return ToolResult(
                    llm_content=result,
                    return_display=result,
                )

            display = f"**Code Definitions in {dir_path.name}**\n```\n{result}\n```"
            
            return ToolResult(
                llm_content=f"Code definitions for {dir_path}:\n{result}",
                return_display=display,
            )
            
        except PermissionError:
            return ToolResult(
                llm_content=f"Error: Permission denied accessing {dir_path}",
                return_display=f"Permission denied: {dir_path}",
                error=ToolError(
                    message=f"Permission denied: {dir_path}",
                    type=ToolErrorType.PERMISSION_DENIED,
                ),
            )
        except Exception as e:
            return ToolResult(
                llm_content=f"Error analyzing code definitions: {str(e)}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )


class ListCodeDefinitionNamesTool(BaseDeclarativeTool[ListCodeDefinitionNamesParams, ToolResult]):
    """Lists top-level code definitions using tree-sitter."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()
        
        super().__init__(
            name="list_code_definition_names",
            display_name="List Code Definition Names",
            description="Lists definition names (classes, functions, methods, etc.) used in source code files at the top level of the specified directory. This tool provides insights into the codebase structure and important constructs, encapsulating high-level concepts and relationships that are crucial for understanding the overall architecture.",
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the directory to analyze for code definitions",
                    },
                    "no_ignore": {
                        "type": "boolean",
                        "description": "If true, parse files inside ignored / hidden paths. Default: false.",
                        "default": False,
                    },
                },
                "required": ["path"],
            },
            params_model=ListCodeDefinitionNamesParams,
        )
    
    def _validate_value_constraints(self, params: dict) -> str | None:
        dir_path = Path(params["path"])

        if not dir_path.is_absolute():
            return f"Directory path must be absolute: {dir_path}"

        # Confine path to workspace root.
        try:
            dir_path.resolve().relative_to(self.workspace_dir)
        except ValueError:
            return f"Directory path must be within workspace: {dir_path}"

        return None

    def create_invocation(self, params: ListCodeDefinitionNamesParams) -> ToolInvocation:
        return ListCodeDefinitionNamesInvocation(params)
