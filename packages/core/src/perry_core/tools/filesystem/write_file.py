"""Write content to a file, creating or overwriting."""

import asyncio
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolConfirmationDetails,
    ToolInvocation,
    ToolKind,
    ToolLocation,
    ToolResult,
)
from perry_core.tools.types import EditConfirmation, ToolError, ToolErrorType


# Skip reading existing file for the confirmation diff above this size.
MAX_DIFF_BYTES = 5 * 1024 * 1024


class WriteFileParams(BaseModel):
    file_path: str = Field(description="Absolute path to the file to write")
    content: str = Field(description="Content to write to the file")

    class Config:
        frozen = True


class WriteFileInvocation(ToolInvocation[WriteFileParams, ToolResult]):

    def get_description(self) -> str:
        file_path = Path(self.params.file_path)
        action = "Create" if not file_path.exists() else "Overwrite"
        return f"{action} file: {file_path.name}"

    def tool_locations(self) -> list[ToolLocation]:
        return [ToolLocation(path=self.params.file_path)]

    async def should_confirm_execute(self) -> Optional[ToolConfirmationDetails]:
        file_path = Path(self.params.file_path)
        original: Optional[str] = None
        description = f"Write {len(self.params.content)} characters to file"

        if file_path.exists():
            try:
                size = await asyncio.to_thread(lambda: file_path.stat().st_size)
            except OSError:
                size = 0
            if size <= MAX_DIFF_BYTES:
                try:
                    original = await asyncio.to_thread(
                        file_path.read_text, encoding="utf-8", errors="replace",
                    )
                except (UnicodeDecodeError, OSError):
                    original = None
            else:
                description = (
                    f"Overwrite {size / (1024 * 1024):.1f} MB file "
                    f"(diff omitted, threshold {MAX_DIFF_BYTES // (1024 * 1024)} MB) "
                    f"with {len(self.params.content)} characters"
                )

        return EditConfirmation(
            title=f"Confirm: Write to {file_path.name}",
            description=description,
            file_path=str(file_path),
            new_content=self.params.content,
            original_content=original,
        )

    async def execute(self) -> ToolResult:
        file_path = Path(self.params.file_path)
        existed_before = file_path.exists()

        try:
            await asyncio.to_thread(
                lambda: file_path.parent.mkdir(parents=True, exist_ok=True)
            )

            await asyncio.to_thread(
                file_path.write_text, self.params.content, encoding='utf-8',
            )

            action = "Overwrote" if existed_before else "Created"
            lines = len(self.params.content.split('\n'))
            
            return ToolResult(
                llm_content=f"Successfully {action.lower()} file: {file_path} ({lines} lines)",
                return_display=f"✓ {action} {file_path.name} ({lines} lines, {len(self.params.content)} chars)",
            )
            
        except PermissionError:
            return ToolResult(
                llm_content=f"Error: Permission denied writing to {file_path}",
                return_display=f"Permission denied: {file_path}",
                error=ToolError(
                    message=f"Permission denied: {file_path}",
                    type=ToolErrorType.PERMISSION_DENIED,
                ),
            )
        except Exception as e:
            return ToolResult(
                llm_content=f"Error writing file: {str(e)}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )


class WriteFileTool(BaseDeclarativeTool[WriteFileParams, ToolResult]):
    """Write content to a file (create or overwrite)."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()
        
        super().__init__(
            name="write_file",
            display_name="Write File",
            description="Writes content to a file, creating it if it doesn't exist or overwriting if it does",
            kind=ToolKind.EDIT,
            parameter_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to the file to write",
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file",
                    },
                },
                "required": ["file_path", "content"],
            },
            params_model=WriteFileParams,
        )
    
    def _validate_value_constraints(self, params: dict) -> str | None:
        file_path = Path(params["file_path"])

        if not file_path.is_absolute():
            return f"File path must be absolute: {file_path}"

        try:
            file_path.resolve().relative_to(self.workspace_dir)
        except ValueError:
            return f"File path must be within workspace: {file_path}"

        return None

    def create_invocation(self, params: WriteFileParams) -> ToolInvocation:
        return WriteFileInvocation(params)
