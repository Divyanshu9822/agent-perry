"""Exact-match string replacement in a file."""

import asyncio
import difflib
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


MAX_EDIT_FILE_BYTES = 100 * 1024 * 1024
MAX_DIFF_BYTES = 5 * 1024 * 1024


class _FileTooLargeError(ValueError):
    pass


class EditParams(BaseModel):
    file_path: str = Field(description="Absolute path to the file to modify")
    old_string: str = Field(description="The exact literal text to replace")
    new_string: str = Field(description="The exact literal text to replace it with")
    expected_replacements: int = Field(default=1, description="Number of occurrences expected to replace")

    class Config:
        frozen = True


class EditInvocation(ToolInvocation[EditParams, ToolResult]):

    def __init__(self, params: EditParams, workspace_dir: Path):
        super().__init__(params)
        self.workspace_dir = workspace_dir
        # (mtime, content) — shared between should_confirm_execute and execute.
        self._read_cache: Optional[tuple[float, str]] = None

    def get_description(self) -> str:
        file_path = Path(self.params.file_path)
        old_snippet = self.params.old_string.split('\n')[0][:30]
        new_snippet = self.params.new_string.split('\n')[0][:30]

        if self.params.old_string == "":
            return f"Create new file: {file_path.name}"

        return f"Edit {file_path.name}: {old_snippet}... => {new_snippet}..."

    def tool_locations(self) -> list[ToolLocation]:
        return [ToolLocation(path=self.params.file_path)]

    def _count_occurrences(self, content: str, substring: str) -> int:
        if not substring:
            return 0
        count = 0
        start = 0
        while True:
            pos = content.find(substring, start)
            if pos == -1:
                break
            count += 1
            start = pos + len(substring)
        return count

    async def _load_current_content(self, file_path: Path) -> tuple[str, int]:
        """Return (content, size), cached by mtime; ("", 0) if missing."""
        if not file_path.exists():
            return "", 0

        st = await asyncio.to_thread(file_path.stat)
        size = st.st_size

        if size > MAX_EDIT_FILE_BYTES:
            raise _FileTooLargeError(
                f"File is {size / (1024*1024):.1f} MB — exceeds the "
                f"{MAX_EDIT_FILE_BYTES // (1024*1024)} MB edit cap. Use shell "
                f"with `sed -i` for a streaming edit, or split the file first."
            )

        if self._read_cache is not None and self._read_cache[0] == st.st_mtime:
            return self._read_cache[1], size

        content = await asyncio.to_thread(file_path.read_text, encoding='utf-8')
        self._read_cache = (st.st_mtime, content)
        return content, size

    async def should_confirm_execute(self) -> Optional[ToolConfirmationDetails]:
        file_path = Path(self.params.file_path)

        try:
            original_content, size = await self._load_current_content(file_path)
        except _FileTooLargeError as exc:
            return EditConfirmation(
                title=f"REFUSED: {file_path.name}",
                description=str(exc),
                file_path=str(file_path),
                file_diff=f"[Refused — {exc}]",
                original_content=None,
                new_content=None,
            )

        if self.params.old_string == "" and not file_path.exists():
            new_content = self.params.new_string
        elif file_path.exists():
            new_content = original_content.replace(
                self.params.old_string,
                self.params.new_string,
                self.params.expected_replacements,
            )
        else:
            new_content = original_content

        if size > MAX_DIFF_BYTES:
            diff_text = (
                f"[Diff omitted — file is {size / (1024*1024):.1f} MB, "
                f"exceeds {MAX_DIFF_BYTES // (1024*1024)} MB diff threshold. "
                f"Edit will modify {self.params.expected_replacements} "
                f"occurrence(s).]"
            )
        else:
            diff = list(difflib.unified_diff(
                original_content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"{file_path.name} (current)",
                tofile=f"{file_path.name} (proposed)",
                lineterm='',
            ))
            diff_text = ''.join(diff) if diff else "No changes"

        return EditConfirmation(
            title=f"Confirm: Edit {file_path.name}",
            description=f"Edit {self.params.expected_replacements} occurrence(s)",
            file_path=str(file_path),
            file_diff=diff_text,
            original_content=original_content if original_content else None,
            new_content=new_content,
        )

    async def execute(self) -> ToolResult:
        file_path = Path(self.params.file_path)

        try:
            if self.params.old_string == "":
                return await self._create_new_file(file_path)
            return await self._replace_in_existing(file_path)
        except PermissionError:
            return _err(
                f"Permission denied modifying {file_path}",
                ToolErrorType.PERMISSION_DENIED,
            )
        except Exception as e:
            return _err(str(e), ToolErrorType.EXECUTION_FAILED)

    async def _create_new_file(self, file_path: Path) -> ToolResult:
        if file_path.exists():
            return _err(
                f"Cannot create file that already exists: {file_path}",
                ToolErrorType.INVALID_PARAMS,
            )

        await asyncio.to_thread(
            lambda: file_path.parent.mkdir(parents=True, exist_ok=True),
        )
        await asyncio.to_thread(
            file_path.write_text, self.params.new_string, encoding='utf-8',
        )

        return ToolResult(
            llm_content=f"Created new file: {file_path}",
            return_display=f"✓ Created {file_path.name}",
        )

    async def _replace_in_existing(self, file_path: Path) -> ToolResult:
        if not file_path.exists():
            return _err(
                f"File not found: {file_path}. Use empty old_string to "
                f"create new file.",
                ToolErrorType.FILE_NOT_FOUND,
            )

        try:
            current_content, _size = await self._load_current_content(file_path)
        except _FileTooLargeError as exc:
            return _err(str(exc), ToolErrorType.EXECUTION_FAILED)

        occurrences = self._count_occurrences(
            current_content, self.params.old_string,
        )

        if occurrences == 0:
            return _err(
                f"Could not find the string to replace in {file_path}. "
                f"Found 0 occurrences.",
                ToolErrorType.EXECUTION_FAILED,
            )

        if occurrences != self.params.expected_replacements:
            return _err(
                f"Expected {self.params.expected_replacements} "
                f"occurrence(s) but found {occurrences} in {file_path}",
                ToolErrorType.EXECUTION_FAILED,
            )

        new_content = current_content.replace(
            self.params.old_string,
            self.params.new_string,
            self.params.expected_replacements,
        )

        if new_content == current_content:
            return _err(
                "No changes to apply. old_string and new_string are identical.",
                ToolErrorType.INVALID_PARAMS,
            )

        await asyncio.to_thread(
            file_path.write_text, new_content, encoding='utf-8',
        )

        self._read_cache = None

        return ToolResult(
            llm_content=f"Successfully modified file: {file_path} ({occurrences} edit(s))",
            return_display=f"✓ Modified {file_path.name} ({occurrences} edit(s))",
        )


def _err(message: str, kind: ToolErrorType) -> ToolResult:
    return ToolResult(
        llm_content=f"Error: {message}",
        return_display=message,
        error=ToolError(message=message, type=kind),
    )


class EditTool(BaseDeclarativeTool[EditParams, ToolResult]):
    """Exact-match string replacement with size guards on diff and edit."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()

        super().__init__(
            name="edit",
            display_name="Edit",
            description="""Edits text within a file. By default, edits a single occurrence, but can edit multiple when expected_replacements is specified.

CRITICAL: old_string must uniquely identify the text to change. Include at least 3 lines of context BEFORE and AFTER the target text, matching whitespace and indentation precisely.""",
            kind=ToolKind.EDIT,
            parameter_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to the file to modify",
                    },
                    "old_string": {
                        "type": "string",
                        "description": "The exact literal text to replace (empty string to create new file)",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "The exact literal text to replace it with",
                    },
                    "expected_replacements": {
                        "type": "integer",
                        "description": "Number of occurrences expected (default: 1)",
                        "default": 1,
                        "minimum": 1,
                    },
                },
                "required": ["file_path", "old_string", "new_string"],
            },
            params_model=EditParams,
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

    def create_invocation(self, params: EditParams) -> ToolInvocation:
        return EditInvocation(params, self.workspace_dir)
