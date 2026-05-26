"""Line-numbered slice of a text file."""

import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import (
    ToolError,
    ToolErrorType,
    ToolKind,
    ToolLocation,
    ToolResult,
)


MAX_FILE_BYTES = 100 * 1024 * 1024
BINARY_PROBE_BYTES = 8192
DEFAULT_LIMIT = 2000
MAX_LIMIT = 10_000
MAX_LINE_CHARS = 2000


class ReadFileParams(BaseModel):
    file_path: str = Field(description="Absolute path to the file to read")
    offset: int = Field(
        default=1, ge=1,
        description=(
            "1-indexed line number to start reading from. Use this with "
            "`limit` to read a specific window of a large file."
        ),
    )
    limit: int = Field(
        default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT,
        description=(
            f"Maximum number of lines to return (default {DEFAULT_LIMIT}, "
            f"hard cap {MAX_LIMIT}). If the file has more lines, the "
            "result includes a hint telling you the next offset to use."
        ),
    )

    class Config:
        frozen = True


class ReadFileInvocation(ToolInvocation[ReadFileParams, ToolResult]):

    def get_description(self) -> str:
        if self.params.offset == 1 and self.params.limit == DEFAULT_LIMIT:
            return f"Read file: {self.params.file_path}"
        return (
            f"Read file: {self.params.file_path} "
            f"(lines {self.params.offset}–{self.params.offset + self.params.limit - 1})"
        )

    def tool_locations(self) -> list[ToolLocation]:
        return [ToolLocation(path=self.params.file_path)]

    async def execute(self) -> ToolResult:
        file_path = Path(self.params.file_path)

        if not file_path.exists():
            return _err(
                f"File not found: {file_path}", ToolErrorType.FILE_NOT_FOUND,
            )

        if not file_path.is_file():
            return _err(
                f"Path is not a file: {file_path}", ToolErrorType.INVALID_PARAMS,
            )

        try:
            outcome = await asyncio.to_thread(self._read_slice, file_path)
        except PermissionError:
            return _err(
                f"Permission denied: {file_path}", ToolErrorType.PERMISSION_DENIED,
            )
        except Exception as e:
            return _err(str(e), ToolErrorType.EXECUTION_FAILED)

        if isinstance(outcome, ToolResult):
            return outcome
        lines, last_idx, more_after, truncated_lines = outcome

        return self._format_result(file_path, lines, last_idx, more_after, truncated_lines)

    def _read_slice(self, file_path: Path):
        """Stat-check, binary-probe, then read the requested line window.

        Returns a ToolResult on refusal, otherwise
        ``(lines, last_line_seen, more_after_window, truncated_line_count)``.
        """
        size = file_path.stat().st_size
        if size > MAX_FILE_BYTES:
            mb = size / (1024 * 1024)
            cap_mb = MAX_FILE_BYTES // (1024 * 1024)
            return _err(
                f"File is {mb:.1f} MB — exceeds the {cap_mb} MB read cap. "
                f"Use shell with `head -c` / `tail -c` for a slice, or `wc -l` "
                f"for stats.",
                ToolErrorType.EXECUTION_FAILED,
            )

        with file_path.open("rb") as fb:
            head = fb.read(BINARY_PROBE_BYTES)
        if b"\x00" in head:
            return _err(
                f"Binary file — read_file refuses NUL-byte content. Use "
                f"`shell` with `xxd | head` or `file {file_path.name}` for a "
                f"binary peek.",
                ToolErrorType.EXECUTION_FAILED,
            )

        offset = self.params.offset
        limit = self.params.limit

        lines: list[tuple[int, str]] = []
        last_idx = offset - 1
        more_after = False
        truncated_lines = 0

        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            for idx, raw in enumerate(f, start=1):
                last_idx = idx
                if idx < offset:
                    continue
                if len(lines) >= limit:
                    more_after = True
                    break
                line = raw.rstrip("\n")
                if len(line) > MAX_LINE_CHARS:
                    line = line[:MAX_LINE_CHARS] + f"  [… line truncated, {len(line) - MAX_LINE_CHARS} more chars]"
                    truncated_lines += 1
                lines.append((idx, line))

        # When the loop broke early, point at the next unseen line so the model can resume.
        if more_after:
            last_idx = offset + limit

        return lines, last_idx, more_after, truncated_lines

    def _format_result(
        self,
        file_path: Path,
        lines: list[tuple[int, str]],
        last_idx: int,
        more_after: bool,
        truncated_lines: int,
    ) -> ToolResult:
        offset = self.params.offset
        limit = self.params.limit

        if not lines:
            if last_idx == 0:
                msg = f"(empty file: {file_path})"
            else:
                msg = (
                    f"No lines at offset={offset} — file has only "
                    f"{last_idx} lines."
                )
            return ToolResult(llm_content=msg, return_display=msg)

        body = "\n".join(f"{idx:6d}\t{text}" for idx, text in lines)

        first_shown = lines[0][0]
        last_shown = lines[-1][0]

        hints: list[str] = []
        if more_after:
            hints.append(
                f"More lines follow — call read_file again with "
                f"offset={last_idx} to continue."
            )
        if truncated_lines:
            hints.append(
                f"{truncated_lines} line(s) were truncated to "
                f"{MAX_LINE_CHARS} chars each."
            )
        hint_block = ("\n\n" + "\n".join(f"_({h})_" for h in hints)) if hints else ""

        header = (
            f"File: {file_path}  (showing lines {first_shown}–{last_shown}"
            f"{'+' if more_after else ''})"
        )
        llm = f"{header}\n{body}{hint_block}"
        display = f"```\n{body}\n```{hint_block}"

        return ToolResult(llm_content=llm, return_display=display)


def _err(message: str, kind: ToolErrorType) -> ToolResult:
    return ToolResult(
        llm_content=f"Error: {message}",
        return_display=message,
        error=ToolError(message=message, type=kind),
    )


class ReadFileTool(BaseDeclarativeTool[ReadFileParams, ToolResult]):
    """Read a line-numbered slice of a text file; refuses binaries and oversized files."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()

        super().__init__(
            name="read_file",
            display_name="Read File",
            description=(
                f"Reads a text file and returns up to {DEFAULT_LIMIT} lines "
                "starting at the given offset, with line numbers prefixed "
                "(`cat -n` style). Use offset/limit to page through large "
                f"files. Refuses files over {MAX_FILE_BYTES // (1024*1024)} MB "
                f"or with binary content; lines over {MAX_LINE_CHARS} chars "
                "are truncated in-place."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to the file to read",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "1-indexed line number to start at",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LIMIT,
                        "default": DEFAULT_LIMIT,
                        "description": (
                            f"Max number of lines to return "
                            f"(default {DEFAULT_LIMIT}, max {MAX_LIMIT})"
                        ),
                    },
                },
                "required": ["file_path"],
            },
            params_model=ReadFileParams,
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

    def create_invocation(self, params: ReadFileParams) -> ToolInvocation:
        return ReadFileInvocation(params)
