"""Glob file search, gitignore-aware with a capped result set."""

import asyncio
import fnmatch
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
    ToolKind,
    ToolResult,
)
from perry_core.tools.filesystem._ignores import is_ignored, iter_files
from perry_core.tools.types import ToolError, ToolErrorType


MAX_RESULTS = 1000


class GlobParams(BaseModel):
    pattern: str = Field(
        description="Glob pattern to match files against (e.g., '**/*.py', '*.md')"
    )
    path: Optional[str] = Field(
        default=None, description="Directory to search within (optional)"
    )
    no_ignore: bool = Field(
        default=False,
        description=(
            "If true, do not skip .git/.venv/node_modules/__pycache__/etc. "
            "Use only when you specifically need to look inside ignored paths."
        ),
    )

    class Config:
        frozen = True


class GlobInvocation(ToolInvocation[GlobParams, ToolResult]):

    def __init__(self, params: GlobParams, workspace_dir: Path):
        super().__init__(params)
        self.workspace_dir = workspace_dir

    def get_description(self) -> str:
        search_dir = self.params.path or "workspace"
        suffix = " (no_ignore)" if self.params.no_ignore else ""
        return f"Find files matching '{self.params.pattern}' in {search_dir}{suffix}"

    async def execute(self) -> ToolResult:
        search_dir = Path(self.params.path) if self.params.path else self.workspace_dir

        if not search_dir.exists():
            return ToolResult(
                llm_content=f"Error: Directory not found: {search_dir}",
                return_display=f"Directory not found: {search_dir}",
                error=ToolError(
                    message=f"Directory not found: {search_dir}",
                    type=ToolErrorType.FILE_NOT_FOUND,
                ),
            )

        # Walk/stat loop runs off-thread so it doesn't stall other tools in the gather.
        try:
            matches, truncated = await asyncio.to_thread(
                self._collect_matches, search_dir,
            )
        except Exception as e:
            return ToolResult(
                llm_content=f"Error during glob search: {e}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        if not matches:
            return ToolResult(
                llm_content=(
                    f"No files found matching pattern '{self.params.pattern}' "
                    f"in {search_dir}"
                ),
                return_display=f"No files found matching '{self.params.pattern}'",
            )

        file_list = "\n".join(str(f) for f in matches)
        count = len(matches)
        trunc_note = (
            f"\n\n_Truncated at {MAX_RESULTS} results — narrow the pattern "
            f"or use a more specific `path`._"
            if truncated else ""
        )

        header = (
            f"**Found {count}{'+' if truncated else ''} file(s) "
            f"matching '{self.params.pattern}'**"
        )
        display = f"{header}\n```\n{file_list}\n```{trunc_note}"
        llm = (
            f"Found {count}{'+' if truncated else ''} file(s) matching "
            f"'{self.params.pattern}' in {search_dir}, sorted by modification "
            f"time (newest first):\n{file_list}{trunc_note}"
        )

        return ToolResult(llm_content=llm, return_display=display)

    def _collect_matches(self, search_dir: Path) -> tuple[list[Path], bool]:
        """Walk, match, cap, sort. Returns (matches, was_truncated)."""
        pattern = self.params.pattern
        no_ignore = self.params.no_ignore

        # Recursive patterns use the pruning walker to skip ignored subtrees entirely.
        is_recursive = "**" in pattern

        matches: list[Path] = []
        truncated = False

        if is_recursive:
            for f in iter_files(search_dir, self.workspace_dir, no_ignore=no_ignore):
                rel = f.relative_to(search_dir).as_posix()
                if fnmatch.fnmatchcase(rel, pattern):
                    matches.append(f)
                    if len(matches) >= MAX_RESULTS:
                        truncated = True
                        break
        else:
            for p in search_dir.glob(pattern):
                if not p.is_file():
                    continue
                if not no_ignore and is_ignored(p, self.workspace_dir):
                    continue
                matches.append(p)
                if len(matches) >= MAX_RESULTS:
                    truncated = True
                    break

        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return matches, truncated


class GlobTool(BaseDeclarativeTool[GlobParams, ToolResult]):
    """Glob pattern search with workspace-aware .gitignore handling and a result cap."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()

        super().__init__(
            name="glob",
            display_name="Find Files",
            description=(
                "Finds files matching specific glob patterns (e.g., '**/*.py', "
                "'*.md'), returning paths sorted by modification time (newest "
                "first). Skips .git, .venv, node_modules, __pycache__, build "
                "artefacts, and anything matched by the workspace .gitignore. "
                f"Capped at {MAX_RESULTS} results — pass a narrower pattern if "
                "you hit the cap. Set no_ignore=true to include ignored paths."
            ),
            kind=ToolKind.SEARCH,
            parameter_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "The glob pattern to match against (e.g., '**/*.py', 'docs/*.md')",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional: The directory to search within. If omitted, searches the workspace root.",
                    },
                    "no_ignore": {
                        "type": "boolean",
                        "description": "If true, do not filter out .git/.venv/node_modules/etc. Default: false.",
                        "default": False,
                    },
                },
                "required": ["pattern"],
            },
            params_model=GlobParams,
        )

    def _validate_value_constraints(self, params: dict) -> str | None:
        if params.get("path"):
            dir_path = Path(params["path"])

            if not dir_path.is_absolute():
                return f"Search path must be absolute: {dir_path}"

            try:
                dir_path.resolve().relative_to(self.workspace_dir)
            except ValueError:
                return f"Search path must be within workspace: {dir_path}"

        if not params.get("pattern") or not params["pattern"].strip():
            return "The 'pattern' parameter cannot be empty"

        return None

    def create_invocation(self, params: GlobParams) -> ToolInvocation:
        return GlobInvocation(params, self.workspace_dir)
