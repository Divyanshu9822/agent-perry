"""Regex search over a directory tree; ripgrep when available, else Python."""

import asyncio
import fnmatch
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
    ToolKind,
    ToolResult,
)
from perry_core.tools.filesystem._ignores import IGNORE_DIRS, iter_files
from perry_core.tools.types import ToolError, ToolErrorType

logger = logging.getLogger(__name__)


MAX_MATCHES_PER_FILE = 50
MAX_TOTAL_MATCHES = 200
MAX_FILESIZE = "10M"        # rg's --max-filesize syntax
MAX_FILESIZE_BYTES = 10 * 1024 * 1024
MAX_COLUMNS = 300
SEARCH_TIMEOUT_SECONDS = 30.0


# Default include set for the Python fallback only; ripgrep scans non-binary files itself.
_FALLBACK_DEFAULT_EXTS = (
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".kt", ".swift",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cs",
    ".rb", ".php", ".sh", ".bash", ".zsh",
    ".md", ".rst", ".txt",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".html", ".css", ".scss", ".sql",
)


class SearchFileContentParams(BaseModel):
    pattern: str = Field(description="Regular expression pattern to search for")
    path: Optional[str] = Field(
        default=None, description="Directory to search within (optional)"
    )
    include: Optional[str] = Field(
        default=None,
        description="Glob pattern to filter files (e.g., '*.py', '**/*.ts')",
    )
    no_ignore: bool = Field(
        default=False,
        description=(
            "If true, also search inside .git/.venv/node_modules/__pycache__/etc. "
            "Default: false."
        ),
    )

    class Config:
        frozen = True


class SearchFileContentInvocation(ToolInvocation[SearchFileContentParams, ToolResult]):

    def __init__(self, params: SearchFileContentParams, workspace_dir: Path):
        super().__init__(params)
        self.workspace_dir = workspace_dir

    def get_description(self) -> str:
        search_dir = self.params.path or "workspace"
        filter_info = f" (filter: {self.params.include})" if self.params.include else ""
        return f"Search for '{self.params.pattern}' in {search_dir}{filter_info}"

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

        rg_bin = shutil.which("rg")
        if rg_bin:
            return await self._run_ripgrep(rg_bin, search_dir)
        logger.info("ripgrep not found on PATH — using Python fallback")
        return await self._run_python_fallback(search_dir)

    async def _run_ripgrep(self, rg_bin: str, search_dir: Path) -> ToolResult:
        cmd: list[str] = [
            rg_bin,
            "--json",
            "--max-count", str(MAX_MATCHES_PER_FILE),
            "--max-filesize", MAX_FILESIZE,
            "--max-columns", str(MAX_COLUMNS),
            "--no-messages",
            "-e", self.params.pattern,
        ]

        if self.params.no_ignore:
            cmd.extend(["--no-ignore", "--hidden"])
        else:
            # Layer hardcoded ignores on top of rg's gitignore so build dirs
            # not listed in .gitignore (target/, dist/) still get skipped.
            for name in IGNORE_DIRS:
                cmd.extend(["--glob", f"!{name}"])

        if self.params.include:
            cmd.extend(["--glob", self.params.include])

        cmd.append(str(search_dir))

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            logger.warning("ripgrep vanished between which() and exec — using fallback")
            return await self._run_python_fallback(search_dir)

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=SEARCH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
            return _err(
                f"Search timed out after {SEARCH_TIMEOUT_SECONDS:.0f}s — narrow "
                f"the pattern, restrict `path`, or use a tighter `include`."
            )

        # rg exit 0 = matches, 1 = no matches, >=2 = real error.
        if proc.returncode not in (0, 1):
            err = (stderr or b"").decode("utf-8", errors="replace").strip()
            return _err(f"ripgrep failed (exit {proc.returncode}): {err[:300]}")

        matches: list[tuple[str, int, str]] = []
        truncated = False
        for raw in stdout.splitlines():
            if not raw:
                continue
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if evt.get("type") != "match":
                continue
            data = evt["data"]
            path_text = (data.get("path") or {}).get("text", "")
            line_no = data.get("line_number", 0)
            line_text = (data.get("lines") or {}).get("text", "").rstrip("\n")
            try:
                rel = str(Path(path_text).relative_to(search_dir))
            except ValueError:
                rel = path_text
            matches.append((rel, line_no, line_text))
            if len(matches) >= MAX_TOTAL_MATCHES:
                truncated = True
                break

        return self._format_result(search_dir, matches, truncated)

    async def _run_python_fallback(self, search_dir: Path) -> ToolResult:
        try:
            regex = re.compile(self.params.pattern)
        except re.error as e:
            return _err(f"Invalid regex pattern: {e}", ToolErrorType.INVALID_PARAMS)

        include = self.params.include
        no_ignore = self.params.no_ignore

        def _scan() -> tuple[list[tuple[str, int, str]], bool]:
            hits: list[tuple[str, int, str]] = []
            truncated = False

            for file_path in iter_files(
                search_dir, self.workspace_dir, no_ignore=no_ignore,
            ):
                rel = file_path.relative_to(search_dir).as_posix()
                if include and not (
                    fnmatch.fnmatchcase(rel, include)
                    or fnmatch.fnmatchcase(file_path.name, include)
                ):
                    continue
                if not include and file_path.suffix.lower() not in _FALLBACK_DEFAULT_EXTS:
                    continue

                try:
                    if file_path.stat().st_size > MAX_FILESIZE_BYTES:
                        continue
                except OSError:
                    continue

                per_file = 0
                try:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        for line_num, line in enumerate(f, start=1):
                            if regex.search(line):
                                text = line.rstrip("\n")
                                if len(text) > MAX_COLUMNS:
                                    text = text[:MAX_COLUMNS] + "…"
                                hits.append((rel, line_num, text))
                                per_file += 1
                                if per_file >= MAX_MATCHES_PER_FILE:
                                    break
                                if len(hits) >= MAX_TOTAL_MATCHES:
                                    return hits, True
                except (OSError, UnicodeDecodeError):
                    continue

            return hits, truncated

        try:
            matches, truncated = await asyncio.wait_for(
                asyncio.to_thread(_scan), timeout=SEARCH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            return _err(
                f"Search timed out after {SEARCH_TIMEOUT_SECONDS:.0f}s "
                f"(Python fallback — install ripgrep for ~30× speedup)."
            )

        return self._format_result(search_dir, matches, truncated)

    def _format_result(
        self,
        search_dir: Path,
        matches: list[tuple[str, int, str]],
        truncated: bool,
    ) -> ToolResult:
        if not matches:
            return ToolResult(
                llm_content=(
                    f"No matches found for pattern '{self.params.pattern}' "
                    f"in {search_dir}"
                ),
                return_display=f"No matches found for '{self.params.pattern}'",
            )

        lines: list[str] = []
        current_file: Optional[str] = None
        for rel, line_no, text in matches:
            if rel != current_file:
                if current_file is not None:
                    lines.append("---")
                lines.append(f"File: {rel}")
                current_file = rel
            lines.append(f"L{line_no}: {text}")

        body = "\n".join(lines)
        count = len(matches)
        file_count = len({m[0] for m in matches})

        trunc_note = (
            f"\n\n_Truncated at {MAX_TOTAL_MATCHES} matches — narrow the "
            f"pattern, restrict `path`, or use a more specific `include`._"
            if truncated else ""
        )

        display = (
            f"**Found {count}{'+' if truncated else ''} match(es) in "
            f"{file_count} file(s)**\n```\n{body}\n```{trunc_note}"
        )
        llm = (
            f"Found {count}{'+' if truncated else ''} matches for pattern "
            f"'{self.params.pattern}' in {search_dir}:\n---\n{body}\n---"
            f"{trunc_note}"
        )
        return ToolResult(llm_content=llm, return_display=display)


def _err(message: str, kind: ToolErrorType = ToolErrorType.EXECUTION_FAILED) -> ToolResult:
    return ToolResult(
        llm_content=f"Error: {message}",
        return_display=message,
        error=ToolError(message=message, type=kind),
    )


class SearchFileContentTool(BaseDeclarativeTool[SearchFileContentParams, ToolResult]):
    """Workspace regex search (ripgrep with Python fallback), gitignore-aware and capped."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()

        super().__init__(
            name="search_file_content",
            display_name="Search Text",
            description=(
                "Searches for a regex pattern within file contents, returning "
                "matching lines with file paths and line numbers. Skips .git, "
                ".venv, node_modules, __pycache__, build artefacts, and "
                "anything matched by the workspace .gitignore. "
                f"Per-file cap {MAX_MATCHES_PER_FILE} matches, global cap "
                f"{MAX_TOTAL_MATCHES}, file size cap {MAX_FILESIZE}, line "
                f"width cap {MAX_COLUMNS}. Set no_ignore=true to search "
                "everywhere."
            ),
            kind=ToolKind.SEARCH,
            parameter_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "The regular expression pattern to search for",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional: The directory to search within. If omitted, searches the workspace root.",
                    },
                    "include": {
                        "type": "string",
                        "description": "Optional: A glob pattern to filter which files are searched (e.g., '*.py', '**/*.ts')",
                    },
                    "no_ignore": {
                        "type": "boolean",
                        "description": "If true, search inside ignored / hidden paths. Default: false.",
                        "default": False,
                    },
                },
                "required": ["pattern"],
            },
            params_model=SearchFileContentParams,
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

        try:
            re.compile(params["pattern"])
        except re.error as e:
            return f"Invalid regex pattern: {e}"

        return None

    def create_invocation(self, params: SearchFileContentParams) -> ToolInvocation:
        return SearchFileContentInvocation(params, self.workspace_dir)
