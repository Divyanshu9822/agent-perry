"""Single-level directory listing, filtered against the workspace ignore set."""

from pathlib import Path

from pydantic import BaseModel, Field

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
    ToolKind,
    ToolLocation,
    ToolResult,
)
from perry_core.tools.filesystem._ignores import (
    gitignore_for,
    should_ignore_dir,
    should_ignore_file,
)
from perry_core.tools.types import ToolError, ToolErrorType


class ListDirectoryParams(BaseModel):
    path: str = Field(description="Absolute path to the directory to list")
    no_ignore: bool = Field(
        default=False,
        description=(
            "If true, include hidden / build / vendored entries (.git, "
            ".venv, node_modules, __pycache__, etc). Default: false."
        ),
    )

    class Config:
        frozen = True


class ListDirectoryInvocation(ToolInvocation[ListDirectoryParams, ToolResult]):

    def __init__(self, params: ListDirectoryParams, workspace_dir: Path):
        super().__init__(params)
        self.workspace_dir = workspace_dir

    def get_description(self) -> str:
        suffix = " (no_ignore)" if self.params.no_ignore else ""
        return f"List directory: {self.params.path}{suffix}"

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
                llm_content=f"Error: Path is not a file: {dir_path}",
                return_display=f"Not a directory: {dir_path}",
                error=ToolError(
                    message=f"Path is not a directory: {dir_path}",
                    type=ToolErrorType.INVALID_PARAMS,
                ),
            )

        try:
            directories: list[str] = []
            files: list[str] = []
            hidden_count = 0

            no_ignore = self.params.no_ignore
            gi = None if no_ignore else gitignore_for(self.workspace_dir)

            for item in sorted(dir_path.iterdir()):
                if not no_ignore:
                    if item.is_dir() and should_ignore_dir(item.name):
                        hidden_count += 1
                        continue
                    if item.is_file() and should_ignore_file(item.name):
                        hidden_count += 1
                        continue
                    # Gitignore directories match with a trailing slash (gitwildmatch).
                    try:
                        rel = item.relative_to(self.workspace_dir).as_posix()
                        if item.is_dir():
                            rel = rel + "/"
                        if gi.match_file(rel):  # type: ignore[union-attr]
                            hidden_count += 1
                            continue
                    except ValueError:
                        pass

                if item.is_dir():
                    directories.append(f"[DIR] {item.name}")
                else:
                    files.append(item.name)

            entries = directories + files

            hidden_note = (
                f"\n\n_({hidden_count} hidden / ignored "
                f"{'entry' if hidden_count == 1 else 'entries'} not shown — "
                f"pass no_ignore=true to include them.)_"
                if hidden_count else ""
            )

            if not entries:
                msg = (
                    f"Directory is empty: {dir_path}" if not hidden_count
                    else f"Directory has no visible entries: {dir_path}"
                )
                return ToolResult(
                    llm_content=msg + hidden_note,
                    return_display="(empty directory)" + hidden_note,
                )

            listing = "\n".join(entries)
            dir_count = len(directories)
            file_count = len(files)

            display = (
                f"**{dir_path.name}** ({dir_count} directories, "
                f"{file_count} files)\n```\n{listing}\n```{hidden_note}"
            )

            return ToolResult(
                llm_content=(
                    f"Directory listing for {dir_path}:\n{listing}{hidden_note}"
                ),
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
                llm_content=f"Error listing directory: {e}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )


class ListDirectoryTool(BaseDeclarativeTool[ListDirectoryParams, ToolResult]):
    """One-level directory listing with workspace ignore set applied."""

    def __init__(self, workspace_dir: str = "."):
        self.workspace_dir = Path(workspace_dir).resolve()

        super().__init__(
            name="list_directory",
            display_name="List Directory",
            description=(
                "Lists the names of files and subdirectories in a specified "
                "directory. Hides .git, .venv, node_modules, __pycache__, "
                "build artefacts, and anything matched by the workspace "
                ".gitignore. A trailing note reports how many entries were "
                "hidden. Set no_ignore=true to see everything."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the directory to list",
                    },
                    "no_ignore": {
                        "type": "boolean",
                        "description": "If true, include hidden / ignored entries. Default: false.",
                        "default": False,
                    },
                },
                "required": ["path"],
            },
            params_model=ListDirectoryParams,
        )

    def _validate_value_constraints(self, params: dict) -> str | None:
        dir_path = Path(params["path"])

        if not dir_path.is_absolute():
            return f"Directory path must be absolute: {dir_path}"

        try:
            dir_path.resolve().relative_to(self.workspace_dir)
        except ValueError:
            return f"Directory path must be within workspace: {dir_path}"

        return None

    def create_invocation(self, params: ListDirectoryParams) -> ToolInvocation:
        return ListDirectoryInvocation(params, self.workspace_dir)
