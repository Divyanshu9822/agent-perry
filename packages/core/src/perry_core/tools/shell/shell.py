"""Shell command tool — facade over a session-level SandboxedShell."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from perry_core.sandbox import SandboxedShell, is_safe_command
from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
    ToolKind,
    ToolResult,
    ToolConfirmationDetails,
)
from perry_core.tools.types import ShellConfirmation, ToolError, ToolErrorType


# Usability guard (NOT security): interactive editors would hang the headless shell.
_INTERACTIVE_EDITORS = re.compile(
    r"\b(vim|vi|nvim|nano|emacs|pico|ed|ex|gedit|kate)\b"
)


class ShellCommandParams(BaseModel):
    command: str = Field(description="The shell command to execute")
    description: Optional[str] = Field(
        default=None,
        description="Brief description of the command's purpose",
    )

    class Config:
        frozen = True


class ShellCommandInvocation(ToolInvocation[ShellCommandParams, ToolResult]):

    def __init__(self, params: ShellCommandParams, shell: SandboxedShell) -> None:
        super().__init__(params)
        self._shell = shell

    def get_description(self) -> str:
        if self.params.description:
            return self.params.description
        head = self.params.command.split("&&")[0].split("||")[0].split(";")[0].strip()
        return f"Run: {head[:50]}"

    async def should_confirm_execute(self) -> Optional[ToolConfirmationDetails]:
        if is_safe_command(self.params.command):
            return None
        return ShellConfirmation(
            title="Confirm: Execute Shell Command",
            description=self.params.description or "Execute shell command",
            command=self.params.command,
        )

    async def execute(self) -> ToolResult:
        try:
            result = await self._shell.run(self.params.command)
        except RuntimeError as exc:
            return ToolResult(
                llm_content=f"Error: shell unavailable. {exc}",
                return_display=str(exc),
                error=ToolError(
                    message=str(exc),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )
        except TimeoutError:
            return ToolResult(
                llm_content="Error: Command timed out",
                return_display="Command timed out",
                error=ToolError(
                    message="Command execution timeout",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        llm_content = "\n\n".join(filter(None, [
            f"Command: {self.params.command}",
            f"Exit Code: {result.exit_code}",
            f"Stdout:\n{result.stdout}" if result.stdout else None,
            f"Stderr:\n{result.stderr}" if result.stderr else None,
        ]))
        display = "\n\n".join(filter(None, [
            f"**Command**: `{self.params.command}`",
            f"**Exit Code**: {result.exit_code}",
            f"**Output**:\n```\n{result.stdout.strip()}\n```" if result.stdout else None,
            f"**Error Output**:\n```\n{result.stderr.strip()}\n```" if result.stderr else None,
        ]))

        if result.exit_code != 0:
            return ToolResult(
                llm_content=llm_content,
                return_display=display,
                error=ToolError(
                    message=f"Command exited with code {result.exit_code}",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )
        return ToolResult(llm_content=llm_content, return_display=display)


class ShellCommandTool(BaseDeclarativeTool[ShellCommandParams, ToolResult]):
    """Execute shell commands inside a session-level SandboxedShell."""

    def __init__(self, shell: SandboxedShell) -> None:
        self._shell = shell

        super().__init__(
            name="run_shell_command",
            display_name="Execute Command",
            description=(
                "Execute a shell command inside the agent's sandboxed bash "
                "session. State (cwd, env vars, virtualenvs) persists "
                "across invocations. Read-only commands run silently; "
                "mutating commands surface a confirmation request to the "
                "caller."
            ),
            kind=ToolKind.EXECUTE,
            parameter_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute",
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional: brief description of the command's purpose",
                    },
                },
                "required": ["command"],
            },
            params_model=ShellCommandParams,
        )

    def _validate_value_constraints(self, params: dict) -> str | None:
        command = params.get("command", "").strip()
        if not command:
            return "The 'command' parameter cannot be empty"

        if _INTERACTIVE_EDITORS.search(command):
            return (
                "Interactive editors (vim, nano, emacs, ...) would hang the "
                "headless sandboxed shell. Use the edit/write_file tools "
                "instead."
            )
        return None

    def create_invocation(self, params: ShellCommandParams) -> ToolInvocation:
        return ShellCommandInvocation(params, self._shell)
