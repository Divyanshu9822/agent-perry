"""Wrap a sub-agent run as a ToolInvocation."""

import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from perry_core.agent.config import Config
from perry_core.subagents.executor import AgentExecutor
from perry_core.subagents.types import AgentDefinition, SubagentActivityEvent
from perry_core.tools.base import ToolInvocation
from perry_core.tools.types import ToolError, ToolErrorType, ToolResult

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str, dict, Any], Awaitable[bool]]


class SubagentInvocation(ToolInvocation[Dict[str, Any], ToolResult]):

    def __init__(
        self,
        params: Dict[str, Any],
        definition: AgentDefinition,
        config: Config,
        workspace_dir: str = ".",
        on_activity: Optional[callable] = None,
        confirm_callback: Optional[ConfirmCallback] = None,
    ):
        # Bypass super().__init__ since we hold raw dict params.
        self._params = params
        self.definition = definition
        self.config = config
        self.workspace_dir = workspace_dir
        self.on_activity = on_activity
        self.confirm_callback = confirm_callback

    @property
    def params(self) -> Dict[str, Any]:
        return self._params

    def get_description(self) -> str:
        return f"Running sub-agent '{self.definition.display_name}'..."

    async def execute(self) -> ToolResult:
        logger.info(f"Executing sub-agent '{self.definition.name}' with params: {self.params}")

        try:
            executor = AgentExecutor(
                definition=self.definition,
                config=self.config,
                workspace_dir=self.workspace_dir,
                on_activity=self._handle_activity,
                confirm_callback=self.confirm_callback,
            )

            output = await executor.run(self.params)

            if output.terminate_reason.value == "goal":
                llm_content = f"Sub-agent '{self.definition.name}' completed successfully.\n\nReport:\n{output.result}"
                display = f"✓ Sub-agent completed\n\n{output.result}"
            else:
                llm_content = f"Sub-agent '{self.definition.name}' terminated ({output.terminate_reason.value}).\n\nPartial result:\n{output.result}"
                display = f"⚠ Sub-agent terminated: {output.terminate_reason.value}\n\n{output.result}"

            return ToolResult(
                llm_content=llm_content,
                return_display=display,
            )

        except Exception as e:
            logger.error(f"Sub-agent execution error: {e}", exc_info=True)
            return ToolResult(
                llm_content=f"Error executing sub-agent: {str(e)}",
                return_display=f"Sub-agent error: {str(e)}",
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

    def _handle_activity(self, event: SubagentActivityEvent) -> None:
        if self.on_activity:
            self.on_activity(event)

        logger.debug(f"Sub-agent activity: {event.type} - {event.data}")
