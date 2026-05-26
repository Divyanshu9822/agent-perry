"""Run a sub-agent in an autonomous loop until completion or termination."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from perry_core.agent.config import Config
from perry_core.agent.turn_assembler import OrderedBlockBuilder
from perry_core.providers.chunks import TextChunk, ThinkingChunk, ToolCallChunk, UsageChunk
from perry_core.utils.parallel import DEFAULT_PARALLEL_TOOL_CAP, bounded_gather
from perry_core.utils.retry import retry_stream
from perry_core.providers.factory import ProviderFactory
from perry_core.sandbox import SandboxProfile, SandboxedShell
from perry_core.subagents.complete_task import CompleteTaskTool
from perry_core.subagents.types import (
    AgentDefinition,
    AgentOutputObject,
    AgentTerminateMode,
    SubagentActivityEvent,
)
from perry_core.tools import (
    EditTool,
    FetchUrlTool,
    GlobTool,
    ListCodeDefinitionNamesTool,
    ListDirectoryTool,
    ReadFileTool,
    SearchFileContentTool,
    ShellCommandTool,
    WebSearchTool,
    WriteFileTool,
)
from perry_core.tools.factory import ToolFactory
from perry_core.tools.types import ToolError, ToolErrorType, ToolResult

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str, dict, Any], Awaitable[bool]]


class AgentExecutor:
    """Drives the sub-agent loop: provider stream, tool execution, history."""

    PARALLEL_TOOL_CAP: int = DEFAULT_PARALLEL_TOOL_CAP

    def __init__(
        self,
        definition: AgentDefinition,
        config: Config,
        workspace_dir: str = ".",
        on_activity: Optional[Callable[[SubagentActivityEvent], None]] = None,
        confirm_callback: Optional[ConfirmCallback] = None,
    ):
        self.definition = definition
        self.config = config
        self.workspace_dir = workspace_dir
        self.on_activity = on_activity
        self.confirm_callback = confirm_callback
        self.history: List[Dict[str, Any]] = []

        # Sub-agents run with a read-only sandboxed shell — they can
        # explore the codebase but cannot mutate it through `bash`. Disk
        # writes must go through tools whitelisted in tool_config.
        self._shell: SandboxedShell = SandboxedShell(
            workspace=Path(workspace_dir),
            profile=SandboxProfile.READ_ONLY,
        )

        if definition.agent_model_config is None:
            raise ValueError(
                f"Agent '{definition.name}' has no model_config. "
                f"Add a model_config block for it in agents.yaml."
            )

        mc = definition.agent_model_config
        provider_config = {
            'provider_type': mc.provider,
            'model': mc.model,
            'temperature': mc.temp,
        }

        if mc.thinking_budget != -1:
            provider_config['thinking_budget'] = mc.thinking_budget

        if mc.api_key:
            provider_config['api_key'] = mc.api_key
        elif mc.provider == 'gemini':
            provider_config['api_key'] = os.getenv('GEMINI_API_KEY')
        elif mc.provider == 'anthropic':
            provider_config['api_key'] = os.getenv('ANTHROPIC_API_KEY')

        if mc.project_id:
            provider_config['project_id'] = mc.project_id
        elif mc.provider == 'vertexai':
            provider_config['project_id'] = os.getenv('GCP_PROJECT_ID')
        if mc.location:
            provider_config['location'] = mc.location

        self.provider = ProviderFactory.create(
            definition.agent_model_config.provider,
            provider_config
        )

        self.registry = self._create_tool_registry()

        logger.info(f"Initialized AgentExecutor for '{definition.name}'")

    def _create_tool_registry(self) -> ToolFactory:
        """Build an isolated tool registry from the definition's whitelist."""
        all_tools = {
            'read_file': ReadFileTool(workspace_dir=self.workspace_dir),
            'write_file': WriteFileTool(workspace_dir=self.workspace_dir),
            'list_directory': ListDirectoryTool(workspace_dir=self.workspace_dir),
            'glob': GlobTool(workspace_dir=self.workspace_dir),
            'search_file_content': SearchFileContentTool(workspace_dir=self.workspace_dir),
            'edit': EditTool(workspace_dir=self.workspace_dir),
            'run_shell_command': ShellCommandTool(shell=self._shell),
            'list_code_definition_names': ListCodeDefinitionNamesTool(workspace_dir=self.workspace_dir),
            'fetch_url': FetchUrlTool(),
        }

        primary_enabled = self.config.is_web_search_enabled()
        agent_override = self.config.get_agent_web_search_enabled(self.definition.name)
        web_search_enabled = agent_override if agent_override is not None else primary_enabled

        if web_search_enabled:
            brave_key = self.config.settings.brave_api_key if self.config.settings else ""
            if brave_key:
                all_tools['web_search'] = WebSearchTool(api_key=brave_key)
            else:
                logger.warning("Web search enabled for sub-agent but BRAVE_API_KEY not set — skipping")

        registry = ToolFactory()
        for tool_name in self.definition.tool_config.tools:
            if tool_name in all_tools:
                registry.register(all_tools[tool_name])
            else:
                logger.warning(f"Tool '{tool_name}' not found in available tools")

        if self.definition.output_config:
            complete_task = CompleteTaskTool(
                output_schema=self.definition.output_config.output_schema,
                schema_description=self.definition.output_config.description,
            )
            registry.register(complete_task)

        return registry

    def _get_tool_schemas(self) -> List[Dict]:
        return [{
            'name': t.schema.name,
            'description': t.schema.description,
            'parameters': t.schema.parameters_schema
        } for t in self.registry.get_all_tools()]

    def _emit_activity(self, event_type: str, data: Dict[str, Any]) -> None:
        if self.on_activity:
            event = SubagentActivityEvent(
                agent_name=self.definition.name,
                type=event_type,
                data=data,
            )
            self.on_activity(event)

    async def run(self, inputs: Dict[str, Any]) -> AgentOutputObject:
        """Run the agent and always close the sandboxed shell on exit."""
        try:
            return await self._run(inputs)
        finally:
            await self._shell.close()

    async def _run(self, inputs: Dict[str, Any]) -> AgentOutputObject:
        start_time = time.time()
        max_seconds = self.definition.run_config.max_time_minutes * 60

        query = self.definition.prompt_config.query_template.format(**inputs)
        logger.debug(f"Sub-agent query: {query}")

        workspace_context = f"""# Workspace Information

You are investigating the codebase at: `{Path(self.workspace_dir).resolve()}`

**IMPORTANT**: All tool calls require ABSOLUTE paths. When using tools like `list_directory`, `read_file`, `glob`, etc., you MUST provide absolute paths starting from the workspace root.

For example:
- To list the agents directory: `{Path(self.workspace_dir).resolve() / 'agents'}`
- To read a file: `{Path(self.workspace_dir).resolve() / 'agents' / 'executor.py'}`
- To use glob: use pattern like `**/*.py` with the workspace root as the path

---

"""

        self.history.append({
            'role': 'user',
            'content': [{'type': 'text', 'text': workspace_context + query}]
        })

        tool_schemas = self._get_tool_schemas()
        completed_report = None
        terminate_reason = AgentTerminateMode.MAX_TURNS

        for turn in range(1, self.definition.run_config.max_turns + 1):
            elapsed = time.time() - start_time
            if elapsed > max_seconds:
                terminate_reason = AgentTerminateMode.TIMEOUT
                break

            logger.info(f"Agent '{self.definition.name}' turn {turn}/{self.definition.run_config.max_turns}")
            self._emit_activity("TURN_START", {"turn": turn})

            builder = OrderedBlockBuilder()

            try:
                async for chunk in retry_stream(
                    lambda: self.provider.create_message(
                        system_prompt=self.definition.prompt_config.system_prompt,
                        messages=self.history,
                        tools=tool_schemas,
                    ),
                    max_attempts=3,
                    label=f"sub-agent '{self.definition.name}' provider stream",
                ):
                    if isinstance(chunk, TextChunk):
                        builder.add_text(chunk)
                        if chunk.text:
                            self._emit_activity("TEXT_CHUNK", {"text": chunk.text})

                    elif isinstance(chunk, ThinkingChunk):
                        builder.add_thinking(chunk)
                        if chunk.reasoning:
                            self._emit_activity("THINKING_CHUNK", {"reasoning": chunk.reasoning})

                    elif isinstance(chunk, ToolCallChunk):
                        builder.add_tool_call(chunk)

                    elif isinstance(chunk, UsageChunk):
                        self._emit_activity("USAGE", {
                            "input_tokens": chunk.input_tokens,
                            "output_tokens": chunk.output_tokens,
                            "cost": chunk.total_cost,
                        })

            except Exception as e:
                logger.error(f"Streaming error in sub-agent: {e}", exc_info=True)
                self._emit_activity("ERROR", {"message": str(e)})
                terminate_reason = AgentTerminateMode.ERROR
                break

            assistant_content, tool_calls = builder.finalize()
            for call in tool_calls:
                self._emit_activity("TOOL_CALL_START", {
                    "tool_name": call['tool_name'],
                    "arguments": call['arguments'],
                })

            if assistant_content:
                self.history.append({'role': 'assistant', 'content': assistant_content})

            if not tool_calls:
                terminate_reason = AgentTerminateMode.ERROR
                break

            tool_results: List[Dict[str, Any]] = []
            regular_calls = []
            for call in tool_calls:
                if call['tool_name'] == 'complete_task':
                    report, result_dict = await self._handle_complete_task(call)
                    tool_results.append(result_dict)
                    if report is not None:
                        completed_report = report
                        terminate_reason = AgentTerminateMode.GOAL
                        break
                    continue
                regular_calls.append(call)

            if regular_calls:
                parallel_results = await bounded_gather(
                    regular_calls,
                    self._run_regular_tool,
                    max_parallel=self.PARALLEL_TOOL_CAP,
                )
                for item in parallel_results:
                    if isinstance(item, BaseException):
                        continue
                    call, result = item
                    content = result.llm_content if not result.error else f"Error: {result.error.message}"
                    tool_results.append({
                        'tool_id': call['tool_id'],
                        'tool_name': call['tool_name'],
                        'content': content,
                    })

            if tool_results:
                self.history.append({
                    'role': 'user',
                    'content': [
                        {
                            'type': 'tool_result',
                            'tool_id': r['tool_id'],
                            'tool_name': r['tool_name'],
                            'content': r['content']
                        } for r in tool_results
                    ]
                })

            if terminate_reason == AgentTerminateMode.GOAL:
                break

        return self._finalize_run(completed_report, terminate_reason)

    async def _handle_complete_task(
        self, call: Dict[str, Any],
    ) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Run one ``complete_task`` invocation.

        Returns ``(completed_report_or_None, tool_result_entry)``. The
        report is None on validation failure so the agent can retry.
        """
        try:
            args = call['arguments']
            if isinstance(args, str):
                args = json.loads(args)

            tool = self.registry.get_tool('complete_task')
            if tool is None:
                return None, {
                    'tool_id': call['tool_id'],
                    'tool_name': call['tool_name'],
                    'content': "Error: complete_task not registered",
                }

            invocation = tool.build(args)
            result = await invocation.execute()

            if result.error:
                logger.warning(f"complete_task validation failed: {result.error.message}")
                return None, {
                    'tool_id': call['tool_id'],
                    'tool_name': call['tool_name'],
                    'content': (
                        f"Error: {result.error.message}. "
                        f"Please fix the report format and call complete_task again."
                    ),
                }

            report = args.get('report', {})
            self._emit_activity("COMPLETE_TASK", {"report": report})
            return report, {
                'tool_id': call['tool_id'],
                'tool_name': call['tool_name'],
                'content': result.llm_content,
            }
        except Exception as e:
            logger.error(f"Error processing complete_task: {e}")
            return None, {
                'tool_id': call['tool_id'],
                'tool_name': call['tool_name'],
                'content': f"Error: {str(e)}",
            }

    async def _run_regular_tool(self, call: Dict[str, Any]) -> tuple:
        """Resolve, confirm, and execute one non-complete_task call."""
        tool = self.registry.get_tool(call['tool_name'])
        if not tool:
            return call, ToolResult(
                llm_content=f"Tool not found: {call['tool_name']}",
                return_display="Tool not found",
            )
        try:
            invocation = tool.build(call['arguments'])
            confirmation = await invocation.should_confirm_execute()
            if confirmation is not None and self.confirm_callback is not None:
                approved = await self.confirm_callback(
                    call['tool_name'], call['arguments'], confirmation,
                )
                if not approved:
                    return call, ToolResult(
                        llm_content="Cancelled by user",
                        return_display="Cancelled",
                        error=ToolError(
                            message="Cancelled by user",
                            type=ToolErrorType.UNKNOWN,
                        ),
                    )
            result = await invocation.execute()
            self._emit_activity("TOOL_CALL_END", {
                "tool_name": call['tool_name'],
                "success": result.error is None,
            })
            return call, result
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            return call, ToolResult(
                llm_content=f"Error: {e}",
                return_display=f"Error: {e}",
            )

    def _finalize_run(
        self,
        completed_report: Optional[Dict[str, Any]],
        terminate_reason: AgentTerminateMode,
    ) -> AgentOutputObject:
        """Validate and render the completed report; fall back if missing."""
        if completed_report and self.definition.output_config:
            try:
                validated = self.definition.output_config.output_schema(**completed_report)

                if self.definition.process_output:
                    result_str = self.definition.process_output(validated)
                else:
                    result_str = json.dumps(completed_report, indent=2)

                return AgentOutputObject(
                    result=result_str,
                    terminate_reason=terminate_reason,
                )
            except Exception as e:
                logger.error(f"Error processing output: {e}")
                return AgentOutputObject(
                    result=f"Error processing output: {str(e)}",
                    terminate_reason=AgentTerminateMode.ERROR,
                )

        return AgentOutputObject(
            result="Agent did not complete task (no report generated)",
            terminate_reason=terminate_reason,
        )
