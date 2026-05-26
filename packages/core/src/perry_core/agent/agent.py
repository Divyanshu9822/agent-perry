"""Core agent loop: provider streaming, tool execution, history management."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional

from perry_core.agent.config import Config
from perry_core.agent.events import (
    AgentEvent, ContextWarningEvent, ErrorEvent, IterationEndEvent,
    TaskListEvent, TextChunkEvent, TextEvent, ThinkingEvent, ToolEndEvent,
    ToolProgressEvent, ToolStartEvent, UsageEvent,
)
from perry_core.agent.task_store import TaskStore
from perry_core.agent.turn_assembler import OrderedBlockBuilder
from perry_core.mcp import McpManager
from perry_core.providers.base import BaseProvider
from perry_core.providers.chunks import (
    FINISH_MAX_TOKENS,
    TextChunk,
    ThinkingChunk,
    ToolCallChunk,
    UsageChunk,
)
from perry_core.utils.parallel import DEFAULT_PARALLEL_TOOL_CAP, bounded_gather
from perry_core.utils.retry import retry_stream
from perry_core.sandbox import SandboxProfile, SandboxedShell
from perry_core.subagents.adapter import SubagentToolWrapper
from perry_core.subagents.registry import AgentRegistry
from perry_core.tools import (
    AskUserQuestionTool, EditTool, FetchUrlTool, GlobTool,
    ListCodeDefinitionNamesTool, ListDirectoryTool, ReadFileTool,
    SearchFileContentTool, ShellCommandTool, TaskCreateTool, TaskGetTool,
    TaskListTool, TaskUpdateTool, WebSearchTool, WriteFileTool,
)
from perry_core.tools.factory import ToolFactory
from perry_core.tools.types import ToolError, ToolErrorType, ToolResult

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str, dict, Any], Awaitable[bool]]
QuestionCallback = Callable[[list[dict]], Awaitable[dict[str, str]]]


def get_directory_context(workspace_dir: str, max_depth: int = 2) -> str:
    """Return a directory-tree summary suitable for injection into the system prompt."""
    workspace_path = Path(workspace_dir).resolve()

    def _recurse(path: Path, depth: int = 0, prefix: str = "") -> list[str]:
        if depth > max_depth:
            return []
        lines = []
        try:
            items = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            for item in items:
                if item.name.startswith('.') or item.name in {'__pycache__', 'node_modules', 'venv', '.git'}:
                    continue
                lines.append(f"{prefix}{item.name}{'/' if item.is_dir() else ''}")
                if item.is_dir() and depth < max_depth:
                    lines.extend(_recurse(item, depth + 1, prefix + "  "))
        except PermissionError:
            pass
        return lines

    structure = _recurse(workspace_path)
    truncated = f'\n... and {len(structure) - 50} more items' if len(structure) > 50 else ''
    return (
        f"# Current Working Directory\n{workspace_path}\n\n"
        f"# Project Structure\n```\n{workspace_path.name}/\n"
        f"{chr(10).join(structure[:50])}{truncated}\n```\n\n"
        f"You have access to tools to explore this project further."
    )


class Agent:
    """UI-free agent driving the provider/tool loop and history."""

    PARALLEL_TOOL_CAP: int = DEFAULT_PARALLEL_TOOL_CAP

    def __init__(
        self,
        provider: BaseProvider,
        system_prompt: str,
        config: Config,
        workspace_dir: str = ".",
        max_turns: int = 50,
        confirm_callback: Optional[ConfirmCallback] = None,
        mcp_config_path: Optional[str] = None,
    ):
        self.provider = provider
        self.system_prompt = system_prompt
        self.config = config
        self.workspace_dir = workspace_dir
        self.max_turns = max_turns
        self.confirm_callback = confirm_callback
        self.question_callback: Optional[QuestionCallback] = None

        self._history: List[Dict[str, Any]] = []
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_write_tokens = 0
        self._last_input_tokens: int = 0
        self._ctx_warned_75 = False
        self._ctx_warned_90 = False

        self.task_store: TaskStore = TaskStore()

        self._shell: Optional[SandboxedShell] = SandboxedShell(
            workspace=Path(self.workspace_dir),
            profile=SandboxProfile.WORKSPACE_WRITE,
        )

        # MCP connections start lazily on the first process_message() so the
        # anyio task group owning the transports is the one calling tools.
        self._mcp = McpManager(
            mcp_config_path=mcp_config_path,
            workspace_dir=workspace_dir,
        )
        self._mcp_started = False

        self.registry = self._create_registry()
        logger.info(f"Initialized Agent with {provider}")

    @property
    def history(self) -> List[Dict[str, Any]]:
        return self._history

    @history.setter
    def history(self, value: List[Dict[str, Any]]) -> None:
        self._history = value
        if not value:
            self._ctx_warned_75 = False
            self._ctx_warned_90 = False
            self._last_input_tokens = 0
            self.task_store.reset()

    def _create_registry(self) -> ToolFactory:
        registry = ToolFactory()

        registry.register(ReadFileTool(workspace_dir=self.workspace_dir))
        registry.register(ListDirectoryTool(workspace_dir=self.workspace_dir))
        registry.register(GlobTool(workspace_dir=self.workspace_dir))
        registry.register(SearchFileContentTool(workspace_dir=self.workspace_dir))
        registry.register(ListCodeDefinitionNamesTool(workspace_dir=self.workspace_dir))
        registry.register(ShellCommandTool(shell=self._shell))
        registry.register(WriteFileTool(workspace_dir=self.workspace_dir))
        registry.register(EditTool(workspace_dir=self.workspace_dir))

        if self.config.is_web_search_enabled():
            brave_key = self.config.settings.brave_api_key if self.config.settings else ""
            if brave_key:
                registry.register(WebSearchTool(api_key=brave_key))
                logger.info("Web search registered")
            else:
                logger.warning("Web search enabled in config but BRAVE_API_KEY not set — skipping")

        registry.register(FetchUrlTool())
        logger.info("Fetch URL registered")

        registry.register(TaskCreateTool(agent=self))
        registry.register(TaskUpdateTool(agent=self))
        registry.register(TaskListTool(agent=self))
        registry.register(TaskGetTool(agent=self))
        logger.info("Task management tools registered")

        registry.register(AskUserQuestionTool(agent=self))
        logger.info("Ask user question tool registered")

        _web_search_available = bool(
            self.config.is_web_search_enabled()
            and self.config.settings
            and self.config.settings.brave_api_key
        )
        try:
            agent_registry = AgentRegistry(config=self.config)
            for agent_def in agent_registry.get_all():
                if agent_def.name == "deep_researcher" and not _web_search_available:
                    logger.info("Skipping deep_researcher: web search not configured")
                    continue
                registry.register(SubagentToolWrapper(
                    definition=agent_def,
                    config=self.config,
                    workspace_dir=self.workspace_dir,
                    confirm_callback=self.confirm_callback,
                ))
                logger.info(f"Registered sub-agent: {agent_def.name}")
        except Exception as e:
            logger.warning(f"Failed to load sub-agents: {e}")

        for tool in self._mcp.all_tools():
            try:
                registry.register(tool)
                logger.info(f"Registered MCP tool: {tool.name}")
            except ValueError as e:
                logger.warning(f"Could not register MCP tool {tool.name}: {e}")

        for tool in self._mcp.resource_tools():
            try:
                registry.register(tool)
                logger.info(f"Registered MCP resource tool: {tool.name}")
            except ValueError as e:
                logger.warning(f"Could not register {tool.name}: {e}")

        return registry

    def _get_tool_schemas(self) -> List[Dict]:
        return [{
            'name': t.schema.name,
            'description': t.schema.description,
            'parameters': t.schema.parameters_schema,
        } for t in self.registry.get_all_tools()]

    def _context_budget_warning(self) -> Optional[ErrorEvent]:
        """Return an ErrorEvent when the prior turn's input came too close to the budget."""
        if self._last_input_tokens <= 0:
            return None
        info = self.provider.get_model_info()
        budget = info['context_window'] - info['max_output_tokens']
        if budget <= 0 or self._last_input_tokens * 1.05 <= budget:
            return None
        pct = int((self._last_input_tokens / budget) * 100)
        return ErrorEvent(
            message=f"Context window nearly full ({pct}%). "
                    f"Reset the conversation (ctrl+r) to continue."
        )

    async def _handle_usage_chunk(
        self, chunk: UsageChunk,
    ) -> AsyncIterator[AgentEvent]:
        """Account totals, emit UsageEvent, and maybe emit a ContextWarningEvent."""
        self.total_cost += chunk.total_cost or 0
        self.total_input_tokens += chunk.input_tokens or 0
        self.total_output_tokens += chunk.output_tokens or 0
        self.total_cache_read_tokens += chunk.cache_read_tokens or 0
        self.total_cache_write_tokens += chunk.cache_write_tokens or 0

        in_uncached = chunk.input_tokens or 0
        cache_r = chunk.cache_read_tokens or 0
        cache_w = chunk.cache_write_tokens or 0
        # UsageChunk guarantees these three are mutually exclusive.
        total_in = in_uncached + cache_r + cache_w
        if total_in:
            self._last_input_tokens = total_in

        info = self.provider.get_model_info()
        yield UsageEvent(
            input_tokens=in_uncached,
            output_tokens=chunk.output_tokens or 0,
            cache_read_tokens=cache_r,
            cache_write_tokens=cache_w,
            total_cost=chunk.total_cost or 0,
            model_id=info.get('model_id', ''),
        )

        if not total_in:
            return
        budget = info['context_window'] - info['max_output_tokens']
        if budget <= 0:
            return
        pct = (total_in / budget) * 100
        if pct >= 90 and not self._ctx_warned_90:
            self._ctx_warned_90 = True
            yield ContextWarningEvent(
                used_tokens=total_in,
                context_window=info['context_window'],
                effective_budget=budget,
                pct=pct,
                level="critical",
            )
        elif pct >= 75 and not self._ctx_warned_75:
            self._ctx_warned_75 = True
            yield ContextWarningEvent(
                used_tokens=total_in,
                context_window=info['context_window'],
                effective_budget=budget,
                pct=pct,
                level="warning",
            )

    async def _prepare_pending(
        self, tool_calls: List[Dict],
    ) -> List[tuple]:
        """Resolve every tool call to (call, args, invocation, approved, err).

        Handles confirmation serially via self.confirm_callback. Returns a
        flat list; the caller partitions serial vs parallel.
        """
        pending: list[tuple] = []
        for call in tool_calls:
            args = call['arguments']
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}

            tool = self.registry.get_tool(call['tool_name'])
            if not tool:
                err = f"Tool not found: {call['tool_name']}"
                pending.append((call, args, None, False, err))
                continue

            try:
                invocation = tool.build(call['arguments'])
                confirmation = await invocation.should_confirm_execute()

                if confirmation:
                    if self.confirm_callback:
                        approved = await self.confirm_callback(
                            call['tool_name'], args, confirmation,
                        )
                    else:
                        approved = True
                    pending.append((call, args, invocation, approved, None))
                else:
                    pending.append((call, args, invocation, True, None))
            except Exception as e:
                pending.append((call, args, None, False, str(e)))
        return pending

    async def _run_pending_tool(
        self, call: Dict, args: Any, invocation, approved: bool, err: Optional[str],
    ) -> tuple:
        """Run one prepared invocation and return (call, args, ToolResult)."""
        if err:
            return call, args, ToolResult(
                llm_content=f"Error: {err}", return_display=err,
                error=ToolError(message=err, type=ToolErrorType.UNKNOWN),
            )
        if not approved:
            msg = "Cancelled by user"
            return call, args, ToolResult(
                llm_content="Cancelled", return_display="Cancelled",
                error=ToolError(message=msg, type=ToolErrorType.UNKNOWN),
            )
        try:
            result = await invocation.execute()
            return call, args, result
        except Exception as exc:
            e_str = str(exc)
            logger.error(f"Tool execution error: {exc}", exc_info=True)
            return call, args, ToolResult(
                llm_content=f"Error: {e_str}", return_display=e_str,
                error=ToolError(message=e_str, type=ToolErrorType.EXECUTION_FAILED),
            )

    async def _drain_progress_during_gather(
        self,
        gather_task: asyncio.Future,
        progress_queue: asyncio.Queue,
    ) -> AsyncIterator[ToolProgressEvent]:
        """Yield progress events while ``gather_task`` is still running."""
        queue_get_task: Optional[asyncio.Task] = None
        try:
            while not gather_task.done():
                if queue_get_task is None or queue_get_task.done():
                    queue_get_task = asyncio.create_task(progress_queue.get())
                done, _pending = await asyncio.wait(
                    {queue_get_task, gather_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if queue_get_task in done:
                    yield queue_get_task.result()
                    queue_get_task = None
        finally:
            if queue_get_task is not None and not queue_get_task.done():
                queue_get_task.cancel()
                try:
                    await queue_get_task
                except asyncio.CancelledError:
                    pass

    async def process_message(self, user_message: str) -> AsyncIterator[AgentEvent]:
        """Drive one user message to completion, yielding AgentEvents."""
        if not self._mcp_started:
            self._mcp_started = True
            await self._mcp.start()
            if self._mcp.has_servers:
                self.registry = self._create_registry()

        if self.task_store.should_remind_about_pending_tasks():
            user_message = (
                "<system-reminder>\n"
                "An active task list exists with pending or in_progress items. "
                "The user has sent a new message — re-evaluate whether the "
                "existing tasks still apply. If the user pivoted, call "
                "task_write to update the plan. If the user just clarified "
                "the current step, keep the list and continue.\n"
                "</system-reminder>\n\n"
                f"{user_message}"
            )
        self.task_store.note_user_message()

        self.history.append({
            'role': 'user',
            'content': [{'type': 'text', 'text': user_message}],
        })

        tool_schemas = self._get_tool_schemas()
        empty_nudge_used = False

        for turn in range(1, self.max_turns + 1):
            budget_warning = self._context_budget_warning()
            if budget_warning is not None:
                yield budget_warning
                yield IterationEndEvent(has_more=False)
                return

            builder = OrderedBlockBuilder()
            finish_reason: str = ""

            # retry_stream only retries before any chunk yielded; once
            # partial state is visible to the consumer it re-raises.
            try:
                async for chunk in retry_stream(
                    lambda: self.provider.create_message(
                        system_prompt=self.system_prompt,
                        messages=self.history,
                        tools=tool_schemas,
                    ),
                    max_attempts=3,
                    label="agent provider stream",
                ):
                    if isinstance(chunk, TextChunk):
                        builder.add_text(chunk)
                        if chunk.text:
                            yield TextChunkEvent(text=chunk.text)
                    elif isinstance(chunk, ThinkingChunk):
                        builder.add_thinking(chunk)
                        if chunk.reasoning:
                            yield ThinkingEvent(text=chunk.reasoning)
                    elif isinstance(chunk, ToolCallChunk):
                        builder.add_tool_call(chunk)
                    elif isinstance(chunk, UsageChunk):
                        if chunk.finish_reason:
                            finish_reason = chunk.finish_reason
                        async for ev in self._handle_usage_chunk(chunk):
                            yield ev
            except Exception as e:
                logger.error(f"Streaming error: {e}", exc_info=True)
                yield ErrorEvent(message=str(e))
                yield IterationEndEvent(has_more=False)
                return

            assistant_content, tool_calls = builder.finalize()

            if assistant_content:
                self.history.append({'role': 'assistant', 'content': assistant_content})

            if not tool_calls:
                final = ''.join(
                    b['text'] for b in assistant_content if b['type'] == 'text'
                )
                if final.strip():
                    yield TextEvent(text=final)
                    yield IterationEndEvent(has_more=False)
                    return
                if finish_reason == FINISH_MAX_TOKENS:
                    yield ErrorEvent(
                        message=(
                            "Response truncated — model hit the output token "
                            "limit before finishing. Ask a follow-up to "
                            "continue, or shorten the request."
                        )
                    )
                    yield IterationEndEvent(has_more=False)
                    return
                # Provider quirk: empty turn after long tool sequences.
                # Nudge once; if still empty, surface honestly.
                if not empty_nudge_used:
                    empty_nudge_used = True
                    logger.warning(
                        f"Empty turn on turn {turn} "
                        f"(finish_reason={finish_reason!r}) — injecting reply nudge"
                    )
                    self.history.append({
                        'role': 'user',
                        'content': [{'type': 'text', 'text': (
                            "<system-reminder>\n"
                            "Your last turn produced no reply. Answer the "
                            "user's original request now, drawing on your "
                            "findings and focusing on the final answer rather "
                            "than the steps taken to produce it.\n"
                            "</system-reminder>"
                        )}],
                    })
                    yield IterationEndEvent(has_more=True)
                    continue
                logger.warning(
                    f"Empty turn after nudge on turn {turn} "
                    f"(finish_reason={finish_reason!r}) — surfacing to user"
                )
                yield ErrorEvent(
                    message=(
                        "Model returned an empty response. Type a follow-up "
                        "to continue."
                    )
                )
                yield IterationEndEvent(has_more=False)
                return

            # Two-phase: confirmations sequentially, then approved calls in parallel.
            pending = await self._prepare_pending(tool_calls)

            # ask_user_question must run serially — the UI needs exclusive
            # terminal control and the user answers one question at a time.
            serial_pending = [
                p for p in pending if p[0]['tool_name'] == 'ask_user_question'
            ]
            parallel_pending = [
                p for p in pending if p[0]['tool_name'] != 'ask_user_question'
            ]

            for call, args, invocation, approved, err in pending:
                if invocation and approved:
                    yield ToolStartEvent(
                        tool_id=call['tool_id'],
                        tool_name=call['tool_name'],
                        arguments=args,
                    )

            serial_results: list = []
            for item in serial_pending:
                serial_results.append(await self._run_pending_tool(*item))

            # MCP tools push notifications/progress into this queue; the
            # drain loop below interleaves them while parallel tools run.
            progress_queue: asyncio.Queue = asyncio.Queue()
            for call, _args, invocation, approved, _err in parallel_pending:
                if not (invocation and approved):
                    continue
                if not hasattr(invocation, 'set_progress_emitter'):
                    continue
                _tid = call['tool_id']
                _tname = call['tool_name']

                def _emit(progress, total, message, _tid=_tid, _tname=_tname):
                    progress_queue.put_nowait(ToolProgressEvent(
                        tool_id=_tid, tool_name=_tname,
                        progress=progress, total=total, message=message,
                    ))
                invocation.set_progress_emitter(_emit)

            gather_task = asyncio.ensure_future(bounded_gather(
                parallel_pending,
                lambda item: self._run_pending_tool(*item),
                max_parallel=self.PARALLEL_TOOL_CAP,
            ))

            async for progress_event in self._drain_progress_during_gather(
                gather_task, progress_queue,
            ):
                yield progress_event

            parallel_results = await gather_task

            while not progress_queue.empty():
                yield progress_queue.get_nowait()

            exec_results = serial_results + list(parallel_results)

            tool_results: list[dict] = []
            for exec_result in exec_results:
                if isinstance(exec_result, BaseException):
                    continue
                call, args, result = exec_result
                yield ToolEndEvent(
                    tool_id=call['tool_id'],
                    tool_name=call['tool_name'],
                    success=result.error is None,
                    error=result.error.message if result.error else None,
                )
                content = result.llm_content if not result.error else f"Error: {result.error.message}"
                tool_results.append({
                    'tool_id': call['tool_id'],
                    'tool_name': call['tool_name'],
                    'content': content,
                })

            self.history.append({
                'role': 'user',
                'content': [
                    {'type': 'tool_result', 'tool_id': r['tool_id'],
                     'tool_name': r['tool_name'], 'content': r['content']}
                    for r in tool_results
                ],
            })

            if self.task_store.pop_pending_event():
                yield TaskListEvent(tasks=list(self.task_store.tasks))

            # Boundary signal: UI commits the current renderer to scrollback
            # and opens a fresh one for the next iteration.
            yield IterationEndEvent(has_more=True)

        yield ErrorEvent(
            message=(
                f"Reached max turns ({self.max_turns}) before the model "
                f"finished. The work above ran, but no summary was produced. "
                f"Ask a follow-up, or restart with --max-turns N to raise the cap."
            )
        )
        yield IterationEndEvent(has_more=False)

    async def _ensure_mcp_started(self) -> None:
        """Start MCP on demand from /mcp UI commands before any user message."""
        if self._mcp_started:
            return
        self._mcp_started = True
        await self._mcp.start()
        if self._mcp.has_servers:
            self.registry = self._create_registry()

    async def mcp_status(self) -> list[Dict[str, Any]]:
        await self._ensure_mcp_started()
        return self._mcp.server_status()

    async def test_mcp(self, server_name: str) -> Dict[str, Any]:
        await self._ensure_mcp_started()
        return await self._mcp.test_server(server_name)

    async def login_mcp(self, server_name: str) -> Dict[str, Any]:
        await self._ensure_mcp_started()
        result = await self._mcp.login(server_name)
        if result.get("ok"):
            self.registry = self._create_registry()
        return result

    async def logout_mcp(self, server_name: str) -> Dict[str, Any]:
        await self._ensure_mcp_started()
        result = await self._mcp.logout(server_name)
        if result.get("ok"):
            self.registry = self._create_registry()
        return result

    async def reload_mcp(self) -> Dict[str, int]:
        """Re-read mcp.json, restart affected servers, rebuild registry.

        Returns {added, removed, restarted, unchanged}. Unchanged servers
        keep their existing session.
        """
        if not self._mcp_started:
            await self._mcp.start()
            self._mcp_started = True
            summary = {
                "added": len(self._mcp.server_status()),
                "removed": 0, "restarted": 0, "unchanged": 0,
            }
        else:
            summary = await self._mcp.reload()
        self.registry = self._create_registry()
        return summary

    async def aclose(self) -> None:
        """Release the sandboxed shell and MCP servers. Idempotent."""
        if self._shell is not None:
            await self._shell.close()
            self._shell = None
        if self._mcp_started:
            await self._mcp.aclose()
