"""Inline terminal UI for the agent."""

import asyncio
import json
import logging
import signal
import time
from pathlib import Path
from typing import Optional

import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style as PTStyle
from rich import markdown as _rich_md
from rich.console import Console, ConsoleOptions, Group, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from perry_cli.ui.streaming_markdown import StreamingMarkdownBuffer

from perry_core.agent.agent import Agent, get_directory_context
from perry_core.agent.events import (
    ContextWarningEvent,
    ErrorEvent,
    IterationEndEvent,
    TaskListEvent,
    TextChunkEvent,
    ThinkingEvent,
    ToolEndEvent,
    ToolProgressEvent,
    ToolStartEvent,
    UsageEvent,
)

logger = logging.getLogger(__name__)

_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

_QUESTION_STYLE = PTStyle([
    ("qmark",       "fg:ansiyellow bold"),
    ("question",    "bold"),
    ("pointer",     "fg:ansiyellow bold"),
    ("highlighted", "fg:ansiyellow bold"),
    ("selected",    "fg:ansiyellow"),
    ("answer",      "fg:ansiyellow bold"),
    ("instruction", "fg:ansibrightblack italic"),
])

# (running form, completed form) per tool category.
_TOOL_CATS: dict[str, tuple[str, str]] = {
    "read":        ("Reading",                       "Read"),
    "write":       ("Writing",                       "Wrote"),
    "edit":        ("Editing",                       "Edited"),
    "list":        ("Listing",                       "Listed"),
    "scan":        ("Scanning definitions in",       "Scanned definitions in"),
    "search":      ("Searching for",                 "Searched for"),
    "shell":       ("Running",                       "Ran"),
    "web":         ("Web searching for",             "Web searched for"),
    "fetch":       ("Fetching",                      "Fetched"),
    "investigate": ("Investigating:",                "Investigated:"),
    "review":      ("Reviewing",                     "Reviewed"),
    "research":    ("Researching:",                  "Researched:"),
    "agent":       ("Running",                       "Ran"),
    "mcp":         ("Calling",                       "Called"),
}


def _shorten_path(path: str, workspace_dir: str, *, max_len: int = 65) -> str:
    """Render a filesystem path for display, relative to workspace when possible."""
    if not path:
        return path
    if workspace_dir and path == workspace_dir:
        return "."
    prefix = workspace_dir.rstrip("/") + "/" if workspace_dir else ""
    if prefix and path.startswith(prefix):
        return path[len(prefix):]
    if len(path) <= max_len:
        return path
    head = max_len // 2 - 2
    tail = max_len - head - 3
    return f"{path[:head]}…{path[-tail:]}"


def _strip_proto(url: str) -> str:
    """Drop the leading http(s):// scheme."""
    for scheme in ("https://", "http://"):
        if url.startswith(scheme):
            return url[len(scheme):]
    return url


def _truncate(s: str, max_len: int) -> str:
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _fmt_elapsed(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds:.1f}s"
    s = int(seconds)
    return f"{s}s" if s < 60 else f"{s // 60}m {s % 60}s"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}m"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


class _LeftHeading(_rich_md.Heading):
    """Heading that renders left-aligned."""

    def __rich_console__(self, console: Console, options: ConsoleOptions):
        text = self.text
        text.justify = "left"
        text.stylize({"h1": "bold underline", "h2": "bold"}.get(self.tag, "bold"))
        if self.tag == "h2":
            yield Text("")
        yield text


class _AgentMarkdown(_rich_md.Markdown):
    elements = {**_rich_md.Markdown.elements, "heading_open": _LeftHeading}


def _response_grid(bullet: str, body: RenderableType) -> Table:
    """Two-column grid: bullet at col 0, body indented at col 2."""
    grid = Table.grid(padding=(0, 1, 0, 0))
    grid.add_column(width=1, no_wrap=True, vertical="top")
    grid.add_column(overflow="fold")
    grid.add_row(Text(bullet, style="bold"), body)
    return grid


class IterationRenderer:
    """Mutable Rich renderable for one LLM iteration within a user turn."""

    def __init__(self) -> None:
        self._thinking: str = ""
        self._thinking_token_count: int = 0
        self._has_thinking: bool = False
        self._spinner_frame: int = 0

        # Tools in emission order so the static commit matches the model's call order.
        self._tools: list[dict] = []
        self._tool_by_id: dict[str, dict] = {}

        # Completed markdown blocks commit to scrollback; only the trailing
        # partial sits in the Live region. Block count drives bullet placement.
        self._response_buffer = StreamingMarkdownBuffer()
        self._committed_block_count: int = 0

        self._error: Optional[str] = None

        # Only render the task-list snapshot when this iteration modified tasks.
        self._tasks: list[dict] = []
        self._tasks_dirty: bool = False

    def tick_spinner(self) -> None:
        self._spinner_frame = (self._spinner_frame + 1) % len(_SPINNER_FRAMES)

    def add_thinking(self, chunk: str) -> None:
        self._thinking += chunk
        self._thinking_token_count = len(self._thinking.split())
        self._has_thinking = True

    def add_tool(self, tool_id: str, category: str, item: str) -> None:
        if tool_id in self._tool_by_id:
            return
        entry = {
            "tool_id": tool_id, "category": category, "item": item,
            "done": False, "success": True,
        }
        self._tools.append(entry)
        self._tool_by_id[tool_id] = entry

    def update_tool_progress(
        self,
        tool_id: str,
        progress: float,
        total: float | None,
        message: str | None,
    ) -> None:
        """Append a live progress suffix to the tool's item label."""
        entry = self._tool_by_id.get(tool_id)
        if entry is None or entry["done"]:
            return

        # Strip any prior progress suffix so suffixes don't accumulate.
        base = entry["item"].split(" — ", 1)[0]

        if total and total > 0:
            pct = min(100, int(progress / total * 100))
            suffix = f"{pct}% ({int(progress)}/{int(total)})"
        else:
            suffix = f"step {int(progress)}"
        if message:
            short = message if len(message) <= 60 else message[:57] + "…"
            suffix = f"{suffix} — {short}"

        entry["item"] = f"{base} — {suffix}"

    def complete_tool(self, tool_id: str, success: bool) -> None:
        entry = self._tool_by_id.get(tool_id)
        if entry is None:
            return
        # Strip any progress suffix so the final label is clean.
        entry["item"] = entry["item"].split(" — ", 1)[0]
        entry["done"] = True
        entry["success"] = success

    def append_response_chunk(self, chunk: str) -> list[str]:
        """Feed a streamed chunk; return any newly-completed markdown blocks."""
        return self._response_buffer.feed(chunk)

    def mark_block_committed(self) -> None:
        """Record that one completed block has been printed to scrollback."""
        self._committed_block_count += 1

    def trailing_partial(self) -> str:
        """Return the in-progress block at the tail of the stream."""
        return self._response_buffer.partial()

    def consume_trailing_partial(self) -> str:
        """Drain the trailing partial."""
        return self._response_buffer.flush()

    def has_committed_blocks(self) -> bool:
        return self._committed_block_count > 0

    def set_error(self, message: str) -> None:
        self._error = message

    def set_tasks(self, tasks: list[dict]) -> None:
        self._tasks = list(tasks)
        self._tasks_dirty = True

    def has_visible_content(self) -> bool:
        """True if `render_static` would emit anything (tools/tasks/error)."""
        return bool(self._tools or self._tasks_dirty or self._error)

    def __rich_console__(self, console: Console, options: ConsoleOptions):
        """Compact, bounded-height view shown inside rich.Live."""
        # Drop the thinking line once tool bullets or trailing text appear
        # so the iteration's actions stay visible without crowding.
        partial = self.trailing_partial()
        has_other_content = bool(self._tools or partial.strip())
        if not self._has_thinking and not has_other_content:
            spinner = _SPINNER_FRAMES[self._spinner_frame]
            yield Text.from_markup(f"  [dim]{spinner} thinking…[/dim]")
        elif self._has_thinking and not has_other_content:
            preview = " ".join(self._thinking.split())
            line = Text.from_markup(f"  [dim italic]· {escape(preview)}[/dim italic]")
            line.overflow = "ellipsis"
            line.no_wrap = True
            yield line

        # Nest tool lines under narration if present; otherwise emit as peer bullets.
        nested = self._has_narration()
        for entry in self._tools:
            line = Text.from_markup(
                self._tool_markup(entry, live=True, nested=nested)
            )
            line.overflow = "ellipsis"
            line.no_wrap = True
            yield line

        if self._tasks_dirty:
            for line_markup in self._task_list_lines():
                line = Text.from_markup(line_markup)
                line.overflow = "ellipsis"
                line.no_wrap = True
                yield line

        # The ● bullet rides the first piece of response; later pieces indent.
        if partial.strip():
            bullet = "●" if not self.has_committed_blocks() else " "
            yield _response_grid(bullet, _AgentMarkdown(partial))

        if self._error is not None:
            yield Text.from_markup(f"[red]✗ {escape(self._error)}[/red]")

    def render_static(self) -> RenderableType:
        """Per-iteration commit: tool bullets, task-list snapshot, error line."""
        parts: list[RenderableType] = []

        nested = self._has_narration()
        for entry in self._tools:
            parts.append(Text.from_markup(
                self._tool_markup(entry, live=False, nested=nested)
            ))

        if self._tasks_dirty:
            task_lines = self._task_list_lines()
            if task_lines:
                parts.append(Text.from_markup("\n".join(task_lines)))

        # Pure-thinking iteration with no other content: hint that the model
        # worked even though it stayed silent.
        if (not parts
                and self._error is None
                and not self.has_committed_blocks()
                and not self.trailing_partial().strip()
                and self._thinking_token_count >= 200):
            parts.append(Text.from_markup(
                f"  [dim]· reasoned ({self._thinking_token_count} tokens)[/dim]"
            ))

        if self._error is not None:
            parts.append(Text.from_markup(f"[red]✗ {escape(self._error)}[/red]"))

        return Group(*parts)

    @staticmethod
    def _tool_markup(entry: dict, *, live: bool, nested: bool) -> str:
        """Build the line markup for one tool call."""
        v_ing, v_ed = _TOOL_CATS.get(entry["category"], ("Running", "Ran"))
        item = escape(entry["item"])
        done = entry["done"]
        success = entry["success"]

        if nested:
            if not done:
                if live:
                    return f"  [dim]⎿  {v_ing} {item}…[/dim]"
                return (
                    f"  [yellow]⎿  {v_ed} {item}[/yellow] "
                    f"[dim yellow](cancelled)[/dim yellow]"
                )
            if not success:
                return (
                    f"  [red]⎿  {v_ed} {item}[/red] "
                    f"[dim red](failed)[/dim red]"
                )
            return f"  [dim]⎿  {v_ed} {item}[/dim]"

        if not done:
            if live:
                return f"[bold]●[/bold] [dim italic]{v_ing} {item}…[/dim italic]"
            return (
                f"[bold yellow]●[/bold yellow] "
                f"[yellow]{v_ed} {item}[/yellow] "
                f"[dim yellow](cancelled)[/dim yellow]"
            )
        if not success:
            return (
                f"[bold red]●[/bold red] "
                f"[red]{v_ed} {item}[/red] "
                f"[dim red](failed)[/dim red]"
            )
        return f"[bold]●[/bold] [dim]{v_ed} {item}[/dim]"

    def _has_narration(self) -> bool:
        """True if this iteration produced any visible response text."""
        return self.has_committed_blocks() or bool(self.trailing_partial().strip())

    def _task_list_lines(self) -> list[str]:
        visible = [t for t in self._tasks if t.get("status") != "deleted"]
        if not visible:
            return []
        lines: list[str] = []
        active = next((t for t in visible if t["status"] == "in_progress"), None)
        if active:
            lines.append(f"  [bold]✦ {escape(active['active_form'])}…[/bold]")
        elif all(t["status"] == "completed" for t in visible):
            lines.append("  [green]✦ All tasks complete[/green]")
        else:
            lines.append("  [dim]✦ Task list[/dim]")

        for t in visible:
            status = t["status"]
            subject = escape(t["subject"])
            blocked = t.get("blocked_by") or []
            blocked_suffix = f"  [dim](blocked by {','.join('#' + b for b in blocked)})[/dim]" if blocked else ""
            if status == "completed":
                lines.append(f"    [green]✓[/green] [dim strike]{subject}[/dim strike]")
            elif status == "in_progress":
                lines.append(f"    [bold]■ {subject}[/bold]{blocked_suffix}")
            else:
                lines.append(f"    [dim]☐ {subject}[/dim]{blocked_suffix}")
        return lines


class InlineUI:
    """Top-level UI controller — owns the Console, input session, and event loop."""

    def __init__(self, agent: Agent, workspace_dir: str, version: str) -> None:
        self.agent = agent
        self.workspace_dir = workspace_dir
        self.version = version
        self.console = Console(highlight=False, soft_wrap=False)

        self._context_sent: bool = False
        self._session_by_model: dict[str, dict] = {}
        self._session_start: float = time.monotonic()

        self._active_live: Optional[Live] = None
        self._current_renderer: Optional[IterationRenderer] = None
        # Last UsageEvent of the turn — used by the end-of-turn footer.
        self._latest_usage_event: Optional[UsageEvent] = None

        self._history = InMemoryHistory()
        # Swallow Enter on empty buffers so accidental taps don't redraw the prompt.
        kb = KeyBindings()

        @kb.add("enter")
        def _accept_or_swallow(event):
            buf = event.current_buffer
            if buf.text.strip():
                buf.validate_and_handle()

        self._prompt_session: PromptSession = PromptSession(
            history=self._history,
            multiline=False,
            mouse_support=False,
            enable_history_search=True,
            key_bindings=kb,
        )

        self.agent.confirm_callback = self._confirm_callback
        self.agent.question_callback = self._question_callback

    async def run(self) -> None:
        self._render_startup_header()
        try:
            while True:
                try:
                    message = await self._read_input()
                except (EOFError, KeyboardInterrupt):
                    self.console.print()
                    self._farewell()
                    return

                message = message.strip()
                if not message:
                    continue

                if not await self._handle_message(message):
                    self._farewell()
                    return
        finally:
            # Tear down subprocesses while the event loop is still alive —
            # GC-time cleanup after the loop closes makes asyncio complain.
            try:
                await self.agent.aclose()
            except Exception as e:
                logger.warning(f"Error during agent shutdown: {e}")

    async def _read_input(self) -> str:
        prompt_html = HTML("<ansicyan>❯ </ansicyan>")
        with patch_stdout(raw=True):
            return await self._prompt_session.prompt_async(prompt_html)

    def _farewell(self) -> None:
        self.console.print("[dim]Goodbye![/dim]\n")

    def _render_startup_header(self) -> None:
        model_info = self.agent.provider.get_model_info()
        model_id = model_info.get("model_id", "unknown")
        provider_name = self._get_provider_name()

        cwd = str(Path(self.workspace_dir).resolve())
        home = str(Path.home())
        if cwd.startswith(home):
            cwd = "~" + cwd[len(home):]

        self.console.print()
        self.console.print(f"[bold]🤖  Agent  v{self.version}[/bold]")
        self.console.print(f"    {escape(model_id)} · {escape(provider_name)}")
        self.console.print(f"    {escape(cwd)}")
        self.console.print(f"[dim]{'─' * 50}[/dim]")
        self.console.print()

    def _get_provider_name(self) -> str:
        name = type(self.agent.provider).__name__.lower()
        if "gemini" in name:
            return "Gemini API"
        if "anthropic" in name:
            return "Anthropic API"
        if "vertex" in name:
            return "Vertex AI"
        return "API"

    async def _handle_message(self, raw: str) -> bool:
        """Return False to exit the REPL."""
        lower = raw.lower()

        if lower in ("/exit", "/quit"):
            return False

        if lower == "/reset":
            self._reset_conversation()
            return True

        if lower == "/help":
            self._show_help()
            return True

        if lower == "/cost":
            self._show_cost()
            return True

        if lower == "/mcp" or lower.startswith("/mcp "):
            await self._handle_mcp_command(raw)
            return True

        full_message = raw
        if not self._context_sent:
            full_message = (
                get_directory_context(self.agent.workspace_dir)
                + "\n\n---\n\n"
                + raw
            )
            self._context_sent = True

        await self._run_turn(full_message)
        return True

    async def _run_turn(self, full_message: str) -> None:
        """Drive one user turn — multiple LLM iterations, one Live region each."""
        turn_start = time.monotonic()
        self._latest_usage_event = None

        renderer = IterationRenderer()
        self._current_renderer = renderer

        loop = asyncio.get_running_loop()
        previous_handler = signal.getsignal(signal.SIGINT)
        cancel_count = {"n": 0}
        drive_task: Optional[asyncio.Task] = None

        def _on_sigint(signum, frame):
            cancel_count["n"] += 1
            if cancel_count["n"] == 1 and drive_task is not None and not drive_task.done():
                loop.call_soon_threadsafe(drive_task.cancel)
            elif cancel_count["n"] >= 2:
                signal.signal(signal.SIGINT, previous_handler)
                raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _on_sigint)

        # Wrapped in a task so Ctrl+C cancels the agent without killing the REPL.
        async def _drive():
            nonlocal renderer
            live: Optional[Live] = None

            try:
                live = self._open_live(renderer)
                async for ev in self.agent.process_message(full_message):
                    if isinstance(ev, IterationEndEvent):
                        live = self._commit_iteration(renderer, live)
                        if ev.has_more:
                            renderer = IterationRenderer()
                            self._current_renderer = renderer
                            live = self._open_live(renderer)
                    else:
                        self._handle_event(ev, renderer)
            finally:
                if live is not None:
                    try:
                        live.stop()
                    except Exception:
                        pass
                self._active_live = None

        drive_task = loop.create_task(_drive())

        spinner_task = loop.create_task(self._tick_spinner())

        try:
            try:
                await drive_task
            except asyncio.CancelledError:
                if self._current_renderer is not None:
                    self._current_renderer.set_error("Interrupted")
                    self._flush_renderer_on_error(self._current_renderer)
            except Exception as e:
                logger.error(f"Agent error: {e}", exc_info=True)
                if self._current_renderer is not None:
                    self._current_renderer.set_error(str(e))
                    self._flush_renderer_on_error(self._current_renderer)
        finally:
            self._current_renderer = None
            spinner_task.cancel()
            try:
                await spinner_task
            except (asyncio.CancelledError, Exception):
                pass
            signal.signal(signal.SIGINT, previous_handler)

        self._print_turn_footer(turn_start)

    def _open_live(self, renderer: IterationRenderer) -> Live:
        """Start a transient Rich Live region rendering `renderer`."""
        region = Live(
            renderer,
            console=self.console,
            transient=True,
            refresh_per_second=8,
            vertical_overflow="ellipsis",
            auto_refresh=True,
        )
        region.start()
        self._active_live = region
        return region

    def _commit_iteration(
        self,
        renderer: IterationRenderer,
        live: Optional[Live],
    ) -> Optional[Live]:
        """Drain partial, stop Live, commit static block, add breathing room.

        Returns the new ``live`` reference (always None after committing).
        """
        tail = renderer.consume_trailing_partial()
        if tail.strip():
            self._print_response_block(renderer, tail)

        if live is not None:
            live.stop()
            self._active_live = None

        if renderer.has_visible_content():
            self.console.print(renderer.render_static())

        # Breathing room after every iteration that emitted something.
        if renderer.has_committed_blocks() or renderer.has_visible_content():
            self.console.print()

        return None

    def _print_turn_footer(self, turn_start: float) -> None:
        """Print the trailing usage + elapsed footer for one turn."""
        elapsed = time.monotonic() - turn_start
        footer_bits: list[str] = []
        if self._latest_usage_event is not None:
            usage_line = self._format_usage(self._latest_usage_event)
            if usage_line:
                footer_bits.append(f"[dim]  {usage_line}[/dim]")
        footer_bits.append(f"[dim]  · worked for {_fmt_elapsed(elapsed)}[/dim]")
        self.console.print(Text.from_markup("\n".join(footer_bits)))
        self.console.print()

    def _flush_renderer_on_error(self, renderer: IterationRenderer) -> None:
        """Commit a renderer to scrollback after a cancellation or exception."""
        tail = renderer.consume_trailing_partial()
        if tail.strip():
            self._print_response_block(renderer, tail)
        if renderer.has_visible_content():
            self.console.print(renderer.render_static())
            self.console.print()

    def _print_response_block(self, renderer: IterationRenderer, block: str) -> None:
        """Print one response block to scrollback as rendered markdown."""
        bullet = "●" if not renderer.has_committed_blocks() else " "
        self.console.print(_response_grid(bullet, _AgentMarkdown(block)))
        renderer.mark_block_committed()

    async def _tick_spinner(self) -> None:
        """Tick the spinner on whichever renderer is currently active."""
        try:
            while True:
                r = self._current_renderer
                if r is not None:
                    r.tick_spinner()
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            return

    def _handle_event(self, event, renderer: IterationRenderer) -> None:
        if isinstance(event, ThinkingEvent):
            renderer.add_thinking(event.text)
        elif isinstance(event, TextChunkEvent):
            for block in renderer.append_response_chunk(event.text):
                self._print_response_block(renderer, block)
        elif isinstance(event, ToolStartEvent):
            result = self._tool_category_and_item(event.tool_name, event.arguments)
            if result is not None:
                category, item = result
                renderer.add_tool(event.tool_id, category, item)
        elif isinstance(event, ToolProgressEvent):
            renderer.update_tool_progress(
                event.tool_id, event.progress, event.total, event.message,
            )
        elif isinstance(event, ToolEndEvent):
            renderer.complete_tool(event.tool_id, event.success)
        elif isinstance(event, TaskListEvent):
            renderer.set_tasks(event.tasks)
        elif isinstance(event, UsageEvent):
            mid = event.model_id or "unknown"
            if mid not in self._session_by_model:
                self._session_by_model[mid] = {
                    "input": 0, "output": 0,
                    "cache_read": 0, "cache_write": 0, "cost": 0.0,
                }
            m = self._session_by_model[mid]
            m["input"] += event.input_tokens
            m["output"] += event.output_tokens
            m["cache_read"] += event.cache_read_tokens
            m["cache_write"] += event.cache_write_tokens
            m["cost"] += event.total_cost
            self._latest_usage_event = event
        elif isinstance(event, ContextWarningEvent):
            pct_str = f"{round(event.pct)}%"
            if event.level == "critical":
                self.console.print(
                    f"[bold red]  ⚠ Context {pct_str} used — type 'reset' to continue[/bold red]"
                )
            else:
                self.console.print(f"[yellow]  ⚠ Context {pct_str} used[/yellow]")
        elif isinstance(event, ErrorEvent):
            renderer.set_error(event.message)

    async def _confirm_callback(
        self, tool_name: str, arguments: dict, confirmation
    ) -> bool:
        live = self._active_live

        # Snapshot Live height BEFORE stopping — we need that many blanks
        # before restarting, otherwise Live re-anchors over the prompt and
        # the user's answer.
        pad_lines = 0
        if live is not None and self._current_renderer is not None:
            try:
                rendered = self.console.render_lines(
                    self._current_renderer, self.console.options
                )
                pad_lines = max(0, len(rendered) - 1)
            except Exception:
                pad_lines = 8
            live.stop()

        try:
            self._print_confirmation_preview(tool_name, arguments, confirmation)
            answer = await self._ask_yes_no()
        finally:
            if live is not None:
                for _ in range(pad_lines):
                    self.console.print()
                live.start()

        return answer

    async def _question_callback(self, questions: list[dict]) -> dict[str, str]:
        """Block the agent on user input via questionary."""
        live = self._active_live
        pad_lines = 0
        if live is not None and self._current_renderer is not None:
            try:
                rendered = self.console.render_lines(
                    self._current_renderer, self.console.options
                )
                pad_lines = max(0, len(rendered) - 1)
            except Exception:
                pad_lines = 8
            live.stop()

        answers: dict[str, str] = {}
        try:
            for q in questions:
                self.console.print()
                # Pre-print the chip — questionary styles the whole message
                # with one class, so the cyan chip can't be styled inline.
                header = q.get("header") or ""
                if header:
                    self.console.print(
                        f"  [bold cyan][{escape(header)}][/bold cyan] "
                        f"[bold]{escape(q['question'])}[/bold]"
                    )
                else:
                    self.console.print(f"  [bold]{escape(q['question'])}[/bold]")

                choices = []
                for o in q["options"]:
                    label = o["label"]
                    desc = (o.get("description") or "").strip()
                    title = f"{label} — {desc}" if desc else label
                    preview = (o.get("preview") or "").strip() or None
                    choices.append(questionary.Choice(
                        title=title,
                        value=label,
                        description=preview,
                    ))

                # Empty message + qmark so the picker sits flush under the header.
                try:
                    if q.get("multiSelect"):
                        selected = await questionary.checkbox(
                            message="",
                            qmark="",
                            choices=choices,
                            style=_QUESTION_STYLE,
                            instruction="(space to toggle, enter to confirm)",
                            show_description=True,
                        ).ask_async()
                        answers[q["question"]] = ", ".join(selected or [])
                    else:
                        selected = await questionary.select(
                            message="",
                            qmark="",
                            choices=choices,
                            style=_QUESTION_STYLE,
                            instruction="(↑/↓ to navigate, enter to confirm)",
                            show_description=True,
                        ).ask_async()
                        answers[q["question"]] = selected or ""
                except (KeyboardInterrupt, EOFError):
                    answers[q["question"]] = ""
        finally:
            if live is not None:
                for _ in range(pad_lines):
                    self.console.print()
                live.start()

        return answers

    async def _ask_yes_no(self) -> bool:
        session: PromptSession = PromptSession()
        try:
            with patch_stdout(raw=True):
                response = await session.prompt_async(
                    HTML("<ansiyellow>  Approve? [Y/n]: </ansiyellow>")
                )
        except (EOFError, KeyboardInterrupt):
            return False
        response = response.strip().lower()
        return response in ("", "y", "yes")

    def _print_confirmation_preview(
        self, tool_name: str, arguments: dict, confirmation
    ) -> None:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception:
                arguments = {}

        self.console.print()
        if tool_name == "edit":
            path = arguments.get("file_path", "file")
            self.console.print(f"[yellow]  ┄ edit · {escape(path)}[/yellow]")
            self.console.print()
            old_text = getattr(confirmation, "original_content", None) or arguments.get("old_text", "")
            new_text = getattr(confirmation, "new_content", None) or arguments.get("new_text", "")
            for ln in old_text.split("\n")[:5]:
                if ln.strip():
                    self.console.print(f"[red]    - {escape(ln[:80])}[/red]")
            for ln in new_text.split("\n")[:5]:
                if ln.strip():
                    self.console.print(f"[green]    + {escape(ln[:80])}[/green]")

        elif tool_name == "run_shell_command":
            cmd = arguments.get("command", "")
            self.console.print(f"[yellow]  ┄ shell[/yellow]")
            self.console.print()
            self.console.print(f"    [bold]$ {escape(cmd)}[/bold]")

        elif tool_name == "write_file":
            path = arguments.get("file_path", "file")
            content = arguments.get("content", "")
            n_lines = len(content.splitlines())
            self.console.print(
                f"[yellow]  ┄ write · {escape(path)}  ({n_lines} lines)[/yellow]"
            )
            self.console.print()
            for ln in content.split("\n")[:5]:
                self.console.print(f"    {escape(ln)}")

        else:
            title = getattr(confirmation, "title", tool_name)
            self.console.print(f"[yellow]  ┄ {escape(str(title))}[/yellow]")
            desc = getattr(confirmation, "description", None)
            if desc:
                self.console.print(f"[dim]  {escape(str(desc))}[/dim]")

        self.console.print()

    def _reset_conversation(self) -> None:
        self.agent.history = []
        self._context_sent = False
        self._session_by_model = {}
        self._session_start = time.monotonic()
        self.console.print(
            "[dim]  ─ conversation reset ─────────────────────────[/dim]"
        )
        self.console.print()

    async def _handle_mcp_command(self, message: str) -> None:
        parts = message.split()
        sub = parts[1].lower() if len(parts) > 1 else ""
        arg = parts[2] if len(parts) > 2 else None

        if sub == "reload":
            self.console.print("[dim]  Reloading MCP servers…[/dim]")
            try:
                summary = await self.agent.reload_mcp()
            except Exception as e:
                self.console.print(f"[red]  Reload failed: {escape(str(e))}[/red]")
                return
            self.console.print(
                f"[dim]  Reloaded — "
                f"{summary['added']} added, "
                f"{summary['removed']} removed, "
                f"{summary['restarted']} restarted, "
                f"{summary['unchanged']} unchanged.[/dim]"
            )
            return

        if sub == "test":
            if not arg:
                self.console.print("[dim]  Usage: /mcp test <server>[/dim]")
                return
            self.console.print(f"[dim]  Probing '{escape(arg)}'…[/dim]")
            result = await self.agent.test_mcp(arg)
            if result.get("ok"):
                self.console.print(
                    f"[green]  ✓[/green] [bold]{escape(result['name'])}[/bold]  "
                    f"[dim]{result['transport']}  "
                    f"{result['tool_count']} tool(s)  "
                    f"{result['latency_ms']}ms[/dim]"
                )
            else:
                self.console.print(
                    f"[red]  ✗[/red] {escape(result.get('name', arg))}  "
                    f"[red]{escape(result.get('error', 'failed'))}[/red]"
                )
            return

        if sub in ("login", "logout"):
            if not arg:
                self.console.print(f"[dim]  Usage: /mcp {sub} <server>[/dim]")
                return
            action = self.agent.login_mcp if sub == "login" else self.agent.logout_mcp
            verb_ing = "Logging in to" if sub == "login" else "Logging out of"
            self.console.print(f"[dim]  {verb_ing} '{escape(arg)}'…[/dim]")
            result = await action(arg)
            if result.get("ok"):
                if sub == "login":
                    self.console.print(
                        f"[green]  ✓[/green] Logged in to "
                        f"[bold]{escape(arg)}[/bold]  "
                        f"[dim]({result.get('tool_count', 0)} tool(s))[/dim]"
                    )
                else:
                    removed = ", ".join(result.get("removed") or []) or "none"
                    self.console.print(
                        f"[green]  ✓[/green] Cleared credentials for "
                        f"[bold]{escape(arg)}[/bold]  [dim]({removed})[/dim]"
                    )
            else:
                self.console.print(
                    f"[red]  ✗ {escape(result.get('error', 'failed'))}[/red]"
                )
            return

        if sub:
            self.console.print(
                f"[red]  Unknown sub-command '/mcp {escape(sub)}'. "
                f"Try /mcp, /mcp reload, /mcp test <server>, "
                f"/mcp login <server>, /mcp logout <server>.[/red]"
            )
            return

        statuses = await self.agent.mcp_status()
        if not statuses:
            self.console.print("[dim]  No MCP servers configured.[/dim]")
            return

        self.console.print()
        self.console.print("[dim]  MCP servers:[/dim]")
        name_w = max(len(s["name"]) for s in statuses)
        for s in statuses:
            mark = "[green]●[/green]" if s["connected"] else "[red]○[/red]"
            padding = " " * (name_w - len(s["name"]))
            self.console.print(
                f"  {mark} [bold]{escape(s['name'])}[/bold]{padding}  "
                f"[dim]{s['transport']:6}  {s['tool_count']:3d} tool(s)[/dim]"
            )
        self.console.print()

    def _show_help(self) -> None:
        lines = [
            "",
            "[dim]  Commands:[/dim]",
            "[dim]  /exit, /quit             Exit[/dim]",
            "[dim]  /reset                   Clear conversation[/dim]",
            "[dim]  /help                    Show this help[/dim]",
            "[dim]  /cost                    Show session cost by model[/dim]",
            "[dim]  /mcp                     Show MCP server status[/dim]",
            "[dim]  /mcp reload              Reload mcp.json and restart servers[/dim]",
            "[dim]  /mcp test <server>       Probe a server (latency + tool count)[/dim]",
            "[dim]  /mcp login <server>      Re-authenticate an OAuth server[/dim]",
            "[dim]  /mcp logout <server>     Clear stored credentials[/dim]",
            "",
            "[dim]  Keyboard shortcuts:[/dim]",
            "[dim]  Ctrl+C    Interrupt agent (twice to exit)[/dim]",
            "[dim]  ↑ / ↓     Recall input history[/dim]",
            "[dim]  Ctrl+R    Search input history[/dim]",
            "",
        ]
        for line in lines:
            self.console.print(line)

    def _show_cost(self) -> None:
        total_cost = sum(m["cost"] for m in self._session_by_model.values())
        wall = time.monotonic() - self._session_start

        self.console.print(
            f"[dim]  Total cost:           [bold]${total_cost:.4f}[/bold][/dim]"
        )
        self.console.print(f"[dim]  Session duration:     {_fmt_duration(wall)}[/dim]")

        if self._session_by_model:
            self.console.print("[dim]  Usage by model:[/dim]")
            max_len = max(len(mid) for mid in self._session_by_model)
            for mid, m in self._session_by_model.items():
                parts = []
                if m["input"]:
                    parts.append(f"{_fmt_tokens(m['input'])} input")
                if m["output"]:
                    parts.append(f"{_fmt_tokens(m['output'])} output")
                if m["cache_read"]:
                    parts.append(f"{_fmt_tokens(m['cache_read'])} cache read")
                if m["cache_write"]:
                    parts.append(f"{_fmt_tokens(m['cache_write'])} cache write")
                tokens_str = ", ".join(parts)
                padding = " " * (max_len - len(mid))
                self.console.print(
                    f"[dim]    {mid}:{padding}  {tokens_str}  "
                    f"[bold](${m['cost']:.4f})[/bold][/dim]"
                )
        self.console.print()

    def _tool_category_and_item(
        self, tool_name: str, arguments: dict
    ) -> Optional[tuple[str, str]]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception:
                arguments = {}

        # Hidden — task tools render via the ✦ task-list block, ask_user_question
        # via its own picker.
        if tool_name in ("task_create", "task_update", "task_list", "task_get"):
            return None
        if tool_name == "ask_user_question":
            return None

        workspace = getattr(self.agent, "workspace_dir", "") or ""

        if tool_name == "read_file":
            return ("read", _shorten_path(
                arguments.get("file_path", "file"), workspace))
        if tool_name == "write_file":
            return ("write", _shorten_path(
                arguments.get("file_path", "file"), workspace))
        if tool_name == "edit":
            return ("edit", _shorten_path(
                arguments.get("file_path", "file"), workspace))
        if tool_name == "list_directory":
            return ("list", _shorten_path(
                arguments.get("path", "."), workspace))
        if tool_name == "list_code_definition_names":
            return ("scan", _shorten_path(
                arguments.get("path", "."), workspace))

        if tool_name == "glob":
            return ("search", _truncate(arguments.get("pattern", "*"), 60))
        if tool_name == "search_file_content":
            return ("search",
                    f'"{_truncate(arguments.get("pattern", ""), 50)}"')

        if tool_name == "run_shell_command":
            return ("shell",
                    f'$ {_truncate(arguments.get("command", ""), 60)}')
        if tool_name == "web_search":
            return ("web",
                    f'"{_truncate(arguments.get("query", ""), 50)}"')
        if tool_name == "fetch_url":
            return ("fetch", _truncate(
                _strip_proto(arguments.get("url", "")), 60))

        if tool_name == "codebase_investigator":
            return ("investigate",
                    _truncate(arguments.get("objective", ""), 60))
        if tool_name == "code_reviewer":
            target = arguments.get("target", "").strip()
            return ("review", target if target else "code")
        if tool_name == "deep_researcher":
            return ("research",
                    _truncate(arguments.get("query", ""), 60))

        # mcp__<server>__<tool> → "server: tool"
        if tool_name.startswith("mcp__"):
            parts = tool_name.split("__", 2)
            if len(parts) == 3:
                _, server, tool = parts
                return ("mcp", f"{server}: {tool}")
            return ("mcp", tool_name)

        desc = (
            arguments.get("objective")
            or arguments.get("query")
            or arguments.get("task")
            or arguments.get("goal")
            or arguments.get("request")
            or arguments.get("description")
            or tool_name.replace("_", " ")
        )
        return ("agent", _truncate(str(desc), 60))

    def _format_usage(self, event: UsageEvent) -> str:
        total_in = event.input_tokens + event.cache_read_tokens + event.cache_write_tokens
        if not total_in:
            return ""
        try:
            info = self.agent.provider.get_model_info()
            budget = info["context_window"] - info["max_output_tokens"]
            if budget > 0:
                pct = (total_in / budget) * 100
                pct_str = "<1%" if pct < 1 else f"{round(pct)}%"
                remaining = budget - total_in
                remaining_str = _fmt_tokens(max(0, remaining))
                return f"· {pct_str} ctx used · {remaining_str} left"
        except Exception:
            pass
        return ""
