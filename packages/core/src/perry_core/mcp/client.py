"""McpClient — one long-lived session per configured server.

Transport contexts (stdio/http/sse) and ClientSession use anyio task
groups internally, and anyio's cancel scopes must be entered and exited
in the same asyncio task. The entire `async with transport: async with
session:` block runs inside a single runner task, signalled to shut
down via an asyncio.Event — straddling tasks would orphan subprocesses
on teardown.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from pydantic import AnyUrl

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .config import MCPServerConfig
from .errors import McpServerStartError, McpToolCallError
from .oauth import build_oauth_provider

logger = logging.getLogger(__name__)


def _make_stderr_pipe(server_name: str) -> tuple[Any, asyncio.Task]:
    """Open an OS pipe for child stderr and forward each line to the logger.

    The SDK forwards `errlog` to anyio's `open_process`, which needs a
    real OS file descriptor — a Python file-like adapter won't work.
    """
    read_fd, write_fd = os.pipe()
    write_file = os.fdopen(write_fd, "w", buffering=1)
    child_log = logging.getLogger(f"mcp.{server_name}.stderr")

    async def _drain() -> None:
        loop = asyncio.get_running_loop()
        with os.fdopen(read_fd, "r", buffering=1) as r:
            while True:
                # readline() blocks — keep it off the event loop.
                line = await loop.run_in_executor(None, r.readline)
                if not line:
                    return
                stripped = line.rstrip("\r\n")
                if stripped:
                    child_log.info(stripped)

    drain_task = asyncio.create_task(
        _drain(), name=f"mcp-stderr[{server_name}]"
    )
    return write_file, drain_task


class McpClient:
    """Long-lived MCP session managed by a background runner task."""

    # Reconnect backoff doubles each failed attempt, capped at 60s.
    _RECONNECT_BASE = 2.0
    _RECONNECT_CAP = 60.0

    # Defensive cap on pagination loops in case a server keeps returning
    # a cursor without advancing.
    _PAGINATION_MAX_PAGES = 100

    def __init__(self, cfg: MCPServerConfig) -> None:
        self.cfg = cfg
        self.degraded: bool = False
        self._session: ClientSession | None = None
        self._runner_task: asyncio.Task | None = None
        self._ready: asyncio.Event = asyncio.Event()
        self._shutdown: asyncio.Event = asyncio.Event()
        self._startup_error: BaseException | None = None

        self._reconnect_attempts: int = 0
        self._next_reconnect_at: float = 0.0

        self._oauth_callback_server: Any | None = None

    @property
    def name(self) -> str:
        return self.cfg.name

    async def _maybe_reconnect(self) -> bool:
        """Revive a degraded client if the backoff window has elapsed."""
        if self._session is not None and not self.degraded:
            return True

        loop = asyncio.get_running_loop()
        now = loop.time()
        if now < self._next_reconnect_at:
            return False

        await self.aclose()

        self.degraded = False
        self._ready = asyncio.Event()
        self._shutdown = asyncio.Event()
        self._startup_error = None

        try:
            await self.connect()
        except McpServerStartError as e:
            self._reconnect_attempts += 1
            delay = min(
                self._RECONNECT_CAP,
                self._RECONNECT_BASE * (2 ** (self._reconnect_attempts - 1)),
            )
            self._next_reconnect_at = loop.time() + delay
            logger.warning(
                f"MCP server '{self.name}' reconnect attempt "
                f"#{self._reconnect_attempts} failed: {e}. "
                f"Next attempt in {delay:.0f}s."
            )
            return False

        self._reconnect_attempts = 0
        self._next_reconnect_at = 0.0
        logger.info(f"MCP server '{self.name}' reconnected")
        return True

    async def connect(self) -> None:
        """Launch the runner task and wait for the session to initialise."""
        if self._runner_task is not None:
            return

        self._runner_task = asyncio.create_task(
            self._run(), name=f"mcp-runner[{self.name}]"
        )

        ready_wait = asyncio.create_task(self._ready.wait())
        try:
            done, pending = await asyncio.wait(
                {ready_wait, self._runner_task},
                return_when=asyncio.FIRST_COMPLETED,
                timeout=self.cfg.timeout,
            )
        finally:
            ready_wait.cancel()

        if self._ready.is_set():
            return

        self.degraded = True
        if self._startup_error is not None:
            raise McpServerStartError(self.name, self._startup_error)
        raise McpServerStartError(
            self.name, f"failed to initialize within {self.cfg.timeout}s"
        )

    async def _run(self) -> None:
        """Own the transport + session lifecycle until `_shutdown` fires."""
        stderr_write_file: Any = None
        stderr_drain: asyncio.Task | None = None
        try:
            if self.cfg.transport == "stdio":
                merged_env = {**os.environ, **self.cfg.env}
                params = StdioServerParameters(
                    command=self.cfg.command,
                    args=self.cfg.args,
                    env=merged_env,
                )
                stderr_write_file, stderr_drain = _make_stderr_pipe(self.name)
                transport_ctx = stdio_client(params, errlog=stderr_write_file)
            else:
                auth_provider = None
                if self.cfg.auth == "oauth":
                    auth_provider, oauth_callback_server = await build_oauth_provider(
                        self.name, self.cfg.url
                    )
                    self._oauth_callback_server = oauth_callback_server

                if self.cfg.transport == "sse":
                    transport_ctx = sse_client(
                        self.cfg.url,
                        headers=self.cfg.headers,
                        auth=auth_provider,
                    )
                else:
                    transport_ctx = streamablehttp_client(
                        self.cfg.url,
                        headers=self.cfg.headers,
                        auth=auth_provider,
                    )

            async with transport_ctx as streams:
                # streamablehttp_client yields a 3-tuple; stdio a 2-tuple.
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(
                        session.initialize(), timeout=self.cfg.timeout
                    )
                    self._session = session
                    self._ready.set()
                    # Park until aclose() fires; the contexts tear down
                    # on the way out in this same task.
                    await self._shutdown.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as e:
            self._startup_error = e
            logger.error(f"MCP server '{self.name}' runner exited: {e}")
        finally:
            self._session = None
            # Close the write end of the stderr pipe so the drain task
            # sees EOF and exits cleanly.
            if stderr_write_file is not None:
                try:
                    stderr_write_file.close()
                except Exception:
                    pass
            if stderr_drain is not None:
                try:
                    await asyncio.wait_for(stderr_drain, timeout=2.0)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    stderr_drain.cancel()
            if self._oauth_callback_server is not None:
                try:
                    await self._oauth_callback_server.stop()
                except Exception:
                    pass
                self._oauth_callback_server = None

    async def list_tools(self) -> list[Any]:
        """Return the server's tool catalog, paginating until exhausted."""
        if self._session is None:
            raise McpServerStartError(self.name, "not connected")
        out: list[Any] = []
        cursor: str | None = None
        try:
            for _ in range(self._PAGINATION_MAX_PAGES):
                result = await asyncio.wait_for(
                    self._session.list_tools(cursor=cursor),
                    timeout=self.cfg.timeout,
                )
                out.extend(result.tools)
                cursor = getattr(result, "nextCursor", None)
                if not cursor:
                    break
            else:
                logger.warning(
                    f"MCP server '{self.name}': list_tools hit the "
                    f"{self._PAGINATION_MAX_PAGES}-page safety cap"
                )
        except Exception as e:
            self.degraded = True
            raise McpServerStartError(self.name, e) from e
        return out

    async def list_resources(self) -> list[Any]:
        """Return the server's resource catalog, paginating until exhausted."""
        if self._session is None:
            raise McpServerStartError(self.name, "not connected")
        out: list[Any] = []
        cursor: str | None = None
        try:
            for _ in range(self._PAGINATION_MAX_PAGES):
                result = await asyncio.wait_for(
                    self._session.list_resources(cursor=cursor),
                    timeout=self.cfg.timeout,
                )
                out.extend(result.resources)
                cursor = getattr(result, "nextCursor", None)
                if not cursor:
                    break
            else:
                logger.warning(
                    f"MCP server '{self.name}': list_resources hit the "
                    f"{self._PAGINATION_MAX_PAGES}-page safety cap"
                )
        except Exception as e:
            logger.debug(f"MCP server '{self.name}' list_resources failed: {e}")
            return []
        return out

    async def read_resource(self, uri: str) -> Any:
        if self._session is None:
            raise McpToolCallError(self.name, "read_resource", "not connected")
        try:
            return await asyncio.wait_for(
                self._session.read_resource(AnyUrl(uri)),
                timeout=self.cfg.timeout,
            )
        except asyncio.TimeoutError as e:
            raise McpToolCallError(
                self.name, "read_resource",
                f"timed out after {self.cfg.timeout}s",
            ) from e
        except Exception as e:
            raise McpToolCallError(self.name, "read_resource", e) from e

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        progress_callback: Any | None = None,
    ) -> Any:
        """Invoke a tool, returning the SDK's CallToolResult.

        Raises McpToolCallError on transport or timeout failure. A
        result with `isError == True` is returned normally — the
        wrapper maps it to a ToolResult.
        """
        if self.degraded or self._session is None:
            healthy = await self._maybe_reconnect()
            if not healthy:
                raise McpToolCallError(
                    self.name, tool_name,
                    "server is unavailable (waiting for reconnect window)",
                )
        try:
            return await asyncio.wait_for(
                self._session.call_tool(
                    tool_name, arguments, progress_callback=progress_callback,
                ),
                timeout=self.cfg.timeout,
            )
        except asyncio.TimeoutError as e:
            raise McpToolCallError(
                self.name, tool_name, f"timed out after {self.cfg.timeout}s"
            ) from e
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Most SDK exceptions here mean the session is no longer
            # usable — mark degraded so the next call triggers reconnect.
            self.degraded = True
            raise McpToolCallError(self.name, tool_name, e) from e

    async def aclose(self) -> None:
        """Signal the runner to exit and wait for it. Idempotent."""
        if self._runner_task is None:
            return
        runner, self._runner_task = self._runner_task, None
        self._shutdown.set()
        try:
            await asyncio.wait_for(runner, timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning(f"MCP server '{self.name}' did not exit cleanly — cancelling")
            runner.cancel()
            try:
                await runner
            except (asyncio.CancelledError, Exception):
                pass
        except Exception as e:
            logger.warning(f"Error closing MCP server '{self.name}': {e}")
        # Yield once so the subprocess transport's connection_lost
        # callbacks fire before the event loop is closed.
        await asyncio.sleep(0)
        logger.info(f"MCP server '{self.name}' closed")
