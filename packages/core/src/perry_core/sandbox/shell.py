"""Persistent sandboxed bash session."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .manager import SandboxManager
from .profile import SandboxProfile

logger = logging.getLogger(__name__)


# Per-stream caps — head + tail kept, middle dropped with a marker so a
# runaway `cat large.log` can't fill chat history.
_HEAD_CAP_CHARS = 8000
_TAIL_CAP_CHARS = 8000


@dataclass
class ShellResult:
    """Output of a single shell command."""
    stdout: str
    stderr: str
    exit_code: int


def _assemble_output(
    head: list[str],
    tail: "deque[str]",
    dropped_chars: int,
) -> str:
    """Join head + tail with a truncation marker when needed."""
    head_s = "".join(head)
    tail_s = "".join(tail)
    if dropped_chars <= 0:
        return head_s + tail_s
    marker = (
        f"\n... [{dropped_chars} chars of output truncated — head/tail "
        f"shown] ...\n"
    )
    return head_s + marker + tail_s


class SandboxedShell:
    """Long-running bash process wrapped in the host sandbox."""

    # Hard ceiling per command — guards against a runaway watch-mode or REPL.
    DEFAULT_TIMEOUT_SECONDS: float = 120.0

    def __init__(
        self,
        workspace: Path,
        profile: SandboxProfile,
        manager: Optional[SandboxManager] = None,
    ) -> None:
        self._workspace = Path(workspace).resolve()
        self._profile = profile
        self._manager = manager or SandboxManager.shared()
        self._process: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()

    @property
    def profile(self) -> SandboxProfile:
        return self._profile

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self) -> None:
        """Spawn the sandboxed bash process. Idempotent."""
        if self.is_running:
            return

        # --norc/--noprofile: ignore user dotfiles for a predictable shell.
        # -i is intentionally omitted — no interactive job control or readline.
        bash_argv = ["bash", "--norc", "--noprofile"]
        argv = self._manager.wrap(bash_argv, self._workspace, self._profile)

        logger.info(
            "Starting SandboxedShell: profile=%s strategy=%s workspace=%s",
            self._profile.value, self._manager.strategy_name, self._workspace,
        )

        self._process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._workspace),
            env=self._build_env(),
        )

    async def close(self) -> None:
        """Close the shell politely; kill if it lingers."""
        if not self.is_running:
            self._process = None
            return

        proc = self._process
        assert proc is not None
        try:
            if proc.stdin and not proc.stdin.is_closing():
                proc.stdin.write(b"exit\n")
                await proc.stdin.drain()
                proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass

        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning("SandboxedShell did not exit cleanly — killing")
            proc.kill()
            await proc.wait()

        self._process = None

    async def run(
        self,
        command: str,
        timeout: Optional[float] = None,
    ) -> ShellResult:
        """Execute a single command. Concurrent callers are serialised."""
        timeout = timeout if timeout is not None else self.DEFAULT_TIMEOUT_SECONDS

        async with self._lock:
            if not self.is_running:
                await self.start()
            assert self._process is not None and self._process.stdin is not None

            sentinel = f"__PERRY_DONE_{secrets.token_hex(8)}__"
            # Echo sentinel+exit-code on both streams so each command's
            # output boundary is unambiguous.
            payload = (
                f"{command}\n"
                f"__rc=$?\n"
                f"echo {sentinel}$__rc\n"
                f"echo {sentinel}$__rc 1>&2\n"
            )

            try:
                self._process.stdin.write(payload.encode("utf-8"))
                await self._process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise RuntimeError(f"Shell stdin closed unexpectedly: {exc}") from exc

            try:
                stdout, exit_code = await asyncio.wait_for(
                    self._read_until_sentinel(self._process.stdout, sentinel),
                    timeout=timeout,
                )
                stderr, _ = await asyncio.wait_for(
                    self._read_until_sentinel(self._process.stderr, sentinel),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.error("Shell command timed out after %.1fs: %s", timeout, command)
                await self._kill_and_restart()
                raise

            return ShellResult(stdout=stdout, stderr=stderr, exit_code=exit_code)

    @staticmethod
    async def _read_until_sentinel(
        stream: Optional[asyncio.StreamReader],
        sentinel: str,
    ) -> tuple[str, int]:
        """Read until "<sentinel><exit_code>"; bounded by head+tail caps."""
        if stream is None:
            return "", -1

        sentinel_bytes = sentinel.encode("utf-8")

        head: list[str] = []
        head_chars = 0
        tail: deque[str] = deque()
        tail_chars = 0
        dropped_chars = 0

        while True:
            line = await stream.readline()
            if not line:
                return _assemble_output(head, tail, dropped_chars), -1

            if sentinel_bytes in line:
                suffix = line.decode("utf-8", errors="replace").split(sentinel, 1)[1]
                try:
                    rc = int(suffix.strip())
                except ValueError:
                    rc = -1
                if dropped_chars:
                    logger.info(
                        "Shell output truncated: dropped %d chars (head=%d, "
                        "tail=%d retained).", dropped_chars, head_chars, tail_chars,
                    )
                return _assemble_output(head, tail, dropped_chars), rc

            decoded = line.decode("utf-8", errors="replace")

            if head_chars + len(decoded) <= _HEAD_CAP_CHARS:
                head.append(decoded)
                head_chars += len(decoded)
                continue

            tail.append(decoded)
            tail_chars += len(decoded)
            while tail_chars > _TAIL_CAP_CHARS and tail:
                popped = tail.popleft()
                tail_chars -= len(popped)
                dropped_chars += len(popped)

    async def _kill_and_restart(self) -> None:
        """Kill the current bash and clear state; caller must restart."""
        if self._process is not None and self._process.returncode is None:
            self._process.kill()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
        self._process = None

    def _build_env(self) -> dict[str, str]:
        """Sanitised environment for the sandboxed shell."""
        env = os.environ.copy()
        # Clean prompt so it doesn't bleed into command output.
        env["PS1"] = ""
        env["PS2"] = ""
        env["HISTFILE"] = "/dev/null"
        # Make tools behave headlessly.
        env["TERM"] = env.get("TERM", "dumb")
        env["NO_COLOR"] = "1"
        return env
