"""Streaming markdown block splitter."""

from __future__ import annotations


class StreamingMarkdownBuffer:
    """Splits a stream of markdown chunks into completed blocks."""

    __slots__ = ("_buf",)

    def __init__(self) -> None:
        self._buf: str = ""

    def feed(self, chunk: str) -> list[str]:
        """Append a chunk; return any newly-completed blocks in order."""
        if chunk:
            self._buf += chunk
        completed: list[str] = []
        while True:
            self._consume_leading_blanks()
            extracted = self._try_extract()
            if extracted is None:
                break
            block, remaining = extracted
            self._buf = remaining
            if block:
                completed.append(block)
        return completed

    def partial(self) -> str:
        """Return the trailing unfinished block without consuming it."""
        return self._buf

    def flush(self) -> str:
        """Drain and return the trailing partial. Buffer becomes empty."""
        rest = self._buf
        self._buf = ""
        return rest.rstrip("\n")

    def _consume_leading_blanks(self) -> None:
        """Strip complete leading blank lines from the buffer."""
        while True:
            nl = self._buf.find("\n")
            if nl == -1:
                return
            if self._buf[:nl].strip() == "":
                self._buf = self._buf[nl + 1:]
            else:
                return

    def _try_extract(self) -> tuple[str, str] | None:
        """Extract the leftmost completed block. Returns None if no boundary yet."""
        buf = self._buf
        n = len(buf)
        if n == 0:
            return None

        in_fence = False
        fence_marker: str = ""
        pos = 0
        block_end: int | None = None

        while pos < n:
            nl = buf.find("\n", pos)
            if nl == -1:
                # Incomplete final line — can't decide a boundary yet.
                break

            line = buf[pos:nl]
            stripped = line.strip()

            if not in_fence:
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    in_fence = True
                    fence_marker = stripped[:3]
                elif stripped == "":
                    block_end = pos
                    break
            else:
                # Fence close must match the opening marker family.
                if stripped.startswith(fence_marker):
                    in_fence = False
                    fence_marker = ""

            pos = nl + 1

        if block_end is None:
            return None

        block = buf[:block_end].rstrip("\n")

        # Consume only *complete* trailing blank lines so we don't eat
        # input we haven't fully received yet.
        next_start = block_end + 1
        while next_start < n:
            next_nl = buf.find("\n", next_start)
            if next_nl == -1:
                break
            if buf[next_start:next_nl].strip() == "":
                next_start = next_nl + 1
            else:
                break

        return block, buf[next_start:]
