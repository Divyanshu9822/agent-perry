"""Bounded async fan-out used by the agent loops."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


# Peak memory and disk I/O scale with this — raise for network-heavy
# tool sets, lower for disk-heavy ones.
DEFAULT_PARALLEL_TOOL_CAP: int = 8


async def bounded_gather(
    items: List[T],
    runner: Callable[[T], Awaitable[R]],
    *,
    max_parallel: int = DEFAULT_PARALLEL_TOOL_CAP,
) -> list:
    """Run ``runner(item)`` for every item with at most ``max_parallel`` in flight.

    Returns the gathered results (with ``return_exceptions=True`` — callers
    must filter out ``BaseException`` instances).
    """
    sem = asyncio.Semaphore(max_parallel)

    async def _bounded(item: T) -> R:
        async with sem:
            return await runner(item)

    return await asyncio.gather(
        *[_bounded(item) for item in items],
        return_exceptions=True,
    )
