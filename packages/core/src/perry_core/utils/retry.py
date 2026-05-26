"""Streaming-aware retry helper for provider calls."""

import asyncio
import logging
from typing import AsyncGenerator, Callable

from .errors import RetriableError

logger = logging.getLogger(__name__)


async def retry_stream(
    source_factory: Callable[[], AsyncGenerator],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    label: str = "provider stream",
) -> AsyncGenerator:
    """Retry an async-generator stream on `RetriableError`.

    Only retries when no chunks have been yielded yet on the current
    attempt — once partial output is visible to the consumer, mid-stream
    retry would corrupt their state, so the exception is re-raised.

    `source_factory` must return a fresh async generator each call.
    Honors `retry_after` on the exception; otherwise uses exponential
    backoff clamped at `max_delay`.
    """
    for attempt in range(1, max_attempts + 1):
        chunks_seen = False
        try:
            async for chunk in source_factory():
                chunks_seen = True
                yield chunk
            return
        except RetriableError as e:
            if chunks_seen or attempt == max_attempts:
                if attempt == max_attempts:
                    logger.error(
                        f"{label}: retriable error on final attempt "
                        f"{attempt}/{max_attempts}: {e}"
                    )
                raise
            delay = e.retry_after if e.retry_after else base_delay * (2 ** (attempt - 1))
            delay = min(delay, max_delay)
            logger.warning(
                f"{label}: retriable error on attempt {attempt}/{max_attempts}: {e}. "
                f"Retrying in {delay:.1f}s…"
            )
            await asyncio.sleep(delay)
