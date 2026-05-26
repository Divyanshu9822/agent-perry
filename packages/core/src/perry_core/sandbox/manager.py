"""Sandbox strategy resolution."""

from __future__ import annotations

import logging
import platform
from pathlib import Path
from typing import Optional

from .profile import SandboxProfile
from .strategy import (
    LinuxStrategy,
    MacOSStrategy,
    NoOpStrategy,
    SandboxStrategy,
)

logger = logging.getLogger(__name__)


class SandboxManager:
    """Resolves and applies the host-appropriate sandbox strategy."""

    _shared: Optional["SandboxManager"] = None

    def __init__(self, strategy: Optional[SandboxStrategy] = None) -> None:
        self._strategy = strategy or self._auto_detect()
        logger.info("SandboxManager using strategy: %s", self._strategy.name)

    @classmethod
    def shared(cls) -> "SandboxManager":
        """Return the process-wide singleton."""
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    @property
    def strategy_name(self) -> str:
        return self._strategy.name

    def wrap(
        self,
        argv: list[str],
        workspace: Path,
        profile: SandboxProfile,
    ) -> list[str]:
        """Wrap argv in the host sandbox."""
        return self._strategy.wrap(argv, workspace.resolve(), profile)

    @staticmethod
    def _auto_detect() -> SandboxStrategy:
        """Pick the best available strategy for the current OS."""
        system = platform.system()
        candidates: list[SandboxStrategy]

        if system == "Darwin":
            candidates = [MacOSStrategy(), NoOpStrategy()]
        elif system == "Linux":
            candidates = [LinuxStrategy(), NoOpStrategy()]
        else:
            logger.warning(
                "No native sandbox available for platform '%s' — falling back to NoOp",
                system,
            )
            candidates = [NoOpStrategy()]

        for strategy in candidates:
            if strategy.is_available():
                return strategy

        # NoOpStrategy is always available; this satisfies the type checker.
        return NoOpStrategy()
