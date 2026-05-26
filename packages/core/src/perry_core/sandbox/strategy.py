"""Platform-specific sandbox strategies."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from .profile import SandboxProfile

logger = logging.getLogger(__name__)

# Source-controlled .sb templates (with {{WORKSPACE}} placeholders).
_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"

# Rendered profiles live in temp — keeps them out of the source tree so
# they can't be committed accidentally and per-workspace renders don't collide.
_RENDERED_DIR = Path(tempfile.gettempdir()) / "perry-sandbox-profiles"


class SandboxStrategy(ABC):
    """Translates a shell invocation into a sandboxed argv list."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier for logging."""

    @abstractmethod
    def is_available(self) -> bool:
        """True if the host supports this strategy."""

    @abstractmethod
    def wrap(
        self,
        argv: list[str],
        workspace: Path,
        profile: SandboxProfile,
    ) -> list[str]:
        """Return an argv list that runs `argv` inside the sandbox."""


class MacOSStrategy(SandboxStrategy):
    """sandbox-exec (Apple Seatbelt)."""

    name = "macos-seatbelt"

    _PROFILE_FILES = {
        SandboxProfile.READ_ONLY: _PROFILES_DIR / "read_only.sb",
        SandboxProfile.WORKSPACE_WRITE: _PROFILES_DIR / "workspace_write.sb",
    }

    def is_available(self) -> bool:
        return shutil.which("sandbox-exec") is not None

    def wrap(
        self,
        argv: list[str],
        workspace: Path,
        profile: SandboxProfile,
    ) -> list[str]:
        profile_path = self._materialize_profile(workspace, profile)
        return ["sandbox-exec", "-f", str(profile_path), *argv]

    def _materialize_profile(self, workspace: Path, profile: SandboxProfile) -> Path:
        """Return a profile file path with {{WORKSPACE}} substituted."""
        src = self._PROFILE_FILES[profile]
        template = src.read_text(encoding="utf-8")

        if "{{WORKSPACE}}" not in template:
            return src

        rendered = template.replace("{{WORKSPACE}}", str(workspace))

        _RENDERED_DIR.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(str(workspace).encode("utf-8")).hexdigest()[:16]
        out = _RENDERED_DIR / f"{profile.value}_{digest}.sb"
        out.write_text(rendered, encoding="utf-8")
        return out


class LinuxStrategy(SandboxStrategy):
    """bubblewrap-based filesystem namespace isolation."""

    name = "linux-bubblewrap"

    def is_available(self) -> bool:
        return shutil.which("bwrap") is not None

    def wrap(
        self,
        argv: list[str],
        workspace: Path,
        profile: SandboxProfile,
    ) -> list[str]:
        bwrap_args = [
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
        ]

        if profile == SandboxProfile.WORKSPACE_WRITE:
            # Re-bind workspace read-write over the read-only root.
            bwrap_args += ["--bind", str(workspace), str(workspace)]
        else:
            bwrap_args += ["--ro-bind", str(workspace), str(workspace)]

        bwrap_args += ["--die-with-parent", "--"]
        return bwrap_args + argv


class NoOpStrategy(SandboxStrategy):
    """Fallback when no native sandbox is available; runs unsandboxed with a warning."""

    name = "no-op"

    def is_available(self) -> bool:
        return True

    def wrap(
        self,
        argv: list[str],
        workspace: Path,
        profile: SandboxProfile,
    ) -> list[str]:
        logger.warning(
            "Running shell command WITHOUT sandbox — host has no supported "
            "sandbox runtime. Workspace=%s profile=%s",
            workspace, profile.value,
        )
        return list(argv)
