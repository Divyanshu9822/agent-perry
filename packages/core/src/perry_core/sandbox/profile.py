"""Sandbox policy declarations."""

from enum import Enum


class SandboxProfile(str, Enum):
    """Filesystem write policy enforced by the sandbox."""

    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
