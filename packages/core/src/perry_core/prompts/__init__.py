"""Bundled prompt loader; works under wheels, zipapps, and Nuitka builds."""

from importlib import resources


def load(name: str) -> str:
    """Load a bundled prompt by relative path, e.g. 'primary/system.md'."""
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")
