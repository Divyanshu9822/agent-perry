"""Perry — provider-agnostic AI coding agent CLI."""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("perry-cli")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0+dev"
