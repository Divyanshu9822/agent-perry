"""Directory scanning for the code-intel parser."""

from pathlib import Path
from typing import List, Optional

from perry_core.tools.filesystem._ignores import iter_files


SUPPORTED_EXTENSIONS = {
    '.js', '.jsx', '.ts', '.tsx',
    '.py',
    '.rs',
    '.go',
    '.c', '.h', '.cpp', '.hpp',
    '.cs',
    '.rb',
    '.java',
    '.php',
    '.swift',
    '.kt',
}


def scan_directory(
    dir_path: Path,
    max_files: int = 50,
    ignored_patterns: Optional[List[str]] = None,  # kept for back-compat
    no_ignore: bool = False,
) -> List[Path]:
    """Return up to ``max_files`` supported source files under ``dir_path``."""
    files: List[Path] = []

    for file_path in iter_files(dir_path, dir_path, no_ignore=no_ignore):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        files.append(file_path)
        if len(files) >= max_files:
            break

    return sorted(files)


def get_extension(file_path: Path) -> str:
    """Return the lowercase file extension without the leading dot."""
    return file_path.suffix.lower().lstrip('.')
