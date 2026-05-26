"""Shared ignore rules for filesystem tree walks."""

from __future__ import annotations

from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path

import pathspec


# Matched against ``path.name`` so a single entry catches the dir at any depth.
IGNORE_DIRS: frozenset[str] = frozenset({
    # VCS
    ".git", ".hg", ".svn", ".bzr",
    # Python
    "__pycache__", ".venv", "venv", "env",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".nox",
    ".eggs",
    # Node / JS / TS
    "node_modules", ".next", ".nuxt", ".svelte-kit",
    ".turbo", ".parcel-cache", ".cache",
    # Build artefacts
    "dist", "build", "target", "out", "bin", "obj",
    ".gradle",
    # Coverage / test artefacts
    "coverage", ".coverage", "htmlcov", ".nyc_output",
    # Editors / IDEs
    ".idea", ".vscode", ".fleet", ".zed",
    # Misc
    "tmp", ".tmp", "temp",
})


IGNORE_FILE_PATTERNS: tuple[str, ...] = (
    # Compiled / object
    "*.pyc", "*.pyo", "*.pyd",
    "*.so", "*.dylib", "*.dll",
    "*.class", "*.jar",
    "*.o", "*.a", "*.obj",
    # Bundles / generated
    "*.min.js", "*.min.css", "*.bundle.js",
    # Lockfiles — usually noise unless the model explicitly asks
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "Cargo.lock", "poetry.lock", "uv.lock", "Pipfile.lock",
    "composer.lock", "Gemfile.lock",
    # Binary media
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.ico", "*.bmp",
    "*.pdf",
    "*.zip", "*.tar", "*.gz", "*.bz2", "*.xz", "*.7z",
    "*.mp4", "*.mp3", "*.mov", "*.wav", "*.flac", "*.avi",
    "*.sqlite", "*.sqlite3", "*.db",
    # OS junk
    ".DS_Store", "Thumbs.db",
)


# Hidden dirs not in this allow-list are skipped by ``should_ignore_dir``.
_ALLOWED_DOTFILES: frozenset[str] = frozenset({
    ".gitignore", ".gitattributes", ".gitmodules",
    ".env.example", ".env.sample",
    ".dockerignore",
    ".editorconfig",
    ".prettierrc", ".eslintrc", ".eslintrc.js", ".eslintrc.json",
    ".python-version", ".nvmrc", ".tool-versions",
    ".github", ".gitlab",
    ".claude", ".cursor",
})


def should_ignore_dir(name: str) -> bool:
    if name in IGNORE_DIRS:
        return True
    if name.startswith(".") and name not in _ALLOWED_DOTFILES:
        return True
    return False


def should_ignore_file(name: str) -> bool:
    return any(fnmatch(name, p) for p in IGNORE_FILE_PATTERNS)


@lru_cache(maxsize=16)
def gitignore_for(workspace: Path) -> pathspec.PathSpec:
    """Compiled .gitignore + .git/info/exclude matcher for ``workspace``."""
    patterns: list[str] = []
    for p in (workspace / ".gitignore", workspace / ".git" / "info" / "exclude"):
        try:
            if p.is_file():
                patterns.extend(p.read_text(encoding="utf-8").splitlines())
        except OSError:
            continue
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)


def is_ignored(path: Path, workspace: Path) -> bool:
    """Hardcoded ignores combined with workspace .gitignore. Use for post-filtering."""
    try:
        rel = path.relative_to(workspace)
    except ValueError:
        return False

    for part in rel.parts[:-1]:
        if should_ignore_dir(part):
            return True

    name = path.name
    if path.is_dir():
        if should_ignore_dir(name):
            return True
    else:
        if should_ignore_file(name):
            return True

    return gitignore_for(workspace).match_file(rel.as_posix())


def iter_files(
    root: Path,
    workspace: Path,
    *,
    no_ignore: bool = False,
    follow_symlinks: bool = False,
) -> list[Path]:
    """Walk ``root``, pruning ignored subtrees during descent."""
    import os

    out: list[Path] = []
    gi = None if no_ignore else gitignore_for(workspace)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
        d = Path(dirpath)

        if not no_ignore:
            # os.walk respects in-place mutation of dirnames to skip descent.
            dirnames[:] = [
                name for name in dirnames
                if not should_ignore_dir(name)
                and not gi.match_file(  # type: ignore[union-attr]
                    (d / name).relative_to(workspace).as_posix() + "/"
                )
            ]

        for fname in filenames:
            if not no_ignore:
                if should_ignore_file(fname):
                    continue
                rel = (d / fname).relative_to(workspace).as_posix()
                if gi.match_file(rel):  # type: ignore[union-attr]
                    continue
            out.append(d / fname)

    return out
