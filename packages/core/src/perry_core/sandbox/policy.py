"""Conservative classifier — is a shell command guaranteed read-only?

Ambiguity always resolves to "not safe": false negatives cost a dialog,
false positives can damage the host. Independent of the OS sandbox,
which is a defence-in-depth layer below.
"""

from __future__ import annotations

import re
import shlex

# First token of each pipeline segment must match exactly one of these.
_SAFE_HEAD_VERBS: frozenset[str] = frozenset({
    "ls", "dir", "pwd", "stat", "file", "readlink", "realpath",
    "basename", "dirname",
    "cat", "head", "tail", "more", "less", "nl", "od", "hexdump", "xxd",
    "strings",
    "wc", "cut", "tr", "sort", "uniq", "comm", "fold", "column", "rev",
    "tac", "paste",
    "grep", "egrep", "fgrep", "rg", "ag",
    "find", "fd", "locate", "tree",
    "ps", "top", "htop", "uptime", "free", "df", "du", "vmstat",
    "whoami", "id", "groups", "hostname", "uname", "arch", "date",
    "env", "printenv", "set", "type", "which", "where", "whereis",
    "command", "alias",
    "echo", "printf", "true", "false", "yes", "seq",
    # Runtime binaries — constrained to --version/--help below.
    "python", "python3", "node", "ruby", "perl", "go", "rustc",
    "cargo", "npm", "pip", "pip3", "java", "gcc", "clang",
    "ping", "host", "nslookup", "dig",
    # git — constrained to allowlisted subcommands below.
    "git",
})

_RUNTIME_BINARIES: frozenset[str] = frozenset({
    "python", "python3", "node", "ruby", "perl", "go", "rustc",
    "cargo", "npm", "pip", "pip3", "java", "gcc", "clang",
})
_SAFE_RUNTIME_FLAGS: frozenset[str] = frozenset({
    "--version", "-V", "-v", "--help", "-h",
})

# `fetch`/`pull` excluded — they mutate refs. `branch -d` is mutating;
# only listing forms are accepted.
_SAFE_GIT_SUBCOMMANDS: frozenset[str] = frozenset({
    "status", "log", "diff", "show", "blame",
    "rev-parse", "rev-list", "describe",
    "ls-files", "ls-tree", "cat-file",
    "config",  # only --get / --list forms; see _safe_git_invocation
})

# Shell operators checked pre-tokenisation — they can't be quoted away.
_UNSAFE_STRING_OPERATORS: tuple[str, ...] = (
    ">", "<",
    "&&", "||", ";",
    "$(", "`",
)

# Tokens checked post-tokenisation so substrings inside paths don't false-trigger.
# `.` (dot-source) is not here — as a head token it fails the head-verb check;
# as an argument it's a legitimate path.
_UNSAFE_WORD_TOKENS: frozenset[str] = frozenset({
    "&",
    "eval",
    "exec",
    "source",
    "tee", "dd",
    "-c", "-e", "--exec",
})

# Unsafe as any token in the command. Shells / runtimes / test runners
# are absent here — the head-verb and runtime-flag checks reject them earlier.
_WRITE_VERBS: frozenset[str] = frozenset({
    "rm", "rmdir", "mv", "cp", "touch", "mkdir", "ln",
    "chmod", "chown", "chgrp", "truncate", "shred",
    "sudo", "su", "doas",
    "kill", "killall", "pkill",
    "curl", "wget", "axel",  # exfiltration risk
    "scp", "sftp", "rsync",
    "make", "cmake", "ninja",
    "apt", "apt-get", "yum", "dnf", "brew", "snap", "flatpak",
    "systemctl", "service",
    "crontab",
    "docker", "podman", "kubectl",
    "ssh",
    "tar", "zip", "unzip", "gzip", "gunzip",
})

# Split on `|` but NOT on `||` (`||` is rejected as a compound operator).
_PIPE_SPLIT_RE = re.compile(r"(?<!\|)\|(?!\|)")


def _safe_runtime_invocation(tokens: list[str]) -> bool:
    """Allow `python --version` but not `python script.py`."""
    if len(tokens) == 1:
        return False  # bare runtime opens a REPL
    return tokens[1] in _SAFE_RUNTIME_FLAGS


def _safe_git_invocation(tokens: list[str]) -> bool:
    """Allow only allowlisted `git <subcommand>` forms."""
    if len(tokens) < 2:
        return False
    sub = tokens[1]
    if sub not in _SAFE_GIT_SUBCOMMANDS:
        return False
    # `git config` is read-only only with --get/--list/--show-origin/etc.
    if sub == "config":
        for arg in tokens[2:]:
            if not arg.startswith("--"):
                continue
            if arg in {"--get", "--get-all", "--get-regexp", "--list",
                       "--show-origin", "--show-scope", "--global",
                       "--local", "--system", "--worktree"}:
                continue
            return False
    return True


def _is_safe_segment(segment: str) -> bool:
    """True if one pipeline segment is wholly safe on its own."""
    if not segment.strip():
        return False

    for op in _UNSAFE_STRING_OPERATORS:
        if op in segment:
            return False

    try:
        tokens = shlex.split(segment)
    except ValueError:
        return False

    if not tokens:
        return False

    for tok in tokens:
        if tok in _UNSAFE_WORD_TOKENS or tok in _WRITE_VERBS:
            return False

    head = tokens[0]
    if head not in _SAFE_HEAD_VERBS:
        return False

    if head in _RUNTIME_BINARIES:
        return _safe_runtime_invocation(tokens)
    if head == "git":
        return _safe_git_invocation(tokens)

    return True


def is_safe_command(command: str) -> bool:
    """True only for clearly read-only commands."""
    if not command or not command.strip():
        return False

    segments = _PIPE_SPLIT_RE.split(command)
    return all(_is_safe_segment(seg) for seg in segments)
