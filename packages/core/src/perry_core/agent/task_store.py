"""Session task list owner — encapsulates the state the task_* tools mutate."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class TaskItem(TypedDict, total=False):
    id: str
    subject: str
    description: str
    active_form: str
    status: str
    owner: Optional[str]
    metadata: Dict[str, Any]
    blocks: List[str]
    blocked_by: List[str]


class TaskStore:
    """Owns the session task list.

    The user-message flag drives when a system reminder gets injected;
    the event flag drives when a `TaskListEvent` is emitted. Both are
    set on opposite ends of the user-message ↔ task-tool cycle.
    """

    def __init__(self) -> None:
        self._tasks: List[TaskItem] = []
        self._next_id: int = 1
        self._seen_in_progress: set[str] = set()
        self._user_msg_pending: bool = False
        self._event_pending: bool = False

    @property
    def tasks(self) -> List[TaskItem]:
        return self._tasks

    def reset(self) -> None:
        """Drop all tasks and reset the lifecycle flags."""
        self._tasks = []
        self._next_id = 1
        self._seen_in_progress = set()
        self._user_msg_pending = False
        self._event_pending = False

    def has_active(self) -> bool:
        return any(t["status"] != "completed" for t in self._tasks)

    def should_remind_about_pending_tasks(self) -> bool:
        """True when a new user message should trigger a re-evaluation prompt."""
        return self.has_active() and self._user_msg_pending

    def note_user_message(self) -> None:
        """Record that a user message just arrived (post-reminder check)."""
        self._user_msg_pending = True

    def record_change(self) -> None:
        """Mark that a task tool just mutated the list."""
        self._user_msg_pending = False
        self._event_pending = True

    def pop_pending_event(self) -> bool:
        """Check and clear the event-pending flag in one call."""
        if not self._event_pending:
            return False
        self._event_pending = False
        return True

    def peek_next_id(self) -> str:
        """Look up the next id without advancing the counter."""
        return str(self._next_id)

    def commit_id(self) -> None:
        """Advance the id counter — call after a successful append()."""
        self._next_id += 1

    def append(self, task: TaskItem) -> None:
        self._tasks.append(task)

    def by_id(self) -> Dict[str, TaskItem]:
        return {t["id"]: t for t in self._tasks}

    def get(self, task_id: str) -> Optional[TaskItem]:
        return next((t for t in self._tasks if t["id"] == task_id), None)

    def mark_seen_in_progress(self, task_id: str) -> None:
        self._seen_in_progress.add(task_id)

    def has_seen_in_progress(self, task_id: str) -> bool:
        return task_id in self._seen_in_progress
