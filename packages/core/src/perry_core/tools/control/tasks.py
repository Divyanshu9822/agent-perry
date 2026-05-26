"""Session task management with stable IDs."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel

from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import (
    ToolKind,
    ToolResult,
    ToolError,
    ToolErrorType,
)


_STATUS_VALUES = ("pending", "in_progress", "completed", "deleted")


def _cycle_exists(blocked_by_map: Dict[str, set], start_id: str) -> bool:
    stack = list(blocked_by_map.get(start_id, set()))
    visited: set = set()
    while stack:
        cur = stack.pop()
        if cur == start_id:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(blocked_by_map.get(cur, set()))
    return False


def _check_deps(
    tasks_by_id: Dict[str, Dict[str, Any]],
    self_id: str,
    add_blocks: List[str],
    add_blocked_by: List[str],
) -> Optional[str]:
    for tid in add_blocks + add_blocked_by:
        target = tasks_by_id.get(tid)
        if target is None:
            return f"Referenced task '{tid}' does not exist."
        if target.get("status") == "deleted":
            return f"Referenced task '{tid}' is deleted."

    blocked_by_map = {
        tid: set(t["blocked_by"]) for tid, t in tasks_by_id.items()
    }
    blocked_by_map.setdefault(self_id, set()).update(add_blocked_by)
    for b in add_blocks:
        blocked_by_map.setdefault(b, set()).add(self_id)

    for tid in {self_id, *add_blocks, *add_blocked_by}:
        if _cycle_exists(blocked_by_map, tid):
            return f"Dependency cycle detected involving task '{tid}'."
    return None


def _reject(msg: str) -> ToolResult:
    return ToolResult(
        llm_content=f"Rejected: {msg}",
        return_display=f"❌ {msg}",
        error=ToolError(message=msg, type=ToolErrorType.INVALID_PARAMS),
    )


def _format_task_summary(t: Dict[str, Any]) -> str:
    bits = [f"#{t['id']} [{t['status']}] {t['subject']}"]
    if t.get("owner"):
        bits.append(f"owner={t['owner']}")
    if t.get("blocked_by"):
        bits.append(f"blockedBy={t['blocked_by']}")
    return " | ".join(bits)


class TaskCreateParams(BaseModel):
    subject: str
    description: str
    activeForm: Optional[str] = None
    owner: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    addBlocks: Optional[List[str]] = None
    addBlockedBy: Optional[List[str]] = None

    class Config:
        frozen = True


class TaskCreateInvocation(ToolInvocation[TaskCreateParams, ToolResult]):
    def __init__(self, params: TaskCreateParams, agent):
        super().__init__(params)
        self.agent = agent

    def get_description(self) -> str:
        return f"Create task: {self.params.subject}"

    async def execute(self) -> ToolResult:
        p = self.params
        add_blocks = list(p.addBlocks or [])
        add_blocked_by = list(p.addBlockedBy or [])

        store = self.agent.task_store
        new_id = store.peek_next_id()
        tasks_by_id = store.by_id()

        err = _check_deps(tasks_by_id, new_id, add_blocks, add_blocked_by)
        if err:
            return _reject(err)

        new_task = {
            "id": new_id,
            "subject": p.subject,
            "description": p.description,
            "active_form": p.activeForm or p.subject,
            "status": "pending",
            "owner": p.owner,
            "metadata": dict(p.metadata) if p.metadata else {},
            "blocks": add_blocks,
            "blocked_by": add_blocked_by,
        }

        store.append(new_task)
        for tid in add_blocks:
            tasks_by_id[tid]["blocked_by"].append(new_id)
        for tid in add_blocked_by:
            tasks_by_id[tid]["blocks"].append(new_id)

        store.commit_id()
        store.record_change()

        return ToolResult(
            llm_content=f"Created task #{new_id}: {p.subject}",
            return_display=f"+ #{new_id} {p.subject}",
        )


class TaskCreateTool(BaseDeclarativeTool[TaskCreateParams, ToolResult]):

    def __init__(self, agent):
        super().__init__(
            name="task_create",
            display_name="Create Task",
            description=(
                "Create a new task in the session task list. Status always "
                "starts as 'pending'. Returns the new task ID."
            ),
            kind=ToolKind.OTHER,
            parameter_schema={
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Imperative title."},
                    "description": {"type": "string", "description": "What needs to be done."},
                    "activeForm": {
                        "type": "string",
                        "description": "Present-continuous form for the spinner. Defaults to subject.",
                    },
                    "owner": {"type": "string"},
                    "metadata": {"type": "object", "additionalProperties": True},
                    "addBlocks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Task IDs that this task blocks.",
                    },
                    "addBlockedBy": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Task IDs that must complete before this one can start.",
                    },
                },
                "required": ["subject", "description"],
                "additionalProperties": False,
            },
            params_model=TaskCreateParams,
        )
        self.agent = agent

    def create_invocation(self, params: TaskCreateParams) -> TaskCreateInvocation:
        return TaskCreateInvocation(params, self.agent)


class TaskUpdateParams(BaseModel):
    taskId: str
    status: Optional[Literal["pending", "in_progress", "completed", "deleted"]] = None
    subject: Optional[str] = None
    description: Optional[str] = None
    activeForm: Optional[str] = None
    owner: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    addBlocks: Optional[List[str]] = None
    addBlockedBy: Optional[List[str]] = None

    class Config:
        frozen = True


class TaskUpdateInvocation(ToolInvocation[TaskUpdateParams, ToolResult]):
    def __init__(self, params: TaskUpdateParams, agent):
        super().__init__(params)
        self.agent = agent

    def get_description(self) -> str:
        if self.params.status == "in_progress":
            t = self.agent.task_store.get(self.params.taskId)
            if t:
                return t.get("active_form") or t.get("subject") or f"Update task #{self.params.taskId}"
        return f"Update task #{self.params.taskId}"

    async def execute(self) -> ToolResult:
        p = self.params
        store = self.agent.task_store
        tasks_by_id = store.by_id()
        task = tasks_by_id.get(p.taskId)
        if task is None:
            return _reject(f"Task '{p.taskId}' does not exist.")

        if task["status"] == "deleted":
            return _reject(f"Task '{p.taskId}' is deleted and cannot be modified.")

        new_status = p.status

        if new_status is not None and new_status != task["status"]:
            current = task["status"]

            if current == "completed" and new_status != "completed":
                return _reject(
                    f"Task '{p.taskId}' was completed and cannot be moved to '{new_status}'."
                )

            if new_status == "completed" and not store.has_seen_in_progress(p.taskId):
                return _reject(
                    f"Task '{p.taskId}' cannot go straight to 'completed' "
                    "without being 'in_progress' first."
                )

            if new_status == "in_progress":
                others = [
                    t for t in store.tasks
                    if t["status"] == "in_progress" and t["id"] != p.taskId
                ]
                if others:
                    names = [f"#{t['id']}" for t in others]
                    return _reject(
                        f"Only one task may be 'in_progress' at a time "
                        f"(already in_progress: {names})."
                    )
                unmet = [
                    bid for bid in task["blocked_by"]
                    if tasks_by_id.get(bid, {}).get("status") != "completed"
                ]
                if unmet:
                    return _reject(
                        f"Task '{p.taskId}' is blocked by uncompleted tasks: {unmet}."
                    )

        add_blocks = list(p.addBlocks or [])
        add_blocked_by = list(p.addBlockedBy or [])
        if add_blocks or add_blocked_by:
            err = _check_deps(tasks_by_id, p.taskId, add_blocks, add_blocked_by)
            if err:
                return _reject(err)

        if new_status is not None:
            task["status"] = new_status
            if new_status == "in_progress":
                store.mark_seen_in_progress(p.taskId)
        if p.subject is not None:
            task["subject"] = p.subject
        if p.description is not None:
            task["description"] = p.description
        if p.activeForm is not None:
            task["active_form"] = p.activeForm
        if p.owner is not None:
            task["owner"] = p.owner
        if p.metadata is not None:
            for k, v in p.metadata.items():
                if v is None:
                    task["metadata"].pop(k, None)
                else:
                    task["metadata"][k] = v
        for tid in add_blocks:
            if tid not in task["blocks"]:
                task["blocks"].append(tid)
            other = tasks_by_id[tid]
            if p.taskId not in other["blocked_by"]:
                other["blocked_by"].append(p.taskId)
        for tid in add_blocked_by:
            if tid not in task["blocked_by"]:
                task["blocked_by"].append(tid)
            other = tasks_by_id[tid]
            if p.taskId not in other["blocks"]:
                other["blocks"].append(p.taskId)

        store.record_change()

        return ToolResult(
            llm_content=f"Updated task #{p.taskId}: {_format_task_summary(task)}",
            return_display=_format_task_summary(task),
        )


class TaskUpdateTool(BaseDeclarativeTool[TaskUpdateParams, ToolResult]):

    def __init__(self, agent):
        super().__init__(
            name="task_update",
            display_name="Update Task",
            description=(
                "Update a task by ID. Set status to progress through "
                "pending → in_progress → completed (or to 'deleted' if "
                "created in error). Only one task may be in_progress at a time."
            ),
            kind=ToolKind.OTHER,
            parameter_schema={
                "type": "object",
                "properties": {
                    "taskId": {"type": "string"},
                    "status": {"type": "string", "enum": list(_STATUS_VALUES)},
                    "subject": {"type": "string"},
                    "description": {"type": "string"},
                    "activeForm": {"type": "string"},
                    "owner": {"type": "string"},
                    "metadata": {"type": "object", "additionalProperties": True},
                    "addBlocks": {"type": "array", "items": {"type": "string"}},
                    "addBlockedBy": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["taskId"],
                "additionalProperties": False,
            },
            params_model=TaskUpdateParams,
        )
        self.agent = agent

    def create_invocation(self, params: TaskUpdateParams) -> TaskUpdateInvocation:
        return TaskUpdateInvocation(params, self.agent)


class TaskListParams(BaseModel):
    class Config:
        frozen = True


class TaskListInvocation(ToolInvocation[TaskListParams, ToolResult]):
    def __init__(self, params: TaskListParams, agent):
        super().__init__(params)
        self.agent = agent

    def get_description(self) -> str:
        return "List tasks"

    async def execute(self) -> ToolResult:
        visible = [t for t in self.agent.task_store.tasks if t["status"] != "deleted"]
        if not visible:
            return ToolResult(llm_content="(no tasks)", return_display="(no tasks)")
        lines = [_format_task_summary(t) for t in visible]
        out = "\n".join(lines)
        return ToolResult(llm_content=out, return_display=out)


class TaskListTool(BaseDeclarativeTool[TaskListParams, ToolResult]):

    def __init__(self, agent):
        super().__init__(
            name="task_list",
            display_name="List Tasks",
            description=(
                "List all non-deleted tasks with id, status, subject, owner, "
                "and blockedBy. Use to check progress or find your next task."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            params_model=TaskListParams,
        )
        self.agent = agent

    def create_invocation(self, params: TaskListParams) -> TaskListInvocation:
        return TaskListInvocation(params, self.agent)


class TaskGetParams(BaseModel):
    taskId: str

    class Config:
        frozen = True


class TaskGetInvocation(ToolInvocation[TaskGetParams, ToolResult]):
    def __init__(self, params: TaskGetParams, agent):
        super().__init__(params)
        self.agent = agent

    def get_description(self) -> str:
        return f"Get task #{self.params.taskId}"

    async def execute(self) -> ToolResult:
        task = self.agent.task_store.get(self.params.taskId)
        if task is None:
            return _reject(f"Task '{self.params.taskId}' does not exist.")
        lines = [
            f"id: #{task['id']}",
            f"status: {task['status']}",
            f"subject: {task['subject']}",
            f"description: {task['description']}",
            f"active_form: {task['active_form']}",
        ]
        if task.get("owner"):
            lines.append(f"owner: {task['owner']}")
        if task.get("blocked_by"):
            lines.append(f"blocked_by: {task['blocked_by']}")
        if task.get("blocks"):
            lines.append(f"blocks: {task['blocks']}")
        if task.get("metadata"):
            lines.append(f"metadata: {task['metadata']}")
        out = "\n".join(lines)
        return ToolResult(llm_content=out, return_display=out)


class TaskGetTool(BaseDeclarativeTool[TaskGetParams, ToolResult]):

    def __init__(self, agent):
        super().__init__(
            name="task_get",
            display_name="Get Task",
            description="Fetch full details (description, metadata, dependencies) for one task by ID.",
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {"taskId": {"type": "string"}},
                "required": ["taskId"],
                "additionalProperties": False,
            },
            params_model=TaskGetParams,
        )
        self.agent = agent

    def create_invocation(self, params: TaskGetParams) -> TaskGetInvocation:
        return TaskGetInvocation(params, self.agent)
