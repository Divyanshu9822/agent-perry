"""Core types and interfaces for the tool system."""

from enum import Enum
from typing import Literal, Optional, Dict, Any, Union, List
from pydantic import BaseModel, Field


class ToolKind(str, Enum):
    READ = "read"
    EDIT = "edit"
    DELETE = "delete"
    MOVE = "move"
    SEARCH = "search"
    EXECUTE = "execute"
    THINK = "think"
    FETCH = "fetch"
    OTHER = "other"


# Side-effecting kinds.
MUTATOR_KINDS = [
    ToolKind.EDIT,
    ToolKind.DELETE,
    ToolKind.MOVE,
    ToolKind.EXECUTE,
]


class ToolErrorType(str, Enum):
    INVALID_PARAMS = "invalid_params"
    FILE_NOT_FOUND = "file_not_found"
    PERMISSION_DENIED = "permission_denied"
    EXECUTION_FAILED = "execution_failed"
    UNKNOWN = "unknown"


class ToolError(BaseModel):
    message: str
    type: ToolErrorType = ToolErrorType.UNKNOWN


class ToolLocation(BaseModel):
    path: str
    line: Optional[int] = None


class ToolResult(BaseModel):
    """Tool execution result; separates LLM-history content from user display."""
    llm_content: Union[str, List[Dict[str, Any]]]
    return_display: Union[str, Dict[str, Any]]
    error: Optional[ToolError] = None

    class Config:
        arbitrary_types_allowed = True


class _ConfirmationBase(BaseModel):
    """Shared header for every confirmation variant."""
    title: str
    description: Optional[str] = None
    requires_approval: bool = True

    class Config:
        arbitrary_types_allowed = True


class EditConfirmation(_ConfirmationBase):
    """File-mutation confirmation — shows a diff of the proposed change."""
    type: Literal["edit"] = "edit"
    file_path: str
    file_diff: Optional[str] = None
    original_content: Optional[str] = None
    new_content: Optional[str] = None


class ShellConfirmation(_ConfirmationBase):
    """Shell-command confirmation — surfaces the exact command to run."""
    type: Literal["exec"] = "exec"
    command: str


class InfoConfirmation(_ConfirmationBase):
    """Lowest-friction confirmation — no preview beyond title/description."""
    type: Literal["info"] = "info"


ToolConfirmationDetails = Union[
    EditConfirmation, ShellConfirmation, InfoConfirmation,
]


class FunctionDeclaration(BaseModel):
    """Tool schema in the shape the LLM expects."""
    name: str
    description: str
    parameters_schema: Dict[str, Any] = Field(alias="parametersJsonSchema")

    class Config:
        populate_by_name = True
