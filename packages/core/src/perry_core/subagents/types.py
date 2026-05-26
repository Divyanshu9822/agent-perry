"""Sub-agent core types."""

from typing import Dict, Any, Optional, List, Callable
from pydantic import BaseModel, Field
from enum import Enum


class AgentTerminateMode(str, Enum):
    GOAL = "goal"
    MAX_TURNS = "max_turns"
    TIMEOUT = "timeout"
    ERROR = "error"
    ABORTED = "aborted"


class AgentInputConfig(BaseModel):
    inputs: Dict[str, Dict[str, Any]]


class AgentOutputConfig(BaseModel):
    output_name: str = Field(..., description="Name of output parameter")
    description: str = Field(..., description="Description of output")
    output_schema: type[BaseModel] = Field(..., description="Pydantic model for validation")


class AgentToolConfig(BaseModel):
    tools: List[str]


class AgentModelConfig(BaseModel):
    """Model config supplied via agents.yaml — no hardcoded defaults."""
    provider: str
    model: str
    temp: float = 1.0
    top_p: float = 0.95
    thinking_budget: int = -1
    api_key: Optional[str] = None
    project_id: Optional[str] = None
    location: Optional[str] = None


class AgentRunConfig(BaseModel):
    max_time_minutes: float = 5.0
    max_turns: int = 15


class AgentPromptConfig(BaseModel):
    system_prompt: str
    query_template: str


class AgentDefinition(BaseModel):
    """Sub-agent definition. Runs with a read-only sandboxed shell and an explicit tool whitelist."""
    name: str
    display_name: str
    description: str
    input_config: AgentInputConfig
    output_config: Optional[AgentOutputConfig]
    tool_config: AgentToolConfig
    agent_model_config: Optional[AgentModelConfig] = None
    run_config: AgentRunConfig
    prompt_config: AgentPromptConfig

    process_output: Optional[Callable[[Any], str]] = None

    class Config:
        arbitrary_types_allowed = True


class SubagentActivityEvent(BaseModel):
    is_subagent_activity_event: bool = True
    agent_name: str
    type: str
    data: Dict[str, Any]


class AgentOutputObject(BaseModel):
    result: str
    terminate_reason: AgentTerminateMode
