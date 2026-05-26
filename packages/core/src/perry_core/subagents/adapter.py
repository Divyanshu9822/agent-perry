"""Wrap a sub-agent definition as an entry in the agent's tool registry."""

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from pydantic import BaseModel, ConfigDict, create_model

from perry_core.agent.config import Config
from perry_core.subagents.invocation import SubagentInvocation
from perry_core.subagents.types import AgentDefinition
from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import ToolKind, ToolResult

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str, dict, Any], Awaitable[bool]]


class SubagentToolWrapper(BaseDeclarativeTool[Dict[str, Any], ToolResult]):
    """Adapts an AgentDefinition to the ToolBuilder interface."""

    def __init__(
        self,
        definition: AgentDefinition,
        config: Config,
        workspace_dir: str = ".",
        on_activity: Optional[callable] = None,
        confirm_callback: Optional[ConfirmCallback] = None,
    ):
        self.definition = definition
        self.config = config
        self.workspace_dir = workspace_dir
        self.on_activity = on_activity
        self.confirm_callback = confirm_callback

        param_schema = self._input_config_to_json_schema(definition.input_config)
        params_model = self._create_params_model(definition.input_config)

        super().__init__(
            name=definition.name,
            display_name=definition.display_name,
            description=definition.description,
            kind=ToolKind.THINK,
            parameter_schema=param_schema,
            params_model=params_model,
        )

    def _input_config_to_json_schema(self, input_config) -> Dict[str, Any]:
        properties = {}
        required = []

        for input_name, input_spec in input_config.inputs.items():
            type_str = input_spec.get("type", "string")
            prop: Dict[str, Any] = {
                "type": type_str,
                "description": input_spec.get("description", ""),
            }
            # Gemini (and strict JSON Schema) require `items` for arrays.
            if type_str == "array":
                prop["items"] = input_spec.get("items", {"type": "string"})
            properties[input_name] = prop

            if input_spec.get("required", True):
                required.append(input_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def _create_params_model(self, input_config) -> type[BaseModel]:
        fields = {}
        for input_name, input_spec in input_config.inputs.items():
            type_str = input_spec.get("type", "string")
            if type_str == "string":
                field_type = str
            elif type_str == "number":
                field_type = float
            elif type_str == "integer":
                field_type = int
            elif type_str == "boolean":
                field_type = bool
            else:
                field_type = Any

            if not input_spec.get("required", True):
                field_type = Optional[field_type]

            fields[input_name] = (field_type, ...)

        model = create_model(
            f"{self.definition.name.title().replace('_', '')}Params",
            __config__=ConfigDict(frozen=True),
            **fields
        )

        return model

    def create_invocation(self, params: Dict[str, Any]) -> ToolInvocation:
        if isinstance(params, BaseModel):
            params_dict = params.model_dump()
        else:
            params_dict = params

        return SubagentInvocation(
            params=params_dict,
            definition=self.definition,
            config=self.config,
            workspace_dir=self.workspace_dir,
            on_activity=self.on_activity,
            confirm_callback=self.confirm_callback,
        )
