"""Terminal `complete_task` tool used by sub-agents to return a validated report."""

from __future__ import annotations

import json
from typing import Any, Dict

from pydantic import BaseModel, ValidationError

from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import ToolError, ToolErrorType, ToolKind, ToolResult


class CompleteTaskParams(BaseModel):
    report: Dict[str, Any]

    class Config:
        frozen = True


class CompleteTaskInvocation(ToolInvocation[CompleteTaskParams, ToolResult]):

    def __init__(self, params: CompleteTaskParams, output_schema: type[BaseModel]):
        super().__init__(params)
        self.output_schema = output_schema

    def get_description(self) -> str:
        return "Complete task and return structured report"

    async def execute(self) -> ToolResult:
        try:
            self.output_schema(**self.params.report)

            result_json = json.dumps(self.params.report, indent=2)

            return ToolResult(
                llm_content=f"Task completed successfully. Report: {result_json}",
                return_display=result_json,
            )
        except ValidationError as e:
            return ToolResult(
                llm_content=f"Error: Report validation failed. {str(e)}",
                return_display=f"Validation failed: {str(e)}",
                error=ToolError(
                    message=f"Report does not match expected schema: {str(e)}",
                    type=ToolErrorType.INVALID_PARAMS,
                ),
            )


class CompleteTaskTool(BaseDeclarativeTool[CompleteTaskParams, ToolResult]):
    """Sub-agent terminal tool — validates the report against the output schema."""

    def __init__(self, output_schema: type[BaseModel], schema_description: str):
        self.output_schema = output_schema

        full_schema = output_schema.model_json_schema()

        # Inline $defs so the LLM sees a self-contained schema.
        if '$defs' in full_schema:
            defs = full_schema.pop('$defs')

            def replace_refs(obj):
                if isinstance(obj, dict):
                    if '$ref' in obj:
                        ref_path = obj['$ref'].split('/')[-1]
                        if ref_path in defs:
                            return defs[ref_path].copy()
                        return obj
                    return {k: replace_refs(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [replace_refs(item) for item in obj]
                return obj

            full_schema = replace_refs(full_schema)

        super().__init__(
            name="complete_task",
            display_name="Complete Task",
            description=f"Complete the investigation and return the final report. {schema_description}",
            kind=ToolKind.OTHER,
            parameter_schema={
                "type": "object",
                "properties": {
                    "report": full_schema,
                },
                "required": ["report"],
            },
            params_model=CompleteTaskParams,
        )

    def create_invocation(self, params: CompleteTaskParams) -> ToolInvocation:
        return CompleteTaskInvocation(params, self.output_schema)
