"""Ask the user a structured question and block on the answer."""

from __future__ import annotations

import json
from typing import List, Optional

from pydantic import BaseModel

from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import ToolKind, ToolResult


class QuestionOption(BaseModel):
    label: str
    description: str
    preview: Optional[str] = None


class AskUserQuestionParams(BaseModel):
    question: str
    header: str
    options: List[QuestionOption]
    multiSelect: bool = False

    class Config:
        frozen = True


class AskUserQuestionInvocation(ToolInvocation[AskUserQuestionParams, ToolResult]):
    def __init__(self, params: AskUserQuestionParams, agent):
        super().__init__(params)
        self.agent = agent

    def get_description(self) -> str:
        return f"Ask the user: {self.params.question}"

    async def execute(self) -> ToolResult:
        if not getattr(self.agent, "question_callback", None):
            return ToolResult(
                llm_content=(
                    "No interactive input available in this context — "
                    "the agent is running without a UI. Proceed with your "
                    "best judgement and explain the choice you made."
                ),
                return_display="",
            )

        questions = [self.params.model_dump()]
        answers = await self.agent.question_callback(questions)
        return ToolResult(
            llm_content=json.dumps(answers, ensure_ascii=False),
            return_display="",
        )


class AskUserQuestionTool(BaseDeclarativeTool[AskUserQuestionParams, ToolResult]):

    def __init__(self, agent):
        super().__init__(
            name="ask_user_question",
            display_name="Ask User Question",
            description=(
                "Ask the user one structured multiple-choice question and block "
                "until they answer. Use ONLY when you reach a genuine fork — two "
                "or more valid approaches with meaningfully different tradeoffs — "
                "and you need the user's preference before proceeding. Do NOT use "
                "for simple yes/no confirmations or to ask permission to use a "
                "tool (those happen automatically). To ask multiple questions in "
                "a single turn, call this tool multiple times in parallel — the "
                "agent runs each picker serially. Each question has 2–4 options. "
                "The user's selection(s) come back as a JSON object mapping the "
                "question to the chosen label."
            ),
            kind=ToolKind.OTHER,
            parameter_schema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Full question text, ending with '?'.",
                    },
                    "header": {
                        "type": "string",
                        "description": "Short chip label (≤12 chars).",
                    },
                    "options": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {
                                    "type": "string",
                                    "description": "Short display text.",
                                },
                                "description": {
                                    "type": "string",
                                    "description": "What this option means.",
                                },
                                "preview": {
                                    "type": "string",
                                    "description": "Optional raw-text preview (mockup or snippet) shown beside the choice.",
                                },
                            },
                            "required": ["label", "description"],
                        },
                    },
                    "multiSelect": {
                        "type": "boolean",
                        "description": "Allow multiple selections. Defaults to false.",
                    },
                },
                "required": ["question", "header", "options"],
            },
            params_model=AskUserQuestionParams,
        )
        self.agent = agent

    def create_invocation(self, params: AskUserQuestionParams) -> AskUserQuestionInvocation:
        return AskUserQuestionInvocation(params, self.agent)
