"""Codebase Investigator agent."""

from typing import List
from pydantic import BaseModel, Field

from perry_core.subagents.types import (
    AgentDefinition,
    AgentInputConfig,
    AgentOutputConfig,
    AgentToolConfig,
    AgentRunConfig,
    AgentPromptConfig,
)


class CodeLocation(BaseModel):
    file_path: str = Field(..., description="Path to the file")
    reasoning: str = Field(..., description="Why this location is important")
    key_symbols: List[str] = Field(default_factory=list, description="Important classes, functions, etc.")


class InvestigationReport(BaseModel):
    summary_of_findings: str = Field(..., description="High-level summary of investigation findings")
    exploration_trace: List[str] = Field(default_factory=list, description="Step-by-step exploration path taken")
    relevant_locations: List[CodeLocation] = Field(default_factory=list, description="All relevant code locations")


def format_investigation_report(report: InvestigationReport) -> str:
    """Render an InvestigationReport as markdown for display."""
    lines = ["# Investigation Report", ""]

    lines.append("## Summary")
    lines.append(report.summary_of_findings)
    lines.append("")

    if report.relevant_locations:
        lines.append("## Key Files")
        for loc in report.relevant_locations:
            lines.append(f"- **{loc.file_path}**: {loc.reasoning}")
            if loc.key_symbols:
                lines.append(f"  - Symbols: {', '.join(loc.key_symbols)}")
        lines.append("")

    if report.exploration_trace:
        lines.append("## Exploration Path")
        for i, step in enumerate(report.exploration_trace, 1):
            lines.append(f"{i}. {step}")
        lines.append("")

    return "\n".join(lines)


from perry_core.prompts import load as _load_prompt

SYSTEM_PROMPT = _load_prompt("subagents/codebase_investigator/system.md")
QUERY_TEMPLATE = _load_prompt("subagents/codebase_investigator/query.md")


CodebaseInvestigatorAgent = AgentDefinition(
    name="codebase_investigator",
    display_name="Codebase Investigator",
    description=(
        "Specialized sub-agent for deep codebase analysis and architectural mapping. "
        "Use this agent when you need to investigate complex codebases, understand system architecture, "
        "find bugs, trace dependencies, or gather comprehensive context before making changes. "
        "The agent will systematically explore the code and return a detailed report with relevant files and insights."
    ),

    input_config=AgentInputConfig(inputs={
        "objective": {
            "description": "Detailed investigation goal with full context about what you're trying to understand or accomplish",
            "type": "string",
            "required": True,
        }
    }),

    output_config=AgentOutputConfig(
        output_name="report",
        description="Structured investigation report with findings, relevant files, and exploration trace",
        output_schema=InvestigationReport,
    ),

    tool_config=AgentToolConfig(tools=[
        "list_directory",
        "read_file",
        "glob",
        "search_file_content",
        "list_code_definition_names",
        "run_shell_command",
    ]),

    run_config=AgentRunConfig(
        max_time_minutes=5.0,
        max_turns=15,
    ),

    prompt_config=AgentPromptConfig(
        system_prompt=SYSTEM_PROMPT,
        query_template=QUERY_TEMPLATE,
    ),

    process_output=format_investigation_report,
)
