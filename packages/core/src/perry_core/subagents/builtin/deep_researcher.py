"""Deep Researcher agent."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field

from perry_core.subagents.types import (
    AgentDefinition,
    AgentInputConfig,
    AgentOutputConfig,
    AgentToolConfig,
    AgentRunConfig,
    AgentPromptConfig,
)


class Citation(BaseModel):
    id: int = Field(..., description="Citation id — referenced inline by claims via cites[]")
    url: str = Field(..., description="Canonical URL of the source")
    title: str = Field(..., description="Source title")
    sitename: Optional[str] = Field(None, description="Site/publication name, when known")
    date: Optional[str] = Field(None, description="Publication date, when known")
    relevance: str = Field(..., description="One sentence: why this source matters")


class Claim(BaseModel):
    statement: str = Field(..., description="The factual assertion, one sentence")
    confidence: Literal["high", "medium", "low"] = Field(
        ..., description="Researcher's confidence in the claim"
    )
    cites: List[int] = Field(
        ..., description="Citation ids supporting this claim (must be non-empty)"
    )
    caveat: Optional[str] = Field(
        None, description="Optional — note contradictions or limitations between sources"
    )


class ResearchReport(BaseModel):
    question: str = Field(..., description="Normalized form of the original question")
    executive_summary: str = Field(
        ..., description="3-5 sentences answering the question directly"
    )
    key_findings: List[str] = Field(
        default_factory=list, description="Ordered bullets, most important first"
    )
    claims: List[Claim] = Field(
        default_factory=list, description="Detailed claims with citations"
    )
    sources: List[Citation] = Field(
        default_factory=list, description="All cited sources"
    )
    open_questions: List[str] = Field(
        default_factory=list, description="Sub-questions that could not be answered"
    )
    research_trace: List[str] = Field(
        default_factory=list,
        description='Step-by-step trace e.g. "searched X", "fetched Y.com"',
    )


def _confidence_marker(confidence: str) -> str:
    return {"high": "", "medium": " _(medium)_", "low": " _(low confidence)_"}.get(confidence, "")


def format_research_report(report: ResearchReport) -> str:
    """Render a ResearchReport as markdown for display."""
    lines = ["# Research Report", ""]

    lines.append(f"**Question:** {report.question}")
    lines.append("")

    lines.append("## Summary")
    lines.append(report.executive_summary)
    lines.append("")

    if report.key_findings:
        lines.append("## Key Findings")
        for finding in report.key_findings:
            lines.append(f"- {finding}")
        lines.append("")

    if report.claims:
        lines.append("## Detailed Findings")
        for claim in report.claims:
            cites = "".join(f"[{cid}]" for cid in claim.cites)
            lines.append(f"- {claim.statement} {cites}{_confidence_marker(claim.confidence)}")
            if claim.caveat:
                lines.append(f"  - _Caveat:_ {claim.caveat}")
        lines.append("")

    if report.sources:
        lines.append("## Sources")
        for source in report.sources:
            extras = []
            if source.sitename:
                extras.append(source.sitename)
            if source.date:
                extras.append(source.date)
            extras_str = f" ({', '.join(extras)})" if extras else ""
            lines.append(f"[{source.id}] {source.title}{extras_str} — {source.url}")
            if source.relevance:
                lines.append(f"  - {source.relevance}")
        lines.append("")

    if report.open_questions:
        lines.append("## Open Questions")
        for q in report.open_questions:
            lines.append(f"- {q}")
        lines.append("")

    return "\n".join(lines)


from perry_core.prompts import load as _load_prompt

SYSTEM_PROMPT = _load_prompt("subagents/deep_researcher/system.md")
QUERY_TEMPLATE = _load_prompt("subagents/deep_researcher/query.md")


DeepResearcherAgent = AgentDefinition(
    name="deep_researcher",
    display_name="Deep Researcher",
    description=(
        "Web research agent. Given a question, searches the web, reads source "
        "pages, cross-references findings, and returns a structured report with "
        "claims and citations. Use for questions requiring current information, "
        "multi-source synthesis, or reading specific URLs."
    ),

    input_config=AgentInputConfig(inputs={
        "question": {
            "description": "The research question to answer.",
            "type": "string",
            "required": True,
        },
        "depth": {
            "description": (
                "Thoroughness: 'quick' (1-2 searches), 'standard' (3-5 searches), "
                "'deep' (exhaustive multi-angle). Defaults to 'standard'."
            ),
            "type": "string",
            "required": False,
        },
        "focus_domains": {
            "description": (
                "Optional list of domains to prefer, e.g. ['arxiv.org', 'github.com']."
            ),
            "type": "array",
            "required": False,
        },
        "exclude_domains": {
            "description": (
                "Optional list of domains to avoid, e.g. ['pinterest.com']."
            ),
            "type": "array",
            "required": False,
        },
        "max_sources": {
            "description": "Maximum number of distinct sources to cite. Defaults to 8.",
            "type": "integer",
            "required": False,
        },
    }),

    output_config=AgentOutputConfig(
        output_name="report",
        description="Research report with claims, citations, and open questions",
        output_schema=ResearchReport,
    ),

    tool_config=AgentToolConfig(tools=["web_search", "fetch_url"]),

    run_config=AgentRunConfig(
        max_time_minutes=20.0,
        max_turns=50,
    ),

    prompt_config=AgentPromptConfig(
        system_prompt=SYSTEM_PROMPT,
        query_template=QUERY_TEMPLATE,
    ),

    process_output=format_research_report,
)
