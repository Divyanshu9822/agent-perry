"""Code Reviewer agent."""

from typing import List, Optional, Literal, Dict
from pydantic import BaseModel, Field

from perry_core.subagents.types import (
    AgentDefinition,
    AgentInputConfig,
    AgentOutputConfig,
    AgentToolConfig,
    AgentRunConfig,
    AgentPromptConfig,
)


class ReviewFinding(BaseModel):
    severity: Literal["critical", "major", "minor", "nit"] = Field(
        ..., description="Severity level — critical/major require confidence high or medium"
    )
    category: Literal["bug", "security", "performance", "design", "test", "style", "docs"] = Field(
        ..., description="Category of the issue"
    )
    file_path: str = Field(..., description="Path to the file containing the issue")
    line_range: Optional[str] = Field(
        None, description='Line range, e.g. "42-58" or "42" for a single line'
    )
    issue: str = Field(..., description="One sentence: what is wrong")
    rationale: str = Field(..., description="Why it matters")
    suggestion: str = Field(..., description="How to fix it (description, not code)")
    confidence: Literal["high", "medium", "low"] = Field(
        ..., description="Reviewer's confidence in the finding"
    )


class SkippedFile(BaseModel):
    path: str = Field(..., description="Path to the skipped file")
    reason: str = Field(..., description="Why this file was skipped")


class ReviewReport(BaseModel):
    overall_assessment: str = Field(
        ..., description="One paragraph summary of the change and overall read"
    )
    risk_level: Literal["safe", "review_needed", "blocker"] = Field(
        ..., description="Aggregate risk: safe | review_needed | blocker"
    )
    findings: List[ReviewFinding] = Field(
        default_factory=list, description="All findings at or above severity_threshold"
    )
    files_reviewed: List[str] = Field(
        default_factory=list, description="Files that were reviewed"
    )
    skipped_files: List[SkippedFile] = Field(
        default_factory=list, description="Files skipped (e.g. oversized diffs)"
    )
    summary_by_severity: Dict[str, int] = Field(
        default_factory=dict, description='Counts e.g. {"critical": 0, "major": 1, "minor": 2, "nit": 1}'
    )
    positive_notes: List[str] = Field(
        default_factory=list, description="Things done well — important for balanced reviews"
    )


_RISK_BADGES = {
    "safe": "✅ safe",
    "review_needed": "🟡 review_needed",
    "blocker": "🔴 blocker",
}

_SEVERITY_ORDER = ["critical", "major", "minor", "nit"]
_SEVERITY_HEADERS = {
    "critical": "## 🔴 Critical",
    "major": "## 🟠 Major",
    "minor": "## 🟡 Minor",
    "nit": "## 💡 Nit",
}


def _render_finding(f: ReviewFinding) -> List[str]:
    loc = f.file_path
    if f.line_range:
        loc = f"{f.file_path}:{f.line_range}"
    lines = [
        f"- **{loc}** · _{f.category}_ · confidence: {f.confidence}",
        f"  - **Issue:** {f.issue}",
        f"  - **Why:** {f.rationale}",
        f"  - **Suggestion:** {f.suggestion}",
    ]
    return lines


def format_review_report(report: ReviewReport) -> str:
    """Render a ReviewReport as markdown for display."""
    badge = _RISK_BADGES.get(report.risk_level, report.risk_level)
    total_findings = len(report.findings)
    file_count = len(report.files_reviewed)

    lines = [
        f"# Code Review · {badge}",
        f"_{total_findings} finding{'s' if total_findings != 1 else ''} · {file_count} file{'s' if file_count != 1 else ''} reviewed_",
        "",
        "## Overall",
        report.overall_assessment,
        "",
    ]

    by_severity: Dict[str, List[ReviewFinding]] = {s: [] for s in _SEVERITY_ORDER}
    for finding in report.findings:
        by_severity.setdefault(finding.severity, []).append(finding)

    for severity in _SEVERITY_ORDER:
        bucket = by_severity.get(severity, [])
        if not bucket:
            continue
        lines.append(f"{_SEVERITY_HEADERS[severity]} · {len(bucket)}")
        for finding in bucket:
            lines.extend(_render_finding(finding))
        lines.append("")

    if report.positive_notes:
        lines.append("## ✅ What's good")
        for note in report.positive_notes:
            lines.append(f"- {note}")
        lines.append("")

    if report.files_reviewed:
        lines.append("## Files reviewed")
        for path in report.files_reviewed:
            lines.append(f"- {path}")
        lines.append("")

    if report.skipped_files:
        lines.append("## Skipped")
        for skipped in report.skipped_files:
            lines.append(f"- {skipped.path} — {skipped.reason}")
        lines.append("")

    return "\n".join(lines)


from perry_core.prompts import load as _load_prompt

SYSTEM_PROMPT = _load_prompt("subagents/code_reviewer/system.md")
QUERY_TEMPLATE = _load_prompt("subagents/code_reviewer/query.md")


CodeReviewerAgent = AgentDefinition(
    name="code_reviewer",
    display_name="Code Reviewer",
    description=(
        "Reviews code changes (staged diff, branch diff, or a specific file) and "
        "returns a structured list of findings categorised by severity and type. "
        "Use when the user asks to review, audit, or check code before committing or merging."
    ),

    input_config=AgentInputConfig(inputs={
        "target": {
            "description": (
                "What to review. Accepted shapes:\n"
                "  'staged'             — review git staged diff\n"
                "  'branch:NAME'        — diff between HEAD and branch NAME\n"
                "  'file:PATH'          — review a single file end-to-end\n"
                "  'range:PATH:L1-L2'   — review specific lines in a file"
            ),
            "type": "string",
            "required": True,
        },
        "focus": {
            "description": (
                "Categories to check. Omit 'style' and 'docs' for faster reviews. "
                "Defaults to ['bug', 'security', 'performance', 'design', 'test']."
            ),
            "type": "array",
            "required": False,
        },
        "context": {
            "description": "Free-form notes from the user, e.g. 'hot path' or 'ignore style'.",
            "type": "string",
            "required": False,
        },
        "severity_threshold": {
            "description": (
                "Lowest severity to include in findings: critical|major|minor|nit. "
                "Defaults to 'minor'."
            ),
            "type": "string",
            "required": False,
        },
    }),

    output_config=AgentOutputConfig(
        output_name="report",
        description="Review report with findings by severity, files reviewed, and positive notes",
        output_schema=ReviewReport,
    ),

    tool_config=AgentToolConfig(tools=[
        "list_directory",
        "read_file",
        "glob",
        "search_file_content",
        "list_code_definition_names",
        "run_shell_command",
        "fetch_url",
        "web_search",
    ]),

    run_config=AgentRunConfig(
        max_time_minutes=15.0,
        max_turns=50,
    ),

    prompt_config=AgentPromptConfig(
        system_prompt=SYSTEM_PROMPT,
        query_template=QUERY_TEMPLATE,
    ),

    process_output=format_review_report,
)
