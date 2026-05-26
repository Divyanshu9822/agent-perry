"""Typer entry point."""

import logging
import sys
from typing import Optional

import typer

from perry_cli import __version__
from perry_cli.commands.chat import run_chat
from perry_cli.commands.providers import providers_app
from perry_cli.logging_config import setup_logging

app = typer.Typer(
    help="Perry — provider-agnostic AI coding agent.",
    no_args_is_help=False,
    add_completion=False,
)
app.add_typer(providers_app, name="providers")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"perry {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    provider: Optional[str] = typer.Option(
        None, "--provider", help="Provider profile (e.g. gemini, anthropic)."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Override model name from the provider profile."
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", help="Path to config YAML (default: bundled)."
    ),
    workspace: Optional[str] = typer.Option(
        None, "--workspace", help="Workspace directory (default: CWD)."
    ),
    max_turns: int = typer.Option(
        50, "--max-turns", help="Max tool-call rounds per user message."
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        case_sensitive=False,
        help="DEBUG | INFO | WARNING | ERROR.",
    ),
    mcp_config: Optional[str] = typer.Option(
        None,
        "--mcp-config",
        help="Path to MCP servers config JSON (default: ~/.perry/mcp.json).",
    ),
    _version: Optional[bool] = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True
    ),
) -> None:
    """Launch the interactive chat UI when no subcommand is given."""
    if ctx.invoked_subcommand is not None:
        return
    setup_logging(log_level)
    try:
        run_chat(
            provider=provider,
            model=model,
            config_path=config_path,
            workspace=workspace,
            max_turns=max_turns,
            mcp_config=mcp_config,
        )
    except KeyboardInterrupt:
        typer.echo("\n\nInterrupted by user. Goodbye!\n")
    except Exception as exc:
        logging.getLogger(__name__).error("Fatal error: %s", exc, exc_info=True)
        typer.echo(f"\nFatal Error: {exc}\n", err=True)
        sys.exit(1)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
