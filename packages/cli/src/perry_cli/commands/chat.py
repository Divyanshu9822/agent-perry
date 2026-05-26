"""`perry chat` — interactive chat REPL."""

import asyncio
from typing import Optional

from perry_cli import __version__
from perry_cli.bootstrap import build_agent, load_config


def run_chat(
    *,
    provider: Optional[str],
    model: Optional[str],
    config_path: Optional[str],
    workspace: Optional[str],
    max_turns: int,
    mcp_config: Optional[str],
) -> None:
    """Build the agent and hand off to the inline UI."""
    config = load_config(config_path)
    agent, workspace_dir = build_agent(
        config,
        provider=provider,
        model=model,
        workspace=workspace,
        max_turns=max_turns,
        mcp_config_path=mcp_config,
    )

    # Deferred so `perry providers list` etc. don't pay the UI import cost.
    from perry_cli.ui.inline import InlineUI

    ui = InlineUI(agent, workspace_dir=workspace_dir, version=__version__)
    asyncio.run(ui.run())
