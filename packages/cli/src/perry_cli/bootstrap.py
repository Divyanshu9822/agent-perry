"""Build a configured Agent from CLI inputs."""

import logging
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

from perry_core.agent.agent import Agent
from perry_core.agent.config import Config
from perry_core.agent.settings import Settings
from perry_core.providers.factory import ProviderFactory

logger = logging.getLogger(__name__)


def _load_env_files(config_path: Optional[str]) -> None:
    """Load .env files before Settings.from_env() is called.

    Order (later values do not override earlier ones):
      1. .env in cwd
      2. env_file referenced from the resolved config YAML
    """
    load_dotenv(Path.cwd() / ".env", override=False)

    env_path = Config.resolve_env_file(config_path)
    if env_path is None:
        return
    if env_path.exists():
        load_dotenv(env_path, override=False)
        logger.info(f"Loaded env file: {env_path}")
    else:
        logger.warning(f"env_file not found: {env_path}")


def load_config(config_path: Optional[str]) -> Config:
    """Load .env files, then build Settings, then Config."""
    _load_env_files(config_path)
    settings = Settings.from_env()
    return Config(config_path, settings)


def build_agent(
    config: Config,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    workspace: Optional[str] = None,
    max_turns: int = 50,
    mcp_config_path: Optional[str] = None,
) -> Tuple[Agent, str]:
    """Assemble an Agent from a loaded Config + CLI overrides."""
    profile_name = provider or config.get_default_provider()
    provider_config = config.get_provider_config(profile_name).copy()
    provider_type = provider_config.get("provider_type", profile_name)
    if model:
        provider_config["model"] = model

    instance = ProviderFactory.create(provider_type, provider_config)
    workspace_dir = workspace if workspace else str(Path.cwd())
    agent = Agent(
        provider=instance,
        system_prompt=config.get_system_prompt(),
        config=config,
        workspace_dir=workspace_dir,
        max_turns=max_turns,
        mcp_config_path=mcp_config_path,
    )
    return agent, workspace_dir
