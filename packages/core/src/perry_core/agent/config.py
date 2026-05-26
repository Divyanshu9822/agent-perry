"""YAML-backed config loader; credentials are injected from Settings."""

import logging
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from perry_core.prompts import load as _load_prompt
from perry_core.utils.errors import ConfigurationError

logger = logging.getLogger(__name__)


def _bundled_path(package: str, name: str) -> Path:
    """Resolve a path to a packaged file across editable, wheel, and Nuitka builds."""
    return Path(str(resources.files(package).joinpath(name)))


class Config:
    """Loads and resolves agent configuration."""

    _BUNDLED_CONFIG = _bundled_path("perry_core.data", "default_config.yaml")
    _USER_DIR       = Path.home() / ".perry"
    _USER_CONFIG    = _USER_DIR / "config.yaml"

    _DEFAULT_CONFIG = _BUNDLED_CONFIG

    @classmethod
    def _resolve_config_path(cls, config_path: str = None) -> Path:
        """Resolve --config flag, then ~/.perry/config.yaml, then bundled default."""
        if config_path:
            return Path(config_path)
        if cls._USER_CONFIG.exists():
            return cls._USER_CONFIG
        return cls._BUNDLED_CONFIG

    def __init__(self, config_path: str = None, settings=None):
        self.config_path = self._resolve_config_path(config_path)
        self.settings = settings
        self.data = self._load_config()
        self._validate()

    @classmethod
    def resolve_env_file(cls, config_path: str = None) -> Optional[Path]:
        """Return the absolute path of the `env_file:` referenced in the resolved
        config YAML, or None if not set. The caller (CLI) is responsible for
        actually loading it; core stays free of dotenv I/O.
        """
        path = cls._resolve_config_path(config_path)
        try:
            with open(path) as f:
                raw = yaml.safe_load(f) or {}
            env_file = raw.get("env_file")
            if env_file:
                return (path.parent / env_file).resolve()
        except Exception:
            return None
        return None

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise ConfigurationError(f"Config file not found: {self.config_path}")
        try:
            with open(self.config_path, "r") as f:
                data = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
            return data
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML in config file: {e}")
        except Exception as e:
            raise ConfigurationError(f"Error loading config file: {e}")

    def _validate(self):
        if "providers" not in self.data:
            raise ConfigurationError("Config must have 'providers' section")
        if "default_provider" not in self.data:
            raise ConfigurationError("Config must have 'default_provider'")
        default = self.data["default_provider"]
        if default not in self.data["providers"]:
            raise ConfigurationError(
                f"Default provider '{default}' not found in providers. "
                f"Available: {list(self.data['providers'].keys())}"
            )
        logger.info(f"Configuration validated. Default provider: {default}")

    def get_provider_config(self, provider: str = None) -> Dict[str, Any]:
        """Return a provider profile with credentials from Settings merged in."""
        if provider is None:
            provider = self.data["default_provider"]

        if provider not in self.data["providers"]:
            raise ConfigurationError(
                f"Provider '{provider}' not found. "
                f"Available: {list(self.data['providers'].keys())}"
            )

        config = self.data["providers"][provider].copy()

        if self.settings:
            provider_type = config.get("provider_type", provider)

            if provider_type == "anthropic":
                if self.settings.anthropic_api_key:
                    config["api_key"] = self.settings.anthropic_api_key

            elif provider_type == "gemini":
                if config.get("is_vertex"):
                    if self.settings.gcp_project_id:
                        config["project_id"] = self.settings.gcp_project_id
                    if self.settings.gcp_region:
                        config["region"] = self.settings.gcp_region
                else:
                    if self.settings.gemini_api_key:
                        config["api_key"] = self.settings.gemini_api_key

            elif provider_type == "vertexai":
                if self.settings.gcp_project_id:
                    config["project_id"] = self.settings.gcp_project_id

        logger.info(f"Retrieved config for provider: {provider}")
        return config

    def get_system_prompt(self) -> str:
        if "system_prompt_file" in self.data:
            prompt_path = (self.config_path.parent / self.data["system_prompt_file"]).resolve()
            if prompt_path.exists():
                prompt = prompt_path.read_text(encoding="utf-8")
                logger.debug(f"Loaded system prompt from {prompt_path} ({len(prompt)} chars)")
                return prompt
            logger.warning(
                f"system_prompt_file '{self.data['system_prompt_file']}' not found at "
                f"{prompt_path}, falling back to bundled default."
            )
        else:
            logger.info("No system_prompt_file in config, using bundled default.")

        return _load_prompt("primary/system.md")

    def get_tool_config(self, tool_name: str) -> Dict[str, Any]:
        return self.data.get("tools", {}).get(tool_name, {})

    def is_web_search_enabled(self) -> bool:
        return bool(self.get_tool_config("web_search").get("enabled", False))

    _AGENT_PROVIDER_OVERRIDES = {
        "model", "temperature", "thinking_budget", "api_key", "project_id", "location"
    }

    def get_agent_config(self, agent_name: str) -> Dict[str, Any]:
        """Return resolved config for a sub-agent, with overrides applied."""
        agents = self.data.get("agents", {})
        if agent_name not in agents:
            raise ConfigurationError(
                f"No config found for agent '{agent_name}'. "
                f"Add it under the 'agents' section in config.yaml."
            )

        agent_cfg = agents[agent_name] or {}
        profile_name = agent_cfg.get("provider_profile", self.data["default_provider"])
        model_cfg = self.get_provider_config(profile_name).copy()

        for field in self._AGENT_PROVIDER_OVERRIDES:
            if field in agent_cfg:
                model_cfg[field] = agent_cfg[field]

        return {
            "model": model_cfg,
            "max_turns": agent_cfg.get("max_turns", 15),
            "max_time_minutes": agent_cfg.get("max_time_minutes", 5.0),
            "tools": agent_cfg.get("tools"),
            "web_search_enabled": agent_cfg.get("web_search", None),
        }

    def get_agent_web_search_enabled(self, agent_name: str) -> Optional[bool]:
        """Return the per-agent web_search override, or None to inherit."""
        agent_cfg = self.data.get("agents", {}).get(agent_name) or {}
        val = agent_cfg.get("web_search")
        return bool(val) if val is not None else None

    def list_providers(self) -> list:
        return list(self.data["providers"].keys())

    def get_default_provider(self) -> str:
        return self.data["default_provider"]

    def list_agent_names(self) -> List[str]:
        return list(self.data.get("agents", {}).keys())
