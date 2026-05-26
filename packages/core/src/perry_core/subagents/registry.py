"""Registry of built-in agent definitions, with model config applied from config.yaml."""

from typing import Dict, List, Optional
import logging

from perry_core.subagents.types import AgentDefinition, AgentModelConfig

logger = logging.getLogger(__name__)


class AgentRegistry:
    """Holds built-in agent definitions and overlays config.yaml model settings."""

    def __init__(self, config: 'Config'):
        self.agents: Dict[str, AgentDefinition] = {}
        self._load_builtin_agents()
        self._apply_config(config)

    def _load_builtin_agents(self) -> None:
        try:
            from perry_core.subagents.builtin import (
                CodebaseInvestigatorAgent,
                CodeReviewerAgent,
                DeepResearcherAgent,
            )
            self.register(CodebaseInvestigatorAgent)
            logger.info("Loaded built-in agent: codebase_investigator")
            self.register(CodeReviewerAgent)
            logger.info("Loaded built-in agent: code_reviewer")
            self.register(DeepResearcherAgent)
            logger.info("Loaded built-in agent: deep_researcher")
        except Exception as e:
            logger.error(f"Error loading built-in agents: {e}", exc_info=True)

    def _apply_config(self, config: 'Config') -> None:
        """Apply config.yaml settings; agents not listed there are disabled."""
        configured = config.list_agent_names()

        for name in list(self.agents.keys()):
            if name not in configured:
                logger.info(f"Agent '{name}' not in config agents section, disabling")
                del self.agents[name]

        for agent_name in list(self.agents.keys()):
            try:
                agent_cfg = config.get_agent_config(agent_name)
            except Exception as e:
                raise ValueError(f"Failed to load config for agent '{agent_name}': {e}") from e

            model_cfg = agent_cfg['model']

            if 'provider_type' not in model_cfg or 'model' not in model_cfg:
                raise ValueError(
                    f"Agent '{agent_name}': resolved provider profile is missing "
                    f"'provider_type' or 'model'. Check config.yaml."
                )

            agent = self.agents[agent_name]
            agent.agent_model_config = AgentModelConfig(
                provider=model_cfg['provider_type'],
                model=model_cfg['model'],
                temp=model_cfg.get('temperature', 1.0),
                top_p=model_cfg.get('top_p', 0.95),
                thinking_budget=model_cfg.get('thinking_budget', -1),
                api_key=model_cfg.get('api_key'),
                project_id=model_cfg.get('project_id'),
                location=model_cfg.get('location'),
            )

            agent.run_config.max_turns = agent_cfg['max_turns']
            agent.run_config.max_time_minutes = agent_cfg['max_time_minutes']

            if agent_cfg['tools']:
                agent.tool_config.tools = agent_cfg['tools']

            logger.info(
                f"Configured agent '{agent_name}' "
                f"({model_cfg['provider_type']}/{model_cfg['model']})"
            )

    def register(self, definition: AgentDefinition) -> None:
        self.agents[definition.name] = definition
        logger.debug(f"Registered agent: {definition.name}")

    def get(self, name: str) -> Optional[AgentDefinition]:
        return self.agents.get(name)

    def get_all(self) -> List[AgentDefinition]:
        return list(self.agents.values())
