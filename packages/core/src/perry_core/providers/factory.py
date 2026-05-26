"""Dynamic registry/factory for LLM providers."""

from typing import Dict, Type, List
import logging

from .base import BaseProvider

logger = logging.getLogger(__name__)


class ProviderFactory:
    """Registry and factory for provider classes."""

    _providers: Dict[str, Type[BaseProvider]] = {}

    @classmethod
    def create(cls, provider_name: str, config: Dict) -> BaseProvider:
        provider_name_lower = provider_name.lower()

        if provider_name_lower not in cls._providers:
            available = ', '.join(cls._providers.keys())
            raise ValueError(
                f"Unknown provider: {provider_name}. "
                f"Available providers: {available}. "
                f"Did you forget to import the provider module?"
            )

        provider_class = cls._providers[provider_name_lower]
        logger.info(f"Creating provider: {provider_name} with model {config.get('model')}")
        return provider_class(config)

    @classmethod
    def register(cls, name: str, provider_class: Type[BaseProvider]):
        if not issubclass(provider_class, BaseProvider):
            raise TypeError(
                f"Provider class must inherit from BaseProvider, "
                f"got {provider_class}"
            )
        cls._providers[name.lower()] = provider_class
        logger.info(f"Registered provider: {name}")

    @classmethod
    def list_providers(cls) -> List[str]:
        return sorted(cls._providers.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name.lower() in cls._providers
