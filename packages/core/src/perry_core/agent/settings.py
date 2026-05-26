"""Process-wide settings loaded from environment at startup."""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    gcp_project_id: str = ""
    gcp_region: str = ""

    brave_api_key: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gcp_project_id=os.getenv("GCP_PROJECT_ID", ""),
            gcp_region=os.getenv("GCP_REGION", ""),
            brave_api_key=os.getenv("BRAVE_API_KEY", ""),
        )

    def validate_for_provider(self, provider_type: str) -> list[str]:
        """Return env var names required but missing for the given provider type."""
        missing = []
        if provider_type == "anthropic" and not self.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY")
        elif provider_type == "gemini" and not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        elif provider_type == "vertexai" and not self.gcp_project_id:
            missing.append("GCP_PROJECT_ID")
        return missing
