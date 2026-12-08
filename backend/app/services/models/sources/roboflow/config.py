"""Roboflow source configuration: `.env` defaults plus per-run overrides.

The API key is a `SecretStr` and is never echoed. The stored job definition only
says `"env"` (use `.env`) or `"runtime"` (key held in memory for the run).
"""

from __future__ import annotations

from pydantic import BaseModel, SecretStr

from app.core.config import Settings
from app.services.models.sources.roboflow.client import RoboflowWorkflowConfig


class RoboflowOverrides(BaseModel):
    """The `roboflow` block of a detect stage config. Empty fields mean "use `.env`"."""

    api_key: str | None = None
    workspace_name: str | None = None
    workflow_id: str | None = None
    use_cache: bool | None = None


class RoboflowSourceConfig(BaseModel):
    """Effective connection settings for one run."""

    api_url: str
    api_key: SecretStr
    workspace_name: str
    workflow_id: str
    use_cache: bool
    confidence: float | None = None

    @classmethod
    def resolve(
        cls,
        settings: Settings,
        overrides: RoboflowOverrides | None = None,
        runtime_key: str | None = None,
        confidence: float | None = None,
    ) -> RoboflowSourceConfig:
        """Merge overrides over `.env` settings.

        Args:
            settings: Application settings (`.env`).
            overrides: Per-run non-secret overrides.
            runtime_key: Key held in memory for this run, if any.
            confidence: Detect-stage confidence; falls back to `ROBOFLOW_CONFIDENCE`.
        """
        overrides = overrides or RoboflowOverrides()
        return cls(
            api_url=settings.roboflow_api_url,
            api_key=SecretStr(runtime_key or settings.roboflow_api_key),
            workspace_name=overrides.workspace_name or settings.roboflow_workspace_name,
            workflow_id=overrides.workflow_id or settings.roboflow_workflow_id,
            use_cache=settings.roboflow_use_cache if overrides.use_cache is None else overrides.use_cache,
            confidence=settings.roboflow_confidence if confidence is None else confidence,
        )

    def to_workflow_config(self) -> RoboflowWorkflowConfig:
        """Return the plain dataclass the client wants (this is where the secret is unwrapped)."""
        return RoboflowWorkflowConfig(
            api_url=self.api_url,
            api_key=self.api_key.get_secret_value(),
            workspace_name=self.workspace_name,
            workflow_id=self.workflow_id,
            use_cache=self.use_cache,
            confidence=self.confidence,
        )
