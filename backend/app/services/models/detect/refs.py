"""One door for local model references: `custom:<id>` and `catalog:<id>`."""

from __future__ import annotations

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import get_engine
from app.services.models.cache import installed
from app.services.models.custom import resolver
from app.services.models.custom.resolver import ResolvedModel


def resolve(settings: Settings, engine: Engine, model_ref: str) -> ResolvedModel:
    """Check a reference and return the loadable model (errors as in `custom.resolver` and `cache.installed`)."""
    if model_ref.startswith(installed.CATALOG_PREFIX):
        return installed.resolve(settings, engine, model_ref)
    return resolver.resolve(settings, engine, model_ref)


class ModelsAdapter:
    """`ModelsPort`: lets the jobs service reject a model that cannot run before the job is queued."""

    def check_ref(self, settings: Settings, model_ref: str) -> None:
        """Raise the `ApiError` of `resolve` when the reference cannot run."""
        resolve(settings, get_engine(settings), model_ref)
