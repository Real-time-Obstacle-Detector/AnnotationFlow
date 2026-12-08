"""One door for local model references: `custom:<id>` and `catalog:<id>`."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import get_engine
from app.core.errors import ApiError
from app.services.models.cache import installed
from app.services.models.catalog import loader
from app.services.models.custom import resolver
from app.services.models.custom.resolver import ResolvedModel


def resolve(
    settings: Settings,
    engine: Engine,
    model_ref: str,
    prompts: list[str] | None = None,
    text_conf: float | None = None,
) -> ResolvedModel:
    """Check a detector reference and return the loadable model (errors as in `custom.resolver` and `cache.installed`).

    Raises:
        ApiError: Also `422 not_a_detector` for a segment-assist model.
    """
    if model_ref.startswith(installed.CATALOG_PREFIX):
        entry = loader.find(model_ref.removeprefix(installed.CATALOG_PREFIX))
        if entry is not None and entry.task == "segment_assist":
            raise ApiError("not_a_detector", f"{entry.name} only refines boxes.", 422, {"model_ref": model_ref})
        return installed.resolve(settings, engine, model_ref, prompts, text_conf)
    return resolver.resolve(settings, engine, model_ref)


def resolve_refiner(settings: Settings, engine: Engine, catalog_id: str) -> ResolvedModel:
    """The SAM model named by `refine`.

    Raises:
        ApiError: `422 not_a_refiner`, or the errors of `cache.installed.resolve`.
    """
    entry = loader.find(catalog_id)
    if entry is None or entry.task != "segment_assist":
        raise ApiError("not_a_refiner", f"'{catalog_id}' cannot refine boxes.", 422, {"refine": catalog_id})
    return installed.resolve(settings, engine, f"{installed.CATALOG_PREFIX}{catalog_id}")


class ModelsAdapter:
    """`ModelsPort`: lets the jobs service reject a detect stage that cannot run before the job is queued."""

    def check_detect(self, settings: Settings, config: dict[str, Any]) -> None:
        """Raise the `ApiError` of `resolve` / `resolve_refiner` when the stage cannot run."""
        engine = get_engine(settings)
        ref = str(config.get("model_ref", "roboflow:default"))
        if not ref.startswith("roboflow:"):
            resolve(settings, engine, ref, config.get("prompts"))
        if config.get("refine"):
            resolve_refiner(settings, engine, str(config["refine"]))
