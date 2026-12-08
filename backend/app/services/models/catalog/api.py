"""HTTP routes of the model catalog and the model cache."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import Engine

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency
from app.core.errors import error_responses
from app.services.models.cache import installed
from app.services.models.cache.schemas import CacheOut, CleanOut
from app.services.models.catalog import controller
from app.services.models.catalog.schemas import CatalogCard, CatalogList, ClassesOut

router = APIRouter(prefix="/models", tags=["catalog"])


@router.get(
    "/catalog",
    response_model=CatalogList,
    summary="List ready-made models",
    description="Reviewed models with pinned files. `license` is `permissive`, `agpl` or `other`; `q` searches "
    "names and class names.",
)
def list_catalog(
    family: str | None = None,
    task: str | None = None,
    license: str | None = None,  # noqa: A002 - the documented query name
    runtime: str | None = None,
    state: str | None = None,
    q: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=100, ge=1, le=200),
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> CatalogList:
    """List the catalog."""
    return controller.list_catalog(settings, engine, family, task, license, runtime, state, q, page, page_size)


@router.get(
    "/catalog/{catalog_id}",
    response_model=CatalogCard,
    summary="Read one model card",
    description="Licence, classes, files, accuracy, resources and the state on this computer.",
    responses=error_responses(404),
)
def read_card(
    catalog_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> CatalogCard:
    """Read a card."""
    return controller.card(settings, engine, catalog_id)


@router.get(
    "/catalog/{catalog_id}/classes",
    response_model=ClassesOut,
    summary="List a model's classes",
    description="The objects the model can annotate.",
    responses=error_responses(404),
)
def read_classes(catalog_id: str) -> ClassesOut:
    """Read the classes."""
    return controller.classes(catalog_id)


@router.get("/cache", response_model=CacheOut, summary="Disk use of downloaded models", description="And partials.")
def read_cache(engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)) -> CacheOut:
    """Read cache usage."""
    return installed.usage(settings, engine)


@router.post(
    "/cache/clean-partials",
    response_model=CleanOut,
    summary="Delete stale partial downloads",
    description="Removes unfinished files older than seven days that no download is using.",
)
def clean_partials(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> CleanOut:
    """Clean partials."""
    return CleanOut(freed_bytes=installed.clean_partials(settings, engine))
