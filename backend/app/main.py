"""FastAPI application factory for AnnotationFlow.

`create_app()` mounts every service router under `/api/v1`, installs the error
handlers and middleware, and keeps the v0.1 routes alive through `app.legacy`.
Run it with `uvicorn app.main:app`; jobs are executed by the separate worker
process (`python -m app.worker`).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.bootstrap import load_models, load_stages, wire_ports
from app.core.config import get_settings
from app.core.db import get_engine
from app.core.errors import API_PREFIX, install_error_handlers
from app.core.logging import install_redaction, register_secret
from app.core.middleware import install_middleware
from app.core.secrets import internal_router
from app.legacy.routes import router as legacy_router
from app.services.exports.api import router as outputs_router
from app.services.imports.api import router as imports_router
from app.services.jobs.api import router as jobs_router
from app.services.logs.api import router as logs_router
from app.services.models.catalog.api import router as catalog_router
from app.services.models.custom.api import router as custom_models_router
from app.services.models.detect.api import router as detect_router
from app.services.models.downloads.api import router as downloads_router
from app.services.models.export.api import router as export_router
from app.services.models.runtimes import hosts
from app.services.models.runtimes.api import router as runtimes_router
from app.services.models.sources.roboflow.api import router as roboflow_router
from app.services.preprocess.augment.api import router as augment_router
from app.services.preprocess.compress.api import router as compress_router
from app.services.preprocess.enhance.api import router as enhance_router
from app.services.preprocess.privacy.api import router as privacy_router
from app.services.presets.api import router as presets_router
from app.services.previews.api import router as previews_router
from app.services.stats.api import router as stats_router
from app.services.system.api import router as system_router

log = logging.getLogger("annotationflow.api")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Migrate the database and set up secret redaction when the server starts."""
    settings = get_settings()
    install_redaction()
    register_secret(settings.roboflow_api_key)
    get_engine(settings)
    log.info("AnnotationFlow %s ready, home=%s", __version__, settings.home)
    yield
    hosts.get_pool().stop_all(settings)  # models loaded for test runs


def create_app() -> FastAPI:
    """Build the application: tables and stages loaded, routers mounted, handlers installed."""
    load_models()
    load_stages()
    wire_ports()
    app = FastAPI(
        title="AnnotationFlow API",
        description="Dataset builder for object detection: imports, pre-processing, detection and export.",
        version=__version__,
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    install_error_handlers(app)
    install_middleware(app)
    # CORS is added last so it is the outermost layer and also decorates error responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_settings().cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    v1 = APIRouter(prefix=API_PREFIX)
    for router in (
        system_router,
        imports_router,
        jobs_router,
        logs_router,
        stats_router,
        outputs_router,
        presets_router,
        previews_router,
        enhance_router,
        compress_router,
        privacy_router,
        augment_router,
        roboflow_router,
        runtimes_router,
        catalog_router,
        downloads_router,
        export_router,
        custom_models_router,
        detect_router,
    ):
        v1.include_router(router)
    app.include_router(v1)
    app.include_router(internal_router)
    app.include_router(legacy_router)
    return app


app = create_app()
