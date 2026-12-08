"""Composition root: loads every table model and stage module and wires cross-service ports.

Services never import each other, so anything that needs several of them (the
Alembic environment, the API factory, the worker) goes through this module.
"""

from __future__ import annotations

import importlib

MODEL_MODULES = (
    "app.core.events",
    "app.services.jobs.models",
    "app.services.presets.models",
    "app.services.imports.models",
    "app.services.models.catalog.models",
    "app.services.models.downloads.models",
    "app.services.models.runtimes.models",
    "app.services.system.models",
)


def load_models() -> None:
    """Import every module that defines a SQLModel table so `SQLModel.metadata` is complete."""
    for module in MODEL_MODULES:
        importlib.import_module(module)


STAGE_MODULES = (
    "app.pipeline.stages.import_",
    "app.pipeline.stages.validate",
    "app.pipeline.stages.split",
    "app.services.preprocess.privacy.stage",
    "app.services.preprocess.enhance.stage",
    "app.services.preprocess.compress.stage",
    "app.services.preprocess.augment.stage",
    "app.services.models.detect.stage",
    "app.services.exports.stage",
)


def load_stages() -> None:
    """Import every stage module so each registers itself in `app.pipeline.registry`."""
    for module in STAGE_MODULES:
        importlib.import_module(module)


def wire_ports() -> None:
    """Install the real implementations of the cross-service ports."""
    from app.core.ports import (
        set_imports_port,
        set_jobs_port,
        set_models_port,
        set_presets_port,
        set_runtimes_port,
    )
    from app.services.imports.controller import ImportsAdapter
    from app.services.jobs.controller import JobsAdapter
    from app.services.models.custom.controller import ModelsAdapter
    from app.services.models.runtimes.controller import RuntimesAdapter
    from app.services.presets.controller import PresetsAdapter

    set_imports_port(ImportsAdapter())
    set_presets_port(PresetsAdapter())
    set_jobs_port(JobsAdapter())
    set_runtimes_port(RuntimesAdapter())
    set_models_port(ModelsAdapter())
