"""Registry that maps a stage name to its `Stage` class."""

from __future__ import annotations

from app.pipeline.stage import Stage

_STAGES: dict[str, type[Stage]] = {}


def register_stage[S: type[Stage]](cls: S) -> S:
    """Class decorator that registers a stage under its `name`."""
    _STAGES[cls.name] = cls
    return cls


def get_stage(name: str) -> type[Stage] | None:
    """Return the stage class for `name`, or `None` if it is not registered."""
    return _STAGES.get(name)


def stage_names() -> list[str]:
    """Return the registered stage names, sorted."""
    return sorted(_STAGES)
