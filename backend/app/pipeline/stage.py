"""Stage contract, plan result and the per-job context handed to every stage.

A stage is one step of the pipeline (import, validate, detect, ...). It has a
typed pydantic config, a side-effect free `plan()` and a `run()` that transforms
the job's working set. See docs: 01-system-design/02-stage-graph.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import JobLogger, StageLogger
from app.pipeline.errors import JobCancelled
from app.shared.types import Detector, Item


class PlanWarning(BaseModel):
    """A pre-run warning shown in the Run dialog (D11: warn only)."""

    code: str
    message: str


class StagePlan(BaseModel):
    """What a stage expects to do, without doing it."""

    items_out: int
    est_seconds: float = 0.0
    est_disk_mb: float = 0.0
    est_ram_mb: float = 0.0
    warnings: list[PlanWarning] = Field(default_factory=list)


@dataclass
class PlanContext:
    """The small context available while planning (no files, no events)."""

    settings: Settings


class Emitter(Protocol):
    """Receiver of job events (the SQLite emitter in workers, a list in tests)."""

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Write one event."""
        ...

    def progress(self, stage: str, done: int, total: int, eta_s: float | None = None) -> None:
        """Write a (throttled) progress event."""
        ...


DetectorFactory = Callable[[Any, "JobContext"], Detector]


@dataclass
class JobContext:
    """Everything a stage may use while running one job.

    Attributes:
        job_id: Id of the job.
        job_dir: Job folder (`work/`, `dataset/`, `logs/`, ...).
        settings: Application settings.
        logger: Tagged job logger; stages use `stage_logger()`.
        emitter: Event emitter (may be `None` in unit tests).
        secrets: Run-time-only secrets such as `roboflow_api_key`. Never persisted.
        input_files: Image files of the job's import.
        input_groups: `{file path: group_id}` for files that must stay in one split (video frames).
        cancel_check: Returns `True` when cancellation was requested.
        detector_factory: Optional override used by tests and the inline worker.
        state: Values stages share (for example the class list).
    """

    job_id: str
    job_dir: Path
    settings: Settings
    logger: JobLogger
    emitter: Emitter | None = None
    secrets: dict[str, str] = field(default_factory=dict)
    input_files: list[Path] = field(default_factory=list)
    input_groups: dict[str, str] = field(default_factory=dict)
    cancel_check: Callable[[], bool] = lambda: False
    detector_factory: DetectorFactory | None = None
    state: dict[str, Any] = field(default_factory=dict)
    _progress_start: dict[str, float] = field(default_factory=dict, repr=False)

    def stage_logger(self, stage: str, tag: str | None = None) -> StageLogger:
        """Return a logger bound to `stage` with tag `#<stage>` unless `tag` is given."""
        return self.logger.bind(stage, tag)

    def check_cancelled(self) -> None:
        """Raise `JobCancelled` if the user asked to cancel this job."""
        if self.cancel_check():
            raise JobCancelled()

    def progress(self, stage: str, done: int, total: int) -> None:
        """Report progress; the emitter throttles to at most four events per second."""
        started = self._progress_start.setdefault(stage, time.monotonic())
        eta: float | None = None
        if 0 < done < total:
            elapsed = time.monotonic() - started
            eta = round(elapsed / done * (total - done), 1)
        if self.emitter is not None:
            self.emitter.progress(stage, done, total, eta)

    def work_dir(self, name: str) -> Path:
        """Return (and create) `work/<name>` inside the job folder."""
        path = self.job_dir / "work" / name
        path.mkdir(parents=True, exist_ok=True)
        return path


class Stage(ABC):
    """One step of the pipeline. Subclasses register themselves by `name`."""

    name: ClassVar[str]
    tag: ClassVar[str]
    Config: ClassVar[type[BaseModel]]

    def __init__(self, config: BaseModel) -> None:
        self.config = config

    @abstractmethod
    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Return the expected item count, time, disk and RAM. Must not have side effects."""

    @abstractmethod
    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Transform the working set.

        Implementations only touch items whose status is `ok`, call
        `ctx.check_cancelled()` between items and `ctx.progress()` as they go.
        """


def count_ok(items: list[Item]) -> int:
    """Return how many items are still `ok`."""
    return sum(1 for item in items if item.status == "ok")
