"""Test helpers: fake Roboflow clients, an in-memory emitter and context/definition builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.bootstrap import load_models, load_stages
from app.core.config import Settings
from app.core.logging import JobLogger
from app.pipeline.definition import JobDefinition, StageSpec
from app.pipeline.stage import JobContext
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.types import Detector

load_models()
load_stages()


def bus_result(width: int = 100, height: int = 50, key: str = "detections") -> list[dict[str, Any]]:
    """A Roboflow-like response with one centred bus box covering 20 x 10 pixels at 100 x 50."""
    return [
        {
            key: {
                "image": {"width": width, "height": height},
                "predictions": [{"class_id": 5, "class": "bus", "x": 50, "y": 25, "width": 20, "height": 10}],
            }
        }
    ]


class FakeClient:
    """Workflow client that returns the same canned response for every image."""

    def __init__(self, result: Any = None) -> None:
        self.result = result if result is not None else bus_result()
        self.calls: list[str] = []

    def run_image(self, image_path: Path) -> Any:
        """Record the call and return the canned response."""
        self.calls.append(image_path.name)
        return self.result


class MemoryEmitter:
    """Collects events in a list instead of writing to SQLite."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Store one event."""
        self.events.append((event_type, payload))

    def progress(self, stage: str, done: int, total: int, eta_s: float | None = None) -> None:
        """Store one progress event."""
        self.events.append(("progress", {"stage": stage, "done": done, "total": total, "eta_s": eta_s}))


def make_images(directory: Path, names: list[str], size: tuple[int, int] = (100, 50)) -> list[Path]:
    """Write distinct solid-colour PNG images and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, name in enumerate(names):
        path = directory / name
        Image.new("RGB", size, (index * 40 % 255, 100, 200 - index * 10)).save(path)
        paths.append(path)
    return paths


def make_definition(
    ratios: tuple[float, float, float] = (1.0, 0.0, 0.0),
    detect: dict[str, Any] | None = None,
    extra_split: dict[str, Any] | None = None,
    export: dict[str, Any] | None = None,
    pre: list[StageSpec] | None = None,
) -> JobDefinition:
    """The four-stage definition used by the v0.1 flow: validate, detect, split, export.

    `pre` adds pre-processing stages (privacy, enhance, compress, augment) after validate.
    """
    train, val, test = ratios
    return JobDefinition(
        stages=[
            StageSpec(name="validate", config={}),
            *(pre or []),
            StageSpec(name="detect", config=detect or {}),
            StageSpec(
                name="split", config={"train": train, "val": val, "test": test, "seed": 42, **(extra_split or {})}
            ),
            StageSpec(name="export", config=export or {}),
        ]
    )


def make_ctx(
    tmp_path: Path,
    images: list[Path],
    client: Any = None,
    cancel_after: int | None = None,
    detector: Detector | None = None,
    settings: Settings | None = None,
) -> tuple[JobContext, MemoryEmitter]:
    """Build a `JobContext` whose detector factory wraps `client` in a `RoboflowDetector`."""
    settings = settings or Settings(_env_file=None, annotationflow_home=tmp_path / "home")  # type: ignore[call-arg]
    emitter = MemoryEmitter()
    job_dir = tmp_path / "job"
    logger = JobLogger("job_test", job_dir / "logs")
    calls = {"n": 0}

    def cancel_check() -> bool:
        calls["n"] += 1
        return cancel_after is not None and calls["n"] > cancel_after

    def factory(_config: Any, _ctx: JobContext) -> Detector:
        return detector or RoboflowDetector(client or FakeClient())

    ctx = JobContext(
        job_id="job_test",
        job_dir=job_dir,
        settings=settings,
        logger=logger,
        emitter=emitter,
        input_files=images,
        cancel_check=cancel_check,
        detector_factory=factory,
    )
    return ctx, emitter


def wire() -> None:
    """Install the real cross-service ports (idempotent)."""
    from app.bootstrap import wire_ports

    wire_ports()


def synthetic_scene(width: int = 160, height: int = 120, seed: int = 0, dark: bool = False) -> np.ndarray:
    """A BGR test scene with a gradient, coloured rectangles and mild texture (not a flat colour)."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(40, 200, width, dtype=np.float32)[None, :].repeat(height, axis=0)
    image = np.stack([gradient, gradient * 0.8, gradient * 0.6], axis=2)
    image[height // 4 : height // 2, width // 5 : width // 2] = (30, 60, 220)
    image[height // 2 : 3 * height // 4, width // 2 : 4 * width // 5] = (200, 180, 40)
    image += rng.normal(0, 3, image.shape)
    if dark:
        image *= 0.3
    return np.asarray(np.clip(image, 0, 255).astype(np.uint8))


def create_import(
    settings: Settings,
    names: list[str],
    size: tuple[int, int] = (100, 50),
    arrays: dict[str, np.ndarray] | None = None,
) -> str:
    """Create an upload import with distinct images (or the given BGR `arrays`) and return its id."""
    from app.core.db import get_engine, session_scope
    from app.services.imports.controller import register_upload

    wire()
    source = settings.home / "src"
    if arrays:
        source.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, array in arrays.items():
            cv2.imwrite(str(source / name), array)
            paths.append(source / name)
    else:
        paths = make_images(source, names, size)
    handles = [path.open("rb") for path in paths]
    try:
        with session_scope(get_engine(settings)) as session:
            return register_upload(session, settings, [(p.name, h) for p, h in zip(paths, handles, strict=True)]).id
    finally:
        for handle in handles:
            handle.close()


def enqueue_job(settings: Settings, import_id: str, definition: JobDefinition | None = None, **kwargs: Any) -> str:
    """Enqueue a job on `import_id` through the jobs controller and return its id."""
    from app.core.db import get_engine, session_scope
    from app.services.jobs import controller

    wire()
    raw = (definition or make_definition()).model_dump(mode="json")
    raw["source"] = {"import_id": import_id}
    with session_scope(get_engine(settings)) as session:
        return controller.enqueue(session, settings, raw, **kwargs).id


def make_video(path: Path, scenes: list[int], fps: int = 10, size: tuple[int, int] = (64, 48)) -> Path:
    """Write a small MJPG video. `scenes` lists how many frames each flat-colour scene lasts.

    Consecutive frames inside a scene are identical; scene colours differ strongly.
    """
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, size)
    for scene, length in enumerate(scenes):
        frame = np.full((size[1], size[0], 3), (scene * 90) % 256, dtype=np.uint8)
        for _ in range(length):
            writer.write(frame)
    writer.release()
    return path


def file_ids(api: Any, import_id: str) -> dict[str, str]:
    """Return `{file name: file_id}` of an import through the API."""
    body = api.get(f"/api/v1/imports/{import_id}/files", params={"page_size": 200}).json()
    return {item["name"]: item["file_id"] for item in body["items"]}
