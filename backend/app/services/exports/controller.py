"""Use cases of the outputs routes: what can be downloaded and re-exporting without re-detecting.

Re-export reads the job's `items.jsonl` (detections are stored there), rewrites the
`dataset/` and `visualized/` folders in the requested formats and rebuilds the ZIPs.
It runs in a background task of the API process and reports through `export_state.json`.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from app import __version__
from app.core.config import Settings
from app.core.errors import ApiError
from app.core.logging import JobLogger
from app.core.ports import JobRef, jobs_port
from app.services.exports.engine.dataset import ExportSettings, export_dataset
from app.services.exports.engine.readme import DatasetMeta
from app.services.exports.schemas import Format, OutputFile, OutputsOut, ReExportIn, ReExportOut
from app.shared.types import Item

STATE_FILE = "export_state.json"
CONFIG_FILE = "export.json"


def require_job(settings: Settings, job_id: str) -> JobRef:
    """Return the job reference or raise `404 job_not_found`."""
    ref = jobs_port().get(settings, job_id)
    if ref is None:
        raise ApiError("job_not_found", f"Job '{job_id}' was not found.", 404, {"job_id": job_id})
    return ref


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object file, or an empty dict when it is missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _zip_info(ref: JobRef, name: str, route: str, requested: bool) -> OutputFile:
    """Describe one ZIP: ready with its size and URL, or not."""
    path = ref.job_dir / "export" / name
    if path.is_file():
        return OutputFile(
            ready=True, requested=True, bytes=path.stat().st_size, url=f"/api/v1/jobs/{ref.id}/outputs/{route}"
        )
    return OutputFile(ready=False, requested=requested)


def outputs(settings: Settings, job_id: str) -> OutputsOut:
    """`GET /jobs/{id}/outputs`."""
    ref = require_job(settings, job_id)
    config = _read_json(ref.job_dir / CONFIG_FILE)
    state = _read_json(ref.job_dir / STATE_FILE)
    formats: list[Format] = [name for name in config.get("formats", []) if name in ("yolo", "coco", "voc")]
    return OutputsOut(
        dataset_zip=_zip_info(ref, f"{job_id}-dataset.zip", "dataset.zip", True),
        visualized_zip=_zip_info(ref, f"{job_id}-visualized.zip", "visualized.zip", bool(config.get("visualize"))),
        formats=formats,
        export_state=state.get("status", "ready" if config else "idle"),
        export_error=state.get("error"),
    )


def zip_path(settings: Settings, job_id: str, kind: str) -> Path:
    """Return the ZIP to download or raise `404 output_not_ready` / `404 output_not_requested`."""
    ref = require_job(settings, job_id)
    name = f"{job_id}-{kind}.zip"
    path = ref.job_dir / "export" / name
    if path.is_file():
        return path
    if kind == "visualized" and not _read_json(ref.job_dir / CONFIG_FILE).get("visualize"):
        raise ApiError("output_not_requested", "Drawn-box images were not requested for this job.", 404)
    raise ApiError("output_not_ready", "This download has not been built yet.", 404)


def start_re_export(settings: Settings, job_id: str, request: ReExportIn) -> tuple[ReExportOut, ExportSettings]:
    """Validate a re-export request and mark it running.

    Raises:
        ApiError: `409 job_not_completed` or `409 export_running`.
    """
    ref = require_job(settings, job_id)
    if ref.status != "completed":
        raise ApiError("job_not_completed", "Only completed jobs can be exported again.", 409)
    if _read_json(ref.job_dir / STATE_FILE).get("status") == "running":
        raise ApiError("export_running", "An export of this job is already running.", 409)
    previous = _read_json(ref.job_dir / CONFIG_FILE)
    chosen = ExportSettings(
        formats=request.formats or previous.get("formats") or ["yolo"],
        visualize=previous.get("visualize", False) if request.visualize is None else request.visualize,
        make_zip=request.zip,
        coco_include_scores=previous.get("coco_include_scores", True)
        if request.coco_include_scores is None
        else request.coco_include_scores,
        voc_one_based=previous.get("voc_one_based", True) if request.voc_one_based is None else request.voc_one_based,
    )
    (ref.job_dir / STATE_FILE).write_text(json.dumps({"status": "running"}), encoding="utf-8")
    return ReExportOut(job_id=job_id, status="exporting"), chosen


def _load_items(job_dir: Path) -> list[Item]:
    """Read the working set saved by the runner."""
    path = job_dir / "items.jsonl"
    if not path.exists():
        return []
    return [Item.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _last_seq(log_path: Path) -> int:
    """Return the highest `seq` already in `job.jsonl` (0 for no file)."""
    if not log_path.exists():
        return 0
    last = 0
    with log_path.open("rb") as handle:
        for line in handle:
            try:
                last = max(last, int(json.loads(line).get("seq", 0)))
            except (json.JSONDecodeError, ValueError):
                continue
    return last


def run_re_export(settings: Settings, job_id: str, chosen: ExportSettings) -> None:
    """Rewrite the dataset of a finished job. Never raises: the outcome is written to `export_state.json`."""
    ref = require_job(settings, job_id)
    job_dir = ref.job_dir
    logger = JobLogger(job_id, job_dir / "logs", start_seq=_last_seq(job_dir / "logs" / "job.jsonl"))
    log = logger.bind("export")
    try:
        summary = _read_json(job_dir / "stats" / "summary.json")
        previous = _read_json(job_dir / CONFIG_FILE)
        definition = _read_json(job_dir / "job.json").get("definition", {})
        meta = DatasetMeta(
            job_id=job_id,
            app_version=__version__,
            created=date.today().isoformat(),
            definition=definition if isinstance(definition, dict) else {},
            detector=previous.get("detector"),
        )
        log.info(
            f"re-export started: {', '.join(chosen.formats)}",
            data={"event": "re_export_started", "formats": list(chosen.formats)},
        )
        export_dataset(
            job_dir,
            _load_items(job_dir),
            list(summary.get("classes") or []),
            chosen,
            meta,
            log,
            timings=summary.get("timings_s"),
        )
        state: dict[str, Any] = {"status": "ready"}
    except Exception as error:  # report any failure to the polling client
        log.error(f"re-export failed: {error}", data={"event": "re_export_failed"})
        state = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    finally:
        logger.close()
    (job_dir / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
