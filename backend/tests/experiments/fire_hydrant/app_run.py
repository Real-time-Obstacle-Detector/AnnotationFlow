"""Run one detector over the whole set through a running AnnotationFlow app, then score and record it."""

from __future__ import annotations

import subprocess
import sys
import time

import httpx
from common import APP_HOME, DATA, HERE, RESULTS, flat, store

API = "http://127.0.0.1:8000/api/v1"
RECORDS = {
    "job.json": "job.json",
    "export.json": "export.json",
    "stats/summary.json": "summary.json",
    "dataset/stats/per_class.csv": "per_class.csv",
    "logs/job.jsonl": "log.jsonl.gz",
    "items.jsonl": "items.jsonl.gz",
    "dataset/annotations/coco/instances_train.json": "predictions_coco.json.gz",
}


def run(tag: str, model: str, conf: float, prompts: list[str] | None = None, refine: str | None = None) -> None:
    """Annotate all images with one model and write records and metrics to results/e1/<tag>."""
    images, unseen = flat("all", ("train", "valid", "test")), flat("unseen", ("test",))
    client = httpx.Client(base_url=API, headers={"X-AnnotationFlow": "1"}, timeout=60)
    body = {"path": str(images / "images"), "mode": "reference", "name": tag}
    created = client.post("/imports/folder", json=body).raise_for_status().json()
    import_id = created.get("import_id") or created.get("id")
    while (state := client.get(f"/imports/{import_id}").json().get("status")) not in ("ready", "failed"):
        time.sleep(1)
    if state != "ready":
        raise SystemExit("import failed")

    detect: dict = {"model_ref": f"catalog:{model}", "include_empty": True, "conf": conf}
    if prompts:
        detect["prompts"] = prompts
    if refine:
        detect["refine"] = refine
    job = {
        "version": 1,
        "name": tag,
        "source": {"import_id": import_id},
        "stages": [
            {"name": "validate", "config": {}},
            {"name": "detect", "config": detect},
            {"name": "split", "config": {"train": 1.0, "val": 0.0, "test": 0.0, "group_by_source": True}},
            {"name": "export", "config": {"formats": ["yolo", "coco"], "zip": False}},
        ],
    }
    job_id = client.post("/jobs", json=job).raise_for_status().json()["job_id"]
    while (state := client.get(f"/jobs/{job_id}").json()["status"]) not in ("completed", "failed", "cancelled"):
        time.sleep(2)
    if state != "completed":
        raise SystemExit(f"{job_id} {state}")

    folder, out = APP_HOME / "jobs" / job_id, RESULTS / "e1" / tag
    for source, target in RECORDS.items():
        store(folder / source, out / target)
    for name, truth in (("metrics_all255.json", images), ("metrics_test25.json", unseen)):
        subprocess.run(
            [sys.executable, str(HERE / "scoring.py"), "--gt-images", str(truth / "images"),
             "--gt-labels", str(truth / "labels"), "--gt-yaml", str(DATA / "data.yaml"),
             "--pred-coco", str(folder / "dataset/annotations/coco/instances_train.json"), "--out", str(out / name)],
            check=True, stdout=subprocess.DEVNULL,
        )
    print(tag, job_id, "done", flush=True)
