"""Measure a downloaded catalog model on the CPU and optionally record it on its card (task LM-11).

The model must be downloaded and its runtime installed in the current app home. Each model is loaded in a fresh
runtime host, warmed up, then run `--runs` times over the images; the median time and the host's peak resident
memory are reported. Numbers only ever come from a run like this one.

Usage: `PYTHONPATH=. python scripts/bench_model.py --images DIR --machine "Apple M2" [--write] ID ...`
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import psutil

from app.bootstrap import load_models
from app.core.config import get_settings
from app.core.db import get_engine
from app.services.models.cache import installed
from app.services.models.catalog.loader import CATALOG_PATH
from app.services.models.runtimes.host_client import RuntimeHostClient
from app.services.models.runtimes.launcher import launch_for


def measure(catalog_id: str, images: list[Path], runs: int, prompts: list[str]) -> tuple[float, int]:
    """Return `(median ms per image, peak RSS in MB)` of one model on the CPU."""
    settings = get_settings()
    model = installed.resolve(settings, get_engine(settings), f"catalog:{catalog_id}", prompts)
    client = RuntimeHostClient(launch_for(settings, model.runtime))
    try:
        client.start()
        client.load(model.payload, "cpu")
        process = psutil.Process(client.pid)
        times: list[float] = []
        peak = 0
        params = {"conf": 0.25, "iou": 0.7, "max_det": 300, "classes": None}
        client.predict(str(images[0]), params)
        for index in range(runs):
            started = time.perf_counter()
            client.predict(str(images[index % len(images)]), params)
            times.append((time.perf_counter() - started) * 1000)
            peak = max(peak, process.memory_info().rss)
        return round(statistics.median(times), 1), round(peak / 1_048_576)
    finally:
        client.stop()


def main() -> int:
    """Measure the given models."""
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--machine", required=True, help="Reference machine shown on the card.")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--prompts", nargs="+", default=["person"], help="Objects for open-vocabulary models.")
    parser.add_argument("--write", action="store_true", help="Store the numbers in catalog.json.")
    args = parser.parse_args()
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        print("no images found", file=sys.stderr)
        return 1
    load_models()
    document = json.loads(CATALOG_PATH.read_text())
    entries = {raw["id"]: raw for raw in document["models"]}
    for catalog_id in args.ids:
        ms, ram = measure(catalog_id, images, args.runs, args.prompts)
        print(f"{catalog_id}: {ms} ms per image, {ram} MB peak memory ({args.runs} runs, CPU)")
        entries[catalog_id].setdefault("resources", {}).update(est_cpu_ms=ms, est_ram_mb=ram, measured_on=args.machine)
    if args.write:
        CATALOG_PATH.write_text(json.dumps(document, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
