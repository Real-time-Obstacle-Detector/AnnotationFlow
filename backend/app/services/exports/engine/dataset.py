"""Writes the whole dataset folder (and ZIPs) from a job's items: shared by the `export` stage and re-export.

Layout (docs: 13-dataset-output): `dataset/{README.md, data.yaml, train|valid|test/{images,labels},
annotations/{coco,voc}, stats/, logs/}` and the optional sibling `visualized/`.
Images are stored once and shared by all formats.
"""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.logging import StageLogger
from app.services.exports.engine import coco, voc, yolo
from app.services.exports.engine.coco import ExportImage
from app.services.exports.engine.readme import DatasetMeta, render_readme
from app.services.exports.engine.visualize import legend_markdown, write_visualized
from app.shared import stats as stats_module
from app.shared.imageio import image_size
from app.shared.types import Item

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class ExportSettings:
    """What to write."""

    formats: Sequence[str] = ("yolo",)
    visualize: bool = False
    make_zip: bool = True
    coco_include_scores: bool = True
    voc_one_based: bool = True


@dataclass
class ExportResult:
    """What was written."""

    dataset_dir: Path
    images: int = 0
    boxes: int = 0
    visualized_dir: Path | None = None
    dataset_zip: Path | None = None
    visualized_zip: Path | None = None
    failed: list[str] = field(default_factory=list)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """Write a small CSV file with a header row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_stats_files(stats_dir: Path, stats: dict[str, Any]) -> None:
    """Write `summary.json`, `per_class.csv`, `per_split.csv` and `per_source.csv`."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(
        stats_dir / "per_class.csv", ["class", *SPLITS, "boxes_total", "images"], stats_module.per_class_rows(stats)
    )
    _write_csv(stats_dir / "per_split.csv", ["split", "images"], stats_module.per_split_rows(stats))
    _write_csv(stats_dir / "per_source.csv", ["variant", "images"], stats_module.per_source_rows(stats))


def copy_logs(logs_dir: Path, target: Path) -> None:
    """Copy `job.txt`, the per-stage TXT files and `job.jsonl` into the dataset."""
    if not logs_dir.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(logs_dir.iterdir()):
        if path.suffix in (".txt", ".jsonl") and path.is_file():
            shutil.copy2(path, target / path.name)


def zip_folders(zip_path: Path, folders: Sequence[Path], arc_root: Path) -> Path:
    """ZIP `folders` with names relative to `arc_root`; images are stored, text is deflated."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w") as archive:
        for folder in folders:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    method = zipfile.ZIP_STORED if path.suffix.lower() in IMAGE_SUFFIXES else zipfile.ZIP_DEFLATED
                    archive.write(path, path.relative_to(arc_root).as_posix(), compress_type=method)
    temp.replace(zip_path)
    return zip_path


def export_dataset(
    job_dir: Path,
    items: Sequence[Item],
    classes: Sequence[str],
    settings: ExportSettings,
    meta: DatasetMeta,
    log: StageLogger,
    timings: dict[str, float] | None = None,
    progress: Callable[[int, int], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> ExportResult:
    """Write every requested format, the drawn-box folder, stats, logs and ZIPs for a job.

    The dataset and visualized folders are rebuilt from scratch, so a re-export with
    other formats leaves no stale files behind.
    """
    dataset_dir, visualized_dir = job_dir / "dataset", job_dir / "visualized"
    shutil.rmtree(dataset_dir, ignore_errors=True)
    shutil.rmtree(visualized_dir, ignore_errors=True)
    shutil.rmtree(job_dir / "export", ignore_errors=True)  # stale ZIPs of an earlier export
    formats = list(settings.formats)
    names = list(classes) or ["object"]
    yolo.ensure_yolo_split_dirs(dataset_dir)
    if "yolo" not in formats:
        for split in SPLITS:
            shutil.rmtree(dataset_dir / split / "labels", ignore_errors=True)

    result = ExportResult(dataset_dir=dataset_dir)
    per_split: dict[str, list[ExportImage]] = {split: [] for split in SPLITS}
    exportable = [item for item in items if item.status == "ok" and item.split in SPLITS]
    for index, item in enumerate(exportable, start=1):
        if check_cancelled:
            check_cancelled()
        assert item.split is not None
        source = Path(item.path)
        try:
            width, height = (item.width, item.height) if item.width and item.height else image_size(source)
            shutil.copy2(source, dataset_dir / item.split / "images" / source.name)
        except (OSError, ValueError) as error:
            result.failed.append(item.name)
            log.error(f"could not export image: {error}", image=item.name, item_id=item.item_id)
            continue
        written: list[str] = []
        if "yolo" in formats:
            yolo.write_detection_label_file(
                dataset_dir / item.split / "labels" / f"{source.stem}.txt", item.detections, width, height
            )
            written.append("yolo")
        per_split[item.split].append(
            ExportImage(name=source.name, width=width, height=height, split=item.split, detections=item.detections)
        )
        if "coco" in formats:
            written.append("coco")
        if "voc" in formats:
            written.append("voc")
        if settings.visualize:
            try:
                write_visualized(source, visualized_dir / item.split / source.name, item.detections)
                written.append("drawn boxes")
            except ValueError as error:
                log.warning(f"drawn-box image skipped: {error}", image=item.name, item_id=item.item_id)
        result.images += 1
        result.boxes += len(item.detections)
        log.info(
            f"wrote {len(item.detections)} boxes to {item.split} ({', '.join(written) or 'images only'})",
            image=item.name,
            item_id=item.item_id,
            data={"event": "exported", "split": item.split, "boxes": len(item.detections), "formats": written},
        )
        if progress:
            progress(index, len(exportable))

    description = f"AnnotationFlow {meta.job_id}"
    for split in SPLITS:
        if "coco" in formats:
            document = coco.build_coco(per_split[split], names, description, settings.coco_include_scores)
            coco.write_coco(dataset_dir / "annotations" / "coco" / f"instances_{split}.json", document)
        if "voc" in formats:
            voc.write_voc(dataset_dir / "annotations" / "voc" / split, per_split[split], settings.voc_one_based)
    if "yolo" in formats:
        yolo.write_data_yaml(dataset_dir, names, "train/images", "valid/images", "test/images", path_ref=".")

    stats = stats_module.compute_stats(items, names, timings)
    write_stats_files(dataset_dir / "stats", stats)
    meta_with_counts = DatasetMeta(
        job_id=meta.job_id,
        app_version=meta.app_version,
        created=meta.created,
        definition=meta.definition,
        detector=meta.detector,
        counts=stats,
    )
    (dataset_dir / "README.md").write_text(
        render_readme(meta_with_counts, names, formats, settings.visualize), encoding="utf-8"
    )
    if settings.visualize:
        visualized_dir.mkdir(parents=True, exist_ok=True)
        (visualized_dir / "LEGEND.md").write_text(legend_markdown(names), encoding="utf-8")
        result.visualized_dir = visualized_dir
    log.info(
        f"wrote dataset with {result.images} images, {result.boxes} boxes, formats: {', '.join(formats)}",
        data={"event": "export_done", "images": result.images, "classes": names, "formats": formats},
    )
    (job_dir / "export.json").write_text(
        json.dumps(
            {
                "formats": formats,
                "visualize": settings.visualize,
                "zip": settings.make_zip,
                "coco_include_scores": settings.coco_include_scores,
                "voc_one_based": settings.voc_one_based,
                "detector": meta.detector,
                "created": meta.created,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    copy_logs(job_dir / "logs", dataset_dir / "logs")
    if settings.make_zip:
        export_dir = job_dir / "export"
        folders = [dataset_dir] + ([visualized_dir] if settings.visualize else [])
        result.dataset_zip = zip_folders(export_dir / f"{meta.job_id}-dataset.zip", folders, job_dir)
        if settings.visualize:
            result.visualized_zip = zip_folders(export_dir / f"{meta.job_id}-visualized.zip", [visualized_dir], job_dir)
        log.info(
            f"wrote {result.dataset_zip.name} ({result.dataset_zip.stat().st_size} bytes)",
            data={"event": "zip_done", "bytes": result.dataset_zip.stat().st_size},
        )
    return result
