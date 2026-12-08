"""`README.md` of an exported dataset: how it was made (docs: 13-dataset-output, ZIP layout)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DatasetMeta:
    """Facts the README needs besides the images and classes.

    Attributes:
        job_id: Id of the job that made the dataset.
        app_version: AnnotationFlow version.
        created: ISO date of the export.
        definition: The job definition (stages and their configs; contains no secrets).
        detector: Detector facts (`name`, `source`, `runtime`, `device`) or `None`.
        counts: Output of `compute_stats` (split counts, cards, totals).
    """

    job_id: str
    app_version: str
    created: str
    definition: dict[str, Any] = field(default_factory=dict)
    detector: dict[str, Any] | None = None
    counts: dict[str, Any] = field(default_factory=dict)


def _stage_config(definition: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Return the config of stage `name` from a definition, or `None` when the stage is absent."""
    for stage in definition.get("stages", []):
        if stage.get("name") == name:
            config = stage.get("config")
            return dict(config) if isinstance(config, dict) else {}
    return None


def _inline(config: dict[str, Any]) -> str:
    """Render a config dict as `key value, key value` (secrets never appear in definitions)."""
    parts = [
        f"{key} {', '.join(map(str, value)) if isinstance(value, list) else value}"
        for key, value in sorted(config.items())
        if value not in (None, {}, [])
    ]
    return ", ".join(parts) or "defaults"


def render_readme(meta: DatasetMeta, classes: Sequence[str], formats: Sequence[str], visualized: bool) -> str:
    """Return the dataset README as Markdown."""
    split = meta.counts.get("split", {})
    cards = meta.counts.get("cards", {})
    detect = _stage_config(meta.definition, "detect") or {}
    split_cfg = _stage_config(meta.definition, "split") or {}
    detector = meta.detector or {}
    model_ref = detect.get("model_ref", "roboflow:default")
    lines = [
        f"# Dataset {meta.job_id}",
        "",
        f"Created by AnnotationFlow {meta.app_version} on {meta.created}.",
        "",
        "## Model",
        "",
        f"- Detector: {detector.get('name', model_ref)} (source: {detector.get('source', model_ref.split(':')[0])})",
        f"- Model reference: `{model_ref}`",
        f"- Confidence threshold: {detect.get('conf', 'workflow default')}",
        "- Licence: set by the model provider. For a Roboflow workflow, check the licence of the model it runs.",
        "",
        "## Pipeline",
        "",
        "| Stage | Settings |",
        "|---|---|",
    ]
    for stage in meta.definition.get("stages", []):
        config = {key: value for key, value in (stage.get("config") or {}).items() if key != "roboflow"}
        lines.append(f"| {stage.get('name')} | {_inline(config)} |")
    lines += [
        "",
        "## Classes",
        "",
        f"{len(classes)} classes: " + (", ".join(f"`{name}`" for name in classes) or "none"),
        "",
        "## Split",
        "",
        f"Ratios train {split_cfg.get('train', 'default')}, valid {split_cfg.get('val', 'default')}, "
        f"test {split_cfg.get('test', 'default')}; seed {split_cfg.get('seed', 'default')}. "
        "Copies of one source image and frames of one video always stay in the same split.",
        "",
        "| Split | Images |",
        "|---|---|",
        f"| train | {split.get('train', 0)} |",
        f"| valid | {split.get('valid', 0)} |",
        f"| test | {split.get('test', 0)} |",
        f"| not annotated | {split.get('not_annotated', 0)} |",
        "",
        f"Duplicates removed: {cards.get('duplicated', 0)}. Failed: {cards.get('failed', 0)}. "
        f"Skipped: {cards.get('skipped', 0)}.",
        "",
        "## Layout",
        "",
        "- `train/`, `valid/`, `test/`: `images/` (shared by every format)"
        + (" and `labels/` (YOLO)" if "yolo" in formats else ""),
    ]
    if "yolo" in formats:
        lines.append("- `data.yaml`: Ultralytics dataset file (`path: .`).")
    if "coco" in formats:
        lines.append(
            "- `annotations/coco/instances_<split>.json`: COCO. `bbox` is `[x, y, w, h]` in pixels, category ids start "
            "at 1, `file_name` is relative to the split's `images/` folder."
        )
    if "voc" in formats:
        lines.append(
            "- `annotations/voc/<split>/*.xml`: Pascal VOC. Pixel coordinates are 1-based (`xmin = round(x1) + 1`) "
            "unless the dataset was exported with `voc_one_based` off."
        )
    lines += [
        "- `stats/`: `summary.json`, `per_class.csv`, `per_split.csv`, `per_source.csv`.",
        "- `logs/`: `job.txt`, one TXT per stage and `job.jsonl`.",
    ]
    if visualized:
        lines.append("- `../visualized/`: the same images with boxes drawn; `LEGEND.md` lists the class colours.")
    lines += [
        "",
        "Labels were produced by a model and are not hand-checked. Review them before you train.",
        "",
    ]
    return "\n".join(lines)
