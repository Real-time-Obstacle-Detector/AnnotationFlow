"""Dataset statistics computed from a job's items (docs: 12-logs-and-statistics/API).

One pure function serves three callers: the stats API (live and finished jobs),
the `stats/` files inside the exported dataset and the dataset README. The pie of
the UI is `split`; the three cards below it are `cards`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from app.shared.types import Item

SPLITS = ("train", "valid", "test")
NOT_ANNOTATED_REASONS = ("no_detections", "predict_failed")


def compute_stats(
    items: Sequence[Item], classes: Sequence[str], timings: dict[str, float] | None = None
) -> dict[str, Any]:
    """Aggregate items into the stats document.

    Args:
        items: The job's working set (final, or the latest persisted while running).
        classes: Class names in YOLO id order.
        timings: Seconds per finished stage.

    Returns:
        A JSON-ready dict with `split`, `cards`, `classes`, `sources`, `privacy`,
        `compression`, `timings_s` and `totals`.
    """
    ok = [item for item in items if item.status == "ok"]
    split_counts = Counter(item.split for item in ok if item.split in SPLITS)
    not_annotated = sum(
        1 for item in items if item.status in ("skipped", "failed") and item.reason in NOT_ANNOTATED_REASONS
    )
    skipped = Counter(item.reason or "unknown" for item in items if item.status == "skipped")
    failed = Counter(item.reason or "unknown" for item in items if item.status == "failed")
    duplicated = sum(1 for item in items if item.status == "duplicate")

    names = list(classes)
    boxes: dict[str, Counter[str]] = {name: Counter() for name in names}
    images_with: dict[str, int] = dict.fromkeys(names, 0)
    for item in ok:
        if item.split not in SPLITS:
            continue
        seen: set[str] = set()
        for detection in item.detections:
            boxes.setdefault(detection.class_name, Counter())[item.split] += 1
            seen.add(detection.class_name)
        for name in seen:
            images_with[name] = images_with.get(name, 0) + 1

    return {
        "split": {
            "train": split_counts["train"],
            "valid": split_counts["valid"],
            "test": split_counts["test"],
            "not_annotated": not_annotated,
            "pending": sum(1 for item in ok if item.split not in SPLITS),
        },
        "cards": {
            "duplicated": duplicated,
            "failed": sum(failed.values()),
            "skipped": sum(skipped.values()),
            "skipped_reasons": dict(skipped),
            "failed_reasons": dict(failed),
        },
        "classes": [
            {
                "name": name,
                "boxes": {split: boxes[name][split] for split in SPLITS},
                "images": images_with.get(name, 0),
            }
            for name in boxes
        ],
        "sources": dict(Counter(item.variant for item in ok)),
        "privacy": None,
        "compression": None,
        "timings_s": {name: round(seconds, 3) for name, seconds in (timings or {}).items()},
        "totals": {"items": len(items), "ok": len(ok), "boxes": sum(len(item.detections) for item in ok)},
    }


def per_class_rows(stats: dict[str, Any]) -> list[list[Any]]:
    """Rows of `per_class.csv`: class, boxes per split and images containing the class."""
    return [
        [entry["name"], *(entry["boxes"][split] for split in SPLITS), sum(entry["boxes"].values()), entry["images"]]
        for entry in stats["classes"]
    ]


def per_split_rows(stats: dict[str, Any]) -> list[list[Any]]:
    """Rows of `per_split.csv`: images per split and the not annotated count."""
    split = stats["split"]
    return [[name, split[name]] for name in (*SPLITS, "not_annotated")]


def per_source_rows(stats: dict[str, Any]) -> list[list[Any]]:
    """Rows of `per_source.csv`: images per variant (original or augmentation op)."""
    return [[variant, count] for variant, count in sorted(stats["sources"].items())]
