"""YOLO label, data.yaml and train/valid/test folder writers. See docs: 13-dataset-output."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.shared.splitting import DatasetSplit, split_items


def _normalized(value: float, divisor: int) -> float:
    """Normalize a pixel value and clamp it into YOLO's expected 0..1 range."""
    if divisor <= 0:
        raise ValueError("image dimensions must be positive")
    return max(0.0, min(1.0, value / divisor))


def prediction_to_yolo_row(
    prediction: Mapping[str, Any],
    image_width: int,
    image_height: int,
) -> str:
    """Convert one Roboflow-style detection into a YOLO label row.

    Roboflow object detections use pixel-space center coordinates and box
    dimensions. YOLO detection labels use the same center-based shape after
    normalizing each coordinate by the image width or height.
    """
    class_id = int(prediction["class_id"])
    x_center = _normalized(float(prediction["x"]), image_width)
    y_center = _normalized(float(prediction["y"]), image_height)
    width = _normalized(float(prediction["width"]), image_width)
    height = _normalized(float(prediction["height"]), image_height)

    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def write_label_file(
    label_path: Path,
    predictions: Sequence[Mapping[str, Any]],
    image_width: int,
    image_height: int,
) -> Path:
    """Write a YOLO `.txt` label file for one image."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        prediction_to_yolo_row(prediction, image_width=image_width, image_height=image_height)
        for prediction in predictions
    ]
    content = "".join(f"{row}\n" for row in rows)
    label_path.write_text(content, encoding="utf-8")
    return label_path


def write_data_yaml(
    dataset_dir: Path,
    class_names: Sequence[str],
    train_ref: str = "../train/images",
    val_ref: str = "../valid/images",
    test_ref: str = "../test/images",
) -> Path:
    """Write a YOLOv8-compatible `data.yaml` file."""
    if not class_names:
        raise ValueError("class_names must contain at least one class")

    dataset_dir.mkdir(parents=True, exist_ok=True)
    names_literal = "[" + ", ".join(repr(name) for name in class_names) + "]"
    content = (
        f"train: {train_ref}\n"
        f"val: {val_ref}\n"
        f"test: {test_ref}\n\n"
        f"nc: {len(class_names)}\n"
        f"names: {names_literal}\n"
    )
    data_yaml_path = dataset_dir / "data.yaml"
    data_yaml_path.write_text(content, encoding="utf-8")
    return data_yaml_path


@dataclass(frozen=True)
class DatasetItem:
    """One image and its matching YOLO label file."""

    image_path: Path
    label_path: Path


def ensure_yolo_split_dirs(output_dir: Path) -> None:
    """Create YOLO train/valid/test image and label directories."""
    for split_name in ("train", "valid", "test"):
        (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)


def copy_split_items(items: Sequence[DatasetItem], output_dir: Path, split_name: str) -> None:
    """Copy one split's images and labels into the YOLO directory layout."""
    for item in items:
        shutil.copy2(item.image_path, output_dir / split_name / "images" / item.image_path.name)
        shutil.copy2(item.label_path, output_dir / split_name / "labels" / item.label_path.name)


def write_split_dataset(
    items: Sequence[DatasetItem],
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> DatasetSplit[DatasetItem]:
    """Split items and copy them into a YOLO train/valid/test dataset."""
    dataset_split = split_items(items, train_ratio, val_ratio, test_ratio, seed)
    ensure_yolo_split_dirs(output_dir)
    copy_split_items(dataset_split.train, output_dir, "train")
    copy_split_items(dataset_split.valid, output_dir, "valid")
    copy_split_items(dataset_split.test, output_dir, "test")
    return dataset_split
