"""The ROD subset script is deterministic and works on a tiny generated YOLO dataset (no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_rod_subsets.py"
spec = importlib.util.spec_from_file_location("make_rod_subsets", SCRIPT)
assert spec and spec.loader
rod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rod)


def make_dataset(root: Path, count: int = 30) -> None:
    """Write a fake YOLO dataset with a `test` split and three classes."""
    images, labels = root / "images" / "test", root / "labels" / "test"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (root / "data.yaml").write_text("names: [Person, Car, Bus]\n", encoding="utf-8")
    for i in range(count):
        Image.new("RGB", (32, 24), (i * 8 % 256,) * 3).save(images / f"im_{i:03d}.jpg")
        (labels / f"im_{i:03d}.txt").write_text(f"{i % 3} 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def test_subsets_are_deterministic_and_cover_every_class(tmp_path: Path) -> None:
    make_dataset(tmp_path / "rod")
    sizes = {"smoke": 6, "privacy": 8, "lowlight": 4, "compress": 5, "augment": 3}
    first = rod.build_subsets(tmp_path / "rod", sizes=sizes)
    second = rod.build_subsets(tmp_path / "rod", sizes=sizes)
    assert first == second
    assert len(first["smoke"]) == 6
    labels = tmp_path / "rod" / "labels" / "test"
    covered = {
        int(line.split()[0])
        for n in first["smoke"]
        for line in (labels / f"{Path(n).stem}.txt").read_text().splitlines()
    }
    assert covered == {0, 1, 2}
    assert len(first["eval"]) == 30
    assert all(int((labels / f"{Path(n).stem}.txt").read_text().split()[0]) in (0, 1) for n in first["privacy"])


def test_write_subsets_links_images_and_records_version(tmp_path: Path) -> None:
    make_dataset(tmp_path / "rod")
    subsets = rod.build_subsets(
        tmp_path / "rod", sizes={"smoke": 4, "privacy": 4, "lowlight": 2, "compress": 2, "augment": 2}
    )
    out = tmp_path / "out"
    rod.write_subsets(tmp_path / "rod", out, subsets, "v1")
    data = json.loads((out / "subsets.json").read_text())
    assert data["version"] == "v1" and data["seed"] == 42
    assert len(list((out / "smoke" / "images").iterdir())) == 4
    assert len(list((out / "smoke" / "labels").iterdir())) == 4
