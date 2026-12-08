"""Build the deterministic ROD test subsets (docs: 15-testing-with-rod, task T-01).

Usage:
    python scripts/make_rod_subsets.py --root /path/to/ROD [--out ~/.annotationflow/testdata/rod]
    python scripts/make_rod_subsets.py            # downloads ROD once with kagglehub (needs network)

The dataset must be in YOLO layout (`images/<split>` + `labels/<split>` or `<split>/images` +
`<split>/labels`, plus `data.yaml` with `names`). Subsets are lists of file names written to
`subsets.json` together with the dataset version; images are symlinked, never copied, and
nothing is committed to the repository. Running twice yields identical lists (seed 42).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageStat

SEED = 42
SIZES = {"smoke": 20, "privacy": 100, "lowlight": 30, "compress": 50, "augment": 10}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATASET_SLUG = "abtinzandi/obstacle-detection-dataset"


def find_split(root: Path, split: str) -> tuple[Path, Path]:
    """Return `(images_dir, labels_dir)` of a split in either common YOLO layout."""
    for images, labels in (
        (root / "images" / split, root / "labels" / split),
        (root / split / "images", root / split / "labels"),
    ):
        if images.is_dir():
            return images, labels
    raise FileNotFoundError(f"no '{split}' split under {root}")


def class_names(root: Path) -> list[str]:
    """Read class names from `data.yaml`."""
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8")).get("names", [])
    return list(names.values()) if isinstance(names, dict) else [str(n) for n in names]


def label_classes(label_file: Path) -> set[int]:
    """Class ids used in one YOLO label file (empty when it is missing)."""
    if not label_file.exists():
        return set()
    return {int(line.split()[0]) for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()}


def mean_luma(path: Path) -> float:
    """Mean brightness (0-255) of an image."""
    with Image.open(path) as image:
        return float(ImageStat.Stat(image.convert("L")).mean[0])


def build_subsets(root: Path, seed: int = SEED, sizes: dict[str, int] | None = None) -> dict[str, list[str]]:
    """Pick the subsets from the test split."""
    sizes = sizes or SIZES
    images_dir, labels_dir = find_split(root, "test")
    names = class_names(root)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    classes = {p.name: label_classes(labels_dir / f"{p.stem}.txt") for p in files}
    rng = random.Random(seed)

    # smoke: at least one image per class (rarest first), then random fill.
    smoke: list[str] = []
    by_class: dict[int, list[str]] = {}
    for name, ids in classes.items():
        for class_id in ids:
            by_class.setdefault(class_id, []).append(name)
    for class_id in sorted(by_class, key=lambda c: (len(by_class[c]), c)):
        if len(smoke) >= sizes["smoke"]:
            break
        if not any(class_id in classes[s] for s in smoke):
            smoke.append(rng.choice(sorted(by_class[class_id])))
    rest = [p.name for p in files if p.name not in smoke]
    rng.shuffle(rest)
    smoke += rest[: max(0, sizes["smoke"] - len(smoke))]
    smoke = sorted(smoke[: sizes["smoke"]])

    wanted = {i for i, n in enumerate(names) if n.lower() in {"person", "car"}}
    privacy_pool = sorted(n for n, ids in classes.items() if ids & wanted)
    rng.shuffle(privacy_pool)

    lowlight = [n for _, n in sorted((mean_luma(images_dir / n), n) for n in classes)[: sizes["lowlight"]]]
    compress = [n for _, n in sorted((-(images_dir / n).stat().st_size, n) for n in classes)[: sizes["compress"]]]
    return {
        "smoke": smoke,
        "privacy": sorted(privacy_pool[: sizes["privacy"]]),
        "lowlight": sorted(lowlight),
        "compress": sorted(compress),
        "augment": smoke[: sizes["augment"]],
        "eval": [p.name for p in files],
    }


def write_subsets(root: Path, out: Path, subsets: dict[str, list[str]], version: str) -> None:
    """Symlink the subset images and write `subsets.json`."""
    images_dir, labels_dir = find_split(root, "test")
    out.mkdir(parents=True, exist_ok=True)
    for name, members in subsets.items():
        if name == "eval":
            continue  # the full test split is addressed in place, not linked
        for kind, source in (("images", images_dir), ("labels", labels_dir)):
            target = out / name / kind
            target.mkdir(parents=True, exist_ok=True)
            for member in members:
                src = source / (member if kind == "images" else f"{Path(member).stem}.txt")
                link = target / src.name
                if src.exists() and not link.exists():
                    link.symlink_to(src)
    (out / "subsets.json").write_text(
        json.dumps(
            {"dataset": DATASET_SLUG, "version": version, "seed": SEED, "root": str(root), "subsets": subsets}, indent=2
        ),
        encoding="utf-8",
    )


def download() -> Path:
    """Download ROD once with kagglehub (network; optional dependency)."""
    try:
        import kagglehub  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        sys.exit("kagglehub is not installed: pip install kagglehub, or pass --root with a local copy.")
    return Path(kagglehub.dataset_download(DATASET_SLUG))


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root", type=Path, help="Local ROD folder (YOLO layout). Downloads with kagglehub when omitted."
    )
    parser.add_argument("--out", type=Path, default=Path.home() / ".annotationflow" / "testdata" / "rod")
    parser.add_argument("--version", default="unknown", help="Dataset version label stored in subsets.json.")
    args = parser.parse_args(argv)
    root = args.root or download()
    subsets = build_subsets(root)
    write_subsets(root, args.out, subsets, args.version)
    print(f"wrote {args.out / 'subsets.json'}: " + ", ".join(f"{k}={len(v)}" for k, v in subsets.items()))


if __name__ == "__main__":
    main()
