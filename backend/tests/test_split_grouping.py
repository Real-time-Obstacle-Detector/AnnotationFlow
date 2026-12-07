"""Split grouping by `group_id` (IM-06): frames of one video never straddle train, valid and test."""

from __future__ import annotations

import random
from pathlib import Path

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.pipeline.stages.split import SplitConfig, SplitStage, group_key
from app.services.imports import controller
from app.shared.types import Item
from tests.support import make_ctx, make_images, make_video


def make_items(rng: random.Random, groups: int, with_groups: bool = True) -> list[Item]:
    """Items where each group has a random number of members (singles have no group)."""
    items: list[Item] = []
    for number in range(groups):
        size = rng.randint(1, 12)
        group = f"grp_{number}" if with_groups and size > 1 else None
        for member in range(size):
            item_id = f"itm_{number}_{member}"
            items.append(Item(item_id=item_id, source_id=item_id, group_id=group, name=f"{item_id}.jpg", path="x"))
    return items


def test_group_key_prefers_group_then_source() -> None:
    """A video group wins; otherwise the source image id is used."""
    assert group_key(Item(item_id="a", source_id="s", group_id="g", name="a", path="a")) == "g"
    assert group_key(Item(item_id="a", source_id="s", name="a", path="a")) == "s"


def test_groups_never_straddle_splits(tmp_path: Path) -> None:
    """Property: for many random layouts and seeds every group lands in exactly one split."""
    for seed in range(40):
        rng = random.Random(seed)
        items = make_items(rng, groups=rng.randint(3, 30))
        ctx, _ = make_ctx(tmp_path / str(seed), [])
        stage = SplitStage(SplitConfig(train=0.7, val=0.2, test=0.1, seed=seed))
        stage.run(ctx, items)
        by_group: dict[str, set[str | None]] = {}
        for item in items:
            by_group.setdefault(group_key(item), set()).add(item.split)
        assert all(len(splits) == 1 and None not in splits for splits in by_group.values()), seed


def test_video_frames_flow_from_import_to_split(tmp_path: Path, settings: Settings) -> None:
    """Group ids written by the import reach the items through the port and the import stage."""
    from app.bootstrap import wire_ports
    from app.core.ports import imports_port
    from app.pipeline.stages.import_ import ImportConfig, ImportStage
    from app.services.imports import runner

    wire_ports()
    video = make_video(tmp_path / "v.avi", [4, 4, 4, 4, 4, 4])
    with session_scope(get_engine(settings)) as session:
        accepted = controller.create_video(
            session,
            settings,
            video,
            False,
            controller.VideoIn(every_n=1, dedupe_threshold=3),
        )
    assert runner.run_import(settings, accepted.import_id) == "ready"
    port = imports_port()
    files, groups = port.list_files(settings, accepted.import_id), port.file_groups(settings, accepted.import_id)
    assert len(files) == 6 and len(set(groups.values())) == 1
    ctx, _ = make_ctx(tmp_path / "job", files)
    ctx.input_groups = groups
    items = ImportStage(ImportConfig()).run(ctx, [])
    assert {item.group_id for item in items} == set(groups.values())
    SplitStage(SplitConfig(train=0.5, val=0.25, test=0.25, seed=1)).run(ctx, items)
    assert len({item.split for item in items}) == 1


def test_ungrouped_images_still_split_individually(tmp_path: Path) -> None:
    """Without groups the split spreads items across splits as before."""
    items = make_items(random.Random(1), groups=40, with_groups=False)
    ctx, _ = make_ctx(tmp_path, [])
    SplitStage(SplitConfig(train=0.6, val=0.2, test=0.2, seed=3)).run(ctx, items)
    assert {item.split for item in items} == {"train", "valid", "test"}
    make_images(tmp_path / "unused", ["a.png"])
