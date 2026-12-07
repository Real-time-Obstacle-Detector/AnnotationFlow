"""Deterministic train/valid/test splitting, optionally grouped by source image (D32)."""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DatasetSplit[T]:
    """Train, validation and test groups of any item type."""

    train: list[T] = field(default_factory=list)
    valid: list[T] = field(default_factory=list)
    test: list[T] = field(default_factory=list)


def _check_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Raise `ValueError` unless the three ratios add up to 1."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")


def split_items[T](
    items: Sequence[T],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> DatasetSplit[T]:
    """Shuffle and split items deterministically.

    Any remainder from integer rounding is assigned to the training split so
    the training set remains the largest split for small datasets.

    Raises:
        ValueError: If the ratios do not add up to 1.
    """
    _check_ratios(train_ratio, val_ratio, test_ratio)

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = int(total * test_ratio)
    train_count += total - (train_count + val_count + test_count)

    return DatasetSplit(
        train=shuffled[:train_count],
        valid=shuffled[train_count : train_count + val_count],
        test=shuffled[train_count + val_count :],
    )


def split_grouped[T](
    items: Sequence[T],
    group_of: Callable[[T], Hashable],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> DatasetSplit[T]:
    """Split so that all items sharing a group key land in the same split.

    Groups are split exactly like single items in `split_items`, so when every
    group has one member the result equals the ungrouped split.
    """
    groups: dict[Hashable, list[T]] = {}
    for item in items:
        groups.setdefault(group_of(item), []).append(item)
    split = split_items(list(groups), train_ratio, val_ratio, test_ratio, seed)

    def expand(keys: list[Hashable]) -> list[T]:
        return [member for key in keys for member in groups[key]]

    return DatasetSplit(train=expand(split.train), valid=expand(split.valid), test=expand(split.test))
