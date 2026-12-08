"""Deterministic per-image random streams.

`seed_for(seed, key, op)` hashes the job seed, a stable image key (its file name) and
the op entry, so re-running a job with the same seed on the same import reproduces every
augmented copy exactly. The docs name the key `source_id`; item ids are random per run,
so the file name is used instead to keep the promise.
"""

from __future__ import annotations

import hashlib

import numpy as np


def seed_for(seed: int, key: str, op: str) -> int:
    """Return a 64-bit seed for one (job seed, image, op entry) triple."""
    digest = hashlib.sha256(f"{seed}|{key}|{op}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rng_for(seed: int, key: str, op: str) -> np.random.Generator:
    """Return the NumPy generator for `seed_for(seed, key, op)`."""
    return np.random.default_rng(seed_for(seed, key, op))
