"""Prefixed id factory (`job_`, `imp_`, `pre_`, `mdl_`, `dl_`, `rt_`, `h_`, `itm_`, `grp_`) built from uuid4 hex."""

from __future__ import annotations

import uuid

PREFIXES = {"job", "imp", "pre", "mdl", "dl", "rt", "itm", "grp", "h", "exp"}


def new_id(prefix: str) -> str:
    """Return a new id such as `job_3f2a...`.

    Args:
        prefix: One of `PREFIXES`.

    Raises:
        ValueError: If the prefix is unknown.
    """
    if prefix not in PREFIXES:
        raise ValueError(f"unknown id prefix: {prefix}")
    return f"{prefix}_{uuid.uuid4().hex}"
