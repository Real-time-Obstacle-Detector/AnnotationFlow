"""List pagination: `?page=1&page_size=50` and the `{items, page, page_size, total, total_pages}` body."""

from __future__ import annotations

import math

from pydantic import BaseModel


class Page[T](BaseModel):
    """One page of a list response."""

    items: list[T]
    page: int
    page_size: int
    total: int
    total_pages: int


def make_page[T](items: list[T], page: int, page_size: int, total: int) -> Page[T]:
    """Wrap rows in a `Page`."""
    return Page(
        items=items,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=math.ceil(total / page_size) if total else 0,
    )
