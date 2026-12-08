"""Plumbing shared by the four pre-processing services (privacy, enhance, compress, augment).

* `OpInfo` describes one op or algorithm for the `GET .../ops` listings.
* `ImageRef` names one file of an import; `resolve_image()` turns it into a path.
* `PreviewStore` keeps before/after/overlay WebP files for one hour so the browser can
  show a slider; `GET /api/v1/previews/{id}/{kind}.webp` serves them.
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.ports import imports_port
from app.shared.cvimage import PREVIEW_DISPLAY_MAX_SIDE, ImageReadError, fit_max_side, load_bgr

PREVIEW_TTL_S = 3600.0
PREVIEW_KINDS = ("before", "after", "overlay")


@dataclass(frozen=True)
class OpInfo:
    """Static facts about one op or algorithm (what `GET .../ops` lists).

    Attributes:
        id: Stable id used in URLs and stage configs.
        title: Short human title.
        group: Grouping label for the UI (for example `contrast`).
        params: Pydantic model of the op's parameters (also the JSON schema source).
        doc: Path of the docs card.
        cost: Qualitative cost on a 1280 px image.
        hint: Optional machine-readable hint shown by the UI.
    """

    id: str
    title: str
    group: str
    params: type[BaseModel]
    doc: str
    cost: str = "low"
    hint: str | None = None

    def schema(self) -> dict[str, Any]:
        """Return the JSON schema of the parameters (defaults, ranges, enums) for the generic params form."""
        return self.params.model_json_schema()


def parse_params[P: BaseModel](model: type[P], raw: dict[str, Any] | None) -> P:
    """Validate raw parameters.

    Raises:
        ApiError: `422 params_invalid` with `details.fields`.
    """
    try:
        return model.model_validate(raw or {})
    except ValidationError as error:
        fields = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in error.errors()]
        raise ApiError("params_invalid", "The parameters are not valid.", 422, {"fields": fields}) from error


class ImageRef(BaseModel):
    """One file of an import, as used by every preview body."""

    import_id: str
    file_id: str


def resolve_image(settings: Settings, ref: ImageRef) -> Path:
    """Return the file path of `ref`.

    Raises:
        ApiError: `404 image_not_found`.
    """
    path = imports_port().resolve_file(settings, ref.import_id, ref.file_id)
    if path is None:
        raise ApiError(
            "image_not_found",
            "That image is not in the import.",
            404,
            {"import_id": ref.import_id, "file_id": ref.file_id},
        )
    return path


def load_image(settings: Settings, ref: ImageRef) -> tuple[Path, np.ndarray]:
    """Resolve and decode an image ref.

    Raises:
        ApiError: `404 image_not_found` or `422 image_unreadable`.
    """
    path = resolve_image(settings, ref)
    try:
        return path, load_bgr(path)
    except ImageReadError as error:
        raise ApiError("image_unreadable", str(error), 422, {"file_id": ref.file_id}) from error


class PreviewLinks(BaseModel):
    """URLs of one stored preview."""

    preview_id: str
    before_url: str
    after_url: str
    overlay_url: str | None = None


class PreviewStore:
    """Stores display WebPs under `<home>/previews/<id>/` and expires them after an hour."""

    def __init__(self, settings: Settings, ttl_s: float = PREVIEW_TTL_S) -> None:
        self.root = settings.home / "previews"
        self.ttl_s = ttl_s

    def save(self, before: np.ndarray, after: np.ndarray, overlay: np.ndarray | None = None) -> PreviewLinks:
        """Write the display copies (longest side at most 1024 px) and return their URLs."""
        self.purge()
        preview_id = "pv_" + uuid.uuid4().hex[:12]
        folder = self.root / preview_id
        folder.mkdir(parents=True, exist_ok=True)
        images = {"before": before, "after": after, **({"overlay": overlay} if overlay is not None else {})}
        for kind, image in images.items():
            ok, data = cv2.imencode(
                ".webp", fit_max_side(image, PREVIEW_DISPLAY_MAX_SIDE), [cv2.IMWRITE_WEBP_QUALITY, 85]
            )
            if not ok:
                raise ApiError("preview_failed", "The preview image could not be encoded.", 500)
            (folder / f"{kind}.webp").write_bytes(data.tobytes())
        base = f"/api/v1/previews/{preview_id}"
        return PreviewLinks(
            preview_id=preview_id,
            before_url=f"{base}/before.webp",
            after_url=f"{base}/after.webp",
            overlay_url=f"{base}/overlay.webp" if overlay is not None else None,
        )

    def path(self, preview_id: str, kind: str) -> Path:
        """Return a stored preview file.

        Raises:
            ApiError: `404 preview_expired`.
        """
        folder = self.root / preview_id
        target = folder / f"{kind}.webp"
        valid = kind in PREVIEW_KINDS and preview_id.startswith("pv_") and preview_id.isidentifier()
        if not valid or not target.is_file() or time.time() - target.stat().st_mtime > self.ttl_s:
            raise ApiError("preview_expired", "This preview is gone; make a new one.", 404)
        return target

    def purge(self) -> None:
        """Delete previews older than the TTL."""
        if not self.root.is_dir():
            return
        now = time.time()
        for folder in self.root.iterdir():
            try:
                if folder.is_dir() and now - folder.stat().st_mtime > self.ttl_s:
                    shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                continue
