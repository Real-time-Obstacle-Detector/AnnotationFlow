"""API contract of one-image detection (docs: 05-model-wrappers/API.md `/detect/preview`)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.preprocess import ImageRef


class DetectOneParams(BaseModel):
    """Detection parameters of a test run."""

    conf: float | None = Field(default=None, ge=0, le=1)
    iou: float | None = Field(default=None, ge=0, le=1)
    classes: list[str] | None = None
    device: str = "auto"
    prompts: list[str] | None = None
    text_conf: float | None = Field(default=None, ge=0, le=1)
    refine: str | None = None


class DetectOneRequest(BaseModel):
    """Body of `POST /detect/preview`."""

    model_ref: str
    image: ImageRef
    params: DetectOneParams = Field(default_factory=DetectOneParams)


class ModelTestRequest(BaseModel):
    """JSON body of `POST /models/{id}/test`."""

    import_id: str
    file_id: str
    params: DetectOneParams = Field(default_factory=DetectOneParams)


class DetectionOut(BaseModel):
    """One detection in pixels of the tested image; `box` is `[x1, y1, x2, y2]`."""

    class_name: str
    class_id: int
    score: float
    box: list[float]


class ImageSize(BaseModel):
    """Size of the tested image."""

    width: int
    height: int


class Timing(BaseModel):
    """Milliseconds spent loading the model (0 when it was already loaded) and predicting."""

    load: float
    predict: float


class DetectOneOut(BaseModel):
    """Detections of one image with an overlay picture."""

    detections: list[DetectionOut]
    image: ImageSize
    overlay_url: str
    timing_ms: Timing
    device: str
