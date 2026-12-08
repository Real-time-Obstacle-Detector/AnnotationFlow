"""Runs a `CompressConfig` on one image: geometry, quantisation, then the chosen codec.

Shared by the stage and by the chain preview so both do exactly the same work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.services.preprocess.compress.engine import avif, color_quantization, jpeg, letterbox, png, resize, webp
from app.services.preprocess.compress.engine.types import Geometry
from app.services.preprocess.compress.schemas import CompressConfig
from app.shared.cvimage import encode

EXTENSIONS = {"jpg": ".jpg", "webp": ".webp", "avif": ".avif", "png": ".png"}


@dataclass
class Outcome:
    """Result of running a config on one image.

    Attributes:
        image: Pixels before the codec (after geometry and quantisation).
        encoded: Final encoded bytes.
        ext: Extension of `encoded`.
        flags: The `imwrite` flags used, saved so later stages can write copies the same way.
        geometry: Pixel map when the size changed.
        quantized: Whether colours were reduced.
        steps: `(name, image)` after each step, only filled when `keep_steps` was set.
    """

    image: np.ndarray
    encoded: bytes
    ext: str
    flags: list[int]
    geometry: Geometry | None = None
    quantized: bool = False
    steps: list[tuple[str, np.ndarray]] = field(default_factory=list)


def codec_flags(config: CompressConfig) -> list[int]:
    """Return the `imwrite` flags of the configured format."""
    return {
        "jpg": lambda: jpeg.flags(config.jpeg),
        "webp": lambda: webp.flags(config.webp),
        "avif": lambda: avif.flags(config.avif),
        "png": lambda: png.flags(config.png),
    }[config.format]()


def encode_final(image: np.ndarray, config: CompressConfig) -> bytes:
    """Encode with the configured codec.

    Raises:
        AlgorithmUnavailableError: For AVIF in a build without libavif.
    """
    if config.format == "avif":
        return avif.encode_image(image, config.avif)
    return encode(image, EXTENSIONS[config.format], codec_flags(config))


def run_config(image: np.ndarray, config: CompressConfig, keep_steps: bool = False) -> Outcome:
    """Apply geometry, quantisation and the codec to one BGR image."""
    geometry: Geometry | None = None
    steps: list[tuple[str, np.ndarray]] = []
    if config.resize is not None:
        result = resize.apply(image, config.resize)
        image, geometry = result.image, result.geometry
        steps.append(("resize", image))
    elif config.letterbox is not None:
        result = letterbox.apply(image, config.letterbox)
        image, geometry = result.image, result.geometry
        steps.append(("letterbox", image))
    quantized = config.quantize is not None
    if config.quantize is not None:
        image = color_quantization.quantize(image, config.quantize)
        steps.append(("color_quantization", image))
    encoded = encode_final(image, config)
    return Outcome(
        image=image,
        encoded=encoded,
        ext=EXTENSIONS[config.format],
        flags=codec_flags(config),
        geometry=geometry,
        quantized=quantized,
        steps=steps if keep_steps else [],
    )
