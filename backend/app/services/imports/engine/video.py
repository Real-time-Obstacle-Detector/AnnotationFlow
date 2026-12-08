"""Video import: turn a video into JPEG frames with OpenCV `VideoCapture`.

Frames are chosen by `every_n` or `frames_per_second`, capped by `max_frames`, and
frames that look almost identical to the previously saved one (mean absolute grey
difference below a threshold) are dropped. Saved frames are named
`<video-stem>_f<frame:06d>.jpg` and share one `group_id`. See docs: 11-image-importing/README.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

JPEG_QUALITY = 95
COMPARE_WIDTH = 160


class VideoUnreadable(Exception):
    """OpenCV could not open the file or read a frame from it."""


@dataclass(frozen=True)
class VideoInfo:
    """Facts read from the container header."""

    fps: float
    frames: int
    duration_s: float
    width: int
    height: int


@dataclass
class FrameResult:
    """Outcome of one extraction."""

    saved: list[Path]
    frames_read: int
    dropped_similar: int


def probe_video(path: Path) -> VideoInfo:
    """Open a video and return its fps, frame count, duration and size.

    Raises:
        VideoUnreadable: If OpenCV cannot open it or finds no frames.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoUnreadable(f"'{path.name}' could not be opened as a video.")
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames <= 0:
            raise VideoUnreadable(f"'{path.name}' has no readable frames.")
        return VideoInfo(
            fps=round(fps, 3),
            frames=frames,
            duration_s=round(frames / fps, 2),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()


def frame_step(fps: float, every_n: int | None, frames_per_second: float | None) -> int:
    """Return how many source frames to advance between saved frames (at least 1)."""
    if frames_per_second:
        return max(1, round(fps / frames_per_second))
    return max(1, every_n or 1)


def _signature(frame: np.ndarray) -> np.ndarray:
    """Return a small grey version of a frame for the similarity check."""
    height, width = frame.shape[:2]
    scale = COMPARE_WIDTH / max(width, 1)
    small = cv2.resize(frame, (COMPARE_WIDTH, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)


def extract_frames(
    path: Path,
    out_dir: Path,
    *,
    every_n: int | None = None,
    frames_per_second: float | None = None,
    max_frames: int | None = None,
    dedupe_threshold: float = 3.0,
    on_frame: Callable[[Path, int], None] | None = None,
    on_dropped: Callable[[int], None] | None = None,
) -> FrameResult:
    """Save selected frames of `path` as JPEG files in `out_dir`.

    Args:
        path: Video file.
        out_dir: Folder for the frames (created).
        every_n: Save every Nth frame (default 1 when no rate is given).
        frames_per_second: Save about this many frames per second of video; wins over `every_n`.
        max_frames: Stop after this many saved frames.
        dedupe_threshold: Drop a frame whose mean absolute grey difference from the last
            saved frame is below this value (0 disables the check).
        on_frame: Called with `(saved_path, frame_index)` after each save.
        on_dropped: Called with the frame index of each dropped near-duplicate.

    Raises:
        VideoUnreadable: If the video cannot be opened.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoUnreadable(f"'{path.name}' could not be opened as a video.")
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    step = frame_step(fps, every_n, frames_per_second)
    saved: list[Path] = []
    dropped = 0
    index = -1
    previous: np.ndarray | None = None
    try:
        while True:
            if max_frames is not None and len(saved) >= max_frames:
                break
            if not capture.grab():
                break
            index += 1
            if index % step:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            if dedupe_threshold > 0:
                signature = _signature(frame)
                if previous is not None and float(np.abs(signature - previous).mean()) < dedupe_threshold:
                    dropped += 1
                    if on_dropped:
                        on_dropped(index)
                    continue
                previous = signature
            target = out_dir / f"{path.stem}_f{index:06d}.jpg"
            cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            saved.append(target)
            if on_frame:
                on_frame(target, index)
    finally:
        capture.release()
    return FrameResult(saved=saved, frames_read=index + 1, dropped_similar=dropped)
