"""Video frame extraction with OpenCV (IM-05)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.imports.engine.video import VideoUnreadable, extract_frames, frame_step, probe_video
from tests.support import make_video


def test_probe_reports_fps_frames_and_size(tmp_path: Path) -> None:
    """The container header gives fps, frame count, duration and size."""
    info = probe_video(make_video(tmp_path / "v.avi", [20], fps=10))
    assert (info.fps, info.frames, info.duration_s, info.width, info.height) == (10.0, 20, 2.0, 64, 48)


def test_every_n_with_dedupe_disabled(tmp_path: Path) -> None:
    """Every 5th frame of 20 gives 4 frames named by their frame index."""
    video = make_video(tmp_path / "clip one.avi", [10, 10])
    result = extract_frames(video, tmp_path / "out", every_n=5, dedupe_threshold=0)
    assert [p.name for p in result.saved] == [f"clip one_f{i:06d}.jpg" for i in (0, 5, 10, 15)]
    assert result.frames_read == 20 and result.dropped_similar == 0


def test_frames_per_second_sets_the_step(tmp_path: Path) -> None:
    """At 10 fps, 2 frames per second means every 5th frame."""
    assert frame_step(10.0, None, 2.0) == 5 and frame_step(30.0, 7, None) == 7 and frame_step(30.0, None, None) == 1
    result = extract_frames(
        make_video(tmp_path / "v.avi", [20]), tmp_path / "o", frames_per_second=2, dedupe_threshold=0
    )
    assert len(result.saved) == 4


def test_near_identical_frames_are_dropped(tmp_path: Path) -> None:
    """Two flat scenes produce two frames when the similarity check is on."""
    video = make_video(tmp_path / "v.avi", [10, 10, 10])
    result = extract_frames(video, tmp_path / "o", every_n=2, dedupe_threshold=3)
    assert [p.name for p in result.saved] == ["v_f000000.jpg", "v_f000010.jpg", "v_f000020.jpg"]
    assert result.dropped_similar == 12


def test_max_frames_caps_the_output(tmp_path: Path) -> None:
    """Extraction stops after `max_frames` saved frames."""
    result = extract_frames(
        make_video(tmp_path / "v.avi", [30]), tmp_path / "o", every_n=1, max_frames=3, dedupe_threshold=0
    )
    assert len(result.saved) == 3


def test_unreadable_video(tmp_path: Path) -> None:
    """A file that is not a video raises `VideoUnreadable`."""
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all")
    with pytest.raises(VideoUnreadable):
        probe_video(bad)
    with pytest.raises(VideoUnreadable):
        extract_frames(bad, tmp_path / "o")
