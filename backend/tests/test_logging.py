"""Tests for the tagged logger: TXT/JSONL formats, per-tag files, debug handling and redaction."""

import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.core.logging import JobLogger, RedactSecrets, redact, register_secret, unregister_secret


def make_logger(tmp_path: Path, sink: Any = None, debug: bool = False) -> JobLogger:
    """Create a logger with a fixed clock at 10:22:01.481 UTC and a UTC+0 TXT zone."""
    fixed = datetime(2026, 12, 7, 10, 22, 1, 481000, tzinfo=UTC)
    return JobLogger("job_1", tmp_path / "logs", sink=sink, debug=debug, clock=lambda: fixed, local_tz=UTC)


def test_txt_line_columns_match_the_spec(tmp_path: Path) -> None:
    """TXT lines have time, 5-wide level, tag, image and message separated like the spec examples."""
    logger = make_logger(tmp_path)
    logger.info("#compress", "compressed 3.48 MB to 0.41 MB", image="IMG_0042.jpg")
    logger.warning("#privacy", "plate detector failed", image="IMG_0043.jpg")
    logger.error("#detect", "predict failed", image="IMG_0050.jpg")
    logger.info("#job", "job started")
    logger.close()
    lines = (tmp_path / "logs" / "job.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "2026-12-07 10:22:01.481  INFO   #compress  IMG_0042.jpg  compressed 3.48 MB to 0.41 MB"
    assert lines[1] == "2026-12-07 10:22:01.481  WARN   #privacy   IMG_0043.jpg  plate detector failed"
    assert lines[2] == "2026-12-07 10:22:01.481  ERROR  #detect    IMG_0050.jpg  predict failed"
    assert lines[3] == "2026-12-07 10:22:01.481  INFO   #job       -  job started"


def test_txt_uses_the_local_time_zone(tmp_path: Path) -> None:
    """The TXT column is local time while JSONL stays UTC with `Z`."""
    fixed = datetime(2026, 12, 7, 10, 22, 1, 481000, tzinfo=UTC)
    zone = timezone(timedelta(hours=-5))
    logger = JobLogger("job_1", tmp_path / "logs", clock=lambda: fixed, local_tz=zone)
    logger.info("#job", "x")
    logger.close()
    assert (tmp_path / "logs" / "job.txt").read_text().startswith("2026-12-07 05:22:01.481")
    assert json.loads((tmp_path / "logs" / "job.jsonl").read_text())["ts"] == "2026-12-07T10:22:01.481Z"


def test_jsonl_keys_and_per_tag_files(tmp_path: Path) -> None:
    """JSONL carries the documented keys; every tag gets its own TXT file plus `job.txt`."""
    logger = make_logger(tmp_path)
    stage = logger.bind("compress")
    stage.info("compressed", image="a.jpg", item_id="itm_1", data={"bytes_before": 10})
    logger.info("#job", "done")
    logger.close()
    record = json.loads((tmp_path / "logs" / "job.jsonl").read_text().splitlines()[0])
    assert set(record) == {"ts", "seq", "job_id", "level", "tag", "stage", "image", "item_id", "message", "data"}
    assert record["tag"] == "#compress" and record["stage"] == "compress" and record["data"] == {"bytes_before": 10}
    names = {path.name for path in (tmp_path / "logs").iterdir()}
    assert names == {"job.jsonl", "job.txt", "compress.txt"}
    assert "done" not in (tmp_path / "logs" / "compress.txt").read_text()


def test_debug_is_off_by_default_and_never_reaches_the_sink(tmp_path: Path) -> None:
    """Debug records are dropped unless enabled, and even then only go to files."""
    received: list[dict[str, Any]] = []

    class Sink:
        def log(self, record: dict[str, Any]) -> None:
            received.append(record)

    off = make_logger(tmp_path / "off", sink=Sink())
    off.debug("#detect", "hidden")
    off.close()
    assert (
        not (tmp_path / "off" / "logs" / "job.jsonl").exists()
        or "hidden" not in (tmp_path / "off" / "logs" / "job.jsonl").read_text()
    )
    on = make_logger(tmp_path / "on", sink=Sink(), debug=True)
    on.debug("#detect", "visible in files")
    on.info("#detect", "also sent")
    on.close()
    assert "visible in files" in (tmp_path / "on" / "logs" / "job.txt").read_text()
    assert [record["message"] for record in received] == ["also sent"]


def test_redaction_of_hub_tokens_and_authorization() -> None:
    """Hugging Face tokens, KGAT tokens and Authorization headers never survive redaction."""
    token = "hf_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    assert token not in redact(f"downloading with {token} now")
    assert "KGAT_abcdef123456" not in redact("key KGAT_abcdef123456")
    assert redact("Authorization: Bearer abc.def.ghi") == "Authorization: [redacted]"
    assert redact('{"api_key": "rf_secret_value"}') == '{"api_key": "[redacted]"}'
    assert redact("KAGGLE_KEY=0123456789abcdef0123456789abcdef") == "KAGGLE_KEY=[redacted]"


def test_registered_secret_is_redacted_in_files(tmp_path: Path) -> None:
    """A registered secret (the Roboflow key) is removed from messages and data before any sink."""
    register_secret("super-secret-key-123")
    try:
        logger = make_logger(tmp_path)
        logger.error("#roboflow", "call failed with super-secret-key-123", data={"url": "x?k=super-secret-key-123"})
        logger.close()
    finally:
        unregister_secret("super-secret-key-123")
    for path in (tmp_path / "logs").iterdir():
        assert "super-secret-key-123" not in path.read_text()


def test_stdlib_filter_redacts_messages_and_tracebacks(caplog) -> None:
    """The `RedactSecrets` filter cleans stdlib log records, including exception text."""
    log = logging.getLogger("redact-test")
    handler = logging.Handler()
    seen: list[logging.LogRecord] = []
    handler.emit = seen.append  # type: ignore[method-assign]
    handler.addFilter(RedactSecrets())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    token = "hf_" + "Z" * 24
    try:
        raise RuntimeError(f"bad token {token}")
    except RuntimeError:
        log.exception("failed with %s", token)
    assert token not in seen[0].getMessage()
    assert token not in (seen[0].exc_text or "")
