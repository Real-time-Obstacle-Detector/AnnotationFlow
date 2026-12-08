"""Tagged job logger with JSONL and per-tag TXT sinks, plus secret redaction.

Every line carries a searchable `#tag` (for example `#compress`), the image it is
about and a plain-English message. Records go to `logs/job.jsonl` (searchable),
to `logs/<tag>.txt` (one file per tag) and to `logs/job.txt` (everything), and
optionally to the SSE event stream. `RedactSecrets` removes tokens and API keys
before anything is written. See docs: 12-logs-and-statistics/LOG-FORMAT and
01-system-design/06-security-and-privacy.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import IO, Any, Protocol

from app.core.timeutil import utcnow

REDACTED = "[redacted]"
LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}
TXT_LEVEL = {"debug": "DEBUG", "info": "INFO", "warning": "WARN", "error": "ERROR"}

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), REDACTED),
    (re.compile(r"KGAT_[A-Za-z0-9]+"), REDACTED),
    (re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+|token\s+)?[^\s,;'\"}]+"), rf"\1{REDACTED}"),
    (
        re.compile(
            r"(?i)([\"']?(?:api[_-]?key|kaggle[_-]?key|access[_-]?token|secret)[\"']?\s*[:=]\s*[\"']?)([^\s\"',}&]+)"
        ),
        rf"\1{REDACTED}",
    ),
]
_registered: set[str] = set()
_registered_lock = threading.Lock()


def register_secret(value: str | None) -> None:
    """Remember an exact secret value (for example the Roboflow key) so it is redacted everywhere."""
    if value and len(value) >= 6:
        with _registered_lock:
            _registered.add(value)


def unregister_secret(value: str | None) -> None:
    """Forget a secret registered with `register_secret` (call when the run ends)."""
    with _registered_lock:
        _registered.discard(value or "")


def redact(text: str) -> str:
    """Return `text` with known token patterns and registered secrets replaced by `[redacted]`."""
    with _registered_lock:
        secrets = sorted(_registered, key=len, reverse=True)
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_obj(value: Any) -> Any:
    """Redact every string inside a JSON-like structure."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: redact_obj(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [redact_obj(item) for item in value]
    return value


class RedactSecrets(logging.Filter):
    """`logging` filter that redacts the message, its arguments and the traceback of each record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite the record in place and keep it."""
        record.msg = redact(record.getMessage())
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


def install_redaction(logger: logging.Logger | None = None) -> None:
    """Attach `RedactSecrets` to every handler of `logger` (default: root). Safe to call twice."""
    target = logger or logging.getLogger()
    for handler in target.handlers:
        if not any(isinstance(existing, RedactSecrets) for existing in handler.filters):
            handler.addFilter(RedactSecrets())


class LogRecordSink(Protocol):
    """Receiver of log records, for example the SSE event emitter."""

    def log(self, record: dict[str, Any]) -> None:
        """Handle one record."""


def _slug(tag: str) -> str:
    """Return a safe file stem for a tag (`#compress` -> `compress`)."""
    return re.sub(r"[^a-z0-9_-]+", "-", tag.lstrip("#").lower()).strip("-") or "misc"


def normalize_tag(tag: str) -> str:
    """Return the tag with exactly one leading `#`."""
    return "#" + tag.lstrip("#")


def format_txt_line(record: dict[str, Any], local_tz: tzinfo | None = None) -> str:
    """Render a record as one TXT line: local time, level, tag, image or `-`, message."""
    moment = datetime.fromisoformat(record["ts"].replace("Z", "+00:00")).astimezone(local_tz)
    stamp = moment.strftime("%Y-%m-%d %H:%M:%S.") + f"{moment.microsecond // 1000:03d}"
    message = " ".join(str(record["message"]).split())
    image = record.get("image") or "-"
    level = TXT_LEVEL[record["level"]]
    return f"{stamp}  {level:<5}  {record['tag']:<9}  {image}  {message}"


class JobLogger:
    """Writes tagged log records of one job to its sinks.

    Args:
        job_id: Id stored in every record.
        log_dir: Folder for `job.jsonl`, `job.txt` and `<tag>.txt`; `None` disables file sinks.
        sink: Optional receiver for non-debug records (SSE emitter).
        debug: Also write `debug` records to the files (never to `sink`).
        clock: Returns the current aware UTC time (injectable for tests).
        local_tz: Time zone of the TXT timestamps; `None` means the machine's zone.
        start_seq: Sequence number to continue from when appending to an existing log.
    """

    def __init__(
        self,
        job_id: str,
        log_dir: Path | None,
        sink: LogRecordSink | None = None,
        debug: bool = False,
        clock: Callable[[], datetime] = utcnow,
        local_tz: tzinfo | None = None,
        start_seq: int = 0,
    ) -> None:
        self.job_id = job_id
        self.log_dir = log_dir
        self.sink = sink
        self.debug_enabled = debug
        self._clock = clock
        self._local_tz = local_tz
        self._seq = start_seq
        self._lock = threading.Lock()
        self._files: dict[str, IO[str]] = {}
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)

    def _file(self, name: str) -> IO[str]:
        """Return the open append handle for a log file name."""
        handle = self._files.get(name)
        if handle is None:
            assert self.log_dir is not None
            handle = (self.log_dir / name).open("a", encoding="utf-8", newline="\n")
            self._files[name] = handle
        return handle

    def log(
        self,
        level: str,
        tag: str,
        message: str,
        *,
        stage: str | None = None,
        image: str | None = None,
        item_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Write one record and return it (or `None` when a debug line is disabled)."""
        if level not in LEVELS:
            raise ValueError(f"unknown log level: {level}")
        if level == "debug" and not self.debug_enabled:
            return None
        tag = normalize_tag(tag)
        with self._lock:
            self._seq += 1
            moment = self._clock().astimezone(UTC)
            record: dict[str, Any] = {
                "ts": moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z",
                "seq": self._seq,
                "job_id": self.job_id,
                "level": level,
                "tag": tag,
                "stage": stage if stage is not None else tag.lstrip("#"),
                "image": image,
                "item_id": item_id,
                "message": redact(message),
                "data": redact_obj(data) if data else None,
            }
            if self.log_dir is not None:
                self._file("job.jsonl").write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
                line = format_txt_line(record, self._local_tz) + "\n"
                self._file("job.txt").write(line)
                self._file(f"{_slug(tag)}.txt").write(line)
                for handle in self._files.values():
                    handle.flush()
        if level != "debug" and self.sink is not None:
            self.sink.log(record)
        return record

    def info(self, tag: str, message: str, **kwargs: Any) -> None:
        """Write an `info` record."""
        self.log("info", tag, message, **kwargs)

    def warning(self, tag: str, message: str, **kwargs: Any) -> None:
        """Write a `warning` record."""
        self.log("warning", tag, message, **kwargs)

    def error(self, tag: str, message: str, **kwargs: Any) -> None:
        """Write an `error` record."""
        self.log("error", tag, message, **kwargs)

    def debug(self, tag: str, message: str, **kwargs: Any) -> None:
        """Write a `debug` record (files only, and only when debug is enabled)."""
        self.log("debug", tag, message, **kwargs)

    def bind(self, stage: str, tag: str | None = None) -> StageLogger:
        """Return a logger bound to a stage name and its tag (default `#<stage>`)."""
        return StageLogger(self, stage, tag or f"#{stage}")

    def close(self) -> None:
        """Flush and close every file handle."""
        with self._lock:
            for handle in self._files.values():
                handle.close()
            self._files.clear()


class StageLogger:
    """A `JobLogger` bound to one stage: callers only pass the message and the image."""

    def __init__(self, parent: JobLogger, stage: str, tag: str) -> None:
        self._parent = parent
        self.stage = stage
        self.tag = normalize_tag(tag)

    def _write(
        self, level: str, message: str, image: str | None, item_id: str | None, data: dict[str, Any] | None
    ) -> None:
        """Forward to the parent logger with the bound stage and tag."""
        self._parent.log(level, self.tag, message, stage=self.stage, image=image, item_id=item_id, data=data)

    def info(
        self, message: str, image: str | None = None, item_id: str | None = None, data: dict[str, Any] | None = None
    ) -> None:
        """Write an `info` record for this stage."""
        self._write("info", message, image, item_id, data)

    def warning(
        self, message: str, image: str | None = None, item_id: str | None = None, data: dict[str, Any] | None = None
    ) -> None:
        """Write a `warning` record for this stage."""
        self._write("warning", message, image, item_id, data)

    def error(
        self, message: str, image: str | None = None, item_id: str | None = None, data: dict[str, Any] | None = None
    ) -> None:
        """Write an `error` record for this stage."""
        self._write("error", message, image, item_id, data)

    def debug(
        self, message: str, image: str | None = None, item_id: str | None = None, data: dict[str, Any] | None = None
    ) -> None:
        """Write a `debug` record for this stage (files only)."""
        self._write("debug", message, image, item_id, data)
