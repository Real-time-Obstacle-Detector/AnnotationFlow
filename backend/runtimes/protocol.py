"""JSON-lines protocol spoken between the worker and a runtime host (see docs: IPC-PROTOCOL.md).

One JSON object per line on stdin/stdout. Images are passed by path, never inline. The host
writes logs to stderr only; stdout carries protocol messages and nothing else.
"""

from __future__ import annotations

import json
from typing import Any

PROTOCOL_VERSION = 1

OPS = (
    "hello",
    "load",
    "set_vocabulary",
    "predict",
    "predict_batch",
    "refine",
    "stats",
    "inspect",
    "export_onnx",
    "shutdown",
)

LOAD_FAILED = "load_failed"
UNSUPPORTED_FORMAT = "unsupported_format"
DEVICE_UNAVAILABLE = "device_unavailable"
PREDICT_FAILED = "predict_failed"
BAD_REQUEST = "bad_request"
ERROR_CODES = (LOAD_FAILED, UNSUPPORTED_FORMAT, DEVICE_UNAVAILABLE, PREDICT_FAILED, BAD_REQUEST)


class ProtocolError(Exception):
    """A request could not be understood (not JSON, not an object, unknown op)."""


def encode(message: dict[str, Any]) -> str:
    """Serialise one message to a single line terminated by a newline."""
    return json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"


def decode(line: str) -> dict[str, Any]:
    """Parse one line into a message object.

    Raises:
        ProtocolError: If the line is not a JSON object.
    """
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ProtocolError(f"invalid JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise ProtocolError("a message must be a JSON object")
    return value


def ok(**fields: Any) -> dict[str, Any]:
    """Build a success response."""
    return {"ok": True, **fields}


def error(code: str, message: str, request_id: Any = None, trace_tail: str = "") -> dict[str, Any]:
    """Build an error response; `trace_tail` is the last lines of a traceback for the log."""
    body: dict[str, Any] = {"ok": False, "error": {"code": code, "message": message, "trace_tail": trace_tail}}
    if request_id is not None:
        body["id"] = request_id
    return body
