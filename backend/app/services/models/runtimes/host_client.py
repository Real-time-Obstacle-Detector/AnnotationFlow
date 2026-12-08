"""Worker-side client of a runtime host: spawns the subprocess and speaks the JSON-lines protocol.

Features (WR-03): per-op timeouts (a timeout kills the host), one automatic restart after a crash with the model
loaded again, stderr forwarded line by line to a logger, and a clean shutdown. The protocol is documented in
docs: 05-model-wrappers/IPC-PROTOCOL.md; `runtimes/protocol.py` is the runtime-side twin of this module.
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import os
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
DEFAULT_TIMEOUTS = {
    "hello": 60.0,
    "load": 600.0,
    "predict": 120.0,
    "predict_batch": 600.0,
    "refine": 120.0,
    "export_onnx": 900.0,
    "inspect": 120.0,
    "default": 30.0,
}


class HostError(Exception):
    """A failure reported by, or about, a runtime host."""

    def __init__(self, code: str, message: str, trace_tail: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.trace_tail = trace_tail


class HostCrashed(HostError):
    """The host process exited while a request was open (or is not running any more)."""

    def __init__(self, message: str, trace_tail: str = "") -> None:
        super().__init__("host_crashed", message, trace_tail)


class HostTimeout(HostError):
    """The host did not answer in time and was killed."""

    def __init__(self, op: str, seconds: float) -> None:
        super().__init__("host_timeout", f"The runtime host did not answer '{op}' within {seconds:.0f} seconds.")


@dataclass(frozen=True)
class Launch:
    """How to start a host: the command, its working directory and extra environment variables."""

    command: list[str]
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)


class RuntimeHostClient:
    """Owns one host subprocess and one loaded model.

    Args:
        launch: Command, working directory and environment of the host.
        on_log: Receives every stderr line of the host.
        timeouts: Overrides of `DEFAULT_TIMEOUTS` in seconds.
        max_restarts: How many times the host may be started again after the first start.
    """

    def __init__(
        self,
        launch: Launch,
        on_log: Callable[[str], None] | None = None,
        timeouts: dict[str, float] | None = None,
        max_restarts: int = 1,
    ) -> None:
        self.launch = launch
        self._on_log = on_log or (lambda _line: None)
        self._timeouts = {**DEFAULT_TIMEOUTS, **(timeouts or {})}
        self._max_restarts = max_restarts
        self.restarts = 0
        self._process: subprocess.Popen[str] | None = None
        self._replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self._last_load: tuple[dict[str, Any], str] | None = None
        self.hello_info: dict[str, Any] = {}
        self.load_info: dict[str, Any] = {}

    @property
    def pid(self) -> int | None:
        """Process id of the running host."""
        return self._process.pid if self._process else None

    @property
    def alive(self) -> bool:
        """Whether the host process is running."""
        return self._process is not None and self._process.poll() is None

    @property
    def stderr_tail(self) -> str:
        """The last stderr lines, for error messages."""
        return "\n".join(self._stderr_tail)

    def _spawn(self) -> None:
        """Start the subprocess and its reader threads."""
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **self.launch.env}
        self._replies = queue.Queue()
        process = subprocess.Popen(
            self.launch.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.launch.cwd,
            env=env,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._process = process
        replies = self._replies
        threading.Thread(target=self._read_stdout, args=(process, replies), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(process,), daemon=True).start()

    @staticmethod
    def _read_stdout(process: subprocess.Popen[str], replies: queue.Queue[dict[str, Any] | None]) -> None:
        """Push parsed reply objects; `None` marks the end of the stream."""
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                replies.put(json.loads(line))
            except json.JSONDecodeError:
                continue  # stray output that is not a protocol message
        replies.put(None)

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        """Forward stderr lines to the logger and keep a short tail."""
        assert process.stderr is not None
        for line in process.stderr:
            text = line.rstrip()
            if text:
                self._stderr_tail.append(text)
                with contextlib.suppress(Exception):
                    self._on_log(text)

    def start(self) -> dict[str, Any]:
        """Spawn the host and exchange `hello`; returns the hello reply.

        Raises:
            HostError: If the protocol version differs (the env must be reinstalled).
        """
        with self._lock:
            self._spawn()
            reply = self._send("hello", {"protocol": PROTOCOL_VERSION}, self._timeouts["hello"])
            if reply.get("protocol") != PROTOCOL_VERSION:
                self.stop()
                raise HostError(
                    "protocol_mismatch",
                    f"The runtime speaks protocol {reply.get('protocol')}; the app needs {PROTOCOL_VERSION}. "
                    "Reinstall it.",
                )
            self.hello_info = reply
            return reply

    def _send(self, op: str, fields: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Write one request and wait for its reply (matched by id)."""
        process = self._process
        if process is None or process.poll() is not None:
            raise HostCrashed(f"The runtime host is not running. {self.stderr_tail}".strip(), self.stderr_tail)
        request_id = f"r{next(self._ids)}"
        message = json.dumps({"op": op, "id": request_id, **fields}, ensure_ascii=False, separators=(",", ":"))
        try:
            assert process.stdin is not None
            process.stdin.write(message + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise HostCrashed("The runtime host closed its input.", self.stderr_tail) from error
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            try:
                reply = self._replies.get(timeout=max(0.0, remaining))
            except queue.Empty:
                self._kill()
                raise HostTimeout(op, timeout) from None
            if reply is None:
                code = process.poll()
                raise HostCrashed(f"The runtime host exited (code {code}).", self.stderr_tail)
            if reply.get("id") not in (request_id, None):
                continue  # a late reply of an earlier, timed-out request
            if not reply.get("ok", False):
                failure = reply.get("error") or {}
                raise HostError(
                    str(failure.get("code", "host_error")),
                    str(failure.get("message", "")),
                    str(failure.get("trace_tail", "")),
                )
            return reply

    def request(self, op: str, timeout: float | None = None, **fields: Any) -> dict[str, Any]:
        """Send a request; restarts a dead host first if the restart budget allows.

        Raises:
            HostCrashed: The host died and cannot be restarted.
            HostTimeout: The host did not answer; it has been killed.
            HostError: The host answered with an error.
        """
        with self._lock:
            self._ensure_alive()
            return self._send(op, fields, timeout or self._timeouts.get(op, self._timeouts["default"]))

    def _ensure_alive(self) -> None:
        """Respawn a dead host (and reload the model) once per restart budget."""
        if self.alive:
            return
        if self._last_load is None or self.restarts >= self._max_restarts:
            raise HostCrashed("The runtime host is not running and cannot be restarted.", self.stderr_tail)
        self._respawn()

    def _respawn(self) -> None:
        """Start a fresh process, send hello and load the last model again."""
        self.restarts += 1
        self._kill()
        self._on_log(f"restarting runtime host (restart {self.restarts} of {self._max_restarts})")
        self._spawn()
        self._send("hello", {"protocol": PROTOCOL_VERSION}, self._timeouts["hello"])
        assert self._last_load is not None
        spec, device = self._last_load
        self.load_info = self._send("load", {"spec": spec, "device": device}, self._timeouts["load"])["info"]

    def load(self, spec: dict[str, Any], device: str) -> dict[str, Any]:
        """Load a model (a `RuntimeSpec` payload) and return the info the host reports."""
        with self._lock:
            self._last_load = (spec, device)
            reply = self._send("load", {"spec": spec, "device": device}, self._timeouts["load"])
            self.load_info = reply["info"]
            return self.load_info

    def predict(self, image_path: str, params: dict[str, Any]) -> dict[str, Any]:
        """Detect on one image; if the host crashes during the call it is restarted once and the call repeated."""
        with self._lock:
            try:
                self._ensure_alive()
                return self._send("predict", {"image_path": image_path, "params": params}, self._timeouts["predict"])
            except HostCrashed:
                if self._last_load is None or self.restarts >= self._max_restarts:
                    raise
                self._respawn()
                return self._send("predict", {"image_path": image_path, "params": params}, self._timeouts["predict"])

    def _kill(self) -> None:
        """Terminate the process immediately."""
        process = self._process
        if process is not None and process.poll() is None:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)

    def stop(self) -> None:
        """Ask the host to shut down, then make sure the process is gone."""
        with self._lock:
            process = self._process
            if process is None:
                return
            if process.poll() is None:
                with contextlib.suppress(HostError):
                    self._send("shutdown", {}, 3.0)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._kill()
            for stream in (process.stdin, process.stdout, process.stderr):
                with contextlib.suppress(Exception):
                    if stream:
                        stream.close()
            self._process = None
