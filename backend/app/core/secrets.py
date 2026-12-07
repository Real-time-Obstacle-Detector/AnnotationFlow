"""Run-time secrets: in-memory vault in the API process and the broker the worker uses.

Secrets such as a per-run Roboflow key are never stored in the database or in a
job folder. The API keeps them in `SecretVault` (memory, expiring) and the worker
fetches them once (`take` deletes on read) through the loopback-only internal
endpoint, protected by a per-boot shared secret. In a single process (tests,
inline mode) the broker reads the vault directly. See docs:
01-system-design/06-security-and-privacy and 02-roboflow-workflow section 2.
"""

from __future__ import annotations

import hmac
import threading
import time

import httpx
from fastapi import APIRouter, Header, Request

from app.core.config import Settings, get_settings
from app.core.errors import ApiError


class SecretVault:
    """Thread-safe, expiring, take-once store of secrets keyed by job id."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[float, dict[str, str]]] = {}
        self._lock = threading.Lock()

    def put(self, job_id: str, secrets: dict[str, str], ttl_s: float) -> None:
        """Store secrets for a job for `ttl_s` seconds."""
        if not secrets:
            return
        with self._lock:
            self._items[job_id] = (time.monotonic() + ttl_s, dict(secrets))

    def take(self, job_id: str) -> dict[str, str]:
        """Return and delete the secrets of a job (empty when missing or expired)."""
        with self._lock:
            expires, secrets = self._items.pop(job_id, (0.0, {}))
            if expires < time.monotonic():
                return {}
            return secrets

    def has(self, job_id: str) -> bool:
        """Return whether unexpired secrets exist for the job."""
        with self._lock:
            entry = self._items.get(job_id)
            return entry is not None and entry[0] >= time.monotonic()

    def clear(self) -> None:
        """Forget everything (tests, shutdown)."""
        with self._lock:
            self._items.clear()


vault = SecretVault()
INTERNAL_SECRET_HEADER = "X-Internal-Secret"
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def take_job_secrets(settings: Settings, job_id: str) -> dict[str, str]:
    """Fetch the run-time secrets of a job once, in-process or through the internal API."""
    if not settings.internal_api_url:
        return vault.take(job_id)
    try:
        response = httpx.post(
            f"{settings.internal_api_url.rstrip('/')}/internal/secrets/{job_id}/take",
            headers={INTERNAL_SECRET_HEADER: settings.internal_secret},
            timeout=5.0,
        )
    except httpx.HTTPError:
        return {}
    if response.status_code != 200:
        return {}
    payload = response.json()
    return {str(key): str(value) for key, value in payload.get("secrets", {}).items()}


internal_router = APIRouter(prefix="/internal", tags=["internal"], include_in_schema=False)


@internal_router.post("/secrets/{job_id}/take")
def take_secrets(
    job_id: str,
    request: Request,
    x_internal_secret: str | None = Header(default=None),
) -> dict[str, dict[str, str]]:
    """Hand the run-time secrets of a job to the worker exactly once.

    Only reachable from loopback with the per-boot shared secret; otherwise it
    answers 404 so the route is not discoverable.
    """
    settings = get_settings()
    host = request.client.host if request.client else ""
    expected = settings.internal_secret
    if not expected or host not in LOOPBACK_HOSTS or not hmac.compare_digest(x_internal_secret or "", expected):
        raise ApiError("not_found", "Not found.", 404)
    return {"secrets": vault.take(job_id)}
