"""Application settings loaded from environment variables and `.env` files.

All v0.1 keys are kept so existing `.env` files keep working. New keys control
the app home folder, the SQLite database, the worker pool and the internal
secret broker. See docs: 01-system-design/05-storage-layout.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

HOME_ENV_VAR = "ANNOTATIONFLOW_HOME"


def default_home(
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    user_home: Path | None = None,
) -> Path:
    """Resolve the app home folder.

    Args:
        env: Environment mapping, defaults to `os.environ`.
        platform: `sys.platform` value, defaults to the running platform.
        user_home: Home of the current user, defaults to `Path.home()`.

    Returns:
        `$ANNOTATIONFLOW_HOME` if set, `%LOCALAPPDATA%\\AnnotationFlow` on Windows,
        otherwise `~/.annotationflow`.
    """
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    if env.get(HOME_ENV_VAR):
        return Path(env[HOME_ENV_VAR]).expanduser()
    if platform.startswith("win") and env.get("LOCALAPPDATA"):
        return Path(env["LOCALAPPDATA"]) / "AnnotationFlow"
    return (user_home or Path.home()) / ".annotationflow"


class Settings(BaseSettings):
    """Typed configuration values used by the API, the worker and the pipeline."""

    # v0.1 keys (kept as is).
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    backend_cors_origins: str = "http://localhost:8081,http://127.0.0.1:8081"
    roboflow_api_url: str = "https://serverless.roboflow.com"
    roboflow_api_key: str = ""
    roboflow_workspace_name: str = ""
    roboflow_workflow_id: str = ""
    roboflow_use_cache: bool = True
    roboflow_confidence: float = 0.4
    upload_dir: Path = Path("uploads")
    output_dir: Path = Path("output")
    dataset_name: str = "annotationflow_dataset"
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    split_seed: int = 42
    include_empty_labels: bool = False

    # v0.2 keys.
    annotationflow_home: Path | None = None
    models_dir: Path | None = None
    max_pipeline_workers: int = 1
    default_device: str = "auto"
    keep_intermediates: bool = False
    heartbeat_interval_s: float = 5.0
    stale_after_s: float = 60.0
    reaper_interval_s: float = 10.0
    max_attempts: int = 3
    claim_poll_interval_s: float = 0.5
    job_secret_ttl_s: float = 3600.0
    internal_secret: str = ""
    internal_api_url: str = ""
    inline_worker: bool = False
    require_client_header: bool = True

    # Import limits (docs: 01-system-design/06-security-and-privacy section 3).
    import_max_files: int = 200_000
    import_max_bytes: int = 50 * 1024**3
    import_max_ratio: float = 100.0
    import_max_request_bytes: int = 2 * 1024**3
    gdrive_max_files: int = 5000

    # Runtime hosts (docs: 05-model-wrappers).
    host_idle_timeout_s: float = 300.0

    model_config = SettingsConfigDict(env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore")

    @property
    def home(self) -> Path:
        """App home folder (`ANNOTATIONFLOW_HOME`, default `~/.annotationflow`)."""
        return self.annotationflow_home or default_home()

    @property
    def db_path(self) -> Path:
        """SQLite database file."""
        return self.home / "annotationflow.db"

    @property
    def jobs_dir(self) -> Path:
        """Folder that holds one sub-folder per job."""
        return self.home / "jobs"

    @property
    def imports_dir(self) -> Path:
        """Folder that holds one sub-folder per import."""
        return self.home / "imports"

    @property
    def effective_models_dir(self) -> Path:
        """Model cache folder (D16); changeable through `MODELS_DIR` or the settings API."""
        return self.models_dir or self.home / "models"

    @property
    def cors_origins(self) -> list[str]:
        """CORS allow-list parsed from the comma separated setting."""
        return [origin.strip() for origin in self.backend_cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
