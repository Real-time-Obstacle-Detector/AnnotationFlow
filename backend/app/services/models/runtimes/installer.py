"""Runtime env installer (D24, D25): `uv` creates one env per runtime under the app home.

Steps (docs: 05-model-wrappers/RUNTIME-ENVS.md): uv-managed Python, `uv venv`, packages from the platform's
requirements file (torch from its own index where the manifest says so), copy the host code, smoke test with a
`hello`. Progress and log lines are written as job events under the install id, so the UI follows them over SSE.
The installer only runs after a confirmed `POST /runtimes/{name}/install`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.timeutil import iso_z, utcnow
from app.services.models.runtimes import paths, repository
from app.services.models.runtimes.host_client import RuntimeHostClient
from app.services.models.runtimes.launcher import launch_for

Emit = Callable[[str, dict[str, Any]], None]
LineSink = Callable[[str], None]
CommandRunner = Callable[[list[str], LineSink], int]
SmokeTest = Callable[[Settings, str], dict[str, Any]]

STEPS = ("python", "venv", "packages", "code", "smoke")
STEP_TITLES = {
    "python": "Preparing Python",
    "venv": "Creating the environment",
    "packages": "Installing packages",
    "code": "Copying the runtime host",
    "smoke": "Checking the environment",
}


class InstallFailed(Exception):
    """An install step failed; the message is shown to the user."""


def run_command(command: list[str], on_line: LineSink) -> int:
    """Run a command, streaming its merged stdout and stderr line by line. Returns the exit code."""
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"
    )
    assert process.stdout is not None
    for line in process.stdout:
        text = line.rstrip()
        if text:
            on_line(text)
    return process.wait()


def directory_size(folder: Path) -> int:
    """Total size in bytes of the files under a folder."""
    return sum(item.stat().st_size for item in folder.rglob("*") if item.is_file() and not item.is_symlink())


def host_code_digest() -> str:
    """Fingerprint of the app's runtime host sources."""
    digest = hashlib.sha256()
    for file in sorted(paths.RUNTIME_SOURCE_DIR.rglob("*.py")):
        digest.update(file.relative_to(paths.RUNTIME_SOURCE_DIR).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def refresh_host_code(destination: Path) -> bool:
    """Replace the env's copy of the host when the app was updated; returns whether it copied."""
    stamp = destination / "runtimes" / ".digest"
    wanted = host_code_digest()
    if not (destination / "runtimes").is_dir() or (stamp.is_file() and stamp.read_text() == wanted):
        return False
    copy_host_code(destination)
    return True


def copy_host_code(destination: Path) -> None:
    """Copy the `runtimes` package (Python files only) next to the env, replacing any older copy."""
    source = paths.RUNTIME_SOURCE_DIR
    target = destination / "runtimes"
    if target.exists():
        shutil.rmtree(target)
    for file in source.rglob("*.py"):
        relative = file.relative_to(source)
        if "__pycache__" in relative.parts or relative.parts[0] == "fixtures" or relative.parts[0].startswith("rt-"):
            continue
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target / relative)
    (target / ".digest").write_text(host_code_digest())


def smoke_test(settings: Settings, name: str) -> dict[str, Any]:
    """Start the host of an env, say `hello` and return what it reports."""
    client = RuntimeHostClient(launch_for(settings, name), timeouts={"hello": 120.0})
    try:
        return client.start()
    finally:
        client.stop()


def missing_packages(name: str, installed: dict[str, str]) -> list[str]:
    """Names of required packages (or alternatives) that the host did not report as installed."""
    missing: list[str] = []
    for item in paths.runtime_entry(name).get("required", []):
        options = item if isinstance(item, list) else [item]
        if not any(option in installed for option in options):
            missing.append(" or ".join(options))
    return missing


def install_runtime(
    settings: Settings,
    engine: Engine,
    name: str,
    install_id: str,
    accelerator: str,
    emit: Emit,
    runner: CommandRunner = run_command,
    smoke: SmokeTest = smoke_test,
    uv_path: str | None = None,
) -> None:
    """Install one runtime env. Never raises: success and failure are written to the events and the runtimes row.

    Args:
        settings: Application settings (app home).
        engine: Database engine.
        name: Runtime env name.
        install_id: Id under which events are written.
        accelerator: `cpu` or `cuda` (already resolved from `auto`).
        emit: Event writer.
        runner: Runs shell commands (replaced in tests).
        smoke: Starts the host and returns its hello (replaced in tests).
        uv_path: Path of the `uv` executable.
    """
    uv = uv_path or shutil.which("uv") or "uv"
    entry = paths.runtime_entry(name)
    key = paths.platform_key(accelerator == "cuda")
    env = paths.env_dir(settings, name)

    def log(message: str, level: str = "info") -> None:
        emit("log", {"level": level, "tag": "#runtime", "message": message, "time": iso_z(utcnow())})

    def step(index: int, command: list[str] | None = None, title: str | None = None) -> None:
        stage = STEPS[index]
        emit("stage_started", {"stage": stage, "title": STEP_TITLES[stage]})
        emit("progress", {"stage": stage, "done": index, "total": len(STEPS)})
        log(title or STEP_TITLES[stage])
        if command:
            code = runner(command, log)
            if code != 0:
                raise InstallFailed(f"'{' '.join(command[:3])}' failed with exit code {code}")

    emit("job_status", {"status": "running", "runtime": name, "accelerator": accelerator})
    try:
        if key is None:
            raise InstallFailed("This operating system or CPU is not supported (macOS Apple Silicon, Linux, Windows).")
        requirements = paths.requirements_file(name, key)
        if not requirements.is_file():
            raise InstallFailed(f"No requirements file for {name} on {key}.")
        python_version = str(paths.manifest()["python"])
        if env.exists():
            shutil.rmtree(env)
        env.mkdir(parents=True)
        python = paths.venv_python(settings, name)

        step(0, [uv, "python", "install", python_version])
        step(1, [uv, "venv", str(env / "venv"), "--python", python_version])
        index = paths.manifest().get("torch_index", {}).get(key)
        torch_packages = entry.get("torch_packages", [])
        emit("stage_started", {"stage": "packages", "title": STEP_TITLES["packages"]})
        emit("progress", {"stage": "packages", "done": 2, "total": len(STEPS)})
        log(STEP_TITLES["packages"])
        if index and torch_packages:
            log(f"Installing {', '.join(torch_packages)} from {index}")
            code = runner([uv, "pip", "install", "--python", str(python), "--index-url", index, *torch_packages], log)
            if code != 0:
                raise InstallFailed("Installing PyTorch failed.")
        code = runner([uv, "pip", "install", "--python", str(python), "-r", str(requirements)], log)
        if code != 0:
            raise InstallFailed("Installing the packages failed.")
        emit("stage_started", {"stage": "code", "title": STEP_TITLES["code"]})
        emit("progress", {"stage": "code", "done": 3, "total": len(STEPS)})
        log(STEP_TITLES["code"])
        copy_host_code(paths.code_dir(settings, name))
        step(4)
        hello = smoke(settings, name)
        if hello.get("protocol") != paths.PROTOCOL_VERSION:
            raise InstallFailed("The environment speaks a different host protocol; try installing again.")
        packages: dict[str, str] = dict(hello.get("packages", {}))
        absent = missing_packages(name, packages)
        if absent:
            raise InstallFailed(f"The environment is missing: {', '.join(absent)}.")
        size = directory_size(env)
        marker = {
            "name": name,
            "python": hello.get("python", python_version),
            "packages": packages,
            "devices": hello.get("devices", ["cpu"]),
            "accelerator": accelerator,
            "protocol": paths.PROTOCOL_VERSION,
            "installed_at": iso_z(utcnow()),
        }
        paths.ready_marker(settings, name).write_text(json.dumps(marker, indent=2), encoding="utf-8")
        log(f"{name} is ready ({size // 1_048_576} MB)")
        emit("progress", {"stage": "smoke", "done": len(STEPS), "total": len(STEPS)})
        emit("job_status", {"status": "completed", "runtime": name})
        repository.finish_install(engine, name, packages, str(marker["python"]), str(env), size)
    except InstallFailed as failure:
        _fail(settings, engine, name, str(failure), emit, log)
    except Exception as failure:
        _fail(settings, engine, name, f"{type(failure).__name__}: {failure}", emit, log)


def _fail(settings: Settings, engine: Engine, name: str, message: str, emit: Emit, log: Callable[..., None]) -> None:
    """Record a failed install and remove the half-built env to give the disk space back."""
    log(message, "error")
    shutil.rmtree(paths.env_dir(settings, name), ignore_errors=True)
    emit("job_status", {"status": "failed", "runtime": name, "error": message})
    repository.fail_install(engine, name, message)
