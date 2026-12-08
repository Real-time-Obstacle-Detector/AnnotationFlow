#!/usr/bin/env sh
# Creates backend/.venv. With uv (needed anyway to install model runtimes) the locked versions are used.
set -eu

cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
  uv sync --frozen --no-dev --inexact
else
  echo "uv was not found: installing with pip. Local models need uv (https://docs.astral.sh/uv/)."
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if [ ! -x .venv/bin/python ]; then
    "$PYTHON_BIN" -m venv .venv
  fi
  .venv/bin/python -m pip install -r requirements.txt
fi
