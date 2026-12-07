#!/usr/bin/env sh
# Starts the API and the worker supervisor. Jobs run in the worker process, not in the API.
set -eu

cd "$(dirname "$0")"

if [ -f ../.env ]; then
  set -a
  . ../.env
  set +a
fi

PYTHON=.venv/bin/python
PORT="${API_PORT:-8000}"

# Per-boot secret shared by the API and the worker for the loopback-only secret hand-off.
INTERNAL_SECRET="$($PYTHON -c 'import secrets; print(secrets.token_hex(24))')"
INTERNAL_API_URL="http://127.0.0.1:${PORT}"
export INTERNAL_SECRET INTERNAL_API_URL

$PYTHON -m app.worker &
WORKER_PID=$!

cleanup() {
  kill "$WORKER_PID" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

$PYTHON -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
