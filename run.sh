#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_DIR"

PYTHON_BIN=${PYTHON_BIN:-python3}
VENV_DIR="$PROJECT_DIR/.venv"
REQUIREMENTS_MARKER="$VENV_DIR/.requirements-checksum"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'Python was not found. Install Python 3.10+ and try again.\n' >&2
    exit 1
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

REQUIREMENTS_CHECKSUM=$(cksum < requirements.txt | awk '{ print $1 ":" $2 }')
if [ ! -f "$REQUIREMENTS_MARKER" ] || [ "$(cat "$REQUIREMENTS_MARKER")" != "$REQUIREMENTS_CHECKSUM" ]; then
    "$VENV_DIR/bin/python" -m pip install -r requirements.txt
    printf '%s\n' "$REQUIREMENTS_CHECKSUM" > "$REQUIREMENTS_MARKER"
fi

if ! command -v curl >/dev/null 2>&1; then
    printf 'curl is required to check that the backend starts successfully.\n' >&2
    exit 1
fi

export OLLAMA_BASE_URL=${OLLAMA_BASE_URL:-http://140.238.231.213:3010}
export OLLAMA_MODEL=${OLLAMA_MODEL:-qwen3:8b}
export CHAT_API_URL=${CHAT_API_URL:-http://127.0.0.1:8000}

BACKEND_PID=
STREAMLIT_PID=

cleanup() {
    if [ -n "$STREAMLIT_PID" ]; then
        kill "$STREAMLIT_PID" 2>/dev/null || true
        wait "$STREAMLIT_PID" 2>/dev/null || true
    fi
    if [ -n "$BACKEND_PID" ]; then
        kill "$BACKEND_PID" 2>/dev/null || true
        wait "$BACKEND_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$VENV_DIR/bin/uvicorn" backend:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

attempt=0
until curl -fsS "$CHAT_API_URL/health" >/dev/null 2>&1; do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        printf 'FastAPI failed to start. Check whether port 8000 is already in use.\n' >&2
        exit 1
    fi
    if [ "$attempt" -ge 30 ]; then
        printf 'FastAPI did not become ready within 30 seconds.\n' >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    sleep 1
done

"$VENV_DIR/bin/streamlit" run streamlit_app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --browser.gatherUsageStats false &
STREAMLIT_PID=$!

printf '\nLocalmind is running at http://localhost:8501\n'
printf 'FastAPI docs: http://localhost:8000/docs\n'
printf 'Press Ctrl+C to stop both services.\n\n'

wait "$STREAMLIT_PID"
