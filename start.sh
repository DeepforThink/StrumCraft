#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_AI="${INSTALL_AI:-auto}"

echo "============================================================"
echo "  StrumCraft — AI Acoustic Guitar Tab & Arrangement Studio"
echo "============================================================"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] $PYTHON_BIN not found. Please install Python 3.10+ first."
  exit 1
fi

# 1. Create virtual environment on first launch
if [ ! -d "$VENV_DIR" ]; then
  echo "[1/3] Creating virtual environment in .venv ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

PIP="$VENV_DIR/bin/pip"
UVICORN="$VENV_DIR/bin/uvicorn"

# 2. Install core (and optional AI) dependencies if uvicorn is missing
if [ ! -x "$UVICORN" ]; then
  echo "[2/3] Installing StrumCraft dependencies (first-time setup)..."
  "$PIP" install --upgrade pip >/dev/null

  OS_NAME="$(uname -s)"
  ARCH_NAME="$(uname -m)"

  if [ "$INSTALL_AI" = "none" ]; then
    "$PIP" install -e ".[dev]"
  elif [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" = "arm64" ]; then
    echo "      Detected Apple Silicon (macOS arm64) — installing core + PyTorch + MLX stack..."
    "$PIP" install -e ".[ai-torch,ai-mlx,dev]" || {
      echo "[WARN] Full AI stack install partially failed; falling back to core dependencies."
      "$PIP" install -e ".[dev]"
    }
  else
    echo "      Detected $OS_NAME ($ARCH_NAME) — installing core + PyTorch AI stack..."
    "$PIP" install -e ".[ai-torch,dev]" || {
      echo "[WARN] PyTorch AI stack install failed; falling back to core dependencies."
      "$PIP" install -e ".[dev]"
    }
  fi
else
  echo "[2/3] Virtual environment ready."
fi

URL="http://${HOST}:${PORT}"
echo "[3/3] Starting StrumCraft server at ${URL} ..."
echo "      Press Ctrl+C to stop."

# Open browser asynchronously once the server is listening (macOS / Linux)
(
  for _ in $(seq 1 30); do
    if "$VENV_DIR/bin/python" -c "import socket; s=socket.create_connection(('${HOST}', ${PORT}), 0.3); s.close()" 2>/dev/null; then
      if command -v open >/dev/null 2>&1; then
        open "$URL" >/dev/null 2>&1 || true
      elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$URL" >/dev/null 2>&1 || true
      fi
      break
    fi
    sleep 0.4
  done
) &

exec "$UVICORN" backend.main:app --app-dir "$ROOT_DIR" --host "$HOST" --port "$PORT"
