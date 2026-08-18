#!/usr/bin/env bash
# Create a venv if needed, install the UI extra, serve on 0.0.0.0:8080.
# Do not use system pip — Ubuntu/Debian (including DGX Spark) blocks that (PEP 668).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${PYTHON:-python3}"
VENV="${ROOT}/.venv"

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "python3 not found. On Ubuntu/DGX: sudo apt install python3-venv python3-full" >&2
  exit 1
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Creating ${VENV}"
  if "${PYTHON}" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "System Python already has CUDA torch; venv will use --system-site-packages"
    "${PYTHON}" -m venv --system-site-packages "${VENV}"
  else
    "${PYTHON}" -m venv "${VENV}"
  fi
  "${VENV}/bin/pip" install -U pip
fi

if [[ ! -x "${VENV}/bin/animal-id" ]] || ! "${VENV}/bin/python" -c "import fastapi, uvicorn" 2>/dev/null; then
  "${VENV}/bin/pip" install -e ".[ui]"
fi

echo "Starting UI (Ctrl-C to stop)"
exec "${VENV}/bin/animal-id" --serve "$@"
