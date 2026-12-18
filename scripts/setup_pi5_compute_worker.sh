#!/usr/bin/env bash
# ==============================================================================
# Garlic LLM — Raspberry Pi 5 / LAN Edge Distributed Compute & Neural TTS Setup
# Installs dedicated venv (edge-tts + piper-tts ONNX ARM64/x86_64 + FastAPI),
# downloads neural Piper ONNX voices, and enables persistent systemd daemon
# `garlic-compute-worker.service` on port 8790.
# ==============================================================================
set -euo pipefail

NODE_ID="${GARLIC_NODE_ID:-pi5}"
PORT="${GARLIC_COMPUTE_PORT:-8790}"
TARGET_USER="${SUDO_USER:-${USER}}"
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6)"
TARGET_HOME="${TARGET_HOME:-${HOME}}"
VENV_DIR="${TARGET_HOME}/garlic-compute-venv"
MODELS_DIR="${TARGET_HOME}/garlic-compute-models/piper"
WORKER_DIR="${TARGET_HOME}/garlic-compute-worker"
CACHE_DIR="/dev/shm/garlic-compute-cache"

echo "[1/5] Ensuring system audio/phoneme tools (ffmpeg, espeak-ng)..."
if command -v apt-get >/dev/null 2>&1; then
  if ! command -v espeak-ng >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg espeak-ng
  fi
fi

echo "[2/5] Creating dedicated virtualenv at ${VENV_DIR}..."
mkdir -p "${MODELS_DIR}" "${WORKER_DIR}" "${CACHE_DIR}"
if [ ! -x "${VENV_DIR}/bin/python3" ]; then
  python3 -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/pip" install --quiet --upgrade pip
"${VENV_DIR}/bin/pip" install --quiet \
  "fastapi>=0.110.0" \
  "uvicorn[standard]>=0.29.0" \
  "httpx>=0.27.0" \
  "edge-tts>=7.0.0" \
  "piper-tts>=1.2.0"

echo "[3/5] Downloading warm-RAM Piper ONNX neural voice models (EN + ES)..."
HF_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

download_model() {
  local rel_dir="$1"
  local name="$2"
  if [ ! -s "${MODELS_DIR}/${name}.onnx" ]; then
    echo "  -> Fetching ${name}.onnx..."
    curl -fsSL "${HF_BASE}/${rel_dir}/${name}.onnx" -o "${MODELS_DIR}/${name}.onnx.tmp"
    mv "${MODELS_DIR}/${name}.onnx.tmp" "${MODELS_DIR}/${name}.onnx"
  fi
  if [ ! -s "${MODELS_DIR}/${name}.onnx.json" ]; then
    curl -fsSL "${HF_BASE}/${rel_dir}/${name}.onnx.json" -o "${MODELS_DIR}/${name}.onnx.json.tmp"
    mv "${MODELS_DIR}/${name}.onnx.json.tmp" "${MODELS_DIR}/${name}.onnx.json"
  fi
}

download_model "en/en_US/lessac/medium" "en_US-lessac-medium"
download_model "en/en_US/ryan/high" "en_US-ryan-high"
download_model "es/es_ES/davefx/medium" "es_ES-davefx-medium"

echo "[4/5] Installing worker script to ${WORKER_DIR}/garlic_compute_worker.py..."
SCRIPT_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/voice/garlic_compute_worker.py"
if [ -f "${SCRIPT_SRC}" ]; then
  cp "${SCRIPT_SRC}" "${WORKER_DIR}/garlic_compute_worker.py"
fi
chmod +x "${WORKER_DIR}/garlic_compute_worker.py"

echo "[5/5] Enabling persistent systemd service garlic-compute-worker.service on :${PORT}..."
SERVICE_UNIT="/etc/systemd/system/garlic-compute-worker.service"
sudo tee "${SERVICE_UNIT}" >/dev/null <<EOF
[Unit]
Description=Garlic Distributed Compute & Low-Latency Neural TTS Worker (:${PORT})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${TARGET_USER}
WorkingDirectory=${WORKER_DIR}
Environment="GARLIC_NODE_ID=${NODE_ID}"
Environment="GARLIC_PIPER_MODELS_DIR=${MODELS_DIR}"
Environment="GARLIC_COMPUTE_CACHE_DIR=${CACHE_DIR}"
Environment="OMP_NUM_THREADS=3"
ExecStart=${VENV_DIR}/bin/uvicorn garlic_compute_worker:app --host 0.0.0.0 --port ${PORT} --log-level info
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

sudo chown -R "${TARGET_USER}:${TARGET_USER}" "${VENV_DIR}" "${TARGET_HOME}/garlic-compute-models" "${WORKER_DIR}" "${CACHE_DIR}"
sudo systemctl daemon-reload
sudo systemctl enable garlic-compute-worker.service
sudo systemctl restart garlic-compute-worker.service

for _i in $(seq 1 25); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "SUCCESS: garlic-compute-worker.service is active on port ${PORT}!"
    curl -fsS "http://127.0.0.1:${PORT}/health"
    echo ""
    exit 0
  fi
  sleep 0.5
done

echo "ERROR: garlic-compute-worker.service did not answer within timeout" >&2
sudo systemctl status garlic-compute-worker.service --no-pager -l >&2 || true
exit 1
