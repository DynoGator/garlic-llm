#!/usr/bin/env bash
# ==============================================================================
# NucBox Local Neural Voice Backend Installer (scripts/setup_nucbox_voice.sh)
# Sets up ~/nucbox-voice PEP 668 virtualenv, CPU-only PyTorch, Parakeet INT8 STT,
# Piper ONNX VITS (EN/ES), Kokoro-82M INT8 ONNX, ChatterboxMultilingualTTS,
# 3 seeded human reference WAVs (~/nucbox-voice/voices/*.wav), and systemd unit
# ~/.config/systemd/user/nucbox-voice.service on 127.0.0.1:8788.
# ==============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VOICE_VENV="${NUCBOX_VOICE_DIR:-${HOME}/nucbox-voice}"
VOICE_HOST="${NUCBOX_VOICE_HOST:-127.0.0.1}"
VOICE_PORT="${NUCBOX_VOICE_PORT:-8788}"
MODELS_DIR="${VOICE_VENV}/models"
VOICES_DIR="${VOICE_VENV}/voices"
ARCH="$(uname -m)"
case "${ARCH}" in
  x86_64|amd64)  ARCH="x86_64" ;;
  aarch64|arm64) ARCH="aarch64" ;;
esac

echo "======================================================================"
echo " NucBox Local Neural Voice Backend Setup (${VOICE_HOST}:${VOICE_PORT})"
echo " Target Venv : ${VOICE_VENV}"
echo " Host Arch   : ${ARCH}"
echo "======================================================================"

for bin in python3 ffmpeg; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "[FAIL] Missing '${bin}'. Install Debian deps: sudo apt-get install -y python3-venv python3-pip ffmpeg libsndfile1 alsa-utils" >&2
    exit 1
  fi
done

if [[ ! -x "${VOICE_VENV}/bin/python" ]]; then
  python3 -m venv "${VOICE_VENV}"
fi
mkdir -p "${MODELS_DIR}" "${VOICES_DIR}"

"${VOICE_VENV}/bin/pip" install --quiet --upgrade pip setuptools wheel cython
"${VOICE_VENV}/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0" "torchaudio==2.6.0"
"${VOICE_VENV}/bin/pip" install --quiet \
  "onnx-asr[cpu,hub]" \
  "piper-tts" \
  "kokoro-onnx" \
  "chatterbox-tts" \
  "soundfile" \
  "numpy" \
  "fastapi" \
  "uvicorn[standard]" \
  "python-multipart"
"${VOICE_VENV}/bin/pip" freeze > "${VOICE_VENV}/requirements.txt"

cp -f "${SCRIPT_DIR}/voice/voice_server.py" "${VOICE_VENV}/voice_server.py"
chmod +x "${VOICE_VENV}/voice_server.py"

REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VOICE_CPU_THREADS="${NUCBOX_VOICE_CPU_THREADS:-}"
if [[ -z "${VOICE_CPU_THREADS}" && -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  VOICE_CPU_THREADS="$("${REPO_ROOT}/.venv/bin/python" -c 'from garlic_hub.config import ConfigManager; print(ConfigManager().voice_cpu_threads)' 2>/dev/null || true)"
fi
if [[ -z "${VOICE_CPU_THREADS}" ]]; then
  if [[ "${ARCH}" == "aarch64" ]]; then
    CORES="$(nproc 2>/dev/null || echo 4)"
    VOICE_CPU_THREADS="$(( CORES > 1 ? (CORES - 1 < 3 ? CORES - 1 : 3) : 1 ))"
  else
    VOICE_CPU_THREADS="4"
  fi
fi
echo "[OK] Voice CPU thread budget: ${VOICE_CPU_THREADS} (arch=${ARCH})"

# Download Kokoro-82M v1.0 INT8 ONNX & voices
if [[ ! -s "${MODELS_DIR}/kokoro-v1.0.int8.onnx" ]]; then
  curl -fL --retry 4 --retry-delay 2 \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx" \
    -o "${MODELS_DIR}/kokoro-v1.0.int8.onnx"
fi
if [[ ! -s "${MODELS_DIR}/voices-v1.0.bin" ]]; then
  curl -fL --retry 4 --retry-delay 2 \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" \
    -o "${MODELS_DIR}/voices-v1.0.bin"
fi

# Download Piper ONNX real-time EN & ES voices
for pair in \
  "en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
  "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
  "es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx" \
  "es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx.json"
do
  fname="$(basename "${pair}")"
  if [[ ! -s "${MODELS_DIR}/${fname}" ]]; then
    curl -fL --retry 4 --retry-delay 2 \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/${pair}" \
      -o "${MODELS_DIR}/${fname}"
  fi
done

# Seed 3 natural reference voice WAVs & pre-cache Parakeet INT8 + Chatterbox Multilingual
"${VOICE_VENV}/bin/python" - "${MODELS_DIR}" "${VOICES_DIR}" <<'PY'
import sys
from pathlib import Path
import perth
import soundfile as sf
import onnx_asr
from kokoro_onnx import Kokoro

if getattr(perth, "PerthImplicitWatermarker", None) is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

models_dir = Path(sys.argv[1])
voices_dir = Path(sys.argv[2])
kokoro = Kokoro(str(models_dir / "kokoro-v1.0.int8.onnx"), str(models_dir / "voices-v1.0.bin"))

seeds = [
    ("nova_warm.wav", "af_heart", "en-us", "Systems online and calibrated. Ready to assist with local engineering, research analysis, and clean neural synthesis."),
    ("atlas_deep.wav", "am_michael", "en-us", "Telemetry channels synchronized across the local control plane. Standing by for technical instructions and code review."),
    ("elena_bilingual.wav", "ef_dora", "es", "Conexión neuronal establecida con éxito en el servidor local. Lista para responder en español y en inglés con claridad."),
]
for fname, voice, lang, text in seeds:
    out = voices_dir / fname
    if not out.is_file():
        samples, sr = kokoro.create(text, voice=voice, speed=1.0, lang=lang)
        sf.write(str(out), samples, sr, subtype="PCM_16")

onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")
ChatterboxMultilingualTTS.from_pretrained(device="cpu")
PY

mkdir -p "${HOME}/.config/systemd/user"
cat > "${HOME}/.config/systemd/user/nucbox-voice.service" <<EOF
[Unit]
Description=NucBox Local Neural Voice Backend — Parakeet STT + Kokoro & Chatterbox TTS (${VOICE_HOST}:${VOICE_PORT})
After=network-online.target

[Service]
Type=simple
WorkingDirectory=${VOICE_VENV}
Environment=PYTHONUNBUFFERED=1
Environment="PATH=${VOICE_VENV}/bin:${HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin"
Environment=NUCBOX_VOICE_HOST=${VOICE_HOST}
Environment=NUCBOX_VOICE_PORT=${VOICE_PORT}
Environment=NUCBOX_VOICE_CPU_THREADS=${VOICE_CPU_THREADS}
Environment=NUCBOX_VOICE_DEFAULT=${NUCBOX_VOICE_DEFAULT:-kokoro:am_michael}
ExecStart=${VOICE_VENV}/bin/uvicorn voice_server:app --host ${VOICE_HOST} --port ${VOICE_PORT} --log-level info
Restart=always
RestartSec=3
StandardOutput=append:${VOICE_VENV}/voice_server.log
StandardError=append:${VOICE_VENV}/voice_server.log

[Install]
WantedBy=default.target
EOF

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if command -v systemctl >/dev/null 2>&1 && [[ -S "${XDG_RUNTIME_DIR}/bus" ]]; then
  systemctl --user daemon-reload
  systemctl --user enable --now nucbox-voice.service
  echo "[OK] Enabled and started nucbox-voice.service on http://${VOICE_HOST}:${VOICE_PORT}"
fi

# Rotate the append: log files (voice + hub + afterglow); copytruncate because the
# units hold the log fd open. Idempotent rewrite of /etc/logrotate.d/garlic-llm.
if sudo -n true 2>/dev/null; then
  if ! command -v logrotate >/dev/null 2>&1; then
    sudo -n apt-get install -y logrotate >/dev/null 2>&1 || true
  fi
  if command -v logrotate >/dev/null 2>&1; then
    sudo -n tee /etc/logrotate.d/garlic-llm >/dev/null <<EOF
# Garlic LLM Control Plane & NucBox Voice — managed by scripts/setup_nucbox_voice.sh
${HOME}/.config/garlic-hub/garlic-hub.log ${VOICE_VENV}/voice_server.log ${HOME}/garlic-llm-tools/afterglow.log {
    su ${USER} ${USER}
    daily
    rotate 7
    missingok
    notifempty
    compress
    delaycompress
    copytruncate
}
EOF
    sudo -n logrotate -d /etc/logrotate.d/garlic-llm >/dev/null 2>&1 \
      && echo "[OK] Log rotation installed at /etc/logrotate.d/garlic-llm" \
      || echo "[WARN] Logrotate config failed validation; check /etc/logrotate.d/garlic-llm"
  fi
else
  echo "[WARN] sudo unavailable: skipping logrotate setup (logs will keep growing)."
fi
