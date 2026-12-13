#!/usr/bin/env bash
# ==============================================================================
# Garlic LLM Control Plane — Health & Readiness Diagnostics (scripts/doctor.sh)
# Verifies PEP 668 .venv, SQLite FTS5, PS4 Pro model discovery, Playwright,
# Antigravity CLI (agy), ports, disk/RAM, and permissions.
# ==============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PY="${REPO_ROOT}/.venv/bin/python"

FAILURES=0
ok()   { echo "[OK]   $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; FAILURES=$((FAILURES + 1)); }

echo "======================================================================"
echo " Garlic LLM Control Plane — System Doctor Diagnostics"
echo "======================================================================"

# 1. PEP 668 Virtualenv
if [[ -x "${VENV_PY}" ]]; then
  PY_INFO="$("${VENV_PY}" -c 'import sys; print(sys.version.split()[0], sys.executable)')"
  ok "Virtualenv Python: ${PY_INFO}"
else
  fail "Missing .venv Python at ${VENV_PY}. Run: bash scripts/install.sh"
fi

# 2. Core Python Imports & Platform Capabilities
if [[ -x "${VENV_PY}" ]]; then
  PLAT_REPORT="$("${VENV_PY}" - <<'PY'
import json
from platform_adapters import detect_platform
from garlic_hub.config import ConfigManager
from garlic_hub.telemetry import TelemetryManager
from garlic_hub.memory_rag import MemoryRAGService

caps = detect_platform()
cfg = ConfigManager()
mem = MemoryRAGService(cfg, TelemetryManager(enabled=False))
st = mem.stats()
print(json.dumps({
    "caps": caps.to_dict(),
    "ps4_url": cfg.ps4_root_url,
    "hub_port": cfg.data["server"]["port"],
    "voice_url": cfg.voice_root_url,
    "afterglow_port": cfg.data["server"].get("afterglow_port", 8000),
    "mem": st,
}))
PY
)"
  FTS_OK="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["caps"]["has_sqlite_fts5"])' "${PLAT_REPORT}")"
  PW_PKG="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["caps"]["has_playwright_pkg"])' "${PLAT_REPORT}")"
  PW_BIN="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["caps"]["has_chromium_binary"])' "${PLAT_REPORT}")"
  AGY_OK="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["caps"]["has_agy_cli"])' "${PLAT_REPORT}")"
  ARCH_STR="$(python3 -c 'import json,sys; c=json.loads(sys.argv[1])["caps"]; print("%s (%s, RAM=%sMB, accel=%s)" % (c["distro"], c["arch"], c["ram_total_mb"], c["accelerator"]))' "${PLAT_REPORT}")"
  PS4_URL="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ps4_url"])' "${PLAT_REPORT}")"
  HUB_PORT="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["hub_port"])' "${PLAT_REPORT}")"
  VOICE_URL="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["voice_url"])' "${PLAT_REPORT}")"
  AFTERGLOW_PORT="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["afterglow_port"])' "${PLAT_REPORT}")"
  MEM_SUMMARY="$(python3 -c 'import json,sys; m=json.loads(sys.argv[1])["mem"]; print("%s docs, %s chunks (%s KB) at %s" % (m["docs"], m["chunks"], m["size_kb"], m["db_path"]))' "${PLAT_REPORT}")"

  ok "Host Platform: ${ARCH_STR}"
  if [[ "${FTS_OK}" == "True" ]]; then
    ok "SQLite FTS5 RAG Store: ${MEM_SUMMARY}"
  else
    fail "SQLite FTS5 extension is unavailable in Python sqlite3."
  fi

  if [[ "${PW_PKG}" == "True" && "${PW_BIN}" == "True" ]]; then
    ok "Playwright & Chromium Binary: READY"
  else
    warn "Playwright/Chromium degraded (pkg=${PW_PKG}, binary=${PW_BIN}) — lightweight HTTP tools remain active."
  fi

  if [[ "${AGY_OK}" == "True" ]]; then
    ok "Antigravity CLI (agy): $(command -v agy)"
  else
    warn "Antigravity CLI (agy) not found on PATH — delegate_agy unavailable until installed."
  fi
else
  PS4_URL="http://192.168.8.50:8080"
  HUB_PORT="8787"
  VOICE_URL="http://127.0.0.1:8788"
  AFTERGLOW_PORT="8000"
fi

# 3. Model-Agnostic PS4 Pro Endpoint Probe (honors Garlic 1.22+ Dual-package loaded=true flag)
if MODELS_JSON="$(curl -fsS --max-time 2 "${PS4_URL}/v1/models" 2>/dev/null)"; then
  MODEL_DESC="$(python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
items = d.get("data") or []
if items:
    m = next((x for x in items if isinstance(x, dict) and x.get("loaded") is True), None)
    if m is None:
        m = next((x for x in items if isinstance(x, dict) and x.get("loaded") is not False), items[0])
    print("%s (context_length=%s)" % (m.get("id", "unknown"), m.get("context_length", "auto")))
else:
    print("online (no model array reported)")
' <<< "${MODELS_JSON}" 2>/dev/null || echo "online")"
  ok "PS4 Pro Inference API (${PS4_URL}): ONLINE -> ${MODEL_DESC}"
else
  warn "PS4 Pro Inference API (${PS4_URL}): STANDBY/OFFLINE (Control Plane auto-syncs when PS4 boots a model)"
fi

# 4. Control Plane Port & Live Health Check
if curl -fsS --max-time 2 "http://127.0.0.1:${HUB_PORT}/api/health" >/dev/null 2>&1; then
  ok "Control Plane HTTP Server: LISTENING on http://127.0.0.1:${HUB_PORT}"
else
  warn "Control Plane HTTP Server is not currently running on :${HUB_PORT} (start with ~/.local/bin/garlic-ps4-start)"
fi

# 5. Local NucBox Neural Voice Backend (:8788) & Afterglow PS4 Exploit Host (:8000)
if VOICE_JSON="$(curl -fsS --max-time 2 "${VOICE_URL}/health" 2>/dev/null)"; then
  VOICE_DESC="$(python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
st = d.get("status", "unknown")
eng = d.get("tts_engines") or {}
active_tts = [k for k, v in eng.items() if v]
print("status=%s | STT=%s | TTS=%s" % (st, d.get("stt_model", "parakeet"), ",".join(active_tts) or "none"))
' <<< "${VOICE_JSON}" 2>/dev/null || echo "online")"
  ok "NucBox Neural Voice Backend (${VOICE_URL}): ONLINE -> ${VOICE_DESC}"
else
  warn "NucBox Neural Voice Backend (${VOICE_URL}): OFFLINE/WARMING (check: systemctl --user status nucbox-voice.service)"
fi

# 5b. Raspberry Pi 5 satellite (Hailo-8 + HackRF Picto-Sight deck on the travel-router Wi-Fi)
PI5_URL="${GARLIC_EDGE_PI5_URL:-http://192.168.8.186:8765}"
if PI5_HTML="$(curl -fsS --max-time 2 "${PI5_URL}/" 2>/dev/null)" && grep -q "PICTO-SIGHT" <<< "${PI5_HTML}"; then
  ok "Pi 5 Picto-Sight deck (${PI5_URL}): ONLINE (Hailo-8 + HackRF bridge)"
else
  warn "Pi 5 Picto-Sight deck (${PI5_URL}): OFFLINE (Wi-Fi node raspberrypi on 192.168.8.186)"
fi

if ss -tln 2>/dev/null | grep -q ":${AFTERGLOW_PORT} "; then
  ok "Afterglow PS4 Exploit Host: LISTENING on :${AFTERGLOW_PORT} (untouched)"
else
  warn "Afterglow PS4 Exploit Host is not currently listening on :${AFTERGLOW_PORT}"
fi

# 5. Disk Space Check (>= 1 GB free recommended)
FREE_MB="$(df -Pm "${REPO_ROOT}" | awk 'NR==2 {print $4}')"
if [[ "${FREE_MB}" -ge 1024 ]]; then
  ok "Available Disk Space: ${FREE_MB} MB free"
else
  warn "Low Disk Space: only ${FREE_MB} MB free"
fi

echo "======================================================================"
if [[ "${FAILURES}" -gt 0 ]]; then
  echo " Doctor finished with ${FAILURES} critical failure(s)."
  exit 1
fi
echo " Doctor Status: HEALTHY (0 critical failures)"
exit 0
