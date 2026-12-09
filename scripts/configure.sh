#!/usr/bin/env bash
# ==============================================================================
# Garlic LLM Control Plane — Interactive & CLI Flag Configurator (configure.sh)
# ==============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PY="${REPO_ROOT}/.venv/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "[FAIL] .venv not found. Run 'bash scripts/install.sh' first." >&2
  exit 1
fi

PS4_HOST=""
PS4_PORT=""
HUB_PORT=""
VOICE_PORT=""
LLM_HOME_ARG=""
THEME_PRESET=""
INTERACTIVE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ps4-host)
      PS4_HOST="$2"; INTERACTIVE=0; shift 2 ;;
    --ps4-port)
      PS4_PORT="$2"; INTERACTIVE=0; shift 2 ;;
    --port)
      HUB_PORT="$2"; INTERACTIVE=0; shift 2 ;;
    --voice-port)
      VOICE_PORT="$2"; INTERACTIVE=0; shift 2 ;;
    --llm-home)
      LLM_HOME_ARG="$2"; INTERACTIVE=0; shift 2 ;;
    --theme)
      THEME_PRESET="$2"; INTERACTIVE=0; shift 2 ;;
    --non-interactive)
      INTERACTIVE=0; shift ;;
    --help|-h)
      cat <<'EOF'
Usage: bash scripts/configure.sh [OPTIONS]
  (No flags)              Run interactive prompt wizard
  --ps4-host <IP>         Set PS4 Pro inference IP / hostname
  --ps4-port <PORT>       Set PS4 Pro inference port (default 8080)
  --port <PORT>           Set Control Plane web port (default 8787)
  --voice-port <PORT>     Set NucBox Neural Voice STT/TTS port (default 8788)
  --llm-home <PATH>       Set persistent memory & sessions path (default ~/Desktop/memory)
  --theme <PRESET>        Set UI theme preset (carbon-crt-green | amber-phosphor | crimson-breach | ice-cyan-netrunner | high-contrast-stealth)
EOF
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ "${INTERACTIVE}" -eq 1 ]]; then
  CUR_HOST="$("${VENV_PY}" -c 'from garlic_hub.config import ConfigManager; print(ConfigManager().ps4_host)')"
  CUR_PORT="$("${VENV_PY}" -c 'from garlic_hub.config import ConfigManager; print(ConfigManager().ps4_port)')"
  CUR_HUB="$("${VENV_PY}" -c 'from garlic_hub.config import ConfigManager; print(ConfigManager().data["server"]["port"])')"
  CUR_MEM="$("${VENV_PY}" -c 'from garlic_hub.config import ConfigManager; print(ConfigManager().data["paths"]["llm_home"])')"

  echo "=== Garlic LLM Control Plane Configuration ==="
  read -r -p "PS4 Pro Inference IP [${CUR_HOST}]: " PS4_HOST
  PS4_HOST="${PS4_HOST:-${CUR_HOST}}"
  read -r -p "PS4 Pro Inference Port [${CUR_PORT}]: " PS4_PORT
  PS4_PORT="${PS4_PORT:-${CUR_PORT}}"
  read -r -p "Control Plane Port [${CUR_HUB}]: " HUB_PORT
  HUB_PORT="${HUB_PORT:-${CUR_HUB}}"
  read -r -p "Persistent Memory & Sessions Path [${CUR_MEM}]: " LLM_HOME_ARG
  LLM_HOME_ARG="${LLM_HOME_ARG:-${CUR_MEM}}"
fi

"${VENV_PY}" - "${PS4_HOST}" "${PS4_PORT}" "${HUB_PORT}" "${VOICE_PORT}" "${LLM_HOME_ARG}" "${THEME_PRESET}" <<'PY'
import sys
from garlic_hub.config import ConfigManager

ps4_host, ps4_port, hub_port, voice_port, llm_home, preset = sys.argv[1:7]
cfg = ConfigManager()

if ps4_host or ps4_port:
    cfg.update_ps4_endpoint(
        host=ps4_host or cfg.ps4_host,
        port=int(ps4_port) if ps4_port else cfg.ps4_port,
    )
if hub_port:
    cfg.data["server"]["port"] = int(hub_port)
if voice_port:
    cfg.data.setdefault("voice", {})["port"] = int(voice_port)
    cfg.data["server"]["voice_port"] = int(voice_port)
if llm_home:
    cfg.data["paths"]["llm_home"] = llm_home
cfg.save_config()

if preset:
    presets = {
        "carbon-crt-green": {"bg_canvas": "#000000", "crt_text": "#33FF33", "crt_muted": "#00CC44", "selection_red": "#FF1E2D", "accent_border": "#19AA44"},
        "amber-phosphor": {"bg_canvas": "#000000", "crt_text": "#FFB000", "crt_muted": "#CC8400", "selection_red": "#FF1E2D", "accent_border": "#AA7000"},
        "crimson-breach": {"bg_canvas": "#000000", "crt_text": "#FF3344", "crt_muted": "#CC1F2F", "selection_red": "#33FF33", "accent_border": "#AA1C28"},
        "ice-cyan-netrunner": {"bg_canvas": "#000000", "crt_text": "#00F0FF", "crt_muted": "#00A8B8", "selection_red": "#FF1E2D", "accent_border": "#118899"},
        "high-contrast-stealth": {"bg_canvas": "#000000", "crt_text": "#E6FFE6", "crt_muted": "#82C882", "selection_red": "#FF1E2D", "accent_border": "#2E7D42"},
    }
    if preset in presets:
        cfg.save_ui_prefs({"preset": preset, **presets[preset]})

print(f"[OK] Saved config to {cfg.user_config_path}")
print(f"     PS4 Endpoint : {cfg.ps4_root_url}")
print(f"     Server Port  : {cfg.data['server']['port']}")
print(f"     Voice Engine : {cfg.voice_root_url}")
print(f"     Memory Home  : {cfg.llm_home}")
PY
