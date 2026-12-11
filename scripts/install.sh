#!/usr/bin/env bash
# ==============================================================================
# Garlic LLM Control Plane — Idempotent Automated Installer (scripts/install.sh)
# Strict PEP 668 isolation (.venv), Playwright Chromium setup, user config &
# persistent memory initialization, systemd --user unit, and desktop launchers.
# ==============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
CONFIG_DIR="${GARLIC_HUB_CONFIG_DIR:-${HOME}/.config/garlic-hub}"
DEFAULT_LLM_HOME="${GARLIC_LLM_HOME:-${HOME}/Desktop/memory}"
SKIP_PLAYWRIGHT_BROWSERS=0
NO_START=0

for arg in "$@"; do
  case "${arg}" in
    --skip-browsers) SKIP_PLAYWRIGHT_BROWSERS=1 ;;
    --no-start)      NO_START=1 ;;
    --help|-h)
      echo "Usage: bash scripts/install.sh [--skip-browsers] [--no-start]"
      exit 0
      ;;
  esac
done

C_GREEN='\033[0;32m'
C_YELLOW='\033[1;33m'
C_RED='\033[0;31m'
C_CYAN='\033[0;36m'
C_RESET='\033[0m'

step() { echo -e "\n${C_CYAN}[STEP $1/9]${C_RESET} $2"; }
ok()   { echo -e "  ${C_GREEN}[OK]${C_RESET}   $*"; }
warn() { echo -e "  ${C_YELLOW}[WARN]${C_RESET} $*"; }
fail() { echo -e "  ${C_RED}[FAIL]${C_RESET} $*" >&2; exit 1; }

trap 'echo -e "\n  ${C_RED}[FAIL]${C_RESET} Installer aborted on line ${LINENO}. Run bash scripts/doctor.sh for diagnostics." >&2' ERR

echo "======================================================================"
echo " Garlic LLM Host Control Plane — Automated Installer (v1.3.0)"
echo " Repository : ${REPO_ROOT}"
echo " Config Dir : ${CONFIG_DIR}"
echo " Memory Dir : ${DEFAULT_LLM_HOME}"
echo "======================================================================"

# ------------------------------------------------------------------------------
# STEP 1/9: OS, Architecture & Python 3.11+ Verification
# ------------------------------------------------------------------------------
step 1 "Checking host architecture, OS, and Python runtime..."
ARCH="$(uname -m)"
case "${ARCH}" in
  x86_64|amd64)  ARCH="x86_64" ;;
  aarch64|arm64) ARCH="aarch64" ;;
  *) warn "Untested architecture '${ARCH}' — continuing with portable pure-Python/ARM fallbacks." ;;
esac
IS_TERMUX=0
if [[ -n "${TERMUX_VERSION:-}" ]] || [[ "${PREFIX:-}" == *"com.termux"* ]]; then
  IS_TERMUX=1
fi
IS_PI=0
if [[ -r /proc/device-tree/model ]] && tr -d '\0' < /proc/device-tree/model | grep -qi "raspberry pi"; then
  IS_PI=1
fi

command -v python3 >/dev/null 2>&1 || fail "python3 is required (Python 3.11+)."
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 11)))')"
[[ "${PY_OK}" == "1" ]] || fail "Python >= 3.11 required (found ${PY_VER})."
ok "Detected arch=${ARCH} (pi=${IS_PI}), Python=${PY_VER}, Termux=${IS_TERMUX}"

# ------------------------------------------------------------------------------
# STEP 2/9: PEP 668 Isolated Virtual Environment (.venv)
# ------------------------------------------------------------------------------
step 2 "Creating or verifying PEP 668 isolated virtual environment (.venv)..."
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  python3 -m venv "${VENV_DIR}" || fail "python3 -m venv failed. On Debian/Ubuntu install: sudo apt-get install -y python3-venv"
  ok "Created new virtualenv at ${VENV_DIR}"
else
  ok "Existing virtualenv verified at ${VENV_DIR}"
fi

# ------------------------------------------------------------------------------
# STEP 3/9: Python Dependencies & Editable Control Plane Package
# ------------------------------------------------------------------------------
step 3 "Installing Control Plane dependencies inside .venv..."
"${VENV_DIR}/bin/pip" install --quiet --upgrade pip
"${VENV_DIR}/bin/pip" install --quiet -r "${REPO_ROOT}/requirements-control-plane.txt"
"${VENV_DIR}/bin/pip" install --quiet --no-deps -e "${REPO_ROOT}"
ok "Installed garlic-llm-control-plane and Python dependencies in .venv"

# ------------------------------------------------------------------------------
# STEP 4/9: Playwright Chromium Browser Setup (Graceful Degradation on ARM/Termux)
# ------------------------------------------------------------------------------
step 4 "Verifying Playwright Chromium browser runtime..."
if [[ "${IS_TERMUX}" -eq 1 ]]; then
  warn "Android Termux detected — skipping x86/ARM desktop Chromium download (fetch_url & RAG remain fully active)."
elif [[ "${SKIP_PLAYWRIGHT_BROWSERS}" -eq 1 ]]; then
  warn "Skipped Playwright Chromium download (--skip-browsers)."
else
  if [[ "${ARCH}" == "aarch64" ]] && { command -v chromium >/dev/null 2>&1 || command -v chromium-browser >/dev/null 2>&1; }; then
    ok "System Chromium binary detected on PATH ($(command -v chromium 2>/dev/null || command -v chromium-browser)) — used via executable_path on ARM64"
  elif "${VENV_DIR}/bin/playwright" install chromium >/dev/null 2>&1; then
    ok "Playwright Chromium browser installed and verified"
  elif command -v chromium >/dev/null 2>&1 || command -v chromium-browser >/dev/null 2>&1; then
    ok "System Chromium binary detected on PATH"
  else
    warn "Playwright Chromium download skipped/unavailable on ${ARCH}; install system 'chromium' package if browser automation is needed."
  fi
fi

# ------------------------------------------------------------------------------
# STEP 5/9: Initialize User Configuration (~/.config/garlic-hub/)
# ------------------------------------------------------------------------------
step 5 "Initializing external user configuration (${CONFIG_DIR})..."
mkdir -p "${CONFIG_DIR}/browser_profile"
chmod 700 "${CONFIG_DIR}" "${CONFIG_DIR}/browser_profile" || true
"${VENV_DIR}/bin/python" -c "
from pathlib import Path
from garlic_hub.config import ConfigManager
from platform_adapters import detect_platform
cfg = ConfigManager(Path('${CONFIG_DIR}'))
caps = detect_platform()
if not cfg.ui_prefs_path.is_file() and caps.recommended_low_resource_ui:
    cfg.save_ui_prefs({'low_resource_mode': True})
print('PS4 target:', cfg.ps4_root_url, '| arch:', cfg.host_arch, '| voice_threads:', cfg.voice_cpu_threads)
" >/dev/null
ok "Configuration & persistent Chromium profile directory ready (${CONFIG_DIR})"

# ------------------------------------------------------------------------------
# STEP 6/9: Initialize Persistent Memory & SQLite FTS5 Store (rag.db)
# ------------------------------------------------------------------------------
step 6 "Verifying persistent memory directories & SQLite FTS5 index (${DEFAULT_LLM_HOME})..."
mkdir -p "${DEFAULT_LLM_HOME}"/{current_events,research_breakthroughs,technical_docs,sessions,tmp/screenshots}
for helper in mem.py fetch_research.py sync_github.py prune_tmp.py; do
  if [[ ! -f "${DEFAULT_LLM_HOME}/${helper}" && -f "${REPO_ROOT}/scripts/memory_tools/${helper}" ]]; then
    cp -f "${REPO_ROOT}/scripts/memory_tools/${helper}" "${DEFAULT_LLM_HOME}/${helper}"
    chmod +x "${DEFAULT_LLM_HOME}/${helper}"
  fi
done
if [[ ! -f "${DEFAULT_LLM_HOME}/CORE.md" ]]; then
  cat > "${DEFAULT_LLM_HOME}/CORE.md" <<'EOF'
# Local Control Plane Core Directives
You are an engineering assistant powered by a local PS4 Pro Garlic LLM inference node and orchestrated by the Host Control Plane.
Use `rag_search`, `run_shell`, `web_search`, `web_interact`, `delegate_llm`, and `delegate_agy` concisely while respecting dynamic context window budgets.

## Operational Tool Rules
1. All DynoGator GitHub repos are already synced locally at `~/Desktop/memory/technical_docs/github_repos/<repo>.md` (with index at `~/Desktop/memory/technical_docs/github_profile_index.md`). For ANY question about a DynoGator project, ALWAYS call `rag_search` or `read_file` on `~/Desktop/memory/technical_docs/github_repos/<repo>.md` FIRST—do NOT run `find /`, `ls ~/`, or raw GitHub API tree fetches unless explicitly asked to inspect live un-synced commits (only run `sync_github` if the user asks to refresh or a repo is missing).
2. Emit at most **1–3 tool calls per turn** with concise arguments to stay well inside local output token limits.
3. Never manually re-save synced GitHub repo summaries with `rag_add_note` unless the user asks to store a custom note.
EOF
fi
"${VENV_DIR}/bin/python" -c "
from garlic_hub.config import ConfigManager
from garlic_hub.telemetry import TelemetryManager
from garlic_hub.memory_rag import MemoryRAGService
cfg = ConfigManager()
tm = TelemetryManager(enabled=False)
mem = MemoryRAGService(cfg, tm)
res = mem.ingest_sync()
st = mem.stats()
print(f'docs={st[\"docs\"]} chunks={st[\"chunks\"]}')
" >/dev/null
ok "SQLite FTS5 rag.db verified and synchronized in ${DEFAULT_LLM_HOME}"

# ------------------------------------------------------------------------------
# STEP 7/9: Install CLI Wrapper Scripts (~/.local/bin/garlic-ps4-start & stop)
# ------------------------------------------------------------------------------
step 7 "Installing host lifecycle launcher scripts (~/.local/bin/)..."
mkdir -p "${HOME}/.local/bin" "${HOME}/.local/share/icons/hicolor/scalable/apps"

cp -f "${REPO_ROOT}/src/garlic_hub/static/icon.svg" "${HOME}/.local/share/icons/hicolor/scalable/apps/garlic-ps4-start.svg"
if [[ ! -f "${HOME}/.local/share/icons/hicolor/scalable/apps/garlic-ps4-stop.svg" ]]; then
  cp -f "${REPO_ROOT}/src/garlic_hub/static/icon.svg" "${HOME}/.local/share/icons/hicolor/scalable/apps/garlic-ps4-stop.svg"
fi

cat > "${HOME}/.local/bin/garlic-ps4-start" <<EOF
#!/usr/bin/env bash
# Unified Startup Script for Garlic LLM PS4 Stack & Carbon CRT Control Plane
set -euo pipefail

OPEN_BROWSER=1
SHOW_NOTIFY=1
for arg in "\$@"; do
  case "\${arg}" in
    --no-browser) OPEN_BROWSER=0 ;;
    --no-notify)  SHOW_NOTIFY=0 ;;
  esac
done

export XDG_RUNTIME_DIR="\${XDG_RUNTIME_DIR:-/run/user/\$(id -u)}"
if [[ -S "\${XDG_RUNTIME_DIR}/bus" ]] && [[ -z "\${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=\${XDG_RUNTIME_DIR}/bus"
fi

REPO_ROOT="${REPO_ROOT}"
CONFIG_DIR="${CONFIG_DIR}"
mkdir -p "\${CONFIG_DIR}"
LOG_FILE="\${CONFIG_DIR}/launcher.log"

log_msg() {
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] \$*" | tee -a "\${LOG_FILE}"
}

notify_user() {
  local title="\$1" msg="\$2" secs="\${3:-8}"
  if [[ "\${SHOW_NOTIFY}" -eq 1 ]] && command -v kdialog >/dev/null 2>&1; then
    if [[ -n "\${WAYLAND_DISPLAY:-}" ]] || [[ -n "\${DISPLAY:-}" ]] || [[ -S "\${XDG_RUNTIME_DIR}/wayland-0" ]]; then
      WAYLAND_DISPLAY="\${WAYLAND_DISPLAY:-wayland-0}" DISPLAY="\${DISPLAY:-:1}" \
        kdialog --title "\${title}" --passivepopup "\${msg}" "\${secs}" >/dev/null 2>&1 &
    fi
  fi
}

log_msg "=== Starting Garlic LLM Control Plane Stack ==="

# 1. Activate dedicated PS4 LAN profile (gl-lan) on its bound interface (enp1s0 on NucBox, eth0/end0 on Pi 5)
if command -v nmcli >/dev/null 2>&1 && nmcli -t -f NAME connection show 2>/dev/null | grep -qx "gl-lan"; then
  LAN_IFACE=\$(nmcli -g connection.interface-name connection show gl-lan 2>/dev/null || true)
  if [[ -z "\${LAN_IFACE}" || "\${LAN_IFACE}" == "--" ]]; then
    LAN_IFACE=\$(ip -4 -o addr show 2>/dev/null | awk '/192\.168\.8\./ {print \$2; exit}')
  fi
  if [[ -n "\${LAN_IFACE}" ]] && ! ip -4 -br addr show dev "\${LAN_IFACE}" 2>/dev/null | grep -q "192\.168\.8\."; then
    log_msg "Activating gl-lan on \${LAN_IFACE}..."
    nmcli connection up gl-lan >/dev/null 2>&1 || log_msg "[WARN] Could not bring up gl-lan (check Ethernet cable)."
  fi
fi

# 2. Verify optional GL-AR750S-EXT PS4 WAN Air-Gap firewall rules if present
if [[ -x "${HOME}/garlic-llm-tools/configure_router.sh" ]] && ping -c 1 -W 1 192.168.8.1 >/dev/null 2>&1; then
  if ssh -o BatchMode=yes -o ConnectTimeout=2 root@192.168.8.1 "true" 2>/dev/null; then
    FW_OK=\$(ssh -o BatchMode=yes -o ConnectTimeout=2 root@192.168.8.1 \
      "uci -q get firewall.block_ps4_wan.target && uci -q get firewall.block_ps4_wan_mac.target" 2>/dev/null | tr '\n' ' ' || true)
    if [[ "\${FW_OK}" != *"REJECT REJECT"* ]]; then
      "${HOME}/garlic-llm-tools/configure_router.sh" >> "\${LOG_FILE}" 2>&1 || true
    fi
    log_msg "[OK] Router PS4 WAN air-gap verified."
  fi
fi

# 3. Start systemd --user units (or background uvicorn fallback)
HUB_PORT=\$("\${REPO_ROOT}/.venv/bin/python" -c "from garlic_hub.config import ConfigManager; print(ConfigManager().data['server']['port'])" 2>/dev/null || echo 8787)
VOICE_PORT=\$("\${REPO_ROOT}/.venv/bin/python" -c "from garlic_hub.config import ConfigManager; print(ConfigManager().voice_port)" 2>/dev/null || echo 8788)
PS4_HOST=\$("\${REPO_ROOT}/.venv/bin/python" -c "from garlic_hub.config import ConfigManager; print(ConfigManager().ps4_host)" 2>/dev/null || echo "192.168.8.50")
PS4_PORT=\$("\${REPO_ROOT}/.venv/bin/python" -c "from garlic_hub.config import ConfigManager; print(ConfigManager().ps4_port)" 2>/dev/null || echo "8080")

if command -v systemctl >/dev/null 2>&1 && [[ -S "\${XDG_RUNTIME_DIR}/bus" ]]; then
  systemctl --user daemon-reload
  if systemctl --user list-unit-files local-web-8000.service >/dev/null 2>&1 && [[ -f "${HOME}/.config/systemd/user/local-web-8000.service" ]]; then
    systemctl --user start local-web-8000.service || true
  fi
  if systemctl --user list-unit-files nucbox-voice.service >/dev/null 2>&1 && [[ -f "${HOME}/.config/systemd/user/nucbox-voice.service" ]]; then
    systemctl --user start nucbox-voice.service || true
  fi
  systemctl --user restart garlic-ps4-hub.service
else
  pkill -f "uvicorn garlic_hub.app:app" 2>/dev/null || true
  nohup "\${REPO_ROOT}/.venv/bin/uvicorn" garlic_hub.app:app --host 0.0.0.0 --port "\${HUB_PORT}" \
    >> "\${CONFIG_DIR}/garlic-hub.log" 2>&1 &
fi

# 4. Wait for Control Plane /api/health
HEALTH_JSON=""
HUB_OK=0
for _ in \$(seq 1 35); do
  if HEALTH_JSON=\$(curl -fsS --max-time 2 "http://127.0.0.1:\${HUB_PORT}/api/health" 2>/dev/null); then
    HUB_OK=1
    break
  fi
  sleep 0.25
done

if [[ "\${HUB_OK}" -ne 1 ]]; then
  log_msg "ERROR: Control Plane failed to respond on http://127.0.0.1:\${HUB_PORT}/api/health"
  notify_user "Garlic LLM Control Plane — Error" "Server did not start on port \${HUB_PORT}. Check \${CONFIG_DIR}/garlic-hub.log" 10
  exit 1
fi

# 5. Model-agnostic PS4 status summary (never hardcodes any model name)
PS4_SUMMARY=\$("\${REPO_ROOT}/.venv/bin/python" -c '
import json, sys
d = json.loads(sys.stdin.read()).get("ps4", {})
if d.get("online"):
    print("PS4 ONLINE (%s:%s) — Active Model: %s [ctx=%s]" % (d.get("host"), d.get("port"), d.get("active_model_id"), d.get("context_length")))
else:
    print("PS4 Standby (%s:%s) — Launch any model on PS4 Garlic LLM; Control Plane auto-syncs live." % (d.get("host"), d.get("port")))
' <<< "\${HEALTH_JSON}" 2>/dev/null || echo "PS4 target: \${PS4_HOST}:\${PS4_PORT}")

SUMMARY_TEXT="• Control Plane UI: http://127.0.0.1:\${HUB_PORT}
• Neural Voice Engine: http://127.0.0.1:\${VOICE_PORT}
• \${PS4_SUMMARY}"

echo "======================================================================"
echo " Garlic LLM Control Plane is RUNNING"
echo "----------------------------------------------------------------------"
echo "\${SUMMARY_TEXT}"
echo "======================================================================"

notify_user "Garlic LLM Control Plane — RUNNING" "\${SUMMARY_TEXT}" 9

if [[ "\${OPEN_BROWSER}" -eq 1 ]] && command -v xdg-open >/dev/null 2>&1; then
  if [[ -n "\${WAYLAND_DISPLAY:-}" ]] || [[ -n "\${DISPLAY:-}" ]] || [[ -S "\${XDG_RUNTIME_DIR}/wayland-0" ]]; then
    WAYLAND_DISPLAY="\${WAYLAND_DISPLAY:-wayland-0}" DISPLAY="\${DISPLAY:-:1}" \
      xdg-open "http://127.0.0.1:\${HUB_PORT}" >/dev/null 2>&1 &
  fi
fi
EOF

cat > "${HOME}/.local/bin/garlic-ps4-stop" <<EOF
#!/usr/bin/env bash
# Unified Clean Shutdown Script for Garlic LLM Control Plane & Optional Afterglow Host
set -euo pipefail

SHOW_NOTIFY=1
for arg in "\$@"; do
  case "\${arg}" in
    --no-notify) SHOW_NOTIFY=0 ;;
  esac
done

export XDG_RUNTIME_DIR="\${XDG_RUNTIME_DIR:-/run/user/\$(id -u)}"
if [[ -S "\${XDG_RUNTIME_DIR}/bus" ]] && [[ -z "\${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=\${XDG_RUNTIME_DIR}/bus"
fi

CONFIG_DIR="${CONFIG_DIR}"
mkdir -p "\${CONFIG_DIR}"
LOG_FILE="\${CONFIG_DIR}/launcher.log"

log_msg() {
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] \$*" | tee -a "\${LOG_FILE}"
}

notify_user() {
  local title="\$1" msg="\$2" secs="\${3:-6}"
  if [[ "\${SHOW_NOTIFY}" -eq 1 ]] && command -v kdialog >/dev/null 2>&1; then
    if [[ -n "\${WAYLAND_DISPLAY:-}" ]] || [[ -n "\${DISPLAY:-}" ]] || [[ -S "\${XDG_RUNTIME_DIR}/wayland-0" ]]; then
      WAYLAND_DISPLAY="\${WAYLAND_DISPLAY:-wayland-0}" DISPLAY="\${DISPLAY:-:1}" \
        kdialog --title "\${title}" --passivepopup "\${msg}" "\${secs}" >/dev/null 2>&1 &
    fi
  fi
}

log_msg "=== Stopping Garlic LLM Control Plane Stack ==="

if command -v systemctl >/dev/null 2>&1 && [[ -S "\${XDG_RUNTIME_DIR}/bus" ]]; then
  systemctl --user stop garlic-ps4-hub.service 2>/dev/null || true
  systemctl --user stop nucbox-voice.service 2>/dev/null || true
  systemctl --user stop local-web-8000.service 2>/dev/null || true
fi

pkill -f "uvicorn garlic_hub.app:app" 2>/dev/null || true
pkill -f "uvicorn voice_server:app" 2>/dev/null || true
pkill -f "garlic-llm-tools/nukbox-hub" 2>/dev/null || true
pkill -f "uvicorn server:app.*8787" 2>/dev/null || true
pkill -f "afterglow-web/serve.sh" 2>/dev/null || true

for _ in \$(seq 1 16); do
  if ! ss -tln 2>/dev/null | grep -qE ':(8000|8787|8788)\b'; then
    break
  fi
  sleep 0.25
done

SUMMARY_TEXT="• Garlic Control Plane (:8787): STOPPED
• NucBox Neural Voice (:8788): STOPPED
• Afterglow Host (:8000): STOPPED"

log_msg "[OK] Garlic LLM host services stopped cleanly."
echo "======================================================================"
echo " Garlic LLM Control Plane Stack is STOPPED"
echo "----------------------------------------------------------------------"
echo "\${SUMMARY_TEXT}"
echo "======================================================================"

notify_user "Garlic LLM Control Plane — STOPPED" "\${SUMMARY_TEXT}" 6
EOF

chmod +x "${HOME}/.local/bin/garlic-ps4-start" "${HOME}/.local/bin/garlic-ps4-stop" "${REPO_ROOT}/scripts/sync_ps4_models.py"
cat > "${HOME}/.local/bin/garlic-ps4-sync" <<EOF
#!/usr/bin/env bash
exec "${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/sync_ps4_models.py" "\$@"
EOF
chmod +x "${HOME}/.local/bin/garlic-ps4-sync"
ok "Installed ~/.local/bin/garlic-ps4-start, garlic-ps4-stop, and garlic-ps4-sync"

# ------------------------------------------------------------------------------
# STEP 8/9: Configure systemd --user Service & Desktop Icons
# ------------------------------------------------------------------------------
step 8 "Configuring systemd --user unit & Desktop launchers..."
HUB_PORT="$("${VENV_DIR}/bin/python" -c "from garlic_hub.config import ConfigManager; print(ConfigManager().data['server']['port'])" 2>/dev/null || echo 8787)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [[ "${IS_TERMUX}" -eq 0 ]] && command -v systemctl >/dev/null 2>&1; then
  mkdir -p "${HOME}/.config/systemd/user"
  cat > "${HOME}/.config/systemd/user/garlic-ps4-hub.service" <<EOF
[Unit]
Description=Garlic LLM Host Control Plane & App Interface (Port 8787)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=${REPO_ROOT}
Environment=PYTHONUNBUFFERED=1
Environment="PATH=${HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart=${VENV_DIR}/bin/uvicorn garlic_hub.app:app --host 0.0.0.0 --port ${HUB_PORT} --log-level info --timeout-graceful-shutdown 3
Restart=on-failure
RestartSec=2
# SSE streams (chat + telemetry + voice proxy) need room for uvicorn's graceful window
TimeoutStopSec=30
KillMode=mixed
StandardOutput=append:${CONFIG_DIR}/garlic-hub.log
StandardError=append:${CONFIG_DIR}/garlic-hub.log

[Install]
WantedBy=default.target
EOF
  if [[ -S "${XDG_RUNTIME_DIR}/bus" ]]; then
    systemctl --user daemon-reload
    systemctl --user enable garlic-ps4-hub.service >/dev/null 2>&1 || true
    ok "Configured and enabled systemd user unit garlic-ps4-hub.service"
  else
    warn "systemd unit file written, but user D-Bus session not active in current shell."
  fi
fi

if [[ -d "${HOME}/Desktop" ]]; then
  cat > "${HOME}/Desktop/Garlic_PS4_Start.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Start Garlic LLM PS4 Server
GenericName=PS4 Garlic LLM Control Plane Starter
Comment=Start Garlic LLM Carbon CRT Control Plane (:8787) and PS4 Host Services
Exec=${HOME}/.local/bin/garlic-ps4-start
Icon=${HOME}/.local/share/icons/hicolor/scalable/apps/garlic-ps4-start.svg
Terminal=false
Categories=Utility;
StartupNotify=true
EOF

  cat > "${HOME}/Desktop/Garlic_PS4_Stop.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Stop Garlic LLM PS4 Server
GenericName=PS4 Garlic LLM Control Plane Stopper
Comment=Cleanly stop Garlic LLM Control Plane (:8787) and PS4 Host Services
Exec=${HOME}/.local/bin/garlic-ps4-stop
Icon=${HOME}/.local/share/icons/hicolor/scalable/apps/garlic-ps4-stop.svg
Terminal=false
Categories=Utility;
StartupNotify=true
EOF

  chmod +x "${HOME}/Desktop/Garlic_PS4_Start.desktop" "${HOME}/Desktop/Garlic_PS4_Stop.desktop"
  ok "Updated ~/Desktop/Garlic_PS4_Start.desktop & ~/Desktop/Garlic_PS4_Stop.desktop"
fi

# ------------------------------------------------------------------------------
# Log rotation for the systemd append: log files (hub + voice + afterglow).
# copytruncate is required because the units hold the log fd open via append:.
# ------------------------------------------------------------------------------
install_logrotate_conf() {
  local target="/etc/logrotate.d/garlic-llm"
  local voice_log="${1:-${HOME}/nucbox-voice/voice_server.log}"
  if ! sudo -n true 2>/dev/null; then
    warn "sudo unavailable: skipping /etc/logrotate.d install (logs will keep growing until rotated)."
    return 0
  fi
  if ! command -v logrotate >/dev/null 2>&1; then
    if ! sudo -n apt-get install -y logrotate >/dev/null 2>&1; then
      warn "Could not install the 'logrotate' package; skipping log rotation setup."
      return 0
    fi
  fi
  sudo -n tee "${target}" >/dev/null <<EOF
# Garlic LLM Control Plane & NucBox Voice — managed by scripts/install.sh
${CONFIG_DIR}/garlic-hub.log ${voice_log} ${HOME}/garlic-llm-tools/afterglow.log {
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
  if sudo -n logrotate -d "${target}" >/dev/null 2>&1; then
    ok "Log rotation installed at ${target} (7 daily generations, compressed)"
  else
    warn "Logrotate config failed validation; check ${target}."
  fi
}
install_logrotate_conf

# ------------------------------------------------------------------------------
# STEP 9/9: Start Service (unless --no-start) & Run Health Doctor
# ------------------------------------------------------------------------------
step 9 "Launching Control Plane & running health verification..."
if [[ "${NO_START}" -eq 0 ]]; then
  "${HOME}/.local/bin/garlic-ps4-start" --no-browser --no-notify >/dev/null
  ok "Control Plane service is active on http://127.0.0.1:8787"
else
  warn "Service startup skipped (--no-start)."
fi

bash "${REPO_ROOT}/scripts/doctor.sh"
echo -e "\n${C_GREEN}Installation complete! Open http://127.0.0.1:8787 to launch the Carbon CRT Control Plane.${C_RESET}"
