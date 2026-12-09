#!/usr/bin/env bash
# ==============================================================================
# Garlic LLM Control Plane — Clean Uninstaller (scripts/uninstall.sh)
# Stops services, removes systemd unit, desktop launchers, and .venv.
# Preserves ~/Desktop/memory/ (RAG knowledge & saved sessions) unless --purge.
# ==============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_DIR="${GARLIC_HUB_CONFIG_DIR:-${HOME}/.config/garlic-hub}"
PURGE=0

for arg in "$@"; do
  case "${arg}" in
    --purge) PURGE=1 ;;
    --help|-h)
      echo "Usage: bash scripts/uninstall.sh [--purge]"
      echo "  Default: Removes service, launchers, and .venv while preserving ~/Desktop/memory and ~/.config/garlic-hub."
      echo "  --purge: Also removes ~/.config/garlic-hub (never deletes ~/Desktop/memory backups)."
      exit 0 ;;
  esac
done

echo "=== Uninstalling Garlic LLM Control Plane ==="

if [[ -x "${HOME}/.local/bin/garlic-ps4-stop" ]]; then
  "${HOME}/.local/bin/garlic-ps4-stop" --no-notify || true
fi

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if command -v systemctl >/dev/null 2>&1 && [[ -S "${XDG_RUNTIME_DIR}/bus" ]]; then
  systemctl --user disable --now garlic-ps4-hub.service 2>/dev/null || true
  rm -f "${HOME}/.config/systemd/user/garlic-ps4-hub.service"
  systemctl --user daemon-reload || true
  echo "[OK] Removed systemd user service garlic-ps4-hub.service"
fi

rm -f "${HOME}/Desktop/Garlic_PS4_Start.desktop" "${HOME}/Desktop/Garlic_PS4_Stop.desktop"
rm -f "${HOME}/.local/bin/garlic-ps4-start" "${HOME}/.local/bin/garlic-ps4-stop" "${HOME}/.local/bin/garlic-ps4-sync"
echo "[OK] Removed desktop launchers and CLI wrappers"

if [[ -d "${REPO_ROOT}/.venv" ]]; then
  rm -rf "${REPO_ROOT}/.venv"
  echo "[OK] Removed ${REPO_ROOT}/.venv"
fi

if [[ "${PURGE}" -eq 1 && -d "${CONFIG_DIR}" ]]; then
  rm -rf "${CONFIG_DIR}"
  echo "[OK] Purged ${CONFIG_DIR}"
else
  echo "[OK] Preserved user configuration (${CONFIG_DIR}) and persistent memory (~/Desktop/memory/)"
fi

echo "Uninstall complete."
