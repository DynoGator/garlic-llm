# Raspberry Pi 5 (16 GB, Raspberry Pi OS Trixie ARM64) Drop-In Port Guide

The **x86_64 Debian 13 (NucBox)** remains the primary development target, but the Control Plane is fully architecture-aware so a **16 GB Raspberry Pi 5 running Raspberry Pi OS Trixie (`aarch64`)** can drop in as the always-on host control plane with **zero changes to the PS4 Pro** or the Android client contract.

The NucBox at `http://192.168.8.10:8787` stays the primary hub. This Pi is `raspberrypi` at `192.168.8.186` on `wlan0` (not `192.168.8.11`). It serves Picto-Sight on port **8765** and can also run this control plane on port **8787**. Hailo-8 stays on the Pi. HackRF One, the AD9363 rev 5 profile, the Leo Bodnar LBE-1421, and DSLV-ZPDI are probed on both hosts by `GET /api/radio/platform`.

---

## 1. Architecture Audit Summary (v1.3.0)

| Component | x86_64 NucBox (Primary) | Raspberry Pi 5 Trixie (`aarch64`) | Status |
| :--- | :--- | :--- | :--- |
| **Python package (`pyproject.toml`)** | `requires-python >=3.11`, pure-Python + universal wheels | Trixie ships Python 3.13; `pydantic_core`, `httptools`, `uvloop`, `watchfiles`, `websockets`, `PyYAML`, `greenlet` all publish `manylinux_aarch64` wheels | **Identical — no x64-only wheels** |
| **Control Plane dependencies** | `fastapi`, `uvicorn[standard]`, `httpx`, `beautifulsoup4`, `tomli-w`, `playwright` | Same PEP 668 `.venv`; `playwright` Python wheel is arch-neutral | **Identical** |
| **PS4 Pro inference (`:8080`) & FTP (`:2121`)** | `http://192.168.8.50:8080` over `gl-lan` | Identical — the Pi 5 **never** loads GGUF weights locally | **Identical** |
| **Playwright Chromium** | `playwright install chromium` downloads bundled x64 build | `apt install chromium` provides `/usr/bin/chromium`; `install.sh` prefers system Chromium on `aarch64` and `browser_escalation.py` passes `executable_path` + `--disable-dev-shm-usage` | **Adapted (system Chromium hook)** |
| **Network interface (`gl-lan`)** | `enp1s0` (`192.168.8.10/24`) | `eth0` or `end0` (`192.168.8.11/24` recommended); `garlic-ps4-start` resolves the `gl-lan` interface dynamically via `nmcli` | **Adapted (dynamic interface lookup)** |
| **Voice CPU threads** | `min(4, cores)` (Intel N100 4 E-cores) | `recommended_voice_threads()` caps ARM64/Pi at **3 threads** so one Cortex-A76 core stays free for the hub & OS | **Adapted (`NUCBOX_VOICE_CPU_THREADS`)** |
| **Web UI compositor** | Carbon weave + scanlines + blur | `detect_platform()` sets `recommended_low_resource_ui=True`; first install seeds `low_resource_mode: true` | **Adapted (auto low-resource default)** |
| **Hailo-8 / Hailo-8L AI Kit** | N/A (`NoOpAccelerator`) | `HailoPi5Accelerator` probes `/dev/hailo0` + `hailortcli`; `[platform] hailo_enabled` / `hailo_device` placeholders | **Hook ready (optional)** |
| **systemd & launchers** | `systemctl --user` + KDE/X11 `.desktop` icons | Identical user units; headless Pi skips `.desktop` files; enable `loginctl enable-linger` for boot persistence | **Identical + linger** |

---

## 2. Step-by-Step Drop-In on Raspberry Pi OS Trixie (64-bit)

### Step 1 — System packages
```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip chromium curl sqlite3 ffmpeg libsndfile1 alsa-utils logrotate
```

### Step 2 — Wire the PS4 Pro travel-router LAN (`192.168.8.x`)
Connect the Pi 5 Ethernet port to the GL-AR750S-EXT (or Gigabit switch) alongside the PS4 Pro (`192.168.8.50`).
If you use a dedicated static NetworkManager profile named `gl-lan` (recommended so Wi-Fi stays free for internet uplink):
```bash
# Use 'end0' instead of 'eth0' if `ip link` shows the Trixie predictable name end0
sudo nmcli connection add type ethernet ifname eth0 con-name gl-lan \
  ipv4.method manual ipv4.addresses 192.168.8.11/24 \
  ipv4.gateway 192.168.8.1 ipv4.dns "192.168.8.1"
sudo nmcli connection up gl-lan
ping -c 2 192.168.8.50
curl -fsS http://192.168.8.50:8080/health
```
> `~/.local/bin/garlic-ps4-start` no longer hardcodes `enp1s0`; it reads `nmcli -g connection.interface-name connection show gl-lan` (falling back to whichever interface holds a `192.168.8.x` address).

### Step 3 — Clone and install the Control Plane
```bash
git clone https://github.com/DynoGator/garlic-llm.git
cd garlic-llm
bash scripts/install.sh
```
What `install.sh` does differently on `aarch64`:
- Normalizes `uname -m` (`arm64`/`aarch64` -> `aarch64`) and detects `/proc/device-tree/model` (`Raspberry Pi`).
- Uses `/usr/bin/chromium` directly instead of failing on missing x64 Playwright browser bundles (pass `--skip-browsers` if you only need `fetch_url` / `web_search` Tier 1).
- Writes `~/.config/systemd/user/garlic-ps4-hub.service` bound to `0.0.0.0:8787` using the configured `[server] port`.
- Installs `mem.py`, `fetch_research.py`, `sync_github.py`, and `prune_tmp.py` into `~/Desktop/memory/`.

### Step 4 — Enable boot persistence on a headless Pi
User units stop at logout unless lingering is enabled:
```bash
sudo loginctl enable-linger "$USER"
systemctl --user enable garlic-ps4-hub.service
systemctl --user restart garlic-ps4-hub.service
```

### Step 5 — (Optional) Provision the local Neural Voice stack
```bash
bash scripts/setup_nucbox_voice.sh
```
- Uses CPU-only PyTorch `2.6.0` (`manylinux_aarch64` wheels from `download.pytorch.org/whl/cpu`), `onnxruntime` (`CPUExecutionProvider`), `piper-tts`, `kokoro-onnx` INT8, and `ChatterboxMultilingualTTS` (`device="cpu"`).
- Keeps `127.0.0.1:8788` bound to loopback; phones and browsers reach it securely through the hub's `:8787` proxy (`/v1/audio/*`).
- Writes `Environment=NUCBOX_VOICE_CPU_THREADS=3` into `~/.config/systemd/user/nucbox-voice.service`.

### Step 6 — Verify
```bash
bash scripts/doctor.sh
curl -fsS http://127.0.0.1:8787/api/health
curl -fsS http://127.0.0.1:8787/api/platform | python3 -m json.tool
curl -fsS http://127.0.0.1:8787/api/mobile/bootstrap | python3 -m json.tool
python3 ~/Desktop/memory/prune_tmp.py --dry-run
```

---

## 3. Configuration Hooks (`~/.config/garlic-hub/config.toml`)

```toml
[platform]
# "auto" detects platform.machine() -> "x86_64" | "aarch64". Override only for cross-host testing.
arch = "auto"

# "local"  = run nucbox-voice on this Pi (127.0.0.1:8788)
# "remote" = proxy /v1/audio/* to another host running the voice server (e.g. NucBox at 192.168.8.10)
# "off"    = disable STT/TTS cleanly (voice.enabled=false in /api/mobile/bootstrap; 503 on STT/TTS)
voice_backend_mode = "local"

# 0 = auto (3 on 4-core ARM64/Pi 5, up to 4 on x86_64). Set 1–4 to pin ONNX/PyTorch threads.
voice_cpu_threads = 0

# Reserved Hailo-8/8L AI Kit hook (PS4 Pro remains the sole LLM inference engine).
hailo_enabled = false
hailo_device = "/dev/hailo0"
```

Environment overrides (useful for systemd drop-ins or containers):
- `GARLIC_HOST_ARCH=aarch64`
- `GARLIC_VOICE_BACKEND_MODE=remote`
- `GARLIC_VOICE_URL=http://192.168.8.10:8788`
- `GARLIC_VOICE_CPU_THREADS=3`
- `NUCBOX_VOICE_CPU_THREADS=3` (read directly by `scripts/voice/voice_server.py`)

### Offloading voice to the NucBox from a Pi 5
If you prefer the Pi 5 to handle only orchestration/RAG while the NucBox handles Chatterbox/Kokoro synthesis:
1. On the NucBox, set `NUCBOX_VOICE_HOST=0.0.0.0` in `~/.config/systemd/user/nucbox-voice.service` and restart it, and arm the hub token with `bash scripts/configure.sh --auth-token <TOKEN>`.
2. On the Pi 5, set:
   ```toml
   [platform]
   voice_backend_mode = "remote"

   [voice]
   host = "192.168.8.10"
   port = 8788
   ```
   After this move, Android clients talk only to the Pi hub URL you assigned. The example address is `http://192.168.8.11:8787`. Until the hub actually moves, they stay on `http://192.168.8.10:8787`.

---

## 4. systemd User Units on Pi 5

```bash
systemctl --user status garlic-ps4-hub.service
systemctl --user status nucbox-voice.service
systemctl --user status local-web-8000.service   # optional Afterglow PS4 exploit host (:8000)
journalctl --user -u garlic-ps4-hub.service -n 80 --no-pager
```

Unit files live in `~/.config/systemd/user/`:
- `garlic-ps4-hub.service` — `WorkingDirectory=<repo>`, `ExecStart=<repo>/.venv/bin/uvicorn garlic_hub.app:app --host 0.0.0.0 --port 8787 --timeout-graceful-shutdown 3`, `TimeoutStopSec=30`, `KillMode=mixed`.
- `nucbox-voice.service` — `WorkingDirectory=~/nucbox-voice`, `Environment=NUCBOX_VOICE_HOST=127.0.0.1`, `NUCBOX_VOICE_PORT=8788`, `NUCBOX_VOICE_CPU_THREADS=3`.
- Log rotation (`/etc/logrotate.d/garlic-llm`) is identical on ARM64 (`copytruncate`, 7 daily compressed generations).

---

## 5. Voice Engine & Hailo Notes

- **STT (Parakeet TDT 0.6B v3 INT8):** Runs via `onnx-asr` + `onnxruntime` `CPUExecutionProvider`. On the 4-core Cortex-A76, expect roughly ~1–2s per short push-to-talk clip with 3 threads.
- **TTS fast lane (Piper):** Real-time on Cortex-A76 for EN/ES; ideal default for `piper:auto_bilingual`.
- **TTS slow lanes (Kokoro INT8 / Chatterbox):** Slower than N100 x86 (~0.3–0.5x realtime on Pi 5). Keep the 75% pre-playback buffer for Chatterbox clones, or switch `voice_backend_mode = "remote"` to the NucBox.
- **Memory (16 GB Pi 5):** Parakeet INT8 + Piper + Kokoro + Chatterbox + hub total ~3–4 GB RSS, leaving ample headroom. Avoid adding swap-heavy desktop effects; `low_resource_mode` is enabled automatically.
- **Hailo-8 / Hailo-8L AI Kit:** Enable PCIe in `/boot/firmware/config.txt` (`dtparam=pciex1`, optional `dtparam=pciex1_gen=3`) and install `hailo-all` / `hailort`. Once `/dev/hailo0` exists, `/api/platform` reports `accelerator: "hailo-npu"` automatically. The Hailo hook is reserved for future local audio/vision pre-processing — **all LLM tokens still come from the PS4 Pro at `192.168.8.50:8080`**.

---

## 6. What Stays Identical vs. What Adapts

**Stays identical:**
- Every `/api/*` and `/v1/audio/*` route, `X-Garlic-Token` auth, CORS policy, and SSE event schema (`context_meter`, `content_delta`, `reasoning_delta`, `tool_start`, `tool_end`, `metrics`, `session_saved`, `done`, `error`).
- `FORGE-CODE` mode (`mode: "forge_code"`, `/forge`, voice `"forge mode"`), `run_shell` echo cap, protected-path safety guards, `rag.db` FTS5 RAG, and session naming/autosave.
- Android APK / PWA client configuration. The hub base URL changes only after the hub itself moves (example `http://192.168.8.11:8787`). The live hub is `http://192.168.8.10:8787`.

**Adapts automatically:**
- `platform_adapters.normalize_arch()` -> `aarch64`.
- System Chromium `executable_path` + `/dev/shm` flag for Playwright.
- `gl-lan` interface discovery (`eth0`/`end0` vs `enp1s0`).
- Voice CPU thread budget (3 vs 4) and optional `remote`/`off` voice routing.
- Low-resource CRT UI default on Pi hardware.
