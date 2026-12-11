# Cross-Platform Porting & Mobile Deployment Guide

The Garlic LLM Host Control Plane is engineered with a clean hardware/OS capability layer in [`src/platform_adapters/detector.py`](../src/platform_adapters/detector.py) so core orchestration contains **zero `x86_64`-only assumptions**.

All platforms connect over your local network to the **PS4 Pro's OpenAI-compatible inference API** (`http://<ps4-ip>:8080/v1`) and dynamically adapt to whichever model is loaded on the console.

---

## 1. Raspberry Pi 5 (Raspberry Pi OS Trixie — ARM64)

> **See the dedicated [Raspberry Pi 5 Trixie Drop-In Port Guide](ARM64_PI5_PORT.md)** for the full v1.3.0+ architecture audit, dynamic `gl-lan` interface setup, system-Chromium `executable_path` hook, 3-thread Cortex-A76 voice budget, systemd lingering, and remote-voice routing.

The Raspberry Pi 5 (4 GB / 8 GB / 16 GB) makes an ideal low-power, always-on companion Control Plane wired directly to the same Gigabit switch or travel router as your PS4 Pro.

### Step-by-Step Setup on Raspberry Pi OS (Debian 13 Trixie ARM64)

1. **Install system packages (including Debian ARM64 Chromium for Playwright):**
   ```bash
   sudo apt-get update
   sudo apt-get install -y git python3 python3-venv python3-pip chromium curl sqlite3
   ```
2. **Clone and run the installer:**
   ```bash
   git clone https://github.com/DynoGator/garlic-llm.git
   cd garlic-llm
   bash scripts/install.sh
   ```
   - `platform_adapters.detect_platform()` automatically detects `aarch64`, Raspberry Pi device-tree metadata, and system `/usr/bin/chromium`.
3. **Enable Low-Resource UI Profile (Optional):**
   - On 4 GB Pi boards or VNC displays, open **Deep Settings -> Low-Resource Mode** (automatically recommended when `recommended_low_resource_ui` is `true`). This disables `backdrop-filter: blur(...)`, scanline overlays, and phosphor text-shadows for zero-compositor-lag rendering.
4. **Optional Hailo-8L / Hailo-8 AI Kit Hook (`HailoPi5Accelerator`):**
   - `src/platform_adapters/detector.py` automatically probes `/dev/hailo0` and `hailortcli`, exposing `HailoPi5Accelerator` on `/api/platform` (`accelerator: "hailo-npu"`) as a clean extension point for offloading local speech-to-text (Whisper) or vision pre-processing without touching the PS4 Pro.

---

## 2. Google Pixel 8 Pro (Stock Android)

You can use a Google Pixel 8 Pro in **two modes**:

### Mode A: Zero-Install Touch PWA Client (Recommended when NucBox or Pi 5 is running)
1. Connect your Pixel 8 Pro to the same Wi-Fi / LAN as the Control Plane host (e.g., `http://192.168.8.10:8787`).
2. Open Chrome on Android and navigate to `http://<control-plane-ip>:8787`.
3. Tap **Menu (⋮) -> Add to Home screen -> Install App**.
4. The Carbon CRT PWA launches fullscreen (`display: standalone`) with mobile touch breakpoints (`412px` width), slide-out Saved Sessions drawer, full access to the NucBox's Playwright browser escalation, `agy` bridge, and live PS4 streaming.

### Mode B: Self-Hosted Control Plane Inside Termux (Direct Phone -> PS4 Pro LAN)
When travelling with only your PS4 Pro, a pocket router, and your Pixel 8 Pro:
1. Install **Termux** (F-Droid release, not legacy Play Store).
2. Inside Termux:
   ```bash
   pkg update && pkg upgrade -y
   pkg install -y git python rust libxml2 libxslt sqlite curl
   git clone https://github.com/DynoGator/garlic-llm.git
   cd garlic-llm
   bash scripts/install.sh --skip-browsers --no-start
   bash scripts/configure.sh --ps4-host 192.168.8.50 --ps4-port 8080 --llm-home "$HOME/memory"
   .venv/bin/garlic-hub --host 127.0.0.1 --port 8787
   ```
3. Open `http://127.0.0.1:8787` in Chrome on the Pixel 8 Pro.
   - **Automatic Capability Degradation:** `detect_platform()` recognizes `is_android_termux = True`, bypasses `systemd --user`, disables desktop Chromium tools cleanly while keeping `fetch_url`, `web_search`, `run_shell`, `rag_search` (SQLite FTS5), `fetch_research`, `sync_github`, and PS4 Pro hot-swap inference 100% functional.
   - *(Optional Full Chromium in PRoot):* If you need headless Playwright on-device, run `pkg install proot-distro && proot-distro install debian`, log in, and `apt install chromium`.

---

## 3. Google Pixel 9 Pro XL (GrapheneOS)

GrapheneOS introduces hardened memory tagging (MTE), Vanadium browser sandboxing, and per-app network toggles. The Control Plane has zero external CDN/font/script requests, making it naturally compatible with strict GrapheneOS policies.

### Mode A: Vanadium PWA Client -> LAN Control Plane
1. Ensure **Vanadium** has the **Network** permission enabled (enabled by default).
2. Connect to the LAN/travel-router SSID and browse to `http://<control-plane-ip>:8787`.
3. Tap **Vanadium Menu -> Add to Home screen** to install the Carbon CRT PWA icon.
4. **GrapheneOS Vanadium Notes:**
   - **JavaScript JIT:** The Carbon CRT frontend uses lightweight vanilla DOM updates and runs smoothly even with Vanadium's default JITless hardening enabled. You do *not* need to enable JavaScript JIT unless desired.
   - **Voice Input & Neural TTS (`Mic [AltGr]` & `Read Aloud`):** Unlike `window.SpeechRecognition`, the v1.2.0+ Control Plane performs all Speech-to-Text (`nemo-parakeet-tdt-0.6b-v3` INT8) and Text-to-Speech (`Piper` / `Kokoro` / `ChatterboxMultilingualTTS`) locally on the NucBox (`127.0.0.1:8788` proxied via `:8787`), so GrapheneOS Vanadium requires **zero** Google Play Speech Services—only standard HTML5 audio playback (and mic permission on secure origins).

### Mode B: Self-Hosted on Pixel 9 Pro XL (Termux on GrapheneOS)
1. Install **Termux** via Accrescent or F-Droid Obtainium and verify **Network** permission is granted to Termux in GrapheneOS App Info.
2. Follow the Termux installation commands from Pixel 8 Pro Mode B above:
   ```bash
   bash scripts/install.sh --skip-browsers --no-start
   .venv/bin/garlic-hub --host 127.0.0.1 --port 8787
   ```
3. To prevent Android background freezer interruption during long research/GitHub syncs, tap **Acquire Wakelock** in the Termux notification shade.
4. Open `http://127.0.0.1:8787` in **Vanadium** (`detect_platform()` automatically detects GrapheneOS properties when running in Termux and recommends the battery-friendly Low-Resource UI profile).
