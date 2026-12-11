# Changelog

All notable changes to the **Garlic LLM Host Control Plane** (`DynoGator/garlic-llm`) are documented here.
Upstream PS4 console inference engine changes are tracked separately in [`docs/UPSTREAM_PS4_CONSOLE.md`](docs/UPSTREAM_PS4_CONSOLE.md).

## [1.3.0] - 2026-12-11

### Added
- **FORGE-CODE Mode (`forge_code`):**
  - Web UI `FORGE-CODE: ON/OFF` pill in the Chat subbar and matching toggle in **Deep Settings → Chat & Code Generation Modes**, persisted to `localStorage` and `~/.config/garlic-hub/ui_prefs.json` (`chat_mode`).
  - `/api/chat/stream` accepts `"mode": "forge_code"` vs `"chat"` (plus `"auto"`/omitted for sticky history), and auto-triggers on user messages starting with `/forge` or voice-dictated `"forge mode"`.
  - Clamps `temperature=0.15` and `top_p=0.85` and appends a strict zero-prose, `write_file`-first system contract while keeping the system prompt byte-identical across turns for PS4 KV-cache prefix reuse.
  - Resolved `mode` is reported in `ps4_status`, `context_meter`, and `metrics` SSE events.
- **Mobile & Android Readiness:**
  - `GET /api/mobile/bootstrap` — single lightweight handshake returning hub version, auth requirement, platform arch, active PS4 model/budget, available modes, voice readiness, and endpoint map.
  - `GET /api/models` — OpenAI-style model list from live PS4 discovery (`data[]`, `active_model_id`, `standby_models`).
  - Configurable CORS middleware (`[server] cors_origins`, default `["*"]`, header auth without cookies, exposed `X-Voice-*` headers, `OPTIONS` preflight bypass).
  - [`docs/ANDROID_API_CONTRACT.md`](docs/ANDROID_API_CONTRACT.md) — complete endpoint table, JSON schemas, SSE event reference, Voice-to-FORGE sequence, and `192.168.8.x` travel-router networking notes.
- **Multi-Arch / Raspberry Pi 5 Trixie (`aarch64`) Hooks:**
  - `[platform]` config section (`arch`, `voice_backend_mode`, `voice_cpu_threads`, `hailo_enabled`, `hailo_device`) with `GARLIC_HOST_ARCH`, `GARLIC_VOICE_BACKEND_MODE`, and `GARLIC_VOICE_CPU_THREADS` env overrides.
  - `platform_adapters.normalize_arch()` and `recommended_voice_threads()` (3 threads on 4-core Pi 5 / ARM64 so one Cortex-A76 core stays free for the hub).
  - [`docs/ARM64_PI5_PORT.md`](docs/ARM64_PI5_PORT.md) — drop-in guide covering dependencies, `gl-lan` setup, systemd user units + lingering, voice engine notes, and Hailo-8/8L hooks.
- **Tmp Pruning CLI:** `scripts/memory_tools/prune_tmp.py` (installed to `~/Desktop/memory/prune_tmp.py`) prunes stale `tmp/run_shell_*` overflow files older than 24h (`--dry-run`, `--hours`, `--dir`).
- **Test Coverage:** `tests/control_plane/test_forge_mode_and_hygiene.py` (41 tests) covering echo truncation, FORGE-CODE triggers/sampling, protected-path guards, mobile bootstrap, CORS preflight, arch helpers, and tmp pruning.

### Changed
- **`run_shell` Echo Cap:** Command echoes are truncated to the first 2 lines / 200 characters (`$ <cmd_echo> ...`) so large heredocs no longer consume the model's 520-word tool output budget.
- **Playwright on ARM64:** `browser_escalation.py` passes system Chromium `executable_path` and `--disable-dev-shm-usage` to all `launch()` / `launch_persistent_context()` calls so Debian Trixie's `/usr/bin/chromium` works out of the box on Pi 5.
- **Installer (`scripts/install.sh`):**
  - Normalizes `uname -m` (`x86_64` / `aarch64`), detects Raspberry Pi hardware, prefers system Chromium on `aarch64`, and seeds `low_resource_mode: true` on first run for Pi/Termux.
  - Resolves the `gl-lan` NetworkManager interface dynamically instead of hardcoding `enp1s0`.
  - Deploys `prune_tmp.py` alongside `mem.py`, `fetch_research.py`, and `sync_github.py`.
- **Voice Stack:** `scripts/voice/voice_server.py` honors `NUCBOX_VOICE_CPU_THREADS` and defaults to an ARM64-safe thread count; `setup_nucbox_voice.sh` provisions the budget into `nucbox-voice.service`.
- **Voice Routing:** `/api/voice/health`, `/v1/audio/voices`, `/v1/audio/transcriptions`, and `/v1/audio/speech` honor `platform.voice_backend_mode = "off"`.

### Security
- **Protected-Path Guards:** `shell_command_blocked_reason()` now blocks destructive shell mutations (`rm`, `rmdir`, `mv`, `cp` overwrite, `dd of=`, `tee`, redirections `>`/`>>`, `sed -i`/`perl -i`, `chmod`/`chown`, mutating `sqlite3`) targeting `/etc`, `/var/cache/debconf`, `garlic-llm/models`, and `Desktop/memory/rag.db` (including `-wal`/`-shm`/`-journal`), while allowing read-only inspection and `mem.py` maintenance.
- **`write_file` Guard:** Refuses to overwrite system paths, `garlic-llm/models`, or the active SQLite `rag.db`.
- Added `*.bak` to `.gitignore`.

### Fixed
- Resolved `HUB_PORT` from `ConfigManager` before rendering `garlic-ps4-hub.service` in `scripts/install.sh` (previously relied on an ambient shell variable under `set -u`).
- Aligned version metadata across `pyproject.toml`, `garlic_hub.__version__`, and `install.sh` (`1.3.0`).
- Fixed 3 pre-existing `ruff` findings (`F541` in `app.py`, `UP037` in `tools.py`).

## [1.2.0] - 2026-12-09
- Local Neural Voice Stack (`127.0.0.1:8788`): Parakeet TDT 0.6B v3 INT8 STT, Piper/Kokoro/Chatterbox TTS, `AltGr` push-to-talk, adaptive pre-playback buffering, floating selection reader, and LAN auth token middleware (`v1.0.6` line).

## [1.1.0] - 2026-12-09
- Three-lane speech engine with adaptive pre-buffering, dual 9B ↔ 27B PS4 hot-swap & GoldHEN FTP sync, and prefill-separated decode `tok/s` + prefix-cache telemetry.

## [1.0.5] - 2026-12-08
- Grok CLI delegation (`~/.grok`) and search relevance filtering (portal/login hit suppression + product-code anchor retries).
