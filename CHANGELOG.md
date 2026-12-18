# Changelog

All notable changes to the **Garlic LLM Host Control Plane** (`DynoGator/garlic-llm`) are documented here.
Upstream PS4 console inference engine changes are tracked separately in [`docs/UPSTREAM_PS4_CONSOLE.md`](docs/UPSTREAM_PS4_CONSOLE.md).

## [1.5.1] - 2026-12-18

### Changed
- **Default voice is now conversational Edge neural speech** (`edge:en-US-AndrewMultilingualNeural`). Web+LAN Fast TTS and Read Aloud are on by default. Local Kokoro fallback prefers `af_heart`, then `af_bella`. Saved profiles that still pointed at Piper Lessac are promoted on load.
- **Faster speech path.** Distributed synthesis forces IPv4 to Edge neural TTS and does not reuse sockets, because a stale websocket was adding about 12 seconds. It speaks native MP3 when the UI asks for it (no ffmpeg transcode, much smaller payload), trims dead air on WAV, and starts a web synthesis race when a LAN node is still going after 240 ms. Prosody cleanup turns markdown tables, units, and hashes into spoken phrases before they hit the voice. The Pi 5 worker reuses one TLS connector and returns MP3 directly when asked.

### Fixed
- Choosing a local or cloned voice (Kokoro, Piper, Chatterbox) uses that engine and its buffer setting even when the Web+LAN toggle was on. The previous path replaced the selection with the network default.
- `POST /v1/audio/speech` honors `response_format`. Omitting it still returns WAV.
- A `/health` probe no longer clears a speech-failure circuit. The live Pi 5 answers health while `POST /v1/audio/speech` returns HTTP 500, and the next utterance was being sent back to that worker. The Pi worker also catches an espeak or cache-metadata failure and returns emergency audio instead of HTTP 500. SSH to the Pi closed before the banner, so this worker update is in the repo and not yet installed on the device.

## [1.5.0] - 2026-12-18

### Added
- **Distributed Compute Offload Fabric & Extensible Task Hooks** (`src/garlic_hub/distributed_compute.py`) — multi-tier compute router that distributes control-plane workloads across LAN edge nodes first (`pi5` at `192.168.8.186:8790` and `pixel9` at `192.168.8.179:8790`), online/web compute services second (`edge-tts` Multilingual HD neural voices + secondary free HTTP web TTS fallback), and local host fallbacks third (`nucbox-voice` `:8788` + `espeak-ng` / stdlib PCM + browser Web Speech API). Includes least-inflight + EMA-latency load balancing, automatic circuit breakers, content-addressed SHA-256 RAM/disk audio caching, and `register_task` / `register_hook` extension hooks (`tts.synthesize`, `memory.compact_summarize`, `web.fetch_extract`, `text.speech_plan`, `batch.map`). API: `GET /api/compute/status`, `POST /api/compute/probe`, `POST /api/compute/dispatch`, `GET /api/tts/voices`.
- **Persistent Raspberry Pi 5 Compute & Neural TTS Worker Daemon** (`scripts/voice/garlic_compute_worker.py`, `scripts/setup_pi5_compute_worker.sh`) — systemd service (`garlic-compute-worker.service` on `:8790`) combining warm in-RAM `piper-tts` ONNX neural voices (`en_US-lessac-medium`, `en_US-ryan-high`, `es_ES-davefx-medium`) with IPv4-optimized `edge-tts` web neural forwarding, in-memory `ffmpeg` 24 kHz PCM WAV transcoding, SHA-256 LRU audio cache, and local Ollama (`qwen2.5-coder:3b`) working-memory summarization.
- **Web + LAN Fast Streaming Neural TTS in Control Plane UI** (`src/garlic_hub/static/index.html`, `src/garlic_hub/static/app.js`) — new `Web+LAN Fast TTS` toggle (`#chk-net-tts` / `#tgl-net-tts`) that automatically activates `Read Aloud (TTS)`, exposes Multilingual HD Edge & RasPi 5 Piper ONNX voices, removes pre-playback buffer delay (`0%` gate with 2x parallel multi-node lookahead prefetching), and introduces **Early-Start Live Streaming Audio** ("Fast First Breath" clause chunking) so speech synthesis and playback start while the LLM is still streaming its reply.

### Fixed
- **Auto-Compact & Refresh Memory PS4 stream error** (`src/garlic_hub/app.py`, `src/garlic_hub/context_refresh.py`, `src/garlic_hub/working_memory.py`, `src/garlic_hub/static/app.js`):
  - Eliminated single-slot PS4 KV-prefix-cache eviction during `hard_refresh` by offloading optional Stage B semantic summarization to the Distributed Compute Fabric (`memory.compact_summarize`) instead of sending a separate non-prefixed `/v1/chat/completions` call to the PS4 (which wiped Zone 0 KV cache and triggered 180s `ReadTimeout` -> `"PS4 stream connection error: "`).
  - Added conversational turn fact extraction (`ingest_conversation_turns`), adaptive hot-window token capping, and Stage B metadata compilation (`decisions_locked`, `next_step_cursor`, `objective`) into persisted State Vectors.
  - `POST /api/sessions/{id}/compact` and `POST /api/sessions/{id}/refresh-context` now automatically load and persist session messages when `body.messages` is omitted; UI gained a 1-click `Compact` button alongside fixed `Refresh`; standalone `/compact` and `/refresh` chat commands execute directly on the control plane even when the PS4 is offline.

### Changed
- Hub version → **1.5.0** (`pyproject.toml` + `src/garlic_hub/__init__.py` sync).

## [1.4.2] - 2026-12-16

### Added
- **LAN fleet probe** (`src/garlic_hub/lan_fleet.py`) — live, measured-only readings from the travel-router LAN: NucBox hub services, Pi 5 Picto-Sight bridge (`hackrf_info` / `hailortcli` identity, systemd units, listen ports), Pixel 9 Pro DSLV telemetry/C2/receiver, PS4 inference + FTP, and the GL-AR750S router. Operator SSH password stays in `<config_dir>/lan-secrets.toml` (env `GARLIC_LAN_SSH_PASS` override) and is scrubbed from every payload by `public_fleet`. API: `GET /api/lan/fleet`, `POST /api/lan/pi5/action` (hardware/realscan/doctor/tune), `POST /api/lan/exec`. Hub UI gained a Travel-router LAN panel with the same controls.
- **Cross-platform radio probe** (`src/garlic_hub/radio_platform.py`) — `GET /api/radio/platform` reports only what sysfs / `hackrf_info` / `iio_info` / a TCP check actually saw on the NucBox and the Pi (HackRF One, AD9363-rev5 / LibreSDR / Pluto, Leo Bodnar LBE-1421, u-blox, DSLV-ZPDI). Hailo-8 stays on the Pi. No tune, scan, or transmit; Picto-Sight is never imported.
- **Model tools `hackrf` and `radio`** — the hub LLM can read HackRF identity/tune/scan/doctor on the Pi and probe radios on both hosts. `hackrf command` is allowlisted to `hackrf_*` binaries with firmware writers (`hackrf_spiflash`, `hackrf_cpldjtag`) refused and no shell operators.
- **Streaming repetition watchdog** (`RepetitionWatchdog` in `src/garlic_hub/budget.py`) — detects a short n-gram repeating consecutively in the PS4 stream (the "FXBRL, FXBRL, …" sampler-degeneration failure), aborts the round, strips the loop from the persisted transcript, and reports `watchdog_tripped` in metrics.
- **Search hygiene** (`src/garlic_hub/tools.py`) — bare year/number tokens no longer qualify a hit (Bank of Canada CSV links), e-commerce hosts drop unless the query shows shopping intent, Bing RSS/HTML backends get a strict 2-token relevance gate, and `sanitize_search_snippet` strips CSV dumps / number lists / repeated-token runs before they reach the model context.
- **Repetition controls on every chat payload** — `repeat_penalty` / `repeat_last_n` (+ `presence_penalty` / `frequency_penalty` when non-zero) from `config/models.toml` (defaults 1.13 / 192; the three 27B profiles 1.15 / 256). The PS4 garlic-llm C parser whitelists its own fields and ignores them; llama.cpp-compatible backends apply them.
- **`[lan]` config section** (`config/default.toml`) — measured fleet addresses, consumed by `lan_settings()` with the same fallbacks.

### Changed
- **Measured LAN addressing everywhere** — the retired `192.168.8.11:8787` "Pi 5 hub" is gone from the Android client (with a localStorage migration shim), `docs/ANDROID_API_CONTRACT.md`, `docs/ARM64_PI5_PORT.md`, and `contrib/grok-app-builder/`. The NucBox at `192.168.8.10:8787` is the only hub; the Pi 5 is Picto-Sight at `192.168.8.186:8765`; Pixel DSLV telemetry is `192.168.8.179:8777`; the router is `192.168.8.1`. `picto_ctl.py` reads the operator SSH password from `lan-secrets.toml` with env override.
- **Findings-report contract is forge/diagnostic-only** — normal chat close-round asks for a direct answer and, on an empty tool-only answer, persists an honest short note instead of the mechanical findings template. The diagnostic "one tool batch, then write the findings" rule moved into the forge-mode system suffix.
- **Default voice → Kokoro `am_michael`** — `NUCBOX_VOICE_DEFAULT` override in `scripts/setup_nucbox_voice.sh`, natural-voice preference in `voice_server.py`, and matching UI prefs. Voice catalog now groups natural neural voices vs. legacy synthetic.
- **Pi 5 edge serial honesty** — the Picto-Sight bridge serial is no longer reported as "verified"; `hackrf_info` on the Pi is the check.
- Hub version → **1.4.2** (`pyproject.toml` + `src/garlic_hub/__init__.py` sync).

### Fixed
- **Bing HTML backend silently disabled** — the captcha-marker gate (reCAPTCHA/hcaptcha scripts load on ordinary Bing result pages) now only applies when no organic results parsed.
- **Poisoned-context loop end-to-end** — the 2026-12-16 thread where a Bing CSV dump triggered "FXBRL" repetition is covered by `tests/control_plane/test_repetition_and_search_hygiene.py`; fleet/radio coverage in `test_lan_fleet.py` + `test_radio_platform.py` (190 control-plane tests green).

## [1.4.1] - 2026-12-13

### Added
- **New PS4 model: `Bonsai-2.5-27B-Heretic`** — third 27B slot and third distinct uncensoring technique in the zoo. OS-Software's Heretic-fork OT-Ridge bake (layers 27-62 + refusal-direction removal written into the ternary weights; KL 0.013 JA / 0.035 EN, 0/400 refusals). Converted locally with `pc/variant_27b.py` against the built-in 27B plan (`--check` passed; 160/668 records differ, `model.idx` byte-identical, sha256 `aac06094…`), staged in `ps4-models-staging`, FTP-synced to `/data/garlic/models/Bonsai-2.5-27B-Heretic` on the PS4, registered in `CURATED_ROSTER` + `config/models.toml` (32K ctx profile).

### Fixed
- **Voice source of truth:** `scripts/voice/voice_server.py` now carries the live `SpeechRequest` validator that maps legacy `text` → OpenAI-spec `input` (unknown keys such as `format` stay ignored). The hub proxy `POST /v1/audio/speech` applies the same map before it forwards, so phones and the Android client can send either key. The ARM64 / Pi 5 thread budget stays in that same voice file, so `scripts/setup_nucbox_voice.sh` no longer overwrites the compat fix or the Pi thread cap.
- **Schema facts keep constraints:** the working-memory extractor records Pydantic defaults and `Field(...)` constraints (for example `speed: float = 1.0`, `input: str = Field(..., min_length=1)`), not only names and types.
- **Memory DB guards:** destructive `run_shell` / `write_file` paths now protect `~/Desktop/memory/working_memory.db` (and its `-wal`/`-shm`/`-journal` sidecars) the same way they protect `rag.db`. Read-only `sqlite3` queries and `mem.py` stay allowed.

## [1.4.0] - 2026-12-13

### Added
- **3-Tier Persistent Working Memory Engine** (`src/garlic_hub/working_memory.py`):
  - **L1 Hot State Vector** (`<WORKING_MEMORY_STATE_VECTOR epoch="N">`, ≤1200 tokens): OBJECTIVE, salience-ranked `[VERIFIED]` facts, FILES_AND_ARTIFACTS, RULED_OUT, DECISIONS_LOCKED, NEXT_STEP_CURSOR. Epoch-pinned: byte-identical between rollovers so the PS4 KV prefix cache stays hot.
  - **L2 Warm Episodes** in `~/Desktop/memory/working_memory.db` (SQLite WAL + FTS5): compacted turn bundles & tool digests with <15 ms surgical snippet recall.
  - **L3 Cold Promotion** to `rag.db`: durable verified facts exported to `technical_docs/auto_learned/` and re-indexed via the `mem.py`-compatible ingest — `rag.db` integrity preserved.
  - Deterministic NucBox-side fact extractor (endpoints, HTTP states, JSON/Pydantic schemas, code defs incl. `grep -n` output, voice IDs, systemd states, errors, spool pointers) at zero PS4 token cost.
  - Smart tool-output hygiene: repetitive log lines collapse (`[... N similar lines collapsed ...]`) before word/char caps; high-entropy lines preserved; full raw spool retained.
- **Dual-Watermark Context Governor & Auto-Context Refresh** (`src/garlic_hub/context_refresh.py`):
  - KV-safe effective budget = `min(max_context_budget, kv_park_floor 16384 − output_reserve 3584) = 12800`; soft compaction at 60%, hard State-Vector rollover at 78%; `/refresh` + `/compact` chat commands.
  - Atomic JSON + Markdown checkpoints in `~/Desktop/memory/state_vectors/`; hybrid compiler: Stage A deterministic (<50 ms) + Stage B bounded PS4 semantic pass (temp 0.1, 450 tokens, 25 s timeout) with seamless fallback.
  - Append-only Zone 2 windows (KV-cache-safe), anti-thrash single-shot recovery nudge.
- **CLI:** `scripts/context_refresh.py inspect|refresh|handoff` (env `GARLIC_HUB_URL`, `GARLIC_HUB_TOKEN`).
- **API:** `GET /api/sessions/{id}/memory`, `POST …/compact`, `POST …/refresh-context`, `POST …/memory/promote`; `working_memory` block in `/api/health`; `working_memory` SSE events; UI WM pill (epoch · facts · KV ratio) + Refresh/L3 buttons.
- **Tests:** `tests/control_plane/test_working_memory.py` (23 tests) — extraction, dedup caps, Zone byte-stability, compaction/rollover persistence, CLI, L2/L3, anti-thrash fallback.
- **Docs:** [`docs/WORKING_MEMORY.md`](docs/WORKING_MEMORY.md) full architecture & usage guide.
- **Imported private-fork content** (sanitized): `android/` WebView+HubBridge client and `contrib/grok-app-builder/` workspace (see `contrib/IMPORTED-FROM.md`).

### Changed
- Hub version → **1.4.0** (`pyproject.toml` sync).
- `nucbox-voice` `SpeechRequest` (live file at `~/nucbox-voice/voice_server.py`, backup `*.bak-20261213`) gained a backward-compatible Pydantic v2 `model_validator(mode="before")` mapping legacy `text` → OpenAI-spec `input` (422 fix).

### Fixed
- 52s TTFT / zero KV-cache-hit sessions: prompts are now held inside the 27B GDN park floor envelope and Zone 0+1 are byte-locked — live PS4 log shows turn 2/3 keeping 1333/1397 prefix tokens at 1.14 s / 2.92 s prefill (vs 22.3 s cold).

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
