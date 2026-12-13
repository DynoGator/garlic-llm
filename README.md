# Garlic LLM — Host Control Plane & Carbon CRT Cyberpunk Interface

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-33FF33.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B%20(PEP%20668%20.venv)-00CC44.svg)](pyproject.toml)
[![Target: Debian 13 Trixie](https://img.shields.io/badge/Host-Debian%2013%20Trixie%20%7C%20Pi%205%20%7C%20Android%20PWA-FF1E2D.svg)](docs/PORTING.md)

A production-ready, **100% model-agnostic local Control Plane, Persistent RAG Memory Hub, Multi-Agent Escalation Router, and Carbon CRT Cyberpunk Web Interface** designed to pair with a **PlayStation 4 Pro** running **Garlic LLM**.

---

## Upstream Attribution & License

This repository is an official fork of **[`leonardo-alegria/garlic-llm`](https://github.com/leonardo-alegria/garlic-llm)** created by **Leonardo Alegría**, who built the Vulkan-accelerated PS4 GPU inference engine (`libgarlic`, custom GCN SPIR-V shaders, and OpenAI-compatible C server on the PS4).

- **Upstream PS4 Console Engine Documentation:** Preserved verbatim in [`docs/UPSTREAM_PS4_CONSOLE.md`](docs/UPSTREAM_PS4_CONSOLE.md) and [`CREDITS.md`](CREDITS.md).
- **Architectural Boundary:** All PS4 console C/Vulkan inference sources (`chat/`, `pc/`, `shaders/`) remain untouched. **The PS4 Pro operates strictly as a pure local inference & model-hosting node**, while all orchestration, RAG, session persistence, webpage automation, frontier web LLM escalation, and coding CLI delegation run on the companion host device.
- **License:** Distributed under the **GNU General Public License v3.0 (GPLv3)** — see [`LICENSE`](LICENSE).

---

## System Architecture

```mermaid
flowchart LR
  subgraph PS4["PS4 Pro (Pure Vulkan Inference Node)"]
    GAPI["Garlic LLM OpenAI API (:8080)<br/>/health &bull; /v1/models &bull; /v1/chat/completions<br/>(Any GGUF Model — Hot-Swappable)"]
  end

  subgraph HOST["Host Control Plane (Debian 13 NucBox / Pi 5 / Termux)"]
    UI["Carbon CRT Hacker PWA (:8787)<br/>6 Dropdown Menus &bull; 6 Workspace Tabs<br/>AltGr PTT &bull; 75% Buffered TTS &bull; Telemetry HUD"]
    VOICE["NucBox Neural Voice (:8788)<br/>Parakeet TDT 0.6B v3 INT8 STT (EN/ES)<br/>Piper Real-Time ONNX + Kokoro + Chatterbox Clones"]
    AFT["Afterglow PS4 Exploit Host (:8000)<br/>local-web-8000.service (Untouched)"]
    ADP["Model-Agnostic PS4 Adapter<br/>Live /v1/models Discovery &bull; Dynamic Context Budgets<br/>Native Tools + JSON Prompt Fallback &bull; &lt;think&gt;/&lt;thought&gt; Parser"]
    SES["Per-Turn Session Autosave<br/>YYYY-MON-DD-HH:MM_THREE_WORD_DESC<br/>(.json + .md + [Ref Session: ID])"]
    RAG["SQLite FTS5 Memory (rag.db)<br/>mem.py &bull; fetch_research.py (arXiv/HN)<br/>sync_github.py"]
    WEB["Playwright Chromium Profile<br/>web_interact &bull; Zero-Key Subscription<br/>Escalation (Kimi / Gemini / Grok)"]
    AGY["Antigravity CLI Bridge<br/>agy -p --output-format stream-json"]
  end

  UI <-->|"SSE Chat + Live Telemetry"| ADP
  UI <-->|"/v1/audio/* Proxy"| VOICE
  ADP <-->|"LAN HTTP Streaming"| GAPI
  ADP <--> SES
  SES -->|"Async FTS5 Index"| RAG
  ADP <--> RAG
  ADP <--> WEB
  ADP <--> AGY
```

---

## Key Capabilities

### 1. Seamless Model-Agnostic PS4 Pro Hot-Swapping & Multi-Model Catalog
- **Zero Hardcoded Model Names or Context Sizes:** The Control Plane dynamically probes `/v1/models` (plus `/health` and `/props` fallbacks) on startup, background heartbeat, before every chat turn, and via the 1-click **Resync PS4 Model** button, honoring Garlic 1.22+ Dual-package `loaded: true/false` flags and persistent HTTP keep-alive connection pooling.
- **1-Click Dual 9B ↔ 27B Engine Switching & Non-Destructive GoldHEN FTP Sync (`:2121`):** Switch between 9B and 27B engines remotely via `/api/ps4/switch` (`503 model_loading` + `Retry-After` auto-reconnect), inspect the full PS4 Pro 9B & 27B model roster (`/api/ps4/catalog`), and non-destructively deploy staged `/data/garlic/models/<name>/` variants + side-by-side Fake PKGs (`/data/pkg/`) via **Sync Staged Models to PS4 FTP** (`garlic-ps4-sync`) or background auto-sync when GoldHEN FTP opens.
- **Pure-Python PS4 Fake PKG Reader (`pc/fpkg_read.py`) & Enhanced Converters:** Inspect or extract embedded weights from any OpenOrbis Fake PKG (`Garlic-LLM-*-1.22.pkg`, `DarkGarlic-LLM-1.20-full.pkg`) using stdlib OpenSSL `EVP_aes_128_xts` + PFSC (no `.NET` or `libssl1.1` required), pass `.pkg` paths or Hugging Face URLs directly as `pc/variant_27b.py --base=...`, and convert both sharded and single-file (`model.safetensors`) Qwen3.5-9B checkpoints via `pc/checkpoint.py` & `pc/modal_qwen35_9b.py`.
- **Accurate Prefill-Separated Decode `tok/s` & Prefix-Cache Telemetry:** Streams with `stream_options.include_usage = true` to report true PS4 GPU decode `tok/s` (excluding TTFT prefill latency) alongside authoritative `prompt_tokens` and `cached_tokens` prefix-cache hits.
- **Live Adaptation Without Server Restarts:** Boot or switch to *any* model on the PS4 Pro's Garlic LLM console UI and the Control Plane automatically:
  1. Hot-updates the active model badge, live `tok/s` meter, and context budget bar.
  2. Scales input trimming and per-tool word caps (`config/models.toml` + `~/.config/garlic-hub/models.toml`).
  3. Supports **native OpenAI tool calling** with automatic seamless fallback to **structured JSON prompt tool calling** for models whose chat templates lack native function calling.
  4. Streams configurable reasoning tags (`<think>...</think>`, `<thought>...</thought>`, `auto`, or `none`) into collapsible reasoning trace drawers.
  5. Preserves active conversation history across model switches so you can swap models mid-session.

### 2. Carbon CRT Hacker UI & Deep Theme Engine
- **Pure `#000000` Canvas + Zero-Asset CSS Carbon-Fiber Toolbars:** Textured carbon-fiber weave across the top menu bar, workspace tab bar, dropdown menus, and floating HUD titlebars, paired with translucent dark glass panels (`rgba(0, 0, 0, 0.72)`, `1px` CRT-green hairline borders, toggleable `backdrop-filter: blur(8px)`).
- **Signature Red Text-Only Selection Highlight:** Highlighting any text turns the characters crimson (`#FF1E2D` with phosphor red glow) while keeping the selection background completely `transparent` (with an optional subtle background tint toggle in **Deep Settings**).
- **6 Keyboard-Accessible Top Dropdown Menus:** `Session`, `PS4 / Models`, `Agents & Web`, `Memory & Research`, `System & Server`, and `View & Themes`.
- **6 Structured Workspace Tabs:** `Chat`, `Memory & RAG`, `Research & GitHub`, `Escalation & Web`, `Server & Diagnostics`, and `Deep Settings`.
- **5 Built-In Presets + Full Custom Matrix:** `Carbon CRT Green` (Default), `Amber Phosphor`, `Crimson Breach`, `Ice Cyan Netrunner`, and `High-Contrast Stealth`, plus custom hex pickers, opacity/blur/typography sliders, Low-Resource Mode, and JSON Export/Import persisted to both `localStorage` and `~/.config/garlic-hub/ui_prefs.json`.

### 3. Per-Turn Session Autosave & FTS5 RAG Memory
- Every completed chat turn automatically saves `<thread_id>.json` and `<thread_id>.md` into `~/Desktop/memory/sessions/` using the strict naming convention:
  ```text
  YYYY-MON-DD-HH:MM_THREE_WORD_DESCRIPTION
  Example: 2026-DEC-07-16:51_LLM_DEV_WORK
  ```
- Non-blocking incremental SHA-256 FTS5 indexing makes all saved sessions, technical docs, arXiv breakthroughs, HackerNews threads, and synced GitHub READMEs searchable via BM25 (`mem.py` / `rag_search`).
- Click **`Ref`** next to any saved session in the sidebar to inject `[Ref Session: <thread_id>]` into the chat composer and pull cross-session context on demand.

### 4. Live Agent Operations Telemetry Floating HUD
- **Active by Default + Resource-Saving Master Switch:** Tracks every `run_shell`, `rag_search`, `fetch_research`, `sync_github`, `web_interact`, `delegate_llm`, and `delegate_agy` operation in real time with `/proc/<pid>` CPU seconds, RSS RAM (MB), process state, ticking elapsed timer, expandable stdout/stderr logs, Pop-Out window mode (`/?popout=telemetry`), and a **`KILL`** button (`SIGTERM -> SIGKILL` process-group termination).
- Clicking **`Telemetry: OFF`** immediately closes active SSE connections and halts `/proc` polling to consume zero background CPU/RAM.

### 5. Zero-API-Key Frontier Web LLM & Antigravity (`agy`) Escalation
- **Playwright Webpage Interaction (`web_interact`):** Clean DOM text/heading extraction, selector click/fill, and PNG screenshot previews.
- **Subscription Web LLM Delegation (`delegate_llm`):** Escalates complex prompts to **Kimi** or **Google Gemini** using your logged-in browser session stored outside git at `~/.config/garlic-hub/browser_profile/` (selectors in [`config/providers.json`](config/providers.json); sign in once via **Manage / Login Accounts**). **Grok** uses the official CLI at `~/.grok/bin/grok` and the session in `~/.grok/auth.json` (`grok login` once). The npm shim `/usr/local/bin/grok` is not the Grok CLI.
- **Antigravity CLI Bridge (`delegate_agy` / `/agy <task>`):** Spawns headless `agy -p "<task>" --output-format stream-json --mode accept-edits|plan`, streaming live progress to the Telemetry HUD and returning a `<500`-word summary safe for local model context windows.

### 6. Local NucBox Neural Voice Stack (`127.0.0.1:8788` — Zero PS4 Overhead)
- **Dedicated Local Port Map (No Port `:8000` Collision):** Because `local-web-8000.service` (`0.0.0.0:8000`) serves the **Afterglow PS4 GoldHEN browser exploit** to the console, the NucBox Neural Voice Backend runs in its own isolated PEP 668 virtualenv (`~/nucbox-voice`, managed by `~/.config/systemd/user/nucbox-voice.service`) on **`127.0.0.1:8788`**, and is seamlessly reverse-proxied through `:8787` (`/v1/audio/voices`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/api/voice/health`):

  | Service | Endpoint / Bind | `systemd --user` Unit | Purpose |
  | :--- | :--- | :--- | :--- |
  | **PS4 Pro Inference** | `192.168.8.50:8080` | *(PS4 Console App)* | Pure Vulkan GCN LLM inference (`/health`, `/v1/models`, `/v1/chat/completions`) |
  | **PS4 GoldHEN FTP** | `192.168.8.50:2121` | *(PS4 GoldHEN)* | Non-destructive `/data/garlic/models/*` & `/data/pkg/*` deployment |
  | **Afterglow Exploit Host** | `0.0.0.0:8000` | `local-web-8000.service` | Static PS4 browser GoldHEN exploit host (preserved untouched on `:8000`) |
  | **Host Control Plane** | `0.0.0.0:8787` | `garlic-ps4-hub.service` | Carbon CRT Web UI, SSE router, SQLite FTS5 RAG, Playwright, AGY & Voice proxy |
  | **NucBox Neural Voice** | `127.0.0.1:8788` | `nucbox-voice.service` | Warm bilingual STT (`Parakeet INT8`) + Multi-Engine CPU TTS (`Piper` + `Kokoro` + `Chatterbox`) |

- **Bilingual English & Spanish Neural STT (`POST /v1/audio/transcriptions`):** Keeps **`nemo-parakeet-tdt-0.6b-v3`** (`quantization="int8"` via `onnx-asr`) warm in memory under a thread lock, converting browser WebM/Opus/WAV uploads via `ffmpeg` to 16 kHz mono PCM and transcribing English and Spanish automatically.
- **Single-Key `AltGr` (`e.code === "AltRight"`) Push-to-Talk:** Hold `AltGr` (right next to the spacebar on keyboards such as the Rii X8) anywhere in the web app—or press & hold the **Mic [AltGr]** button—to capture audio, and release to transcribe straight into the prompt composer (with optional **Auto-Send**). Calls `e.preventDefault()` and ignores key-repeat events so focus never drops.
- **Multi-Engine CPU Neural TTS (`GET /v1/audio/voices`, `POST /v1/audio/speech`) — three concurrency lanes (v1.1.0):**
  STT, realtime TTS, and the zero-shot cloner each run under **their own lock** with **adaptive pre-buffering**, so no engine ever queues behind an unrelated one. The **fast lane** (Parakeet STT + Piper) warms at startup; Kokoro (measured ~0.5x realtime on the N100) and the **~2 GB Chatterbox cloner** load in the background 2 minutes after boot (or on first request) so boot is fast and memory stays free until needed. Clone/Kokoro requests are capped at 320 chars so a slow synthesis never hogs a lane.
  1. **Instant Real-Time CPU Voice (`piper-tts`):** Piper measures **~7-9x faster-than-realtime** on the 4-core Intel N100 (~1.9s for a 2-sentence chunk) with native English & Spanish voices and automatic language detection.
  2. **Expressive & Zero-Shot Voices (`kokoro-onnx` INT8 + `ChatterboxMultilingualTTS` on CPU):** Kokoro-82M INT8 (expressive EN/ES) and Chatterbox clones of `~/nucbox-voice/voices/*.wav` (pre-seeded with `nova_warm.wav`, `atlas_deep.wav`, `elena_bilingual.wav`, plus any user-dropped 5–10s `.wav` clip; speaker `Conditionals` cached by `(path, mtime)`) deliver higher fidelity at roughly 0.5x realtime or slower on an N100, so they are labeled non-realtime and buffered at 75%.
- **Adaptive Pre-Playback Buffer, Auto-Resume & Selection Reader:**
  - Splits responses into clean 1–2 sentence chunks and pre-buffers **25% for realtime Piper/Kokoro voices** (they synthesize faster than playback, so speech starts after ~1 chunk) and **75% for CPU Chatterbox clones** (while synthesizing the remainder in the background) so speech is fluid and unbroken—with a **Play Now** button whenever you want immediate early start. A customized `tts_buffer_pct` UI pref overrides the per-engine target.
  - Persists active message ID and exact sentence index in `localStorage` with **2x automatic chunk retry**, **Pause**, **Resume** (resumes at the exact sentence index), **Skip Sentence**, and **Stop** controls.
  - Highlighting any text inside a chat message pops up a Carbon-CRT floating toolbar with **`▶ Read Selection`** and **`⏭ Read From Here → End`**.

### 7. Hardened LAN Ops (v1.0.6)

- **Optional Shared LAN Auth Token:** The hub stays open by default for single-operator LAN use, but `bash scripts/configure.sh --auth-token <TOKEN>` arms middleware that requires `X-Garlic-Token: <TOKEN>` (or `?token=<TOKEN>` for `EventSource`) on every `/api/*` and `/v1/audio/*` route. The PWA shell, static assets, and `/api/health` stay open so the UI boots and prompts; the Carbon CRT **Deep Settings → Hub Security & LAN Access** panel stores the token per-browser in `localStorage`, auto-prompts on any `401`, and reloads cleanly once saved. Token changes via `PUT /api/config` apply live and require the current token—only token holders can reconfigure. When armed, `run_shell` exports `GARLIC_HUB_TOKEN` and the system prompt teaches the PS4 model to use it.
- **Prompt-Injection Safety Guards on Model Tools:** `run_shell` refuses irreversible hazards (recursive top-level/home deletes, fork bombs, `mkfs`/`wipefs`/`dd` on block devices, shutdown/reboot, killing the hub/voice processes, stopping their systemd units) with a clear reason; `read_file`/`write_file` refuse credential material (`~/.ssh`, `~/.gnupg`, `~/.aws`, the browser profile, token/auth files, `.env`, `.pem`, `.netrc`). The human operator's own terminal is unaffected.
- **Log Rotation:** `install.sh` / `setup_nucbox_voice.sh` install `/etc/logrotate.d/garlic-llm` (7 daily compressed generations, `copytruncate`) for `garlic-hub.log`, `voice_server.log`, and `afterglow.log`, so the systemd `append:` logs no longer grow without bound.
- **Clean Shutdown & Quiet Logs:** The hub unit's `TimeoutStopSec` is raised to 30s so SSE-heavy stops no longer fail with `Failed with result 'timeout'`, the unit now honors a custom `--port`, and the UI's 12s `/api/ps4/status` poll is silenced from the access log to keep it actionable.

### 8. FORGE-CODE Mode, Tool Hygiene & Protected Paths (v1.3.0)

- **Sticky `FORGE-CODE` Engineering Mode:** Toggle **`FORGE-CODE`** in the Chat subbar pill or **Deep Settings → Chat & Code Generation Modes**, send `"mode": "forge_code"` via `/api/chat/stream`, or trigger it with `/forge <task>` / voice **"forge mode \<task\>"**. It clamps `temperature=0.15` / `top_p=0.85` and appends a strict zero-prose, `write_file`-first contract while keeping the system prompt byte-identical across turns for PS4 KV-cache reuse. Selecting `"mode": "chat"` cleanly exits forge mode on subsequent turns.
- **`run_shell` Echo Cap:** Large heredocs and multi-line commands are echoed back to the model capped at **2 lines / 200 chars** (`$ <cmd_echo> ...`), leaving the full 520-word tool budget for actual stdout/stderr while still executing the full command.
- **Protected-Path Safety Guards:** `shell_command_blocked_reason()` now blocks destructive writes/deletes (`rm`, `mv`, `dd`, redirections, `sed -i`, `chmod`, mutating `sqlite3`, etc.) against **`/etc`**, **`/var/cache/debconf`**, **`garlic-llm/models`**, **`Desktop/memory/rag.db`**, and **`Desktop/memory/working_memory.db`** while allowing read-only inspection and `mem.py` / `prune_tmp.py` maintenance. `write_file` also refuses to overwrite system paths, model weights, or those live SQLite databases.
- **Tmp Overflow Pruning:** `scripts/memory_tools/prune_tmp.py` (deployed to `~/Desktop/memory/prune_tmp.py`) prunes stale `tmp/run_shell_*` files older than 24h (`--dry-run`, `--hours`, `--dir` supported).

### 9. Multi-Arch Hooks (Raspberry Pi 5 Trixie) & Native Android API (v1.3.0)

- **Architecture-Aware Platform Layer:** `platform_adapters.normalize_arch()` and `[platform]` config (`arch`, `voice_backend_mode = "local"|"remote"|"off"`, `voice_cpu_threads`, `hailo_enabled`, `hailo_device`) keep x86_64 Debian 13 (NucBox) as the primary target while making a **16 GB Raspberry Pi 5 on Raspberry Pi OS Trixie (`aarch64`)** a drop-in control plane:
  - System Chromium `executable_path` + `--disable-dev-shm-usage` for Playwright on ARM64.
  - Dynamic `gl-lan` interface discovery (`eth0`/`end0` on Pi 5 vs `enp1s0` on NucBox).
  - 3-thread Cortex-A76 voice CPU budget (`NUCBOX_VOICE_CPU_THREADS`) and automatic Low-Resource UI default on Pi.
  - Full guide: [**docs/ARM64_PI5_PORT.md**](docs/ARM64_PI5_PORT.md).
- **Mobile-Ready Backend & Contract:** Configurable CORS (`[server] cors_origins`, `X-Garlic-Token` header + `OPTIONS` preflight support), new **`GET /api/mobile/bootstrap`** (active PS4 model, `chat`/`forge_code` modes, voice readiness, hub version, endpoint map) and **`GET /api/models`**, plus documented SSE event schemas and the Voice-to-FORGE flow in [**docs/ANDROID_API_CONTRACT.md**](docs/ANDROID_API_CONTRACT.md).

### 10. 3-Tier Working Memory, Auto-Compaction & Auto-Context Refresh (v1.4.0)

- **KV-Cache-Locked 3-Zone Prompt Layout (fixes 52s TTFT / `cached_tokens: 0` sessions):** Zone 0 (immutable static system prefix, byte-identical every turn) + Zone 1 (`<WORKING_MEMORY_STATE_VECTOR epoch="N">`, epoch-pinned and frozen between rollovers) + Zone 2 (append-only turns since the epoch anchor + deterministic per-turn `<STATE_DELTA>` tails). Verified live on the 27B: turn 2+ keeps 1333/1397 prefix tokens and drops TTFT from **22.3s → 1.1-2.9s (~19x)**.
- **Dual-Watermark Context Governor:** soft compaction at 60% and hard State-Vector rollover at 78% of the **KV-safe budget** — `min(max_context_budget, PS4 27B GDN park floor 16384 − generation reserve)`, the only envelope in which the PS4 keeps its cross-request KV state copy (`chat/api_run.inc`).
- **Deterministic NucBox-Side Fact Extractor (zero PS4 tokens):** every tool result is parsed into `[VERIFIED]` SQLite facts — endpoints, HTTP states, JSON schemas, code/class definitions with field defaults and `Field(...)` constraints, voice IDs, errors/ruled-out dead ends, spool pointers — with log-spam line collapsing in tool caps. **Anti-thrash guard:** reasoning-only stalls get a single-shot recovery nudge instead of dropping the task.
- **Auto-Context Refresh:** atomic JSON+MD checkpoints in `~/Desktop/memory/state_vectors/`, hybrid Stage A (deterministic) / Stage B (bounded 25s PS4 semantic pass, seamless fallback) compiler, `/refresh` + `/compact` commands, `scripts/context_refresh.py inspect|refresh|handoff` CLI, `GET/POST /api/sessions/{id}/memory|compact|refresh-context|memory/promote`, and a UI WM pill with KV hit-ratio badge. Full guide: [**docs/WORKING_MEMORY.md**](docs/WORKING_MEMORY.md).

---

## Quickstart (Debian 13 Trixie x86_64)

```bash
# 1. Clone your fork
git clone https://github.com/DynoGator/garlic-llm.git
cd garlic-llm

# 2. Run the idempotent PEP 668 installer (.venv, Playwright Chromium, systemd service, Desktop icons)
bash scripts/install.sh

# 2b. (Optional) Provision the local NucBox Neural Voice STT + TTS daemon (~/nucbox-voice on 127.0.0.1:8788)
bash scripts/setup_nucbox_voice.sh

# 3. (Optional) Customize PS4 IP/port, Control Plane port, Voice port (:8788), memory path, theme preset, or LAN auth token
bash scripts/configure.sh --ps4-host 192.168.8.50 --ps4-port 8080 --voice-port 8788
#    (Optional) Require the shared LAN token on every API/audio route:
#    bash scripts/configure.sh --auth-token "your-strong-token"   # then enter it once in Deep Settings on each browser

# 4. Run full health diagnostics anytime
bash scripts/doctor.sh
```

Once installed:
- Open **`http://127.0.0.1:8787`** (or `http://<host-lan-ip>:8787` from any phone/tablet on your LAN).
- Use the desktop icons **`Start Garlic LLM PS4 Server`** and **`Stop Garlic LLM PS4 Server`** (or `~/.local/bin/garlic-ps4-start` / `~/.local/bin/garlic-ps4-stop`) for 1-click startup and clean shutdown.

---

## Repository Layout (Control Plane Additions)

```text
garlic-llm/
├── config/
│   ├── default.toml            # Default host, PS4, telemetry, browser & AGY settings
│   ├── models.toml             # Model-agnostic dynamic defaults & per-model profile schema
│   └── providers.json          # Maintainable selectors for Kimi, Gemini & Grok web escalation
├── docs/
│   ├── ARM64_PI5_PORT.md       # Raspberry Pi 5 (16 GB) Raspberry Pi OS Trixie ARM64 drop-in port guide
│   ├── ANDROID_API_CONTRACT.md # Native Android REST/SSE/voice API schemas, auth & LAN networking
│   ├── PORTING.md              # Cross-platform porting overview (Pi 5, Pixel 8 Pro & Pixel 9 Pro XL GrapheneOS)
│   ├── TROUBLESHOOTING.md      # LAN, model hot-swap, PEP 668, Playwright & AGY diagnostics
│   └── UPSTREAM_PS4_CONSOLE.md # Original upstream PS4 Garlic LLM documentation
├── pc/
│   ├── fpkg_read.py            # Pure-Python PS4 Fake PKG (AES-128-XTS + PFS/PFSC) reader & extractor
│   ├── variant_27b.py          # Ternary Bonsai 2.5 27B PTQ1_0 GGUF -> PS4 converter (accepts .pkg --base)
│   ├── checkpoint.py           # Sharded & single-file Qwen3.5-9B safetensors validator
│   └── modal_qwen35_9b.py      # Modal cloud Q4I/Q3I converter for Qwen3.5-9B fine-tunes/abliterations
├── scripts/
│   ├── install.sh              # Idempotent installer (.venv, Chromium, systemd, Desktop icons)
│   ├── setup_nucbox_voice.sh   # Automated ~/nucbox-voice installer (Parakeet INT8 + Piper/Kokoro/Chatterbox + systemd :8788)
│   ├── voice/voice_server.py   # Reference FastAPI neural STT + tri-engine CPU TTS server deployed to ~/nucbox-voice/
│   ├── configure.sh            # Interactive & CLI-flag configuration wizard
│   ├── doctor.sh               # Comprehensive stack health & connectivity checker
│   ├── memory_tools/           # mem.py, fetch_research.py, sync_github.py & prune_tmp.py (24h tmp reaper)
│   ├── sync_ps4_models.py      # Non-destructive PS4 Pro model roster & GoldHEN FTP (:2121) / USB sync CLI
│   └── uninstall.sh            # Clean removal (preserves ~/Desktop/memory by default)
├── src/
│   ├── platform_adapters/      # OS/arch/Termux/GrapheneOS/Pi 5 Hailo detection & hooks
│   └── garlic_hub/             # FastAPI Control Plane, PS4 adapter, RAG, Telemetry & Static PWA
└── tests/
    └── control_plane/          # Automated pytest + Playwright UI & hot-swap test suite
```

---

## Further Documentation

- [**Changelog**](CHANGELOG.md)
- [**Raspberry Pi 5 Trixie (ARM64) Drop-In Port Guide**](docs/ARM64_PI5_PORT.md)
- [**Android Native Client API Contract**](docs/ANDROID_API_CONTRACT.md)
- [**Cross-Platform Porting Guide (Raspberry Pi 5, Pixel 8 Pro & Pixel 9 Pro XL GrapheneOS)**](docs/PORTING.md)
- [**Troubleshooting & Operations Guide**](docs/TROUBLESHOOTING.md)
- [**Upstream PS4 Console Build & Usage Guide**](docs/UPSTREAM_PS4_CONSOLE.md)
