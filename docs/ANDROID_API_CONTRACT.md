# Garlic LLM Android Client — Backend API Contract (v1.3.0+)

This document is the single source of truth for building the native Android client (Kotlin / Jetpack Compose / OkHttp or Ktor) against the Garlic LLM Host Control Plane.

---

## 1. LAN / Travel-Router Networking

All inference runs on the **PS4 Pro**; the **Control Plane host** (NucBox x86_64 or Pi 5 ARM64) orchestrates tools, RAG, sessions, and voice. The Android phone only talks to the **Hub (`:8787`)**.

| Role | Bind / Address | Reachable from Android? | Notes |
| :--- | :--- | :--- | :--- |
| **Travel Router (GL-AR750S-EXT)** | `192.168.8.1` | Gateway / DHCP | PS4 WAN is firewalled (air-gap); LAN clients reach internet via router uplink |
| **Control Plane Hub (NucBox)** | `http://192.168.8.10:8787` | **Yes — the only hub base URL** | `garlic-ps4-hub.service` (`0.0.0.0:8787`). The Pi does not run this hub. |
| **Picto-Sight H8 (Pi 5)** | `http://192.168.8.186:8765` | Deck / bridge, not the hub API | `picto-sight-bridge.service`. Hailo-8 and HackRF One live here. Agent studio is `:8800`, Ollama is `:11434`. |
| **DSLV-ZPDI (Pixel 9 Pro XL)** | `http://192.168.8.179:8777/telemetry` | Yes, DSLV HTTP | C2 `:8444` (`/api/v1/status`, `/cli/exec`). Receiver health `:5775/health`. |
| **Travel router (GL-AR750S)** | `http://192.168.8.1` | Admin panel | Model string from `/api/router/model` is `ar750s`. |
| **NucBox Neural Voice** | `127.0.0.1:8788` on hub host | **Via Hub proxy only** | Hub reverse-proxies `/v1/audio/*` and `/api/voice/health` |
| **PS4 Pro Garlic LLM** | `http://192.168.8.50:8080` | Optional (normally via Hub) | Pure Vulkan inference (`/health`, `/v1/models`, `/v1/chat/completions`) |
| **PS4 GoldHEN FTP** | `192.168.8.50:2121` | No (host-side ops) | Model package staging only |
| **Afterglow Exploit Host** | `http://192.168.8.10:8000` | Browser only | Serves PS4 GoldHEN jailbreak; do not send API traffic here |

### Android cleartext & timeout configuration
- The hub serves **HTTP** on the private LAN. In `AndroidManifest.xml`, set `android:usesCleartextTraffic="true"` (or scope a `network_security_config.xml` domain rule to `192.168.8.10`).
- **SSE timeouts:** `/api/chat/stream` and `/api/telemetry/stream` are long-lived. Use OkHttp `readTimeout(0, TimeUnit.MILLISECONDS)` (or `>= 300s`) for the streaming client, and a standard `10s` connect/read timeout for REST/STT/TTS calls.
- **Runtime permission:** `android.permission.INTERNET` and `android.permission.RECORD_AUDIO` (request mic permission at runtime before PTT).

---

## 2. Authentication & CORS

### LAN Auth Header
The hub is open by default on a trusted LAN. When armed via `bash scripts/configure.sh --auth-token <TOKEN>`:
- Send **`X-Garlic-Token: <TOKEN>`** on **every** `/api/*` and `/v1/audio/*` request.
- **Open without token:** `GET /api/health`, `GET /`, `GET /manifest.json`, and `/static/*`.
- **SSE / `EventSource` fallback:** `?token=<TOKEN>` query parameter is accepted (e.g. `/api/telemetry/stream?token=<TOKEN>`). Prefer the header in native OkHttp.
- **Failure:** `401 Unauthorized` with JSON `{"detail": "LAN auth token required. Pass the X-Garlic-Token header or ?token= query param."}`. Prompt the user for the token and retry.

### CORS (WebView / Hybrid clients)
- Configured by `[server] cors_origins` in `config.toml` (default `["*"]`).
- `allow_methods = ["*"]`, `allow_headers = ["*"]` (includes `X-Garlic-Token` and `Content-Type`), `allow_credentials = false` (header auth, no cookies).
- Exposed response headers: `X-Voice-Engine`, `X-Voice-Id`, `X-Voice-Language`, `X-Synthesis-Ms`.
- `OPTIONS` preflight requests bypass token auth and return `200` with CORS headers.

---

## 3. Endpoint Reference

| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/health` | Open | Liveness probe, hub `version`, cached `ps4` status, telemetry state |
| `GET /api/mobile/bootstrap` | Token | **Single app-launch handshake:** hub version, auth requirement, active PS4 model, chat modes, voice readiness, endpoint map |
| `GET /api/models` | Token | OpenAI-style model list (`data[]`) from live PS4 discovery + `active_model_id` / `standby_models` |
| `GET /api/ps4/status` | Token | Full PS4 adapter state (latency, context budget, `tok/s`, cached tokens) |
| `POST /api/ps4/resync` | Token | Force re-probe of PS4 `/health` + `/v1/models` |
| `POST /api/ps4/switch` | Token | Dual-PKG 9B ↔ 27B switch (`{"model": "<id>"}`; returns `switching: true` + `retry_after_sec`) |
| `GET /api/ps4/catalog?probe_ftp=true` | Token | Full PS4 9B/27B model roster & FTP staging state |
| `POST /api/chat/stream` | Token | **SSE chat stream** with tool loop, RAG, FORGE-CODE mode, and per-turn autosave |
| `GET /api/sessions?q=` | Token | List saved sessions (sorted by `updated_at` desc) |
| `POST /api/sessions` | Token | Save/upsert a session manually |
| `GET /api/sessions/{thread_id}` | Token | Fetch full session JSON (`messages[]`) |
| `PUT /api/sessions/{thread_id}/rename` | Token | Rename (`{"title": "..."}`) |
| `DELETE /api/sessions/{thread_id}` | Token | Delete session |
| `GET /api/sessions/{thread_id}/export.md` | Token | Download Markdown transcript |
| `GET /api/memory/search?q=&limit=6` | Token | SQLite FTS5 BM25 search across RAG memory |
| `GET /api/voice/health` | Token | Voice daemon readiness (`online`, `ready`, `stt_model`, `tts_engines`) |
| `GET /v1/audio/voices` | Token | Available STT/TTS voices + `recommended_buffer_pct` |
| `POST /v1/audio/transcriptions` | Token | **STT:** multipart audio upload -> Parakeet INT8 transcript |
| `POST /v1/audio/speech` | Token | **TTS:** JSON text -> WAV audio bytes (`audio/wav`) |
| `GET /api/telemetry/stream` | Token | Live agent/tool job SSE stream (`init`, `job_started`, `job_updated`, `job_finished`, `: keepalive`) |

> **Note on thread IDs:** Session IDs are URL-safe strings like `2026-DEC-11-03:27_FORGE_CODE_MODE`. Always `URLEncoder.encode(id, UTF_8)` path segments (colons are legal in URL paths, and the hub also accepts percent-encoded IDs).

---

## 4. Request & Response Schemas

### 4.1 `GET /api/health`
```json
{
  "status": "ok",
  "version": "1.3.0",
  "ps4": { "online": true, "active_model_id": "Bonsai-2.5-27B-Uncensored", "context_length": 32768 },
  "telemetry_enabled": true,
  "running_jobs": 0
}
```

### 4.2 `GET /api/mobile/bootstrap`
Returns everything the Android app needs on cold start in one round trip (uses cached PS4 state + a 1.2s-connect-timeout voice probe):
```json
{
  "ok": true,
  "hub": {
    "name": "garlic-llm-control-plane",
    "version": "1.3.0",
    "api_version": "1",
    "auth_required": false,
    "auth_header": "X-Garlic-Token"
  },
  "platform": {
    "host_arch": "x86_64",
    "distro": "Debian GNU/Linux 13 (trixie)",
    "is_raspberry_pi": false,
    "voice_backend_mode": "local",
    "voice_cpu_threads": 4,
    "accelerator": "cpu-only"
  },
  "ps4": {
    "online": true,
    "busy": false,
    "host": "192.168.8.50",
    "port": 8080,
    "base_url": "http://192.168.8.50:8080/v1",
    "active_model_id": "Bonsai-2.5-27B-Uncensored",
    "standby_models": ["Qwen3.5-9B"],
    "switching_to": null,
    "switch_eta_sec": null,
    "context_length": 32768,
    "max_context_budget": 28835,
    "tool_calling_mode": "auto",
    "last_tps": 14.2,
    "last_cached_tokens": 1024,
    "last_error": ""
  },
  "modes": [
    { "id": "chat", "label": "Chat", "temperature": 0.6, "top_p": 0.95 },
    { "id": "forge_code", "label": "FORGE-CODE", "temperature": 0.15, "top_p": 0.85 }
  ],
  "active_mode": "chat",
  "voice": {
    "enabled": true,
    "online": true,
    "ready": true,
    "mode": "local",
    "stt_model": "nemo-parakeet-tdt-0.6b-v3 (int8)",
    "tts_engines": { "piper_realtime_cpu": true, "kokoro_realtime_cpu": true, "chatterbox_multilingual_cpu": true },
    "default_voice": "piper:auto_bilingual",
    "buffer_threshold_pct": 75,
    "error": null
  },
  "endpoints": {
    "health": "/api/health",
    "bootstrap": "/api/mobile/bootstrap",
    "chat_stream": "/api/chat/stream",
    "models": "/api/models",
    "sessions": "/api/sessions",
    "memory_search": "/api/memory/search",
    "voice_health": "/api/voice/health",
    "voices": "/v1/audio/voices",
    "stt": "/v1/audio/transcriptions",
    "tts": "/v1/audio/speech",
    "telemetry_stream": "/api/telemetry/stream"
  }
}
```
When `platform.voice_backend_mode == "off"`, `voice.enabled` is `false` and `/v1/audio/transcriptions` + `/v1/audio/speech` return `503`.

### 4.3 `GET /api/models`
```json
{
  "object": "list",
  "online": true,
  "active_model_id": "Bonsai-2.5-27B-Uncensored",
  "switching_to": null,
  "standby_models": ["Qwen3.5-9B"],
  "data": [
    { "id": "Bonsai-2.5-27B-Uncensored", "object": "model", "context_length": 32768, "loaded": true },
    { "id": "Qwen3.5-9B", "object": "model", "context_length": 16384, "loaded": false }
  ]
}
```

### 4.4 `POST /api/chat/stream` — Request
```json
{
  "thread_id": "2026-DEC-11-03:27_FORGE_CODE_MODE",
  "title": "Optional session title",
  "messages": [
    { "role": "user", "content": "Write a Python script that prints PS4 health status." }
  ],
  "mode": "forge_code",
  "tools_enabled": true,
  "thinking_enabled": true
}
```
| Field | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `messages` | `array` | **required** | OpenAI-style `{role, content}` list; send full conversation history (or reload from `GET /api/sessions/{id}` after each turn) |
| `thread_id` | `string?` | `null` | Omit on first turn; hub creates `YYYY-MON-DD-HH:MM_THREE_WORD_DESC` and returns it in `session_saved` |
| `mode` | `"chat" \| "forge_code" \| "auto"` | `"auto"` | `"forge_code"` locks strict code mode; `"chat"` exits it (unless the latest user message starts with `/forge` or `forge mode`); omitted/`"auto"` keeps sticky forge mode from history |
| `tools_enabled` | `bool` | `true` | Enables `write_file`, `read_file`, `run_shell`, `rag_search`, etc. |
| `thinking_enabled` | `bool` | `true` | Passed as `chat_template_kwargs.enable_thinking` when supported |
| `temperature` / `max_tokens` | `float?` / `int?` | profile defaults | Ignored for sampling clamp when `mode == "forge_code"` (`temperature=0.15`, `top_p=0.85`) |

**Response headers:** `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`.

### 4.5 `GET /api/sessions` & `GET /api/sessions/{thread_id}`
List item (`{"sessions": [...]}`):
```json
{
  "id": "2026-DEC-11-03:27_FORGE_CODE_MODE",
  "title": "FORGE CODE MODE",
  "created_at": 1796974020.12,
  "updated_at": 1796974055.48,
  "active_model_id": "Bonsai-2.5-27B-Uncensored",
  "models_used": ["Bonsai-2.5-27B-Uncensored"],
  "message_count": 4
}
```
Full session document adds `messages: [...]` (roles `user`, `assistant`, `tool`; assistant turns may include `reasoning_content`, `tool_calls`, and `model`).

---

## 5. Exact SSE Event Types (`/api/chat/stream`)

Framing: every event is a single UTF-8 line **`data: <compact-json>\n\n`** (no `event:` field; inspect the JSON `"type"` key). Ignore blank lines and `:` comment keepalives.

| Order | `"type"` | Payload fields | Client action |
| :--- | :--- | :--- | :--- |
| 1 (or inline for `/agy`) | `ps4_status` | `mode`, `ps4` (`active_model_id`, `context_length`, `online`, ...) | Update model badge & resolved mode pill |
| Per round | `context_meter` | `mode`, `used`, `budget`, `context_length`, `model` | Update context usage bar (`used / budget`) |
| Streaming | `reasoning_delta` | `text` | Append to collapsible reasoning trace |
| Streaming | `content_delta` | `text` | Append to visible assistant bubble (may precede/accompany tool calls) |
| Tool loop | `tool_start` | `id`, `name`, `arguments` (JSON string or object) | Show tool card (`write_file`, `run_shell`, `rag_search`, ...) |
| Tool loop | `tool_end` | `id`, `name`, `result` | Mark tool card complete with capped output |
| End of round | `metrics` | `mode`, `tps`, `ttft_ms`, `chunks`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `context_used`, `context_budget`, `model` | Update decode `tok/s` & KV prefix-cache hit counter |
| On failure | `error` | `message` | Show inline error (stream still closes with `session_saved` + `done` when possible) |
| Pre-final | `session_saved` | `session` (`id`, `title`, `created_at`, `updated_at`, `active_model_id`, `models_used`, `message_count`) | Persist `session.id` as `thread_id` for follow-up turns |
| Final | `done` | *(empty)* | Close stream; optionally refetch `/api/sessions/{id}` for canonical tool turns |

Example wire capture (FORGE-CODE):
```text
data: {"type": "ps4_status", "mode": "forge_code", "ps4": {"online": true, "active_model_id": "Bonsai-2.5-27B-Uncensored"}}

data: {"type": "context_meter", "mode": "forge_code", "used": 1840, "budget": 28835, "context_length": 32768, "model": "Bonsai-2.5-27B-Uncensored"}

data: {"type": "tool_start", "id": "call_0_1796974021", "name": "write_file", "arguments": "{\"path\":\"~/Desktop/memory/tmp/health.py\",\"content\":\"...\"}"}

data: {"type": "tool_end", "id": "call_0_1796974021", "name": "write_file", "result": "Wrote 412 chars to /home/dynogator/Desktop/memory/tmp/health.py."}

data: {"type": "content_delta", "text": "Task complete."}

data: {"type": "metrics", "mode": "forge_code", "tps": 15.1, "ttft_ms": 620, "chunks": 4, "prompt_tokens": 2100, "cached_tokens": 1840, "completion_tokens": 32, "context_used": 2100, "context_budget": 28835, "model": "Bonsai-2.5-27B-Uncensored"}

data: {"type": "session_saved", "session": {"id": "2026-DEC-11-03:27_FORGE_CODE_MODE", "title": "FORGE CODE MODE", "message_count": 4}}

data: {"type": "done"}

```

---

## 6. Voice-to-FORGE Flow (STT → `forge_code` → TTS)

```mermaid
sequenceDiagram
  participant App as Android App
  participant Hub as Hub (:8787)
  participant Voice as Voice (:8788 loopback)
  participant PS4 as PS4 Pro (:8080)

  App->>Hub: POST /v1/audio/transcriptions (multipart file, X-Garlic-Token)
  Hub->>Voice: POST /v1/audio/transcriptions
  Voice-->>App: {"text": "forge mode write backup.py", "language": "en"}
  App->>Hub: POST /api/chat/stream {"mode": "forge_code", "messages": [{"role":"user","content":"forge mode write backup.py"}]}
  Hub->>PS4: POST /v1/chat/completions (temp=0.15, top_p=0.85)
  PS4-->>App: SSE tool_start/tool_end (write_file) + content_delta ("Task complete.") + done
  loop Per 1–2 sentence chunk (25% buffer for Piper/Kokoro, 75% for Chatterbox)
    App->>Hub: POST /v1/audio/speech {"input": "Task complete.", "voice": "piper:auto_bilingual"}
    Hub->>Voice: POST /v1/audio/speech
    Voice-->>App: audio/wav + X-Voice-Engine / X-Voice-Language
  end
```

### Step 1 — STT (`POST /v1/audio/transcriptions`)
- **Body:** `multipart/form-data` with file part named **`file`** (filename e.g. `ptt_capture.webm`, `ptt_capture.m4a`, `ptt_capture.ogg`, or `ptt_capture.wav`). Do **not** manually set `Content-Type` on the request — let OkHttp `MultipartBody` set the boundary.
- **Response `200`:**
  ```json
  { "text": "forge mode write a backup script", "language": "en", "duration_sec": 2.1, "latency_ms": 380 }
  ```
- **Errors:** `400` on empty upload; `503` if voice daemon is offline or `voice_backend_mode=off`.

### Step 2 — Chat (`POST /api/chat/stream`)
- Send `"mode": "forge_code"` explicitly when the user toggles FORGE-CODE in the Android UI.
- Spoken `"forge mode ..."` or typed `"/forge ..."` also triggers FORGE-CODE on the backend automatically (and locks sticky mode when `mode` is omitted/`"auto"`).

### Step 3 — TTS (`POST /v1/audio/speech`)
- **Request:**
  ```json
  { "input": "Task complete. Run python3 backup.py to verify.", "voice": "piper:auto_bilingual" }
  ```
- **Response `200`:** raw `audio/wav` bytes (`PCM_16`).
- **Metadata headers:** `X-Voice-Engine`, `X-Voice-Id`, `X-Voice-Language`, `X-Synthesis-Ms`.
- **Buffering guidance:** query `GET /v1/audio/voices` and honor each voice's `recommended_buffer_pct` (`25` for `realtime: true` Piper/Kokoro voices; `75` for `realtime: false` Chatterbox clones). Split long replies on sentence boundaries and prefetch chunk `N+1` while playing chunk `N`.
- **Errors:** `400` on empty `input`; `503` when voice is disabled/unreachable.

---

## 7. Kotlin / OkHttp Implementation Notes

```kotlin
// 1. Auth interceptor (attach token when configured)
val authInterceptor = Interceptor { chain ->
    val req = chain.request().newBuilder()
        .header("X-Garlic-Token", tokenStore.token)
        .header("Accept", "application/json")
        .build()
    chain.proceed(req)
}

// 2. Dedicated streaming client (never reuse a 10s readTimeout client for SSE)
val sseClient = OkHttpClient.Builder()
    .addInterceptor(authInterceptor)
    .connectTimeout(5, TimeUnit.SECONDS)
    .readTimeout(0, TimeUnit.MILLISECONDS) // infinite for SSE
    .build()

// 3. Line-buffered SSE parser: append decoded UTF-8 chunks, split on '\n',
//    handle lines starting with "data:", trim prefix, JSONObject(line.removePrefix("data:").trim()),
//    dispatch on obj.getString("type"), stop on "done" or stream EOF.
```

- **Offline resilience:** If `/api/health` fails, surface "Hub unreachable on 192.168.8.10:8787". The Pi 5 is Picto-Sight at `192.168.8.186:8765`, not a second hub.
- **PS4 busy (`503` / `switching_to`):** If `ps4.switching_to != null`, show "Switching to `<model>` (~`<switch_eta_sec>`s)" and poll `/api/ps4/status` every 3s until `online && active_model_id == switching_to`.
- **Security:** Never hardcode the LAN token in source; store it in Android `EncryptedSharedPreferences` / Keystore.
