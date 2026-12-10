# Troubleshooting & Operations Runbook

Quick diagnostics and fixes for every layer of the Garlic LLM Host Control Plane stack.
Run the automated health check first whenever diagnosing an issue:

```bash
bash scripts/doctor.sh
```

---

## 1. PS4 Pro LAN Connectivity & Port `:8080`

### Symptom: Top Menu Bar shows `PS4 OFFLINE (192.168.8.50:8080)`
1. **Verify physical/router link:**
   - On `nukbox` with the dedicated GL-AR750S-EXT Ethernet link (`enp1s0`), ensure the `gl-lan` NetworkManager profile holds `192.168.8.10/24`:
     ```bash
     nmcli connection up gl-lan
     ip -4 -br addr show enp1s0
     ping -c 2 192.168.8.50
     ```
2. **Verify Garlic LLM is launched on the PS4 Pro:**
   - If the PS4 answers `ping` on `192.168.8.50` but `curl http://192.168.8.50:8080/health` times out, ensure GoldHEN is active (`http://192.168.8.10:8000` on PS4 Browser) and launch the **Garlic LLM** homebrew application on the PS4 Pro.
3. **Update PS4 IP/Port if DHCP changed:**
   - Edit directly in **Server & Diagnostics -> Model-Agnostic PS4 Pro Endpoint**, or via CLI:
     ```bash
     bash scripts/configure.sh --ps4-host <NEW_PS4_IP> --ps4-port 8080
     ```
   - Then click **Resync PS4 Model** (`Alt+R`).

---

## 2. PS4 Pro Model Hot-Swapping & Custom Model Profiles

### How Hot-Swapping Works
- Whenever you load or switch to a different `.gguf` model on the PS4 Pro, you do **not** need to restart the Control Plane.
- The background heartbeat (every 8 seconds when idle), pre-turn chat probe, and **Resync PS4 Model** button automatically detect the new model ID and context window from `/v1/models` and create an entry in `~/.config/garlic-hub/models.toml`.

### Symptom: A newly tested local model emits raw `<thought>` tags or fails native tool calling
- Open **Server & Diagnostics -> Active Profile** (or edit `~/.config/garlic-hub/models.toml`):
  - Set **Tool Calling Mode** to `json_fallback` if the model's Jinja chat template does not support native OpenAI `tools` arrays (Note: `auto` mode already falls back automatically if the PS4 returns HTTP 400/422/501, and parses JSON `{"tool_call": ...}` blocks).
  - Set **Reasoning Tag Parser** to `think`, `thought`, `auto`, or `none`.
  - Override **Context Window** if `/v1/models` does not report `context_length` for a custom build.

---

## 3. Debian 13 (Trixie) PEP 668 Virtualenv Errors

### Symptom: `error: externally-managed-environment` when running `pip`
- Debian 13 strictly enforces PEP 668 to protect system Python packages.
- **Never** use `pip install --break-system-packages`. Always invoke binaries inside the repository's isolated `.venv`:
  ```bash
  /home/dynogator/garlic-llm/.venv/bin/pip list
  /home/dynogator/garlic-llm/.venv/bin/pytest
  bash scripts/install.sh
  ```

---

## 4. Playwright Chromium & Web LLM Subscription Login (`Kimi`, `Gemini`, `Grok`)

### Symptom: `"The headed 'Manage / Login Accounts' Chromium window is currently open"`
- Chromium locks a user profile directory (`~/.config/garlic-hub/browser_profile/`) to one browser instance at a time.
- Complete your login to Kimi, Gemini, or Grok in the visible Chromium window and **close that window** so headless `web_interact` and `delegate_llm` calls can use your saved cookies.
- If a crashed Chromium process left a stale `SingletonLock`:
  ```bash
  pkill -f "garlic-hub/browser_profile" || true
  rm -f ~/.config/garlic-hub/browser_profile/Singleton*
  ```

### Symptom: `delegate_llm (grok)` returns "No response text captured" or the CLI is not signed in
- Grok does not scrape `grok.com`. `config/providers.json` sets `"transport": "grok-cli"` and calls `~/.grok/bin/grok --prompt-file ...` (single turn, no tools). The CLI keeps its own session in `~/.grok/auth.json` and refreshes it, so a Control Plane restart does not require a new browser login.
- There is no `XAI_API_KEY` on this machine. Do not point `cli_path` at `/usr/local/bin/grok`; that file is a different npm package.
- One-time sign-in, only if `~/.grok/auth.json` is missing or the tool reports that the CLI has no saved session:

  ```bash
  ~/.grok/bin/grok login
  ```

- To force the old browser path, set `"transport": "web"` in `~/.config/garlic-hub/providers.json`. That path still depends on the selectors below and on the Chromium profile.

### Symptom: Web LLM provider changed its DOM selectors
- Web chat UIs periodically rename CSS classes. Update selectors without touching Python code in:
  - Repository defaults: [`config/providers.json`](../config/providers.json)
  - User override file (survives `git pull`): `~/.config/garlic-hub/providers.json`

### Symptom: Anti-Bot or Human Verification Gate Detected
- By strict design and policy, `web_interact` and `delegate_llm` immediately stop and report if a webpage presents a CAPTCHA or human-verification gate. Use **Manage / Login Accounts** in **Escalation & Web** to interact directly in a visible browser window when signing into your own accounts.

---

## 5. `web_search` backends and junk portal results

- `web_search` tries key-free HTTP backends in order: Bing RSS, Bing HTML, DuckDuckGo Lite/HTML, the Wikipedia API, then DuckDuckGo Instant Answer plus the public Stack Exchange API. Playwright runs only after every HTTP backend returns nothing relevant.
- A hit is kept only when its title, URL, or snippet shares a significant token with the query. A product code such as `Hailo-8` must match as a unit (`Hailo-8`, `Hailo 8`, or `hailo8`); the taxi company named Hailo does not count. Homepage and login URLs (YouTube, Yahoo, Facebook, Amazon, MSN, AT&T, Gmail) are dropped even if the feed lists them. Bing sometimes ignores an unusual query and returns that portal feed; the cascade then retries the same backend once with the product code or rarest token before moving on.
- DuckDuckGo HTML on this network often returns an empty HTTP 202 page. That response is skipped.
- If every backend is empty, use `fetch_research` (`arxiv` or `hn`) for academic queries, or `fetch_url` / `web_interact` against a known documentation URL.

---

## 6. Antigravity CLI (`agy`) Delegation (`delegate_agy` / `/agy`)

### Symptom: `Antigravity CLI ('agy') is not installed or not on PATH`
1. Verify `agy` is reachable from your user shell:
   ```bash
   which agy
   agy --version
   ```
2. If running via `systemd --user` (`garlic-ps4-hub.service`) and `agy` lives in a custom directory (such as `~/.local/bin`), ensure `PATH` includes that directory in `~/.config/systemd/user/garlic-ps4-hub.service` and run `systemctl --user daemon-reload && systemctl --user restart garlic-ps4-hub.service`.

---

## 7. Telemetry HUD Resource Pause & Runaway Job Recovery

- **Killing a stuck shell command or subprocess:** Expand **AGENT TELEMETRY** (bottom-right HUD or `Alt+T`) and click the red **`KILL`** button next to any `RUNNING` job. The backend sends `SIGTERM` to the entire POSIX process group (`os.killpg`) and escalates to `SIGKILL` after 1.4 seconds if any child process survives.
- **Zero-overhead mode:** Click **`Telemetry: ON`** in the top menu bar (toggling it to **`OFF`**) to disconnect all `/api/telemetry/stream` SSE clients and stop `/proc/<pid>` polling immediately. Click **`OFF`** anytime to re-enable live tracking.

---

## 8. Local Neural Voice Backend (`127.0.0.1:8788`, `nucbox-voice.service`)

### Why Port `8788` Instead of `8000`?
- Port `:8000` (`local-web-8000.service`) hosts the **Afterglow PS4 GoldHEN exploit static server** (`0.0.0.0:8000`). To avoid breaking PS4 jailbreak bookmarks or causing `EADDRINUSE` collisions, the NucBox Neural Voice Backend binds `127.0.0.1:8788` (configured in [`config/default.toml`](../config/default.toml) under `[voice]`), and `:8787` reverse-proxies `/v1/audio/*` and `/api/voice/health` to `127.0.0.1:8788`.

### Checking Status, Logs & Custom Cloned Voices
```bash
systemctl --user status nucbox-voice.service
curl -s http://127.0.0.1:8788/health | python3 -m json.tool
curl -s http://127.0.0.1:8787/v1/audio/voices | python3 -m json.tool
```
- **Adding Custom Zero-Shot Voices:** Drop any clean 5–10 second mono/stereo `.wav` speech clip into `~/nucbox-voice/voices/<voice_name>.wav`. Reload or re-open the Voice dropdown in the Control Plane (`GET /v1/audio/voices` scans `~/nucbox-voice/voices/*.wav` dynamically—no daemon restart required).
- **Browser Microphone Permissions (`AltGr` Push-to-Talk):** Browsers allow `navigator.mediaDevices.getUserMedia` automatically on `http://127.0.0.1:8787` and `http://localhost:8787`. If accessing `:8787` over a plain HTTP LAN IP from another device, either use HTTPS/tunnel or allow the origin under `chrome://flags/#unsafely-treat-insecure-origin-as-secure`.
