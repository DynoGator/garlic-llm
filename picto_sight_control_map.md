# Picto-Sight H8 — LAN Control Map

> Verified live against the running system on **2026-12-13**. Host: Raspberry Pi 5
> ("Picto-Sight-H8" Wasteland SIGINT platform, DynoGatorLabs), running the
> `ai-rf-smart-scanner` PyQt6 GUI plus the `pi_remote_bridge.py` handset bridge.
> Do not kill PID 1637 (`smart_scanner_cli.py --gui --single-instance`) — it owns
> the SDR/Hailo hardware handles.

## 1. Connection Details

| Item | Value |
|---|---|
| Host (LAN) | `192.168.8.186` |
| SSH | `ssh dynogator@<host>` — password kept operator-side only; provide via `PICTO_SSH_PASS` env (never committed). `sshpass -p "$PICTO_SSH_PASS" ssh -o StrictHostKeyChecking=no dynogator@192.168.8.186 ...` |
| **Bridge (primary control)** | TCP **8765** — WebSocket JSON control + HTTP deck + UDP audio (PID 1514) |
| Agent studio | TCP **8800** — HTTP AI coding agent (`server.py`, PID 1512) |
| Ollama | TCP **11434** (model `unlocked-system-agent:latest` used by 8800) |
| GPSD | TCP 2947 (localhost only) |
| Hailo NPU | `/dev/hailo0`, 26 TOPS, service `hailort_service` (PID 1244) |
| Bridge token | Fetch at runtime from the LAN deck page (`curl -s http://192.168.8.186:8765/ \| grep "token:"`); override at bridge startup with `--token`. Export it as `PICTO_TOKEN` for `picto_ctl.py`. |
| gqrx backend | bridge default `127.0.0.1:7356` (rigctl-style TCP). NOTE: gqrx was **not running** at verification time → bridge reports `gqrx: STANDBY` and TUNE state-updates without a live receiver. Start gqrx from the GUI, or use `picto_ctl.py tunegqrx <MHz>`, for real demod. |

## 2. Live Services (verified `ss -tulpn` / `ps`)

| PID | Process | Port |
|---|---|---|
| 1244 | `/usr/bin/hailort_service` (Hailo-8 NPU daemon, root) | — |
| 1512 | `python3 /home/dynogator/ai-coding-agent/server.py 8800` | 8800 |
| 1514 | `python3 /home/dynogator/Downloads/pi_remote_bridge.py --host 0.0.0.0 --port 8765` | 8765, UDP 58633 (audio) |
| 1637 | `.venv/bin/python smart_scanner_cli.py --gui --single-instance` | GUI / owns SDR+Hailo |

## 3. Bridge Protocol (port 8765) — VERIFIED LIVE

Transport: raw WebSocket (RFC 6455, no TLS, no subprotocol). HTTP endpoints served
on the same port. Every control message is one JSON text frame: `{"op": "<OP>", ...}`.

### 3.1 Command ops (whitelisted in `Node.command()`)

| op | Payload fields | Effect (live-verified behavior) |
|---|---|---|
| `AUTH` | `token` | Sets authed = (token == bridge token) or token empty. Must precede other ops. |
| `SELECT_SDR` | `sdr` (`"PLUTO"`/`"LIBRE"` or `"HACKRF"`) | Switches `active_sdr` + reported serial. Live repo build also accepts `"AUTO"` and pushes the choice into `core.sdr_arbiter`. |
| `START_SCAN` | — | `scanning=true`, stage=1, clears signals, demod off. Stage auto-advances 1→4 (~1.2 s/stage); at stage ≥4 the built-in FIELD table populates simulated signals/decodes (bridge demo sweep). |
| `STOP_SCAN` | — | `scanning=false`. **Verified live as safe no-op when idle.** |
| `RESET_SDR` | — | Scan stop + stage/signals reset + `U DSP 0` to gqrx. |
| `TUNE` | `hz` (int Hz), optional `mode` | `apply_tune()`: sets freq/mode, sends gqrx `F <hz>` and `M <mode> <passband>` (no-op while gqrx STANDBY, state still updates). |
| `PRESET` | `id` (see 3.3) | TUNE with the preset's hz+mode. |

gqrx wire commands used by the bridge: `F <hz>` set freq · `M <mode> <passband>` mode
· `U DSP 0` reset DSP · `f` liveness probe. Passbands: WFM 200000, AM 10000,
USB/LSB 2700, RAW 1000000, FM default 12500 (gqrx clamps FM; bridge maps FM→FM 12500).

### 3.2 Verified live state (2026-12-13)

```json
{"freqHz": 146520000, "mode": "FM", "scanning": false, "stage": 0, "demod": true,
 "gqrx": "STANDBY", "activeSdr": "HACKRF_ONE",
 "serial": "0000000000000000010961dc2a7c5f4f",
 "plutoOnline": false, "hackrfOnline": true,
 "hailoLoad": 0.118, "hailoTemp": 44.3, "hailoTops": 26,
 "dbfs": -75.06, "grid": "DM78lj", "locality": "Penrose", "engine": "DYNOGATOR LABS"}
```

`AUTH` + `STOP_SCAN` round-trip verified; telemetry frames
stream continuously after connect.

### 3.3 Presets (exact table from the live file)

| ID | Freq (Hz) | Mode |
|---|---|---|
| `CB19` | 27,185,000 | AM |
| `Fire` | 154,280,000 | FM |
| `Sheriff` | 155,475,000 | FM |
| `SAR` | 155,160,000 | FM |
| `Rail` | 160,110,000 | FM |
| `+1V6` | 146,520,000 | FM |
| `Ch25 TV` | 539,000,000 | RAW |
| `NOAA` | 162,550,000 | WFM |
| `Vault101` | 101,300,000 | WFM |
| `Conelrad` | 1,240,000 | AM |
| `Enclave` | 145,800,000 | FM |

### 3.4 Telemetry frame (server→client, camelCase)

`type` · `nodeIp` · `allIps` · `freqHz` · `mode` · `scanning` · `stage` · `demod` ·
`gqrx` (ACTIVE/STANDBY) · `sdr`/`activeSdr` · `serial` · `sdrModel` `sdrSerial`
`sdrFirmware` `sdrInterface` `sdrAdcBits` `sdrRssi` · `plutoOnline` `plutoSerial` ·
`hackrfOnline` · `hailoLoad` `hailoTemp` `hailoTops` · `dbfs` · `elapsedSec` ·
`grid` `locality` · `latencyMs` · `engine` · `sdrDevices[]` · `signals[]` ·
`decodes[]` (APRS/VAULT/DGL/POCSAG/433M/TV demo payloads during scans) ·
`contacts[]` (demo ADS-B tracks) · `waterfall` (binned spectrum).

### 3.5 HTTP endpoints (same port)

| Path | Content |
|---|---|
| `GET /` | "Wasteland SIGINT Deck" HTML control page (buttons fire the WS ops above; embeds the token). |
| `GET /apk` | Sideloads `PictoSight-H8-2.2.0.apk` (repo build also 2.1.0 + `/opt` paths). |
| `GET /telemetry` | WebSocket upgrade → telemetry stream. |

## 4. Operational gotchas (read before driving scans)

1. **Bridge `START_SCAN` is a demo sweep, not the Hailo-8 pipeline.**
   `scan start` only runs the bridge's internal FIELD table (simulated
   signals/decodes/contacts). A real HackRF + Hailo-8 scan must go through the
   running GUI's single-instance IPC:
   `picto_ctl.py realscan quick|deep|custom` (SSH → `smart_scanner_cli.py
   --auto-scan <mode>`, dispatched to PID 1637).
2. **`tune`/`preset` are state-only while gqrx is STANDBY.** They update bridge
   JSON and will act on the receiver once gqrx is up. For a live tune/launch:
   `picto_ctl.py tunegqrx <MHz>` (`GqrxController.tune_and_launch`).
3. **Live bridge is the older fork** (`Downloads` copy, md5 `44f25b1b…`). On the
   next Pi autostart change, point the service at `smart_scanner_cli.py
   --bridge` (repo copy, md5 `926c6f86…) to get `AUTO` SDR + arbiter/GPS wiring.
4. **SSH credentials stay out of git.** Password via `PICTO_SSH_PASS` env;
   bridge token via `PICTO_TOKEN` (stock default documented in §3 / fetched
   from the LAN deck page).

## 5. Copy-paste control examples

```bash
# Status: fetch deck page + confirm token
curl -s http://192.168.8.186:8765/ | grep -E "Node IP|token:"

# One-shot status via python (stdlib only)
python3 - <<'PY'
import socket, base64, os, json, struct
s = socket.create_connection(("192.168.8.186", 8765), 6)
k = base64.b64encode(os.urandom(16)).decode()
s.sendall((f"GET /telemetry HTTP/1.1\r\nHost: 192.168.8.186:8765\r\nUpgrade: websocket\r\n"
           f"Connection: Upgrade\r\nSec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
buf = b""
while b"\r\n\r\n" not in buf: buf += s.recv(4096)
rest = buf.split(b"\r\n\r\n",1)[1]
def rd(n):
    global rest
    while len(rest) < n: rest += s.recv(65536)
    o, rest = rest[:n], rest[n:]; return o
h = rd(2); ln = h[1] & 0x7F
if ln == 126: ln = struct.unpack(">H", rd(2))[0]
elif ln == 127: ln = struct.unpack(">Q", rd(8))[0]
d = json.loads(rd(ln))
print({k: d[k] for k in ("freqHz","mode","scanning","gqrx","activeSdr","hackrfOnline","hailoTemp")})
PY
```

Use `./picto_ctl.py` (see repo root) for the full client: `status`, `scan start|stop`,
`tune <hz> [mode]`, `preset <id>`, `sdr <PLUTO|HACKRF|AUTO>`, `reset`, `watch`.

## 6. Core RF control surface (`/home/dynogator/ai-rf-smart-scanner/`)

Mapped via function signatures (2026-12-13).

### `smart_scanner_cli.py` — CLI flags
`--gui` · `--single-instance` · `--auto-scan {quick,deep,custom}` · `--scan --mode
{quick,deep,custom} --min MHz --max MHz --snr dB --peak dBFS --demod --frames N
--dwell-passes N --tune-top --tune-freq MHz --voice-only --fremont-guide
--list-profiles --doctor [--doctor-json] --provision-gqrx --bridge -v`.
Single-instance IPC: `acquire_single_gui_instance()` /
`dispatch_ipc_to_running_gui()` — a second CLI invocation forwards
`--auto-scan quick|deep|custom` to the running GUI instead of spawning a duplicate
hardware owner. Headless path: `run_headless_scan(...)`.

### `core/scanner_pipeline.py`
`MultiLayerScannerPipeline(callback)` — `run_scan(min_mhz, max_mhz, mode, ...)` /
`run_scan_with_config(...)`, `stop_scan()`, `is_scanning()`, `ScanProgressUpdate`
progress dataclass. Orchestrates wideband sweep → candidate detection → multi-frame
Hailo classification → Location Profiles. This is the pipeline the GUI owns; the
bridge's START_SCAN is a separate lightweight demo sweep.

### `core/sdr_arbiter.py` — `SDRResourceArbiter` (singleton via `get_sdr_arbiter()`)
Hardware arbitration between GUI, gqrx, and aux receivers:
`detect_plutosdr_network/sysfs` · `detect_hackrf_sysfs` ·
`format_osmosdr_{plutosdr,hackrf}_device_arg` · `sanitize_gqrx_crash_flags` ·
`get/set_active_sdr` (`LIBRESDR_PLUTO` / `HACKRF_ONE` / `AUTO`) ·
`get_available_sdrs` · `get_sdr_device_arg` · `register_aux_stopper` /
`stop_aux_receivers` / `prepare_for_aux_receiver` / `release_aux_receiver` ·
`is_gqrx_running` · `is_scanner_active` · `probe_hackrf_hardware` ·
`get_status_snapshot` (`SDRStatusSnapshot.to_dict()`) · `reset_hackrf_usb_port` ·
`stop_gqrx_cleanly` · `acquire_for_scanner` / `release_from_scanner` (flock-based
ownership) · `prepare_for_gqrx`.

### `core/bandplans.py`
`SUPPORTED_DEMOD_MODES` · `GQRX_DEMOD_SPECS` · `BOOKMARK_CATEGORY_COLORS` ·
`NOAA_WX_CHANNELS_HZ` · `BANDPLANS_FCC_US: List[BandDefinition]` ·
`find_band_definition(freq_hz, region)` · `snap_to_channel_raster` ·
`refine_precision_channel_frequency` · `compute_optimal_hackrf_gains` ·
`normalize_gqrx_waterfall_bounds` · `evaluate_signal_demod_feasibility` ·
`classify_voice_broadcast`.

### `core/demod_engine.py`
`get_installed_demod_tools()` · `identify_atsc_tv_channel(freq_hz)` ·
`get_demod_profile_for_signal(...)` (`DemodProfile.to_dict()`) ·
`run_telemetry_decode(...)` (rtl_433 IoT/weather/meters) · `run_pager_data_decode`
(POCSAG/FLEX/EAS) · `run_aprs_data_decode` · `run_atsc_tv_analysis(freq_hz,
measure_live)` (GNU Radio ATSC) · `fm_demodulate_iq_to_pcm` · `demodulate_signal(...)`
· `launch_in_gui_terminal`.

### `core/gqrx_controller.py` — `GqrxController`
`is_gqrx_running` · `send_remote_command(cmd, timeout)` (raw rigctl strings) ·
`generate_profile(...)` · `tune_and_launch(freq_hz, ...)` (full auto-tune:
sampling tier, passband clamp `_clamp_rigctl_passband`, live TCP push, launch +
verify) · `query_live_telemetry()` · `mark_bookmarks_dirty` ·
`_ensure_audio_live` · `_launch_gqrx_and_verify`.

### Other core modules (inventory)
`hackrf_engine.py` (HackRF sweep/IQ) · `pluto_engine.py` (AD9361 via libiio/Soapy) ·
`pictogram_engine.py` + `hailo_pictogram.py` (Hailo-8 26-TOPS multi-frame
spectrogram classifier; 16 categories: PICTO_GLYPH/PICTO_RASTER/PICTO_GEOMETRIC/
PICTO_BURST_MATRIX/PICTO_CARRIER_COMB/BROADCAST_WFM/BROADCAST_TV/ISM_TELEMETRY/
AVIATION_ADSB/WEATHER_SAT_TELEM/APRS_PACKET/PAGER_DATA/AVIATION_AM/WEATHER_NFM/
NARROWBAND_FM/NOISE_REJECT; ≥3 × 1 MHz STFT frames, 7.629 Hz fine zoom) ·
`tv_demodulator.py` · `gps_engine.py` (GPSD → maidenhead grid, locality) ·
`adsb_receiver.py` (dump1090 aux receiver) · `profile_organizer.py` (saved Location
Profiles) · `scripts/doctor_check.py` (`--doctor` / `--doctor-json` full-stack
health) · `scripts/train_hailo_rf_classifier.py`.

## 7. Agent studio (port 8800)

`/home/dynogator/ai-coding-agent/server.py` (354 lines, ThreadingHTTPServer,
binds 0.0.0.0, **no auth observed — LAN-only surface, do not port-forward**):

| Endpoint | Behavior |
|---|---|
| `GET /` | "Pi 5 AI Coding Agent Studio" HTML UI |
| `POST /api/execute_tool` | `{name, args}` → `tools_engine.execute_tool` (autonomous tool calling) |
| python-exec handler (~line 233) | Runs submitted Python via `subprocess` with timeout → full system control as `dynogator`. Exact path/query shape intentionally not published here; read `server.py` on the Pi if you need it. |
| streaming chat endpoint | Proxies Ollama at `127.0.0.1:11434` (default model `unlocked-system-agent:latest`) |

Use for: shell/system control of the Pi over HTTP. Treat as sensitive — anyone
on the LAN can drive it.

## 8. Version control notes (bridge drift)

| Copy | md5 | Status |
|---|---|---|
| `/home/dynogator/Downloads/pi_remote_bridge.py` (LIVE, PID 1514) | `44f25b1b...` | Older fork: no AUTO SDR, no arbiter/GPS integration, hardcoded `DM78lj/Penrose`, simpler USB sysfs scan, `hackrf_info` serial fallback, camelCase telemetry. |
| `ai-rf-smart-scanner/pi_remote_bridge.py` | `926c6f86...` | Newer: `AUTO` SDR op, pushes selection to `core.sdr_arbiter`, live GPS grid/locality via `core.gps_engine`, extra APK/cover search paths, snake_case internals. |
| `ai-rf-smart-scanner/scripts/pi_remote_bridge.py` | `926c6f86...` | Identical to repo root copy. |

The repo copy is the maintained version; the live Downloads copy predates the
arbiter/GPS integration. The CLI's `--bridge` flag launches the repo version.

## 9. Security posture

- Bridge: plaintext ws://, single shared token compared with `==`, empty token =
  open, no rate limiting, op whitelist only. Binds 0.0.0.0 → exposed to LAN.
- Agent studio: no authentication on any endpoint, includes arbitrary Python
  execution.
- Hailo NPU service runs as root; scanner GUI runs as `dynogator`.
- Recommended: keep on isolated LAN segment; do not port-forward 8765/8800.
