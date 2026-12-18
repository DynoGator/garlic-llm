"""Live LAN fleet for the Garlic control plane.

Every address here is probed. Status fields are copied from the device that
answered. Nothing in this module invents a host, a port, or a sensor reading.
The operator SSH password stays in ``<config_dir>/lan-secrets.toml`` and is
never copied into a status payload.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import ConfigManager
from .edge_node import probe_http_deck, read_bridge_telemetry, summarize_telemetry

_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_CACHE_TTL_SEC = 12.0
_ROUTER_SSH: dict[str, Any] | None = None
_NODE_IP_RE = re.compile(r"Node IP:\s*[0-9.]+:(\d+)")
_LISTEN_RE = re.compile(r":(\d+)\s")


def lan_secrets_path(cfg: ConfigManager) -> Path:
    return cfg.config_dir / "lan-secrets.toml"


def load_lan_secrets(cfg: ConfigManager) -> dict[str, str]:
    """Operator credentials. Missing file yields empty strings, not defaults."""
    path = lan_secrets_path(cfg)
    user = "dynogator"
    password = ""
    if path.is_file():
        try:
            import tomllib

            with path.open("rb") as handle:
                raw = tomllib.load(handle)
            if isinstance(raw, dict):
                user = str(raw.get("ssh_user") or user).strip() or user
                password = str(raw.get("ssh_password") or "")
        except (OSError, ValueError):
            password = ""
    env_pass = os.environ.get("GARLIC_LAN_SSH_PASS", "").strip()
    if env_pass:
        password = env_pass
    env_user = os.environ.get("GARLIC_LAN_SSH_USER", "").strip()
    if env_user:
        user = env_user
    return {"ssh_user": user, "ssh_password": password}


def lan_settings(cfg_data: dict[str, Any]) -> dict[str, Any]:
    """Configured fleet. Defaults match the travel-router LAN that was measured."""
    raw = cfg_data.get("lan") if isinstance(cfg_data.get("lan"), dict) else {}
    pi = raw.get("pi5") if isinstance(raw.get("pi5"), dict) else {}
    pixel = raw.get("pixel") if isinstance(raw.get("pixel"), dict) else {}
    router = raw.get("router") if isinstance(raw.get("router"), dict) else {}
    nuc = raw.get("nucbox") if isinstance(raw.get("nucbox"), dict) else {}
    ps4 = cfg_data.get("ps4") if isinstance(cfg_data.get("ps4"), dict) else {}
    edge = ((cfg_data.get("edge") or {}).get("pi5") or {}) if isinstance(cfg_data.get("edge"), dict) else {}
    return {
        "ssh_user": str(raw.get("ssh_user") or "dynogator"),
        "pi5": {
            "host": str(pi.get("host") or edge.get("host") or "192.168.8.186").strip(),
            "picto_port": int(pi.get("picto_port") or edge.get("port") or 8765),
            "agent_port": int(pi.get("agent_port") or 8800),
            "compute_port": int(pi.get("compute_port") or (cfg_data.get("compute") or {}).get("pi5_port") or 8790),
            "ollama_port": int(pi.get("ollama_port") or 11434),
            "scanner_dir": str(pi.get("scanner_dir") or "/home/dynogator/ai-rf-smart-scanner"),
        },
        "pixel": {
            "host": str(pixel.get("host") or "192.168.8.179").strip(),
            "telemetry_port": int(pixel.get("telemetry_port") or 8777),
            "c2_port": int(pixel.get("c2_port") or 8444),
            "receiver_port": int(pixel.get("receiver_port") or 5775),
            "compute_port": int(pixel.get("compute_port") or (cfg_data.get("compute") or {}).get("pixel_port") or 8790),
        },
        "ps4": {
            "host": str(ps4.get("host") or "192.168.8.50").strip(),
            "port": int(ps4.get("port") or 8080),
            "ftp_port": int(ps4.get("ftp_port") or 2121),
        },
        "router": {
            "host": str(router.get("host") or "192.168.8.1").strip(),
        },
        "nucbox": {
            "host": str(nuc.get("host") or "192.168.8.10").strip(),
        },
    }


def endpoint_map(cfg_data: dict[str, Any]) -> dict[str, str]:
    """Stable URLs from configuration. These are not liveness claims."""
    s = lan_settings(cfg_data)
    hub_port = int((cfg_data.get("server") or {}).get("port") or 8787)
    pi = s["pi5"]
    pixel = s["pixel"]
    ps4 = s["ps4"]
    return {
        "hub": f"http://{s['nucbox']['host']}:{hub_port}",
        "picto_sight": f"http://{pi['host']}:{pi['picto_port']}/",
        "picto_agent": f"http://{pi['host']}:{pi['agent_port']}/",
        "pi5_compute": f"http://{pi['host']}:{pi['compute_port']}/health",
        "pixel_telemetry": f"http://{pixel['host']}:{pixel['telemetry_port']}/telemetry",
        "pixel_c2": f"http://{pixel['host']}:{pixel['c2_port']}/api/v1/status",
        "pixel_receiver": f"http://{pixel['host']}:{pixel['receiver_port']}/health",
        "pixel_compute": f"http://{pixel['host']}:{pixel['compute_port']}/health",
        "ps4": f"http://{ps4['host']}:{ps4['port']}",
        "router": f"http://{s['router']['host']}/",
    }


def parse_hackrf_info(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"present": "Found HackRF" in text}
    for line in text.splitlines():
        if line.startswith("hackrf_open() failed"):
            out["open_error"] = line.replace("\x00", "").strip()
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        name = key.strip().lower()
        val = value.replace("\x00", "").strip()
        if name == "serial number":
            out["serial"] = val
        elif name == "board id number":
            out["board_id"] = val
        elif name == "firmware version":
            out["firmware"] = val
        elif name == "hardware revision":
            out["revision"] = val
        elif name == "part id number":
            out["part_id"] = val
    return out


def parse_hailo_identify(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"present": "Board Name:" in text}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        name = key.strip().lower()
        val = value.replace("\x00", "").strip()
        if name == "firmware version":
            out["firmware"] = val
        elif name == "board name":
            out["board"] = val
        elif name == "device architecture":
            out["architecture"] = val
        elif name == "control protocol version":
            out["control_protocol"] = val
    return out


def _section(text: str, label: str) -> str:
    marker = f"---{label}---"
    if marker not in text:
        return ""
    rest = text.split(marker, 1)[1]
    nxt = rest.find("\n---")
    return rest if nxt < 0 else rest[:nxt]


def _tcp_open(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def _http_json(url: str, timeout: float = 2.5) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw = resp.read(200_000)
            status = getattr(resp, "status", 200)
    except urllib.error.HTTPError as exc:
        raw = exc.read(8000)
        status = exc.code
    except Exception as exc:
        return {"url": url, "online": False, "error": str(exc)}
    text = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    result: dict[str, Any] = {"url": url, "online": True, "status": status}
    if isinstance(payload, dict):
        result["json"] = payload
    else:
        result["body"] = text[:400]
    return result


def _local_ipv4s() -> set[str]:
    found: set[str] = set()
    try:
        proc = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=2)
        for line in (proc.stdout or "").splitlines():
            parts = line.split()
            if "inet" in parts:
                idx = parts.index("inet")
                if idx + 1 < len(parts):
                    found.add(parts[idx + 1].split("/", 1)[0])
    except (OSError, subprocess.TimeoutExpired):
        pass
    return found


_RADIO_BINS = {
    "hackrf_info",
    "hackrf_sweep",
    "hackrf_transfer",
    "hackrf_debug",
    "hackrf_clock",
    "hackrf_operacake",
}
_RADIO_FIRMWARE_BINS = {"hackrf_spiflash", "hackrf_cpldjtag"}
_SHELL_META_RE = re.compile(r"[|&;<>`$\\\n]")


def radio_command_refused(command: str) -> str | None:
    """None when the command is one allowed hackrf_* invocation."""
    text = (command or "").strip()
    if not text:
        return "command is required"
    secret = command_refused(text)
    if secret:
        return secret
    if _SHELL_META_RE.search(text):
        return "command must be a single hackrf_* invocation with no shell operators"
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        return f"command could not be parsed: {exc}"
    while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
        tokens = tokens[1:]
    if tokens and tokens[0] == "sudo":
        return "pass sudo=true instead of prefixing the command with sudo"
    if not tokens:
        return "command is required"
    binary = Path(tokens[0]).name
    if binary in _RADIO_FIRMWARE_BINS:
        return f"{binary} rewrites HackRF firmware and is not available through the model tool"
    if binary not in _RADIO_BINS:
        return (
            "command must start with hackrf_info, hackrf_sweep, hackrf_transfer, "
            "hackrf_debug, hackrf_clock, or hackrf_operacake"
        )
    return None


def command_refused(command: str) -> str | None:
    text = command or ""
    if "lan-secrets.toml" in text or "GARLIC_LAN_SSH_PASS" in text:
        return "refusing to read or print the operator SSH secret"
    if len(text) > 4000:
        return "command is longer than 4000 characters"
    return None


def _run_local(command: str, *, sudo: bool, password: str, timeout: float) -> dict[str, Any]:
    refused = command_refused(command)
    if refused:
        return {"ok": False, "error": refused}
    if sudo:
        if not password:
            return {"ok": False, "error": "sudo requested and no operator password is configured"}
        argv = ["sudo", "-S", "-p", "", "bash", "-c", command]
        proc_input = password + "\n"
    else:
        argv = ["bash", "-c", command]
        proc_input = None
    try:
        proc = subprocess.run(
            argv,
            input=proc_input,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {timeout:.0f}s"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "output": output[-20000:]}


def _ssh(
    host: str,
    user: str,
    password: str,
    command: str,
    *,
    sudo: bool = False,
    timeout: float = 12.0,
) -> dict[str, Any]:
    refused = command_refused(command)
    if refused:
        return {"ok": False, "error": refused}
    if not password:
        return {"ok": False, "error": "no operator SSH password configured"}
    remote = command
    proc_input = None
    if sudo:
        remote = "sudo -S -p '' bash -c " + shlex.quote(command)
        proc_input = password + "\n"
    else:
        remote = "bash -c " + shlex.quote(command)
    env = os.environ.copy()
    env["SSHPASS"] = password
    argv = [
        "sshpass",
        "-e",
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "PreferredAuthentications=publickey,password",
        "-o", "NumberOfPasswordPrompts=1",
        "-o", "ConnectTimeout=5",
        f"{user}@{host}",
        remote,
    ]
    try:
        proc = subprocess.run(
            argv,
            input=proc_input,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"ssh timed out after {timeout:.0f}s"}
    except FileNotFoundError:
        return {"ok": False, "error": "sshpass is not installed"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    # sudo -S writes a prompt to stderr even with -p ''. Drop that empty noise.
    if output.startswith("[sudo] password for "):
        output = output.split("\n", 1)[-1]
    auth_failed = proc.returncode != 0 and "Permission denied" in output
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "auth_failed": auth_failed,
        "output": output[-20000:],
    }


def _pi_hardware_script() -> str:
    return (
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; "
        "echo '---HACKRF---'; hackrf_info 2>&1 || true; "
        "echo '---HAILO---'; hailortcli fw-control identify 2>&1 || true; "
        "echo '---UNITS---'; systemctl is-active picto-sight-bridge.service; systemctl is-active hailort.service; "
        "echo '---LISTEN---'; ss -ltn"
    )


def _scanner_cmd(settings: dict[str, Any], args: str) -> str:
    root = settings["pi5"]["scanner_dir"].rstrip("/")
    return f"{root}/.venv/bin/python {root}/smart_scanner_cli.py {args}"


def _probe_pi(cfg: ConfigManager, settings: dict[str, Any], secrets: dict[str, str]) -> dict[str, Any]:
    pi = settings["pi5"]
    host = pi["host"]
    port = int(pi["picto_port"])
    device: dict[str, Any] = {
        "id": "pi5",
        "name": "raspberrypi",
        "role": "picto-sight-h8",
        "host": host,
        "online": False,
        "picto": {
            "configured_port": port,
            "deck_url": f"http://{host}:{port}/",
            "bridge_http": False,
            "listen_port": None,
            "port_matches_listener": False,
        },
    }
    try:
        device["picto"]["bridge_http"] = probe_http_deck(host, port)
    except OSError as exc:
        device["picto"]["error"] = str(exc)
    page = _http_text(f"http://{host}:{port}/")
    if page:
        found = _NODE_IP_RE.search(page)
        if found:
            device["picto"]["deck_reported_port"] = int(found.group(1))
        device["picto"]["deck_identifies_as_picto"] = "PICTO-SIGHT" in page.upper() or "Wasteland SIGINT" in page
    try:
        frame = read_bridge_telemetry(host, port)
    except (OSError, json.JSONDecodeError, ValueError):
        frame = None
    if isinstance(frame, dict):
        device["picto"]["bridge"] = summarize_telemetry(frame)
        device["picto"]["bridge_scan_is_hardware"] = False
    ssh = _ssh(host, secrets["ssh_user"], secrets["ssh_password"], _pi_hardware_script(), timeout=18)
    device["ssh"] = {"user": secrets["ssh_user"], "ok": bool(ssh.get("ok")), "auth_failed": bool(ssh.get("auth_failed"))}
    if ssh.get("error") and not ssh.get("output"):
        device["ssh"]["error"] = ssh["error"]
    if ssh.get("output"):
        text = str(ssh["output"])
        hackrf = parse_hackrf_info(_section(text, "HACKRF"))
        hailo = parse_hailo_identify(_section(text, "HAILO"))
        device["hackrf"] = hackrf
        device["hailo"] = hailo
        units = _section(text, "UNITS").strip().splitlines()
        device["systemd"] = {
            "picto-sight-bridge.service": units[0].strip() if units else "",
            "hailort.service": units[1].strip() if len(units) > 1 else "",
        }
        listen = _section(text, "LISTEN")
        ports = sorted({int(m.group(1)) for m in _LISTEN_RE.finditer(listen)})
        device["listen_ports"] = [
            p for p in ports if p in (port, pi["agent_port"], pi["compute_port"], pi["ollama_port"], 22)
        ]
        if port in ports:
            device["picto"]["listen_port"] = port
            device["picto"]["port_matches_listener"] = True
        bridge_serial = str((device["picto"].get("bridge") or {}).get("hackrf_serial") or "")
        info_serial = str(hackrf.get("serial") or "")
        if info_serial:
            hackrf["matches_bridge_serial"] = bool(bridge_serial) and bridge_serial == info_serial
            hackrf["source"] = "hackrf_info"
    device["online"] = bool(device["picto"].get("bridge_http") or device["ssh"].get("ok") or device.get("hackrf", {}).get("present"))
    device["agent_port_open"] = _tcp_open(host, int(pi["agent_port"]))
    device["compute_port_open"] = _tcp_open(host, int(pi["compute_port"]))
    device["ollama_port_open"] = _tcp_open(host, int(pi["ollama_port"]))
    return device


def _http_text(url: str, timeout: float = 2.0) -> str:
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.read(12000).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _pixel_view(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Copy identity and live sensor fields. Leave absent fields out."""
    if not isinstance(payload, dict):
        return {}
    keep_top = (
        "ok", "version", "node_id", "role", "model", "sdk", "front_end",
        "hardware_tier", "clock", "coherence", "faults", "amp_fault",
        "baro_hpa", "heading_deg", "timestamp_utc",
    )
    view = {key: payload[key] for key in keep_top if key in payload}
    for key in ("sdr", "pipeline", "gps", "magnetometer", "accelerometer", "gyro"):
        if key in payload:
            view[key] = payload[key]
    return view


def _probe_pixel(settings: dict[str, Any]) -> dict[str, Any]:
    pixel = settings["pixel"]
    host = pixel["host"]
    tel_port = int(pixel["telemetry_port"])
    c2_port = int(pixel["c2_port"])
    rx_port = int(pixel["receiver_port"])
    telemetry = _http_json(f"http://{host}:{tel_port}/telemetry")
    health = _http_json(f"http://{host}:{tel_port}/health")
    c2 = _http_json(f"http://{host}:{c2_port}/api/v1/status")
    receiver = _http_json(f"http://{host}:{rx_port}/health")
    tel_json = telemetry.get("json") if isinstance(telemetry.get("json"), dict) else {}
    c2_json = c2.get("json") if isinstance(c2.get("json"), dict) else {}
    name = str(c2_json.get("model") or tel_json.get("node_id") or "pixel")
    return {
        "id": "pixel9",
        "name": name,
        "role": "dslv-zpdi",
        "host": host,
        "online": bool(telemetry.get("online") or c2.get("online") or health.get("online")),
        "ports": {
            "telemetry": tel_port,
            "c2": c2_port,
            "receiver": rx_port,
            "compute": int(pixel["compute_port"]),
        },
        "compute_port_open": _tcp_open(host, int(pixel["compute_port"])),
        "telemetry": _pixel_view(tel_json),
        "c2": _pixel_view(c2_json),
        "telemetry_health_online": bool(health.get("online")),
        "receiver_health_online": bool(receiver.get("online")),
        "receiver_health": _pixel_view(receiver.get("json") if isinstance(receiver.get("json"), dict) else None),
        "errors": [item["error"] for item in (telemetry, c2, receiver) if item.get("error")],
    }


def _probe_ps4(settings: dict[str, Any]) -> dict[str, Any]:
    ps4 = settings["ps4"]
    health = _http_json(f"http://{ps4['host']}:{ps4['port']}/health", timeout=2.0)
    body = health.get("json") if isinstance(health.get("json"), dict) else {}
    kept = {key: body[key] for key in ("status", "busy", "waiting") if key in body}
    return {
        "id": "ps4",
        "name": "PS4 Pro",
        "role": "inference",
        "host": ps4["host"],
        "port": ps4["port"],
        "ftp_port": ps4["ftp_port"],
        "online": bool(health.get("online")),
        "ftp_open": _tcp_open(ps4["host"], int(ps4["ftp_port"])),
        "health": kept,
        "error": health.get("error") or "",
    }


def _probe_router(settings: dict[str, Any], secrets: dict[str, str]) -> dict[str, Any]:
    global _ROUTER_SSH
    host = settings["router"]["host"]
    model = _http_json(f"http://{host}/api/router/model", timeout=2.0)
    model_name = ""
    if isinstance(model.get("json"), dict):
        model_name = str(model["json"].get("model") or "")
    ssh_open = _tcp_open(host, 22)
    if _ROUTER_SSH is None and ssh_open:
        attempt = _ssh(host, "root", secrets["ssh_password"], "uci get system.@system[0].hostname", timeout=8)
        _ROUTER_SSH = {
            "ok": bool(attempt.get("ok")),
            "auth_failed": bool(attempt.get("auth_failed")) or not attempt.get("ok"),
            "hostname": (attempt.get("output") or "").splitlines()[-1].strip() if attempt.get("ok") else "",
        }
    ssh_state = _ROUTER_SSH or {"ok": False, "auth_failed": False, "hostname": ""}
    return {
        "id": "router",
        "name": model_name or "travel-router",
        "role": "gateway",
        "host": host,
        "online": bool(model.get("online") or ssh_open),
        "http": bool(model.get("online")),
        "model": model_name,
        "ssh_port_open": ssh_open,
        "ssh": {
            "user": "root",
            "ok": bool(ssh_state.get("ok")),
            "auth_failed": bool(ssh_state.get("auth_failed")),
            "hostname": ssh_state.get("hostname") or "",
        },
    }


def _local_listeners() -> dict[int, str]:
    """Map a listening TCP port to the process name ``ss`` printed, when it printed one."""
    found: dict[int, str] = {}
    try:
        proc = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return found
    for line in (proc.stdout or "").splitlines():
        match = re.search(r":(\d+)\s", line)
        if not match:
            continue
        port = int(match.group(1))
        name = ""
        users = re.search(r'users:\(\("([^"]+)"', line)
        if users:
            name = users.group(1)
        found.setdefault(port, name)
    return found


def _probe_nuc(settings: dict[str, Any], cfg_data: dict[str, Any]) -> dict[str, Any]:
    host = settings["nucbox"]["host"]
    local = host in _local_ipv4s() or host in ("127.0.0.1", "localhost")
    hub_port = int((cfg_data.get("server") or {}).get("port") or 8787)
    voice_port = int((cfg_data.get("voice") or {}).get("port") or 8788)
    afterglow = int((cfg_data.get("server") or {}).get("afterglow_port") or 8000)
    names = {
        hub_port: "garlic-hub",
        voice_port: "nucbox-voice",
        afterglow: "afterglow",
    }
    listeners = _local_listeners() if local else {}
    services = []
    for port, process in sorted(listeners.items()):
        services.append({
            "name": names.get(port) or process or "tcp",
            "process": process,
            "port": port,
            "listening": True,
        })
    if not local:
        for port, name in ((hub_port, "garlic-hub"), (22, "ssh")):
            if _tcp_open(host, port):
                services.append({"name": name, "port": port, "listening": True})
    return {
        "id": "nucbox",
        "name": socket.gethostname() if local else "nucbox",
        "role": "control-plane",
        "host": host,
        "online": local or bool(services),
        "local": local,
        "sudo": True,
        "services": services,
    }


def probe_fleet(cfg: ConfigManager, *, refresh: bool = False) -> dict[str, Any]:
    now = time.time()
    cached = _CACHE.get("payload")
    if not refresh and isinstance(cached, dict) and now - float(_CACHE.get("at") or 0) < _CACHE_TTL_SEC:
        return dict(cached)
    settings = lan_settings(cfg.data)
    secrets = load_lan_secrets(cfg)
    jobs = (
        lambda: _probe_nuc(settings, cfg.data),
        lambda: _probe_pi(cfg, settings, secrets),
        lambda: _probe_pixel(settings),
        lambda: _probe_ps4(settings),
        lambda: _probe_router(settings, secrets),
    )
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        devices = [future.result() for future in [pool.submit(job) for job in jobs]]
    payload = {
        "checked_at": now,
        "password_configured": bool(secrets["ssh_password"]),
        "endpoints": endpoint_map(cfg.data),
        "devices": devices,
    }
    _CACHE["at"] = now
    _CACHE["payload"] = payload
    return payload


def pi5_action(cfg: ConfigManager, body: dict[str, Any]) -> dict[str, Any]:
    action = str(body.get("action") or "").strip().lower()
    settings = lan_settings(cfg.data)
    secrets = load_lan_secrets(cfg)
    host = settings["pi5"]["host"]
    user = secrets["ssh_user"]
    password = secrets["ssh_password"]
    if action == "hardware":
        result = _probe_pi(cfg, settings, secrets)
        return {"ok": bool(result.get("online")), "device": result}
    if action == "realscan":
        mode = str(body.get("mode") or "quick").strip().lower()
        if mode not in ("quick", "deep", "custom"):
            return {"ok": False, "error": "mode must be quick, deep, or custom"}
        cmd = _scanner_cmd(settings, f"--auto-scan {mode}")
        result = _ssh(host, user, password, cmd, timeout=120)
        result["action"] = "realscan"
        result["mode"] = mode
        result["note"] = "Dispatched to the running scanner GUI. This is the HackRF + Hailo pipeline, not the bridge demo sweep."
        return result
    if action == "doctor":
        result = _ssh(host, user, password, _scanner_cmd(settings, "--doctor-json"), timeout=40)
        result["action"] = "doctor"
        return result
    if action == "tune":
        try:
            mhz = float(body.get("mhz"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "mhz is required"}
        result = _ssh(host, user, password, _scanner_cmd(settings, f"--tune-freq {mhz}"), timeout=90)
        result["action"] = "tune"
        result["mhz"] = mhz
        return result
    return {"ok": False, "error": "action must be hardware, realscan, doctor, or tune"}


def exec_device(cfg: ConfigManager, body: dict[str, Any]) -> dict[str, Any]:
    device = str(body.get("device") or "").strip().lower()
    command = str(body.get("command") or "").strip()
    sudo = bool(body.get("sudo"))
    if not command:
        return {"ok": False, "error": "command is required"}
    refused = command_refused(command)
    if refused:
        return {"ok": False, "error": refused}
    settings = lan_settings(cfg.data)
    secrets = load_lan_secrets(cfg)
    if device == "nucbox":
        result = _run_local(command, sudo=sudo, password=secrets["ssh_password"], timeout=60)
        result["device"] = "nucbox"
        return result
    if device == "pi5":
        result = _ssh(
            settings["pi5"]["host"],
            secrets["ssh_user"],
            secrets["ssh_password"],
            command,
            sudo=sudo,
            timeout=60,
        )
        result["device"] = "pi5"
        return result
    if device == "pixel9":
        if sudo:
            return {"ok": False, "error": "Pixel 9 Pro has no SSH sudo channel. DSLV CLI is HTTP on the C2 port."}
        pixel = settings["pixel"]
        url = f"http://{pixel['host']}:{pixel['c2_port']}/cli/exec"
        data = json.dumps({"cmd": command}).encode()
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=20) as resp:
                raw = resp.read(200_000).decode("utf-8", errors="replace")
                status = getattr(resp, "status", 200)
        except Exception as exc:
            return {"ok": False, "device": "pixel9", "error": str(exc)}
        return {"ok": status < 400, "device": "pixel9", "status": status, "output": raw[:20000]}
    if device == "router":
        result = _ssh(
            settings["router"]["host"],
            "root",
            secrets["ssh_password"],
            command,
            sudo=sudo,
            timeout=30,
        )
        result["device"] = "router"
        if not result.get("ok"):
            result["error"] = result.get("error") or "Travel router SSH rejected the operator password for root."
        return result
    return {"ok": False, "error": "device must be pi5, nucbox, or pixel9"}


def public_fleet(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop any secret-shaped keys before a payload leaves the process."""
    banned = {"ssh_password", "password", "sshpw", "token"}

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items() if key not in banned}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return scrub(payload)


def _format_radio_status(device: dict[str, Any]) -> str:
    hack = device.get("hackrf") if isinstance(device.get("hackrf"), dict) else {}
    hailo = device.get("hailo") if isinstance(device.get("hailo"), dict) else {}
    picto = device.get("picto") if isinstance(device.get("picto"), dict) else {}
    bridge = picto.get("bridge") if isinstance(picto.get("bridge"), dict) else {}
    lines = [
        f"host {device.get('host')} ssh {'ok' if (device.get('ssh') or {}).get('ok') else 'failed'}",
    ]
    if hack.get("present"):
        identity = ["HackRF present"]
        if hack.get("board_id"):
            identity.append(str(hack["board_id"]))
        if hack.get("revision"):
            identity.append(f"rev {hack['revision']}")
        if hack.get("firmware"):
            identity.append(f"fw {hack['firmware']}")
        lines.append(" ".join(identity))
        if hack.get("serial"):
            lines.append(f"serial {hack['serial']} source {hack.get('source') or 'hackrf_info'}")
        if hack.get("part_id"):
            lines.append(f"part {hack['part_id']}")
        if hack.get("open_error"):
            lines.append(str(hack["open_error"]))
    elif device.get("ssh", {}).get("ok"):
        lines.append("hackrf_info did not find a HackRF")
    if hailo.get("present"):
        lines.append(
            f"{hailo.get('board') or 'Hailo'} {hailo.get('architecture') or ''} fw {hailo.get('firmware') or ''}".strip()
        )
    if bridge:
        lines.append(
            f"bridge sdr {bridge.get('active_sdr') or ''} gqrx {bridge.get('gqrx') or ''} "
            f"scanning {'yes' if bridge.get('scanning') else 'no'}"
        )
    ssh_error = (device.get("ssh") or {}).get("error")
    if ssh_error:
        lines.append(str(ssh_error))
    return "\n".join(line for line in lines if line.strip())


def _format_action_result(result: dict[str, Any]) -> str:
    if result.get("output"):
        head = result["output"]
    elif result.get("error"):
        head = str(result["error"])
    else:
        head = json.dumps({k: result.get(k) for k in ("ok", "exit_code", "action", "mode", "mhz") if k in result})
    note = result.get("note")
    if note:
        return f"{head}\n{note}"
    return str(head)


def model_hackrf(cfg: ConfigManager, args: dict[str, Any]) -> str:
    """Tool body for the local model. Returns live Pi output and never includes the SSH password."""
    action = str(args.get("action") or "status").strip().lower()
    if action == "status":
        result = pi5_action(cfg, {"action": "hardware"})
        device = result.get("device") if isinstance(result.get("device"), dict) else {}
        return _format_radio_status(device)
    if action == "tune":
        return _format_action_result(pi5_action(cfg, {"action": "tune", "mhz": args.get("mhz")}))
    if action in ("scan", "realscan"):
        return _format_action_result(pi5_action(cfg, {"action": "realscan", "mode": args.get("mode") or "quick"}))
    if action == "doctor":
        return _format_action_result(pi5_action(cfg, {"action": "doctor"}))
    if action == "command":
        command = str(args.get("command") or "").strip()
        refused = radio_command_refused(command)
        if refused:
            return refused
        try:
            timeout = float(args.get("timeout_sec") or 25)
        except (TypeError, ValueError):
            timeout = 25.0
        timeout = min(90.0, max(3.0, timeout))
        settings = lan_settings(cfg.data)
        secrets = load_lan_secrets(cfg)
        sudo = bool(args.get("sudo"))
        result = _ssh(
            settings["pi5"]["host"],
            secrets["ssh_user"],
            secrets["ssh_password"],
            command,
            sudo=sudo,
            timeout=timeout,
        )
        output = str(result.get("output") or result.get("error") or "")
        return f"[exit_code={result.get('exit_code')}]\n{output}".strip()
    return "action must be status, tune, scan, doctor, or command"
