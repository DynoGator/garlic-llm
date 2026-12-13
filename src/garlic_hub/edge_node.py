"""Read-only status for the Raspberry Pi 5 edge node on the travel LAN.

The Pi runs the Picto-Sight deck (Hailo-8 advertisement + HackRF / LibreSDR
bridge) at ``http://<host>:8765``. This module checks that the deck is up and
reads one telemetry frame. It does not send tune, scan, or SDR-select commands.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
from typing import Any

# The Picto-Sight bridge returns this serial when hackrf_info and sysfs both fail.
HACKRF_SERIAL_SENTINEL = "0000000000000000010961dc2a7c5f4f"
_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_CACHE_TTL_SEC = 8.0


def edge_settings(cfg_data: dict[str, Any]) -> dict[str, Any]:
    raw = ((cfg_data.get("edge") or {}).get("pi5") or {})
    enabled = bool(raw.get("enabled", True))
    if os.environ.get("GARLIC_EDGE_PI5", "").strip().lower() in ("0", "off", "false"):
        enabled = False
    host = os.environ.get("GARLIC_EDGE_PI5_HOST") or str(raw.get("host") or "192.168.8.186")
    port = int(os.environ.get("GARLIC_EDGE_PI5_PORT") or raw.get("port") or 8765)
    name = str(raw.get("name") or "raspberrypi")
    return {
        "enabled": enabled,
        "host": host.strip(),
        "port": port,
        "name": name,
        "role": "pi5-hailo8-hackrf",
        "deck_url": f"http://{host.strip()}:{port}/",
    }


def summarize_telemetry(frame: dict[str, Any] | None) -> dict[str, Any]:
    """Keep identity fields. Drop spectrum, signals, and decode payloads."""
    if not isinstance(frame, dict):
        return {}
    serial = str(frame.get("sdrSerial") or frame.get("serial") or "")
    verified = bool(serial) and serial != HACKRF_SERIAL_SENTINEL
    return {
        "active_sdr": frame.get("activeSdr") or "",
        "sdr_model": frame.get("sdrModel") or "",
        "hackrf_reported": bool(frame.get("hackrfOnline")),
        "hackrf_serial_tail": serial[-8:] if verified else "",
        "hackrf_serial_verified": verified,
        "pluto_online": bool(frame.get("plutoOnline")),
        "hailo_advertised_tops": frame.get("hailoTops"),
        "gqrx": frame.get("gqrx") or "",
        "node_ip": frame.get("nodeIp") or "",
        "scanning": bool(frame.get("scanning")),
    }


def _recv_exact(sock: socket.socket, n: int, buf: bytearray) -> bytes | None:
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _read_ws_text(sock: socket.socket, initial: bytes) -> str | None:
    buf = bytearray(initial)
    while True:
        hdr = _recv_exact(sock, 2, buf)
        if hdr is None:
            return None
        opcode = hdr[0] & 0x0F
        masked = hdr[1] & 0x80
        length = hdr[1] & 0x7F
        if length == 126:
            ext = _recv_exact(sock, 2, buf)
            if ext is None:
                return None
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            return None
        mask = _recv_exact(sock, 4, buf) if masked else b""
        if mask is None:
            return None
        payload = _recv_exact(sock, length, buf) or b""
        if masked and mask:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        if opcode == 0x8:
            return None
        if opcode == 0x9:
            sock.sendall(bytes([0x8A, len(payload)]) + payload)
            continue
        if opcode == 0x1:
            return payload.decode("utf-8", errors="replace")


def read_bridge_telemetry(host: str, port: int, timeout: float = 1.6) -> dict[str, Any] | None:
    """Open ``/telemetry`` and return the first JSON text frame. Sends no commands."""
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET /telemetry HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock = socket.create_connection((host, port), timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(request.encode())
        blob = bytearray()
        while b"\r\n\r\n" not in blob and len(blob) < 8192:
            chunk = sock.recv(1024)
            if not chunk:
                return None
            blob.extend(chunk)
        head, _, rest = bytes(blob).partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            return None
        accept = base64.b64encode(hashlib.sha1((key + _WS_MAGIC).encode()).digest()).decode()
        if accept.encode() not in head:
            return None
        text = _read_ws_text(sock, rest)
        if not text:
            return None
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    finally:
        sock.close()


def probe_http_deck(host: str, port: int, timeout: float = 1.4) -> bool:
    request = f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
    sock = socket.create_connection((host, port), timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(request.encode())
        blob = bytearray()
        while len(blob) < 4096:
            chunk = sock.recv(1024)
            if not chunk:
                break
            blob.extend(chunk)
        text = blob.decode("utf-8", errors="replace")
        return "PICTO-SIGHT" in text.upper() and " 200 " in text.split("\r\n", 1)[0]
    finally:
        sock.close()


def probe_pi5_edge(cfg_data: dict[str, Any], *, use_cache: bool = True) -> dict[str, Any]:
    settings = edge_settings(cfg_data)
    now = time.time()
    if use_cache and _CACHE["payload"] is not None and now - float(_CACHE["at"]) < _CACHE_TTL_SEC:
        cached = _CACHE["payload"]
        if cached.get("host") == settings["host"] and cached.get("port") == settings["port"]:
            return dict(cached)
    result: dict[str, Any] = {
        **settings,
        "online": False,
        "bridge_http": False,
        "telemetry": {},
        "error": "",
        "checked_at": now,
    }
    if not settings["enabled"]:
        result["error"] = "disabled"
        return result
    errors: list[str] = []
    try:
        result["bridge_http"] = probe_http_deck(settings["host"], settings["port"])
    except OSError as exc:
        errors.append(str(exc))
    try:
        frame = read_bridge_telemetry(settings["host"], settings["port"])
        result["telemetry"] = summarize_telemetry(frame)
    except OSError as exc:
        errors.append(str(exc))
    except (json.JSONDecodeError, ValueError) as exc:
        errors.append(f"telemetry parse: {exc}")
    result["online"] = bool(result["bridge_http"] or result["telemetry"])
    if errors and not result["online"]:
        result["error"] = errors[0]
    elif not result["online"]:
        result["error"] = "bridge did not answer"
    if use_cache:
        _CACHE["at"] = now
        _CACHE["payload"] = dict(result)
    return result
