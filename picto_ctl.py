#!/usr/bin/env python3
"""picto_ctl.py — LAN control client for the Picto-Sight H8 bridge (port 8765).

Stdlib-only WebSocket client. Talks JSON text frames to pi_remote_bridge.py.

Usage:
  python3 picto_ctl.py status                 # one telemetry snapshot
  python3 picto_ctl.py watch [SECONDS]        # stream telemetry frames
  python3 picto_ctl.py scan start|stop
  python3 picto_ctl.py tune 146520000 [FM]    # Hz + optional mode
  python3 picto_ctl.py preset CB19            # see: presets
  python3 picto_ctl.py presets                # list preset IDs
  python3 picto_ctl.py sdr PLUTO|HACKRF|AUTO  # AUTO needs repo bridge build
  python3 picto_ctl.py reset
  python3 picto_ctl.py realscan quick|deep|custom   # REAL HackRF+Hailo scan via GUI IPC (SSH)
  python3 picto_ctl.py tunegqrx 146.52             # live gqrx tune/launch in MHz (SSH)
  python3 picto_ctl.py cli <args...>               # raw smart_scanner_cli.py passthrough (SSH)
  python3 picto_ctl.py send '<json>'          # raw op, e.g. '{"op":"STOP_SCAN"}'

Env: PICTO_HOST (default 192.168.8.186), PICTO_PORT (default 8765),
     PICTO_TOKEN (bridge auth token; stock bridge default is 'pictosight').
SSH-backed commands (realscan / tunegqrx / cli) use:
     PICTO_SSH_USER (default dynogator), PICTO_SSH_PASS (SSH password),
     PICTO_SSH_HOST (default = PICTO_HOST).
They run smart_scanner_cli.py inside the project venv on the Pi. Note: bridge
`scan start` is only the bridge's built-in demo sweep — `realscan` is the real
HackRF + Hailo-8 pipeline via the running GUI's single-instance IPC. `tunegqrx`
is the live-receiver path (GqrxController.tune_and_launch); plain `tune` only
updates bridge JSON state while gqrx is STANDBY.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import time

HOST = os.environ.get("PICTO_HOST", "192.168.8.186")
PORT = int(os.environ.get("PICTO_PORT", "8765"))
TOKEN = os.environ.get("PICTO_TOKEN", "pictosight")
PATH = "/telemetry"

def _ssh_password() -> str:
    env = os.environ.get("PICTO_SSH_PASS", "")
    if env:
        return env
    path = os.path.expanduser("~/.config/garlic-hub/lan-secrets.toml")
    try:
        import tomllib
        with open(path, "rb") as handle:
            raw = tomllib.load(handle)
        return str((raw or {}).get("ssh_password") or "")
    except (OSError, ValueError):
        return ""


SSH_USER = os.environ.get("PICTO_SSH_USER", "dynogator")
SSH_PASS = _ssh_password()
SSH_HOST = os.environ.get("PICTO_SSH_HOST", HOST)
PI_DIR = "/home/dynogator/ai-rf-smart-scanner"
PI_VENV_PY = f"{PI_DIR}/.venv/bin/python"
PI_CLI = f"{PI_DIR}/smart_scanner_cli.py"

PRESETS = {
    "CB19": (27_185_000, "AM"), "Fire": (154_280_000, "FM"),
    "Sheriff": (155_475_000, "FM"), "SAR": (155_160_000, "FM"),
    "Rail": (160_110_000, "FM"), "+1V6": (146_520_000, "FM"),
    "Ch25 TV": (539_000_000, "RAW"), "NOAA": (162_550_000, "WFM"),
    "Vault101": (101_300_000, "WFM"), "Conelrad": (1_240_000, "AM"),
    "Enclave": (145_800_000, "FM"),
}

STATUS_KEYS = ("nodeIp", "freqHz", "mode", "scanning", "stage", "demod", "gqrx",
               "activeSdr", "serial", "plutoOnline", "hackrfOnline", "hailoLoad",
               "hailoTemp", "hailoTops", "dbfs", "elapsedSec", "grid", "locality")


class BridgeClient:
    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 8.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET {PATH} HTTP/1.1\r\nHost: {host}:{port}\r\n"
               "Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("handshake failed: connection closed")
            head += chunk
        head, _, self._buf = head.partition(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0].decode(errors="replace")
        if "101" not in status:
            raise ConnectionError(f"handshake failed: {status}")

    def _exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def recv(self, timeout: float = 8.0) -> dict:
        self.sock.settimeout(timeout)
        hdr = self._exact(2)
        ln = hdr[1] & 0x7F
        if ln == 126:
            ln = struct.unpack(">H", self._exact(2))[0]
        elif ln == 127:
            ln = struct.unpack(">Q", self._exact(8))[0]
        return json.loads(self._exact(ln).decode(errors="replace"))

    def send(self, obj: dict) -> None:
        data = json.dumps(obj).encode()
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        n = len(data)
        if n < 126:
            hdr = struct.pack("!BB", 0x81, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x81, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x81, 0x80 | 127, n)
        self.sock.sendall(hdr + mask + masked)

    def command(self, op: str, **kw) -> None:
        self.send({"op": "AUTH", "token": TOKEN})
        self.send({"op": op, **kw})

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def ssh_cli(args: list[str], timeout: float = 120.0) -> int:
    """Run smart_scanner_cli.py on the Pi over SSH (real pipeline / live gqrx)."""
    import subprocess

    remote = f"{PI_VENV_PY} {PI_CLI}"
    target = f"{SSH_USER}@{SSH_HOST}"
    if SSH_PASS:
        cmd = ["sshpass", "-p", SSH_PASS, "ssh", "-o", "StrictHostKeyChecking=no",
               "-o", "BatchMode=no", target, remote]
    else:
        cmd = ["ssh", "-o", "StrictHostKeyChecking=no", target, remote]
    cmd += [str(a) for a in args]
    try:
        return subprocess.call(cmd, timeout=timeout)
    except FileNotFoundError as e:
        print(f"missing executable: {e.filename} (install sshpass or set up SSH keys)")
        return 127
    except subprocess.TimeoutExpired:
        print(f"ssh timed out after {timeout:.0f}s")
        return 124


def fmt_status(d: dict) -> str:
    lines = [f"{k}: {d.get(k)}" for k in STATUS_KEYS if k in d]
    for dev in d.get("sdrDevices") or []:
        flag = "ONLINE " if dev.get("online") else "offline"
        lines.append(f"  sdr[{dev.get('id')}]: {flag} {dev.get('serial', dev.get('uri', ''))}")
    for extra in ("signals", "decodes", "contacts"):
        if isinstance(d.get(extra), list):
            lines.append(f"{extra}: {len(d[extra])} entries")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[1], argv[2:]

    if cmd == "presets":
        for pid, (hz, mode) in PRESETS.items():
            print(f"{pid:10s} {hz/1e6:>10.3f} MHz  {mode}")
        return 0

    if cmd == "realscan":
        mode = rest[0].lower() if rest else "quick"
        if mode not in ("quick", "deep", "custom"):
            print("usage: realscan quick|deep|custom")
            return 2
        print(f"triggering real HackRF+Hailo scan ({mode}) via GUI single-instance IPC ...")
        return ssh_cli(["--auto-scan", mode])

    if cmd in ("tunegqrx", "tune-live"):
        if not rest:
            print("usage: tunegqrx <MHz>   (launches/tunes live gqrx receiver)")
            return 2
        return ssh_cli(["--tune-freq", str(float(rest[0]))], timeout=180.0)

    if cmd == "cli":
        if not rest:
            print("usage: cli <smart_scanner_cli args...>  e.g. cli --list-profiles | cli --doctor-json")
            return 2
        return ssh_cli(rest, timeout=300.0)

    client = BridgeClient()
    try:
        if cmd == "status":
            print(fmt_status(client.recv()))
        elif cmd == "watch":
            seconds = float(rest[0]) if rest else 0.0
            end = time.time() + seconds if seconds else None
            n = 0
            while end is None or time.time() < end:
                print(json.dumps(client.recv(timeout=10)))
                n += 1
                if rest and n >= 1 and seconds == 0.0:
                    break
        elif cmd == "scan":
            action = rest[0].lower() if rest else ""
            if action == "start":
                client.command("START_SCAN")
            elif action == "stop":
                client.command("STOP_SCAN")
            else:
                print("usage: scan start|stop")
                return 2
            print(fmt_status(client.recv()))
        elif cmd == "tune":
            hz = int(float(rest[0]))
            mode = rest[1].upper() if len(rest) > 1 else None
            client.command("TUNE", hz=hz, **({"mode": mode} if mode else {}))
            print(fmt_status(client.recv()))
        elif cmd == "preset":
            pid = " ".join(rest)
            known = PRESETS.get(pid)
            if not known:
                print(f"unknown preset '{pid}' — see: presets")
                return 2
            client.command("PRESET", id=pid)
            print(fmt_status(client.recv()))
        elif cmd == "sdr":
            client.command("SELECT_SDR", sdr=rest[0].upper())
            print(fmt_status(client.recv()))
        elif cmd == "reset":
            client.command("RESET_SDR")
            print(fmt_status(client.recv()))
        elif cmd == "send":
            client.send(json.loads(rest[0]))
            print(json.dumps(client.recv()))
        else:
            print(f"unknown command '{cmd}' — see: --help")
            return 2
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
