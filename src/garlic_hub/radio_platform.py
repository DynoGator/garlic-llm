"""Cross-platform Picto-Sight radio probe.

Reports only what sysfs, hackrf_info, iio_info, or a short TCP check actually
saw. HackRF One, the AD9363-rev5 / LibreSDR / Pluto profile, the Leo Bodnar
LBE-1421 GPSDO, and DSLV-ZPDI are portable. Hailo-8 stays on the Raspberry Pi.

This module does not import Picto-Sight (PyQt, NumPy, Hailo) and does not
tune, scan, or transmit. The Pluto dataclass defaults in picto-sight
(serial JZVM5MFLOSD7WTN6, firmware tezuka-v0.3.12) are never filled in here.
"""
from __future__ import annotations

import re
import subprocess
import time
from typing import Any

from .config import ConfigManager
from .lan_fleet import (
    _ssh,
    command_refused,
    lan_settings,
    load_lan_secrets,
    parse_hackrf_info,
    parse_hailo_identify,
)

HACKRF_USB = ("1d50", "6089")
PLUTO_USB = {("0456", "b673"), ("0456", "b674")}
UBLOX_VID = "1546"
# Flipper Zero family on this bench enumerates as 0483:5740. It is not a GPSDO.
FLIPPER_USB = ("0483", "5740")
BODNAR_TOKENS = ("bodnar", "lbe-1421", "lbe1421", "gpsdo")
SOFTWARE_PROFILE_AD9363 = "AD9363-rev5"
PLUTO_TCP = ("192.168.2.1", 30431)
HAILO_PI_ONLY = "Hailo-8 stays on the Raspberry Pi 5"

# id, picto module or None, hardware key or None, binary or None, hailo-only
_FEATURES: tuple[tuple[str, str | None, str | None, str | None, bool], ...] = (
    ("hackrf_sweep", "core/hackrf_engine.py", "hackrf", "hackrf_sweep", False),
    ("hackrf_iq", "core/hackrf_engine.py", "hackrf", "hackrf_transfer", False),
    ("ad9363_iq", "core/pluto_engine.py", "ad9363", "iio_info", False),
    ("sdr_arbiter", "core/sdr_arbiter.py", None, None, False),
    ("gqrx", "core/gqrx_controller.py", None, "gqrx", False),
    ("demod", "core/demod_engine.py", None, None, False),
    ("adsb", "core/adsb_receiver.py", None, None, False),
    ("tv_demod", "core/tv_demodulator.py", None, None, False),
    ("gps_ublox", "core/gps_engine.py", "ublox", None, False),
    ("lbe1421", None, "bodnar", None, False),
    ("dslv_zpdi", None, None, None, False),
    ("hailo_pictogram", "core/hailo_pictogram.py", "hailo", "hailortcli", True),
    ("pictogram_engine", "core/pictogram_engine.py", "hailo", None, True),
    ("bandplans", "core/bandplans.py", None, None, False),
    ("scanner_pipeline", "core/scanner_pipeline.py", None, None, False),
    ("profile_organizer", "core/profile_organizer.py", None, None, False),
)

_REV_RE = re.compile(r"rev(?:ision)?[.\s]*([0-9]+)", re.IGNORECASE)
_CACHE: dict[str, Any] = {"key": None, "at": 0.0, "payload": None}
_CACHE_TTL_SEC = 8.0

PROBE_SCRIPT = r"""
echo ---HOST---
uname -m
printf 'MODEL=%s\n' "$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || true)"
printf 'HOSTNAME=%s\n' "$(hostname)"
echo ---USB---
for d in /sys/bus/usb/devices/[0-9]*; do
  [ -f "$d/idVendor" ] || continue
  printf '%s:%s|%s|%s|%s\n' "$(cat "$d/idVendor")" "$(cat "$d/idProduct")" "$(tr -d '\0' < "$d/manufacturer" 2>/dev/null || true)" "$(tr -d '\0' < "$d/product" 2>/dev/null || true)" "$(tr -d '\0' < "$d/serial" 2>/dev/null || true)"
done
echo ---DEV---
printf 'hailo0=%s\n' "$([ -e /dev/hailo0 ] && echo yes || echo no)"
printf 'pps0=%s\n' "$([ -e /dev/pps0 ] && echo yes || echo no)"
printf 'gpsd=%s\n' "$(systemctl is-active gpsd 2>/dev/null || echo inactive)"
ls -1 /dev/ttyACM* 2>/dev/null || true
ls -1 /dev/iio:device* 2>/dev/null || true
echo ---BINS---
for b in hackrf_info hackrf_sweep hackrf_transfer iio_info hailortcli gqrx; do
  command -v "$b" 2>/dev/null || echo "missing:$b"
done
echo ---HACKRF---
hackrf_info 2>&1 || true
echo ---IIO---
timeout 4 iio_info -s 2>&1 || true
echo ---PLUTO---
python3 -c 'import socket;s=socket.socket();s.settimeout(0.3);print("open" if s.connect_ex(("192.168.2.1",30431))==0 else "closed")'
echo ---HAILO---
if [ -e /dev/hailo0 ] && tr -d '\0' < /proc/device-tree/model 2>/dev/null | grep -qi 'raspberry pi'; then
  hailortcli fw-control identify 2>&1 || true
else
  echo pi-only
fi
echo ---PICTO---
for root in "$HOME/picto-sight-h8" /opt/picto-sight-h8 "$HOME/ai-rf-smart-scanner"; do
  [ -d "$root" ] || continue
  echo "ROOT:$root"
  echo "COMMIT:$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo none)"
  for rel in core/hackrf_engine.py core/pluto_engine.py core/sdr_arbiter.py core/gqrx_controller.py core/demod_engine.py core/adsb_receiver.py core/tv_demodulator.py core/gps_engine.py core/hailo_pictogram.py core/bandplans.py core/scanner_pipeline.py core/pictogram_engine.py core/profile_organizer.py; do
    [ -f "$root/$rel" ] && echo "FILE:$rel"
  done
done
[ -x /usr/bin/picto-sight ] && echo BIN:/usr/bin/picto-sight
echo ---DSLV---
if [ -d "$HOME/dslv-zpdi" ]; then echo "ROOT:$HOME/dslv-zpdi"; fi
if [ -f "$HOME/dslv-zpdi/src/dslv_zpdi/layer1_ingestion/timing/lbe1421.py" ]; then echo FILE:lbe1421.py; fi
"""


def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("---") and stripped.endswith("---") and len(stripped) > 6:
            current = stripped.strip("-")
            sections[current] = []
            continue
        if current:
            sections[current].append(line)
    return {key: "\n".join(lines) for key, lines in sections.items()}


def parse_usb_lines(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.replace("\x00", "").strip()
        if "|" not in line or ":" not in line.split("|", 1)[0]:
            continue
        vidpid, rest = line.split("|", 1)
        if ":" not in vidpid:
            continue
        vid, pid = (part.strip().lower() for part in vidpid.split(":", 1))
        parts = [part.strip() for part in rest.split("|")]
        while len(parts) < 3:
            parts.append("")
        rows.append({
            "vid": vid,
            "pid": pid,
            "manufacturer": parts[0],
            "product": parts[1],
            "serial": parts[2],
        })
    return rows


def _blob(row: dict[str, str]) -> str:
    return f"{row.get('manufacturer', '')} {row.get('product', '')}".lower()


def _is_bodnar_text(row: dict[str, str]) -> bool:
    blob = _blob(row)
    return any(token in blob for token in BODNAR_TOKENS)


def classify_usb(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {"hackrf": [], "ad9363": [], "ublox": [], "bodnar": []}
    for row in rows:
        ident = (row["vid"], row["pid"])
        blob = _blob(row)
        if ident == HACKRF_USB:
            grouped["hackrf"].append(row)
            continue
        if ident in PLUTO_USB or any(token in blob for token in ("ad9363", "ad9361", "plutosdr", "pluto", "libresdr", "adalm-pluto")):
            grouped["ad9363"].append(row)
            continue
        if row["vid"] == UBLOX_VID:
            grouped["ublox"].append(row)
            continue
        if ident == FLIPPER_USB:
            continue
        if _is_bodnar_text(row):
            grouped["bodnar"].append(row)
    return grouped


def _chip_family(text: str) -> str | None:
    low = text.lower()
    if "ad9363" in low:
        return "AD9363"
    if "ad9361" in low:
        return "AD9361"
    if any(token in low for token in ("plutosdr", "pluto", "libresdr", "0456:b673", "0456:b674")):
        return "AD936x"
    return None


def _measured_revision(text: str) -> str | None:
    match = _REV_RE.search(text)
    if not match:
        return None
    return match.group(1)


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.replace("\x00", "").strip()
    return out


def _bins(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("missing:"):
            found[line.split(":", 1)[1].strip()] = ""
            continue
        name = line.rsplit("/", 1)[-1]
        found[name] = line
    return found


def _parse_host_section(text: str) -> dict[str, Any]:
    arch = ""
    model = ""
    hostname = ""
    for line in text.splitlines():
        line = line.replace("\x00", "").strip()
        if not line:
            continue
        if line.startswith("MODEL="):
            model = line.split("=", 1)[1].strip()
        elif line.startswith("HOSTNAME="):
            hostname = line.split("=", 1)[1].strip()
        elif not arch:
            arch = line
    return {
        "arch": arch,
        "model": model or None,
        "hostname": hostname or None,
        "is_raspberry_pi": "raspberry pi" in model.lower(),
    }


def _picto_view(text: str) -> dict[str, Any]:
    roots: list[dict[str, str]] = []
    files: set[str] = set()
    binary = None
    current: dict[str, str] | None = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("ROOT:"):
            current = {"path": line.split(":", 1)[1].strip(), "commit": ""}
            roots.append(current)
        elif line.startswith("COMMIT:") and current is not None:
            current["commit"] = line.split(":", 1)[1].strip()
        elif line.startswith("FILE:"):
            files.add(line.split(":", 1)[1].strip())
        elif line.startswith("BIN:"):
            binary = line.split(":", 1)[1].strip()
    return {"roots": roots, "files": files, "binary": binary}


def _dslv_view(text: str) -> dict[str, Any]:
    root = None
    lbe = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("ROOT:"):
            root = line.split(":", 1)[1].strip()
        elif line == "FILE:lbe1421.py":
            lbe = True
    return {"root": root, "lbe1421_source": lbe}


def assemble_host(sections: dict[str, str], *, host_id: str, address: str | None) -> dict[str, Any]:
    """Build one host report from probe sections. Absent hardware stays absent."""
    identity = _parse_host_section(sections.get("HOST", ""))
    usb = classify_usb(parse_usb_lines(sections.get("USB", "")))
    dev = _kv(sections.get("DEV", ""))
    bins = _bins(sections.get("BINS", ""))
    hack_info = parse_hackrf_info(sections.get("HACKRF", ""))
    iio_text = sections.get("IIO", "")
    pluto_open = "open" in sections.get("PLUTO", "").lower() and "closed" not in sections.get("PLUTO", "").lower()
    picto = _picto_view(sections.get("PICTO", ""))
    dslv = _dslv_view(sections.get("DSLV", ""))
    hailo_text = sections.get("HAILO", "")
    hailo_info = parse_hailo_identify(hailo_text)
    is_pi = bool(identity["is_raspberry_pi"])
    hailo_node = dev.get("hailo0") == "yes"
    pps = dev.get("pps0") == "yes"

    hack_row = usb["hackrf"][0] if usb["hackrf"] else {}
    hack_present = bool(usb["hackrf"]) or bool(hack_info.get("present"))
    hackrf: dict[str, Any] = {"present": hack_present, "usb": "1d50:6089" if usb["hackrf"] else None}
    for key in ("board_id", "firmware", "revision", "part_id", "open_error"):
        if hack_info.get(key):
            hackrf[key] = hack_info[key]
    serial = hack_info.get("serial") or hack_row.get("serial") or None
    if serial:
        hackrf["serial"] = serial
        hackrf["serial_source"] = "hackrf_info" if hack_info.get("serial") else "sysfs"

    ad_text = " ".join(filter(None, [iio_text, " ".join(_blob(row) for row in usb["ad9363"])]))
    chip = _chip_family(ad_text)
    ad_present = bool(usb["ad9363"]) or chip is not None or pluto_open
    transport = None
    if usb["ad9363"]:
        transport = "usb"
    elif pluto_open:
        transport = "network"
    product = usb["ad9363"][0]["product"] if usb["ad9363"] else ""
    revision_src = product if product else ""
    if chip and iio_text:
        revision_src = f"{revision_src}\n{iio_text}"
    ad9363 = {
        "present": ad_present,
        "software_profile": SOFTWARE_PROFILE_AD9363,
        "chip_family": chip if ad_present else None,
        "model": product or None,
        "revision": _measured_revision(revision_src) if ad_present else None,
        "transport": transport if ad_present else None,
        "network": f"{PLUTO_TCP[0]}:{PLUTO_TCP[1]}" if pluto_open else None,
        "usb": f"{usb['ad9363'][0]['vid']}:{usb['ad9363'][0]['pid']}" if usb["ad9363"] else None,
    }
    iio_serial = None
    serial_match = re.search(r"serial[=:\s]+([A-Za-z0-9]+)", iio_text, re.IGNORECASE)
    if serial_match and ad_present:
        iio_serial = serial_match.group(1)
        ad9363["serial"] = iio_serial

    ublox_row = usb["ublox"][0] if usb["ublox"] else {}
    ublox = {
        "present": bool(usb["ublox"]),
        "product": ublox_row.get("product") or None,
        "usb": f"{ublox_row['vid']}:{ublox_row['pid']}" if ublox_row else None,
        "gpsd": dev.get("gpsd") or None,
    }

    bodnar_row = usb["bodnar"][0] if usb["bodnar"] else {}
    leo = {
        "present": bool(usb["bodnar"]),
        "product": bodnar_row.get("product") or None,
        "manufacturer": bodnar_row.get("manufacturer") or None,
        "pps_present": pps,
        "lock": None,
        "lock_note": "not measured; the NMEA port is not opened by this probe",
        "serial_ports": [
            line.strip() for line in sections.get("DEV", "").splitlines() if "ttyACM" in line
        ],
    }

    if is_pi and hailo_node:
        hailo: dict[str, Any] = {
            "role": "pi-only",
            "present": True,
            "device": "/dev/hailo0",
        }
        if hailo_info.get("present"):
            for key in ("board", "architecture", "firmware", "control_protocol"):
                if hailo_info.get(key):
                    hailo[key] = hailo_info[key]
        hailo["ready"] = bool(hailo_info.get("present") or bins.get("hailortcli"))
        if not hailo["ready"]:
            hailo["reason"] = "Hailo-8 device node is present and hailortcli did not identify it"
    else:
        hailo = {
            "role": "pi-only",
            "present": False,
            "ready": False,
            "reason": HAILO_PI_ONLY,
        }
        if hailo_node and not is_pi:
            hailo["device_node_ignored"] = "/dev/hailo0"

    hardware = {
        "hackrf": hack_present,
        "ad9363": ad_present,
        "ublox": bool(usb["ublox"]),
        "bodnar": bool(usb["bodnar"]),
        "hailo": bool(hailo.get("present")),
    }
    files = picto["files"]
    features = []
    for feature_id, module, hardware_key, binary, hailo_only in _FEATURES:
        if feature_id == "lbe1421":
            code_present = bool(dslv["lbe1421_source"])
        elif feature_id == "dslv_zpdi":
            code_present = bool(dslv["root"])
        else:
            code_present = bool(module and module in files)
        binary_present = True if not binary else bool(bins.get(binary))
        if hailo_only and not is_pi:
            features.append({
                "id": feature_id,
                "portable": False,
                "code_present": code_present,
                "runnable": False,
                "ready": False,
                "reason": HAILO_PI_ONLY,
            })
            continue
        reason = None
        if not code_present:
            reason = "source is not on this host"
        elif binary and not binary_present:
            reason = f"{binary} is not installed"
        elif hardware_key and not hardware.get(hardware_key):
            reason = _missing_hardware_reason(hardware_key)
        runnable = code_present and binary_present and not (hailo_only and not is_pi)
        ready = runnable and (hardware_key is None or bool(hardware.get(hardware_key)))
        if ready:
            reason = None
        features.append({
            "id": feature_id,
            "portable": not hailo_only,
            "code_present": code_present,
            "runnable": runnable,
            "ready": ready,
            "reason": reason,
        })

    picto_root = picto["roots"][0]["path"] if picto["roots"] else None
    return {
        "id": host_id,
        "address": address,
        "online": True,
        "hostname": identity["hostname"],
        "arch": identity["arch"],
        "model": identity["model"],
        "is_raspberry_pi": is_pi,
        "imports_picto": False,
        "picto_root": picto_root,
        "picto_commit": picto["roots"][0].get("commit") if picto["roots"] else None,
        "picto_roots": picto["roots"],
        "picto_binary": picto["binary"],
        "dslv_root": dslv["root"],
        "dslv_lbe1421_source": dslv["lbe1421_source"],
        "hackrf": hackrf,
        "ad9363": ad9363,
        "leo_bodnar_lbe1421": leo,
        "gps_ublox": ublox,
        "hailo8": hailo,
        "features": features,
    }


def _missing_hardware_reason(key: str) -> str:
    return {
        "hackrf": "HackRF One is not attached",
        "ad9363": "no AD936x / LibreSDR / Pluto is attached",
        "ublox": "no u-blox receiver is attached",
        "bodnar": "Leo Bodnar LBE-1421 is not attached",
        "hailo": "Hailo-8 device node /dev/hailo0 was not found",
    }.get(key, "device is not attached")


def format_platform(report: dict[str, Any]) -> str:
    lines: list[str] = []
    note = report.get("note")
    if note:
        lines.append(str(note))
    pixel = report.get("dslv_pixel")
    if isinstance(pixel, dict) and pixel.get("telemetry"):
        lines.append(f"dslv pixel telemetry configured {pixel['telemetry']}")
    for host in report.get("hosts") or []:
        if not isinstance(host, dict):
            continue
        if not host.get("online"):
            lines.append(f"{host.get('id')} {host.get('address') or ''} offline {host.get('error') or ''}".strip())
            continue
        pi = "raspberry-pi" if host.get("is_raspberry_pi") else host.get("arch") or ""
        lines.append(
            f"{host.get('id')} {host.get('hostname') or ''} {host.get('address') or ''} {pi}".strip()
        )
        hack = host.get("hackrf") if isinstance(host.get("hackrf"), dict) else {}
        if hack.get("present"):
            bits = ["HackRF One"]
            if hack.get("board_id"):
                bits.append(str(hack["board_id"]))
            if hack.get("revision"):
                bits.append(f"rev {hack['revision']}")
            if hack.get("firmware"):
                bits.append(f"fw {hack['firmware']}")
            lines.append("  " + " ".join(bits))
            if hack.get("serial"):
                lines.append(f"  serial {hack['serial']} source {hack.get('serial_source') or 'hackrf_info'}")
            if hack.get("open_error"):
                lines.append(f"  {hack['open_error']}")
        else:
            lines.append("  HackRF One not attached")
        ad = host.get("ad9363") if isinstance(host.get("ad9363"), dict) else {}
        if ad.get("present"):
            lines.append(
                "  AD936x present"
                + (f" chip {ad['chip_family']}" if ad.get("chip_family") else "")
                + (f" model {ad['model']}" if ad.get("model") else "")
                + (f" rev {ad['revision']}" if ad.get("revision") else "")
                + (f" via {ad['transport']}" if ad.get("transport") else "")
            )
        else:
            lines.append(f"  {SOFTWARE_PROFILE_AD9363} profile, no AD936x attached")
        leo = host.get("leo_bodnar_lbe1421") if isinstance(host.get("leo_bodnar_lbe1421"), dict) else {}
        if leo.get("present"):
            lines.append(
                f"  Leo Bodnar {leo.get('product') or 'LBE-1421'} pps={'yes' if leo.get('pps_present') else 'no'} lock=not measured"
            )
        else:
            lines.append(f"  Leo Bodnar LBE-1421 not attached pps={'yes' if leo.get('pps_present') else 'no'}")
        ublox = host.get("gps_ublox") if isinstance(host.get("gps_ublox"), dict) else {}
        if ublox.get("present"):
            lines.append(f"  u-blox {ublox.get('product') or ''} {ublox.get('usb') or ''}".rstrip())
        hailo = host.get("hailo8") if isinstance(host.get("hailo8"), dict) else {}
        if hailo.get("present"):
            lines.append(
                f"  Hailo-8 {hailo.get('board') or ''} {hailo.get('architecture') or ''} fw {hailo.get('firmware') or ''}".rstrip()
            )
        else:
            lines.append(f"  Hailo-8 pi-only {hailo.get('reason') or HAILO_PI_ONLY}")
        if host.get("picto_root"):
            commit = f" {host['picto_commit']}" if host.get("picto_commit") else ""
            lines.append(f"  picto {host['picto_root']}{commit}")
        if host.get("dslv_root"):
            lines.append(f"  dslv {host['dslv_root']}")
        ready = [item["id"] for item in host.get("features") or [] if isinstance(item, dict) and item.get("ready")]
        waiting = [
            f"{item['id']} ({item.get('reason')})"
            for item in host.get("features") or []
            if isinstance(item, dict) and item.get("runnable") and not item.get("ready")
        ]
        lines.append("  ready: " + (", ".join(ready) if ready else "none"))
        if waiting:
            lines.append("  runnable, hardware not attached: " + ", ".join(waiting))
    return "\n".join(lines)


def _local_ipv4() -> set[str]:
    try:
        proc = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {part for part in (proc.stdout or "").split() if part.count(".") == 3}


def _run_local_probe() -> dict[str, Any]:
    refused = command_refused(PROBE_SCRIPT)
    if refused:
        return {"ok": False, "error": refused}
    try:
        proc = subprocess.run(["bash", "-c", PROBE_SCRIPT], capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "probe timed out after 25s"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "output": output}


def _host_from_result(host_id: str, address: str | None, result: dict[str, Any]) -> dict[str, Any]:
    output = str(result.get("output") or "")
    if "---HOST---" not in output:
        return {
            "id": host_id,
            "address": address,
            "online": False,
            "error": result.get("error") or output or "probe failed",
            "features": [],
        }
    host = assemble_host(split_sections(output), host_id=host_id, address=address)
    host["probe_ok"] = bool(result.get("ok"))
    if result.get("error"):
        host["error"] = result["error"]
    return host


def probe_radio_platform(cfg: ConfigManager, host: str = "both") -> dict[str, Any]:
    """Probe this machine and, when asked, the other travel-LAN host over SSH."""
    target = (host or "both").strip().lower()
    if target not in {"local", "pi5", "nucbox", "both"}:
        target = "both"
    now = time.time()
    cached = _CACHE.get("payload")
    if _CACHE.get("key") == target and isinstance(cached, dict) and now - float(_CACHE.get("at") or 0) < _CACHE_TTL_SEC:
        return dict(cached)
    settings = lan_settings(cfg.data)
    secrets = load_lan_secrets(cfg)
    ips = _local_ipv4()
    local_id = "local"
    if settings["pi5"]["host"] in ips:
        local_id = "pi5"
    elif settings["nucbox"]["host"] in ips:
        local_id = "nucbox"
    wanted: list[tuple[str, str | None]] = []
    if target in {"local", "both"}:
        wanted.append((local_id, _address_for(local_id, settings, ips)))
    if target == "pi5" or (target == "both" and local_id != "pi5"):
        wanted.append(("pi5", settings["pi5"]["host"]))
    if target == "nucbox" or (target == "both" and local_id != "nucbox"):
        wanted.append(("nucbox", settings["nucbox"]["host"]))
    # Drop a second probe of the same address (local already covered it).
    seen: set[str] = set()
    hosts: list[dict[str, Any]] = []
    for host_id, address in wanted:
        key = address or host_id
        if key in seen:
            continue
        seen.add(key)
        if address and address in ips:
            result = _run_local_probe()
        elif address is None or host_id == local_id:
            result = _run_local_probe()
        else:
            result = _ssh(
                address,
                secrets["ssh_user"],
                secrets["ssh_password"],
                PROBE_SCRIPT,
                timeout=28,
            )
        hosts.append(_host_from_result(host_id, address, result))
    pixel = settings["pixel"]
    payload = {
        "checked_at": now,
        "host_arg": target,
        "note": "Probe only. No tune, scan, or transmit. Picto-Sight is not imported by the hub. Hailo-8 stays on the Pi.",
        "backends": {
            "hackrf_one": {"usb": "1d50:6089", "hosts": ["nucbox", "pi5"]},
            "ad9363_rev5": {
                "software_profile": SOFTWARE_PROFILE_AD9363,
                "usb": ["0456:b673", "0456:b674"],
                "network": "192.168.2.1:30431",
                "hosts": ["nucbox", "pi5"],
            },
            "leo_bodnar_lbe1421": {
                "identify": "manufacturer or product contains bodnar, lbe-1421, or gpsdo",
                "pps": "/dev/pps0",
                "hosts": ["nucbox", "pi5"],
            },
            "dslv_zpdi": {"hosts": ["nucbox", "pi5"]},
            "hailo8": {"hosts": ["pi5"], "reason": HAILO_PI_ONLY},
        },
        "dslv_pixel": {
            "telemetry": f"http://{pixel['host']}:{pixel['telemetry_port']}/telemetry",
            "c2": f"http://{pixel['host']}:{pixel['c2_port']}/api/v1/status",
            "note": "configured address, not a live reading",
        },
        "hosts": hosts,
    }
    payload["summary"] = format_platform(payload)
    _CACHE["key"] = target
    _CACHE["at"] = now
    _CACHE["payload"] = payload
    return payload


def _address_for(host_id: str, settings: dict[str, Any], ips: set[str]) -> str | None:
    if host_id == "pi5":
        return settings["pi5"]["host"]
    if host_id == "nucbox":
        return settings["nucbox"]["host"]
    return next(iter(ips), None)


def model_radio(cfg: ConfigManager, args: dict[str, Any]) -> str:
    """Tool body. Status only: the model must not tune, scan, or transmit from here."""
    action = str(args.get("action") or "status").strip().lower()
    if action != "status":
        return "action must be status. The radio tool probes and does not tune, scan, or transmit."
    host = str(args.get("host") or "both").strip().lower()
    if host not in {"local", "pi5", "nucbox", "both"}:
        return "host must be local, pi5, nucbox, or both"
    report = probe_radio_platform(cfg, host)
    return str(report.get("summary") or "radio probe returned no hosts")
