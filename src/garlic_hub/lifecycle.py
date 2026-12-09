"""
Service Lifecycle, System Health Diagnostics, Log Viewer & Doctor Runner.
Powers the 'Server & Diagnostics' tab and 'System & Server' dropdown menu.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from platform_adapters import detect_platform

from .config import REPO_ROOT, ConfigManager, expand_path
from .memory_rag import MemoryRAGService
from .ps4_adapter import PS4Adapter
from .telemetry import TelemetryManager


def _port_listening(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except Exception:
        return False


def _systemd_unit_state(unit: str) -> str:
    if not shutil.which("systemctl"):
        return "unavailable"
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        return (proc.stdout or proc.stderr or "unknown").strip()
    except Exception:
        return "unknown"


def _host_resource_metrics(target_path: Path) -> dict[str, Any]:
    load1, load5, load15 = (0.0, 0.0, 0.0)
    if hasattr(os, "getloadavg"):
        try:
            load1, load5, load15 = os.getloadavg()
        except Exception:
            pass

    mem_total_mb = 0
    mem_avail_mb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if ln.startswith("MemTotal:") and len(parts) >= 2 and parts[1].isdigit():
                mem_total_mb = int(parts[1]) // 1024
            elif ln.startswith("MemAvailable:") and len(parts) >= 2 and parts[1].isdigit():
                mem_avail_mb = int(parts[1]) // 1024

    du = shutil.disk_usage(target_path)
    return {
        "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "ram_total_mb": mem_total_mb,
        "ram_used_mb": max(0, mem_total_mb - mem_avail_mb),
        "ram_available_mb": mem_avail_mb,
        "disk_total_gb": round(du.total / (1024**3), 1),
        "disk_free_gb": round(du.free / (1024**3), 1),
    }


class LifecycleService:
    def __init__(
        self,
        cfg: ConfigManager,
        telemetry: TelemetryManager,
        ps4: PS4Adapter,
        memory: MemoryRAGService,
    ) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self.ps4 = ps4
        self.memory = memory
        self.started_at = time.time()

    def status(self) -> dict[str, Any]:
        caps = detect_platform()
        hub_port = int(self.cfg.data["server"].get("port", 8787))
        afterglow_port = int(self.cfg.data["server"].get("afterglow_port", 8000))
        voice_port = self.cfg.voice_port
        voice_host = self.cfg.voice_host
        start_d = expand_path(self.cfg.data["paths"].get("desktop_start_launcher", "~/Desktop/Garlic_PS4_Start.desktop"))
        stop_d = expand_path(self.cfg.data["paths"].get("desktop_stop_launcher", "~/Desktop/Garlic_PS4_Stop.desktop"))

        return {
            "uptime_sec": round(time.time() - self.started_at, 1),
            "pid": os.getpid(),
            "repo_root": str(REPO_ROOT),
            "config_dir": str(self.cfg.config_dir),
            "llm_home": str(self.cfg.llm_home),
            "services": {
                "control_plane": {
                    "unit": "garlic-ps4-hub.service",
                    "systemd_state": _systemd_unit_state("garlic-ps4-hub.service") if caps.has_systemd_user else "direct",
                    "port": hub_port,
                    "listening": _port_listening(hub_port),
                },
                "voice": {
                    "unit": "nucbox-voice.service",
                    "systemd_state": _systemd_unit_state("nucbox-voice.service") if caps.has_systemd_user else "n/a",
                    "host": voice_host,
                    "port": voice_port,
                    "listening": _port_listening(voice_port, host=voice_host),
                },
                "afterglow": {
                    "unit": "local-web-8000.service",
                    "systemd_state": _systemd_unit_state("local-web-8000.service") if caps.has_systemd_user else "n/a",
                    "port": afterglow_port,
                    "listening": _port_listening(afterglow_port),
                },
            },
            "desktop_launchers": {
                "start_desktop": {"path": str(start_d), "exists": start_d.is_file()},
                "stop_desktop": {"path": str(stop_d), "exists": stop_d.is_file()},
            },
            "resources": _host_resource_metrics(self.cfg.llm_home),
            "platform": caps.to_dict(),
        }

    def read_logs(self, lines: int = 120, unit: str = "garlic-ps4-hub.service") -> dict[str, Any]:
        n = max(20, min(500, int(lines)))
        allowed_units = {"garlic-ps4-hub.service", "nucbox-voice.service", "local-web-8000.service"}
        chosen_unit = unit if unit in allowed_units else "garlic-ps4-hub.service"

        if shutil.which("journalctl"):
            try:
                proc = subprocess.run(
                    ["journalctl", "--user", "-u", chosen_unit, "-n", str(n), "--no-pager"],
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                )
                txt = (proc.stdout or proc.stderr or "").strip()
                if txt and "No journal files" not in txt and "-- No entries --" not in txt:
                    return {"ok": True, "unit": chosen_unit, "source": "journalctl", "lines": txt.splitlines()}
            except Exception:
                pass

        if chosen_unit == "nucbox-voice.service":
            voice_log = expand_path(self.cfg.data.get("voice", {}).get("venv_dir", "~/nucbox-voice")) / "voice_server.log"
            if voice_log.is_file():
                tail = voice_log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
                return {"ok": True, "unit": chosen_unit, "source": str(voice_log), "lines": tail}
        elif chosen_unit == "local-web-8000.service":
            ag_log = expand_path("~/garlic-llm-tools/afterglow.log")
            if ag_log.is_file():
                tail = ag_log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
                return {"ok": True, "unit": chosen_unit, "source": str(ag_log), "lines": tail}

        fallback_log = self.cfg.config_dir / "garlic-hub.log"
        if fallback_log.is_file():
            tail = fallback_log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
            return {"ok": True, "unit": chosen_unit, "source": str(fallback_log), "lines": tail}

        # Fall back to recent Telemetry job logs
        snap = self.telemetry.snapshot(include_logs=True)
        synth: list[str] = []
        for j in snap["jobs"][:25]:
            synth.append(f"[{j['status']}] {j['kind']} :: {j['title']} ({j['elapsed_sec']}s)")
            for lg in (j.get("logs") or [])[-8:]:
                synth.append(f"  {lg}")
        return {"ok": True, "unit": chosen_unit, "source": "telemetry_ring_buffer", "lines": synth[-n:]}

    async def run_doctor(self) -> dict[str, Any]:
        doctor_script = REPO_ROOT / "scripts" / "doctor.sh"
        if doctor_script.is_file() and os.access(doctor_script, os.X_OK):
            rc, out, job = await self.telemetry.run_tracked_subprocess(
                kind="doctor",
                title="System Diagnostics (scripts/doctor.sh)",
                argv=["bash", str(doctor_script)],
                cwd=REPO_ROOT,
                timeout_sec=35.0,
            )
            return {
                "ok": rc == 0,
                "exit_code": rc,
                "job_id": job.job_id,
                "report": out,
            }

        # Built-in fallback diagnostic report
        caps = detect_platform()
        ps4_state = await self.ps4.probe(force=True, emit_swap_job=False)
        mem_stats = self.memory.stats()
        checks = [
            {"name": "Python Virtualenv", "ok": ".venv" in os.sys.executable, "detail": os.sys.executable},
            {"name": "SQLite FTS5 Engine", "ok": caps.has_sqlite_fts5, "detail": mem_stats["db_path"]},
            {
                "name": "PS4 Pro Inference API",
                "ok": ps4_state["online"],
                "detail": f"{ps4_state['base_url']} -> {ps4_state['active_model_id']} (ctx={ps4_state['context_length']})",
            },
            {
                "name": "Playwright Chromium",
                "ok": caps.has_playwright_pkg and caps.has_chromium_binary,
                "detail": f"pkg={caps.has_playwright_pkg}, chromium={caps.has_chromium_binary}",
            },
            {"name": "Antigravity CLI (agy)", "ok": caps.has_agy_cli, "detail": shutil.which("agy") or "not on PATH"},
        ]
        lines = [f"[{'OK' if c['ok'] else 'WARN'}] {c['name']}: {c['detail']}" for c in checks]
        return {"ok": all(c["ok"] for c in checks[:2]), "checks": checks, "report": "\n".join(lines)}

    async def control_service(self, action: str) -> dict[str, Any]:
        caps = detect_platform()
        act = (action or "").strip().lower()
        if not caps.has_systemd_user:
            return {"ok": False, "error": "systemd --user is not available on this platform."}

        if act == "restart-afterglow":
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="service",
                title="Restart local-web-8000.service",
                argv=["systemctl", "--user", "restart", "local-web-8000.service"],
                timeout_sec=15.0,
            )
            return {"ok": rc == 0, "action": act, "output": out}

        if act == "stop-afterglow":
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="service",
                title="Stop local-web-8000.service",
                argv=["systemctl", "--user", "stop", "local-web-8000.service"],
                timeout_sec=15.0,
            )
            return {"ok": rc == 0, "action": act, "output": out}

        if act == "start-afterglow":
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="service",
                title="Start local-web-8000.service",
                argv=["systemctl", "--user", "start", "local-web-8000.service"],
                timeout_sec=15.0,
            )
            return {"ok": rc == 0, "action": act, "output": out}

        if act in ("restart-voice", "stop-voice", "start-voice"):
            verb = act.split("-", 1)[0]
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="service",
                title=f"{verb.capitalize()} nucbox-voice.service",
                argv=["systemctl", "--user", verb, "nucbox-voice.service"],
                timeout_sec=20.0,
            )
            return {"ok": rc == 0, "action": act, "output": out}

        if act == "restart-hub":
            # Schedule detached restart after 0.6s so HTTP response delivers cleanly
            async def _delayed_restart() -> None:
                await asyncio.sleep(0.6)
                subprocess.Popen(
                    ["systemctl", "--user", "restart", "garlic-ps4-hub.service"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )

            asyncio.create_task(_delayed_restart())
            return {"ok": True, "action": act, "message": "Scheduled garlic-ps4-hub.service restart in 0.6s."}

        return {"ok": False, "error": f"Unsupported service action: {action}"}
