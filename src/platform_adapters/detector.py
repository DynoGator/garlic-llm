"""
Platform detection & graceful degradation layer for:
  - Debian 13 (Trixie) x86_64 (NucBox host primary target)
  - Raspberry Pi 5 (Raspberry Pi OS Trixie ARM64 + optional Hailo accelerator hook)
  - Google Pixel 8 Pro (Stock Android) & Google Pixel 9 Pro XL (GrapheneOS) via Termux / PRoot
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlatformCapabilities:
    os_name: str
    arch: str
    host_arch: str
    distro: str
    is_debian_trixie: bool
    python_version: str
    cpu_cores: int
    ram_total_mb: int
    is_x86_64: bool
    is_arm64: bool
    is_raspberry_pi: bool
    is_android_termux: bool
    is_grapheneos_likely: bool
    has_systemd_user: bool
    has_display: bool
    has_playwright_pkg: bool
    has_chromium_binary: bool
    has_agy_cli: bool
    has_sqlite_fts5: bool
    accelerator: str
    recommended_low_resource_ui: bool
    recommended_voice_cpu_threads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_arch(machine: str | None = None) -> str:
    """Normalize uname -m / platform.machine() into canonical wheel/arch names (x86_64, aarch64, ...)."""
    raw = (machine or platform.machine() or "").strip().lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if raw in ("aarch64", "arm64"):
        return "aarch64"
    return raw or "unknown"


def recommended_voice_threads(is_arm64: bool, is_pi: bool, cpu_cores: int) -> int:
    """Leave one Cortex-A76 core free on 4-core Pi 5 boards so STT/TTS never starves the hub."""
    cores = max(1, int(cpu_cores))
    if is_pi or is_arm64:
        return max(1, min(3, cores - 1)) if cores > 1 else 1
    return max(2, min(4, cores))


class AcceleratorHook:
    """Clean abstraction for optional local co-processors (e.g., Raspberry Pi 5 Hailo-8L/8)."""

    name: str = "none"

    def available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "available": self.available()}


class NoOpAccelerator(AcceleratorHook):
    name = "cpu-only"


class HailoPi5Accelerator(AcceleratorHook):
    name = "hailo-npu"

    def available(self) -> bool:
        return Path("/dev/hailo0").exists()

    def status(self) -> dict[str, Any]:
        dev_exists = Path("/dev/hailo0").exists()
        cli_path = shutil.which("hailortcli")
        return {
            "name": self.name,
            "available": dev_exists,
            "device_node": "/dev/hailo0" if dev_exists else None,
            "cli": cli_path,
        }


def _read_ram_total_mb() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) // 1024
    return 0


def _detect_distro() -> str:
    if os.environ.get("TERMUX_VERSION") or "com.termux" in os.environ.get("PREFIX", ""):
        return "Android Termux"
    os_rel = Path("/etc/os-release")
    if os_rel.is_file():
        for line in os_rel.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def _detect_raspberry_pi() -> bool:
    for p in (Path("/proc/device-tree/model"), Path("/sys/firmware/devicetree/base/model")):
        if p.is_file():
            txt = p.read_bytes().decode("utf-8", errors="ignore").lower()
            if "raspberry pi" in txt:
                return True
    return False


def _check_systemd_user() -> bool:
    if not shutil.which("systemctl"):
        return False
    uid = os.getuid() if hasattr(os, "getuid") else 1000
    runtime_bus = Path(f"/run/user/{uid}/bus")
    if runtime_bus.exists():
        return True
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-system-running"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        return proc.returncode == 0 or "running" in proc.stdout or "degraded" in proc.stdout
    except Exception:
        return False


def _check_sqlite_fts5() -> bool:
    try:
        import sqlite3

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(c)")
        conn.close()
        return True
    except Exception:
        return False


def _check_playwright_chromium() -> tuple[bool, bool]:
    has_pkg = False
    try:
        import importlib.util

        has_pkg = importlib.util.find_spec("playwright") is not None
    except Exception:
        has_pkg = False

    # Check either system chromium or Playwright ms-playwright cache
    for b in ("chromium", "chromium-browser", "google-chrome"):
        if shutil.which(b):
            return has_pkg, True
    pw_cache = Path.home() / ".cache" / "ms-playwright"
    if pw_cache.is_dir():
        for child in pw_cache.rglob("chrome"):
            if child.is_file() and os.access(child, os.X_OK):
                return has_pkg, True
        for child in pw_cache.rglob("headless_shell"):
            if child.is_file() and os.access(child, os.X_OK):
                return has_pkg, True
    return has_pkg, False


def get_accelerator() -> AcceleratorHook:
    hailo = HailoPi5Accelerator()
    if hailo.available():
        return hailo
    return NoOpAccelerator()


def detect_platform() -> PlatformCapabilities:
    machine = platform.machine().lower()
    is_x86_64 = machine in ("x86_64", "amd64")
    is_arm64 = machine in ("aarch64", "arm64")
    is_termux = bool(os.environ.get("TERMUX_VERSION") or "com.termux" in os.environ.get("PREFIX", ""))
    is_pi = _detect_raspberry_pi()
    ram_mb = _read_ram_total_mb()
    has_pw, has_chrome = _check_playwright_chromium()
    accel = get_accelerator()

    is_graphene = False
    if is_termux and shutil.which("getprop"):
        try:
            out = subprocess.check_output(["getprop", "ro.build.flavor"], text=True, timeout=1.5).lower()
            is_graphene = "graphene" in out or Path("/system/app/Auditor").exists()
        except Exception:
            is_graphene = False

    uid = os.getuid() if hasattr(os, "getuid") else 1000
    has_display = bool(
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or Path(f"/run/user/{uid}/wayland-0").exists()
    )

    low_resource = is_termux or is_pi or (0 < ram_mb <= 4500)
    distro = _detect_distro()
    cores = os.cpu_count() or 1

    return PlatformCapabilities(
        os_name=platform.system(),
        arch=machine,
        host_arch=normalize_arch(machine),
        distro=distro,
        is_debian_trixie="trixie" in distro.lower() or "debian 13" in distro.lower(),
        python_version=platform.python_version(),
        cpu_cores=cores,
        ram_total_mb=ram_mb,
        is_x86_64=is_x86_64,
        is_arm64=is_arm64,
        is_raspberry_pi=is_pi,
        is_android_termux=is_termux,
        is_grapheneos_likely=is_graphene,
        has_systemd_user=False if is_termux else _check_systemd_user(),
        has_display=has_display,
        has_playwright_pkg=has_pw,
        has_chromium_binary=has_chrome,
        has_agy_cli=shutil.which("agy") is not None,
        has_sqlite_fts5=_check_sqlite_fts5(),
        accelerator=accel.name,
        recommended_low_resource_ui=low_resource,
        recommended_voice_cpu_threads=recommended_voice_threads(is_arm64, is_pi, cores),
    )
