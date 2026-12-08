#!/usr/bin/env python3
"""
PS4 Pro Multi-Model Roster Inspector, GoldHEN FTP Sync, & USB PKG Stager.

Usage:
  python scripts/sync_ps4_models.py --status
  python scripts/sync_ps4_models.py --sync
  python scripts/sync_ps4_models.py --watch
  python scripts/sync_ps4_models.py --copy-pkgs-to-usb /mnt/ps4usb
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from garlic_hub.config import ConfigManager  # noqa: E402
from garlic_hub.model_catalog import ModelCatalogService  # noqa: E402
from garlic_hub.ps4_adapter import PS4Adapter  # noqa: E402
from garlic_hub.telemetry import TelemetryManager  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


async def _print_status(catalog: ModelCatalogService, ps4: PS4Adapter) -> dict:
    await ps4.probe(force=True, emit_swap_job=False)
    cat = await catalog.get_catalog(probe_ftp=True)
    print("=" * 72)
    print(" Garlic LLM — PS4 Pro Multi-Model Roster & Staging Status")
    print("=" * 72)
    print(f" PS4 API ({cat['ps4_host']}:{cat['ps4_api_port']}) : {'ONLINE -> ' + cat['active_model_id'] if ps4.online else 'OFFLINE/STANDBY'}")
    print(f" GoldHEN FTP ({cat['ps4_host']}:{cat['ps4_ftp_port']}) : {'ONLINE' if cat['ftp_online'] else 'STANDBY (Enable FTP Server in GoldHEN Settings)'}")
    print("-" * 72)
    for m in cat["roster"]:
        tags = []
        if m["active_now"]:
            tags.append("ACTIVE_NOW")
        elif m["on_ps4"]:
            tags.append("ON_PS4")
        if m["staged_locally"]:
            tags.append("STAGED_LOCAL")
        state = " | ".join(tags) if tags else "NOT_STAGED"
        print(f" [{m['family']:3s}] {m['id']:<32s} :: {state}")
    if cat["staged_pkgs"]:
        print("-" * 72)
        print(" Staged PS4 Fake PKGs:")
        for p in cat["staged_pkgs"]:
            gb = p["size_bytes"] / (1024**3)
            v = f"SHA256={p['sha256'][:16]}..." if p["verified"] else "UNVERIFIED"
            on_hdd = " [ON PS4 /data/pkg/]" if cat["remote_pkgs"].get(p["name"]) else ""
            print(f"   • {p['name']} ({gb:.2f} GiB) [{v}]{on_hdd}")
    print("=" * 72)
    return cat


async def _run_sync(catalog: ModelCatalogService) -> int:
    res = await catalog.sync_staged_to_ps4_ftp(upload_pkgs=True)
    if res.get("ok"):
        print(f"[OK] {res['summary']}")
        return 0
    print(f"[WAIT/WARN] {res.get('error')}", file=sys.stderr)
    return 1


async def _run_watch(catalog: ModelCatalogService, ps4: PS4Adapter) -> int:
    cat = await _print_status(catalog, ps4)
    if not cat["pending_ftp_models"] and not any(
        p["verified"] and p["install_to_ps4_hdd"] and p["name"] not in cat["remote_pkgs"]
        for p in cat["staged_pkgs"]
    ):
        print("[OK] All staged models & side-by-side PKGs are already synced to the PS4 Pro!")
        return 0
    print(
        f"Watching {cat['ps4_host']}:{cat['ps4_ftp_port']} for GoldHEN FTP... "
        f"(Pending models: {', '.join(cat['pending_ftp_models']) or 'PKGs only'})"
    )
    while True:
        res = await catalog.sync_staged_to_ps4_ftp(upload_pkgs=True)
        if res.get("ok"):
            print(f"[OK] {res['summary']}")
            return 0
        await asyncio.sleep(5.0)


def _copy_pkgs_to_usb(catalog: ModelCatalogService, usb_dir: Path) -> int:
    if not usb_dir.is_dir():
        print(f"ERROR: USB mountpoint {usb_dir} is not a directory.", file=sys.stderr)
        return 1
    staged = catalog.scan_local_staging()
    pkgs = [p for p in staged["pkgs"] if p["verified"] and p["install_to_ps4_hdd"]]
    if not pkgs:
        print("No verified side-by-side PKGs found in staging.")
        return 0
    for p in pkgs:
        src = Path(p["path"])
        dst = usb_dir / p["name"]
        print(f"Copying {src.name} -> {dst} ...")
        shutil.copy2(src, dst)
        got = _sha256_file(dst)
        if got != p["sha256"]:
            print(f"FATAL: SHA-256 mismatch on {dst}! Expected {p['sha256']}, got {got}", file=sys.stderr)
            return 1
        print(f"[OK] Verified on USB: {dst.name} (SHA-256 {got})")
    return 0


async def _amain() -> int:
    parser = argparse.ArgumentParser(description="PS4 Pro Multi-Model Roster & Non-Destructive GoldHEN FTP Sync")
    parser.add_argument("--status", action="store_true", help="Show PS4 Pro & local staging model roster")
    parser.add_argument("--sync", action="store_true", help="Upload staged models & side-by-side PKGs to PS4 FTP (:2121)")
    parser.add_argument("--watch", action="store_true", help="Wait for GoldHEN FTP (:2121) and sync automatically")
    parser.add_argument("--copy-pkgs-to-usb", type=Path, help="Copy verified side-by-side PKGs to mounted exFAT USB")
    args = parser.parse_args()

    cfg = ConfigManager()
    telemetry = TelemetryManager(enabled=False)
    ps4 = PS4Adapter(cfg=cfg, telemetry=telemetry)
    catalog = ModelCatalogService(cfg=cfg, telemetry=telemetry, ps4=ps4)
    try:
        if args.copy_pkgs_to_usb:
            return _copy_pkgs_to_usb(catalog, args.copy_pkgs_to_usb)
        if args.sync:
            await _print_status(catalog, ps4)
            return await _run_sync(catalog)
        if args.watch:
            return await _run_watch(catalog, ps4)
        await _print_status(catalog, ps4)
        return 0
    finally:
        await ps4.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_amain()))
