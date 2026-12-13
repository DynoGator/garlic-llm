"""
PS4 Pro Multi-Model Roster, Local Staging Validator, & Non-Destructive GoldHEN FTP Sync Engine.
Manages custom 9B (`qwen3.5-9b-q4s.bin`) and 27B (`bonsai-2.5-27b-t1.bin`) folders for
`/data/garlic/models/<name>/` and side-by-side PS4 Fake PKGs (`/data/pkg/`), preserving
all existing models installed on the PS4 Pro.
"""
from __future__ import annotations

import asyncio
import ftplib
import json
import socket
import struct
import time
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, ConfigManager
from .ps4_adapter import PS4Adapter
from .telemetry import TelemetryManager

MODELS_REMOTE_ROOT = "/data/garlic/models"
PKGS_REMOTE_ROOT = "/data/pkg"

# Curated roster of known PS4 Pro models (existing + newly converted uncensored 9B/27B variants)
CURATED_ROSTER: list[dict[str, Any]] = [
    {
        "id": "Qwen3.5-9B",
        "family": "9B",
        "source": "Qwen/Qwen3.5-9B (Built-in PKG)",
        "builtin": True,
        "notes": "Built-in stock Qwen3.5-9B inside Garlic LLM 9B / Dual PKG (~60 tok/s on PS4 Pro).",
    },
    {
        "id": "Bonsai-2.5-27B-Uncensored",
        "family": "27B",
        "source": "AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF (PTQ1_0)",
        "builtin": False,
        "notes": "27B ternary PTQ1_0 reasoning/math/code upgrade (0/24 refusals, 81.2% MMLU, 32K ctx, ~17-20 tok/s).",
    },
    {
        "id": "Qwen3.5-9B-abliterated-huihui",
        "family": "9B",
        "source": "huihui-ai/Huihui-Qwen3.5-9B-abliterated",
        "builtin": False,
        "notes": "Orthogonal refusal-direction abliteration with native MTP head (~60 tok/s).",
    },
    {
        "id": "Qwen3.5-9B-Uncensored-bowman",
        "family": "9B",
        "source": "bowmanslayer/Qwen3.5-9B-Uncensored",
        "builtin": False,
        "notes": "High-retention weight-space abliteration (-0.54 pp across 11 benchmarks, 2/100 refusal, own MTP head).",
    },
    {
        "id": "Qwen3.5-9B-Heretic-llmfan46",
        "family": "9B",
        "source": "llmfan46/Qwen3.5-9B-ultra-uncensored-heretic",
        "builtin": False,
        "notes": "Heretic v1.2.0 Arbitrary-Rank Ablation (ARA, 0.0241 KL divergence, uses built-in MTP head).",
    },
    {
        "id": "DarkGarlic-1.20-9B",
        "family": "9B",
        "source": "bemor187/darkgarlic-llm-ps4 (DarkGarlic-LLM-1.20-full.pkg)",
        "builtin": False,
        "notes": "DarkGarlic 1.20 weights extracted from SHA-256 verified PKG so it runs alongside all models without downgrading PSAI00001.",
    },
    {
        "id": "Qwen3.5-9B-abliterated-wangzhang",
        "family": "9B",
        "source": "wangzhang/Qwen3.5-9B-abliterated",
        "builtin": False,
        "notes": "Existing PS4 Pro abliterated Qwen3.5-9B checkpoint (preserved).",
    },
    {
        "id": "Qwen3.5-9B-abliterated-lukey03",
        "family": "9B",
        "source": "lukey03/Qwen3.5-9B-abliterated",
        "builtin": False,
        "notes": "Existing PS4 Pro abliterated Qwen3.5-9B checkpoint (preserved).",
    },
    {
        "id": "Ternary Bonsai 2.5 27B",
        "family": "27B",
        "source": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF (Garlic-LLM-27B-1.22.pkg PSAI00027)",
        "builtin": True,
        "notes": "Built-in stock 27B ternary model inside Garlic LLM 27B (PSAI00027) / Dual 1.22 PKG.",
    },
    {
        "id": "Bonsai-2.5-27B-Heretic",
        "family": "27B",
        "source": "OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF (PTQ1_0)",
        "builtin": False,
        "notes": "Heretic-fork OT-Ridge bake on layers 27-62 + refusal-direction removal, written into ternary weights (KL 0.013 JA / 0.035 EN, 0/400 refusals; converted with pc/variant_27b.py, built-in MTP head).",
    },
]


def _model_name_ok(name: str) -> bool:
    try:
        raw = name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return (
        0 < len(raw) <= 32
        and not name.startswith(".")
        and "/" not in name
        and "\\" not in name
        and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in name)
    )


def _expected_sizes() -> dict[str, int]:
    """Read authoritative byte lengths from chat/assets_9b and chat/assets_27b index files."""
    out = {
        "qwen3.5-9b-q4s.bin": 4_641_752_088,
        "qwen3.5-9b-mtp.bin": 212_420_608,
        "bonsai-2.5-27b-t1.bin": 6_051_082_240,
    }
    try:
        idx9 = (REPO_ROOT / "chat" / "assets_9b" / "model.idx").read_bytes()
        n9 = struct.unpack_from("<I", idx9, 188)[0]
        recs9 = [struct.unpack_from("<QQIIQI", idx9, 224 + 36 * i) for i in range(n9)]
        out["qwen3.5-9b-q4s.bin"] = max(o + s for o, s, *_ in recs9)

        mtp9 = (REPO_ROOT / "chat" / "assets_9b" / "mtp.idx").read_bytes()
        out["qwen3.5-9b-mtp.bin"] = sum(struct.unpack_from("<QQ", mtp9, 136))

        idx27 = (REPO_ROOT / "chat" / "assets_27b" / "model.idx").read_bytes()
        n27, flags27 = struct.unpack_from("<I", idx27, 188)[0], struct.unpack_from("<I", idx27, 224)[0]
        recs27 = [struct.unpack_from("<QQIIQI", idx27, 256 + 36 * i) for i in range(n27)]
        end27 = max(o + s for o, s, *_ in recs27)
        at = 256 + 36 * n27
        if flags27 & 64 and idx27[at : at + 4] == b"PEXT":
            end27 = max(end27, sum(struct.unpack_from("<QQ", idx27, at + 32)))
            at += 48 + 36 * struct.unpack_from("<I", idx27, at + 4)[0]
            if flags27 & 128 and idx27[at : at + 4] == b"PMTP":
                end27 = max(end27, sum(struct.unpack_from("<QQ", idx27, at + 8)))
        out["bonsai-2.5-27b-t1.bin"] = end27
    except Exception:
        pass
    return out


def validate_local_model_folder(folder: Path) -> dict[str, Any]:
    """Validate a staged PS4 model folder against chat/models.c & pc/upload_model.py requirements."""
    sizes = _expected_sizes()
    name = folder.name
    if not folder.is_dir():
        return {"valid": False, "name": name, "reason": "not a directory"}
    if not _model_name_ok(name):
        return {"valid": False, "name": name, "reason": "folder name must be 1..32 UTF-8 bytes"}

    w9 = folder / "qwen3.5-9b-q4s.bin"
    w27 = folder / "bonsai-2.5-27b-t1.bin"
    idx_f = folder / "model.idx"

    def _idx_ready() -> str | None:
        if not idx_f.is_file() or idx_f.stat().st_size == 0:
            return "model.idx not finalized yet"
        return None

    def _file_summary(has_own_mtp: bool, family: str) -> dict[str, Any]:
        files = [p.name for p in sorted(folder.iterdir()) if p.is_file() and not p.name.endswith(".part")]
        total = sum((folder / f).stat().st_size for f in files)
        return {
            "valid": True,
            "name": name,
            "family": family,
            "files": files,
            "total_bytes": total,
            "has_own_mtp": has_own_mtp,
        }

    if w27.is_file():
        sz = w27.stat().st_size
        exp = sizes["bonsai-2.5-27b-t1.bin"]
        if sz != exp:
            return {
                "valid": False,
                "name": name,
                "family": "27B",
                "reason": f"bonsai-2.5-27b-t1.bin is {sz} B (expected {exp})",
            }
        idx_reason = _idx_ready()
        if idx_reason:
            return {"valid": False, "name": name, "family": "27B", "reason": idx_reason}
        return _file_summary(True, "27B")

    if w9.is_file():
        sz = w9.stat().st_size
        exp = sizes["qwen3.5-9b-q4s.bin"]
        if sz != exp:
            return {
                "valid": False,
                "name": name,
                "family": "9B",
                "reason": f"qwen3.5-9b-q4s.bin is {sz} B (expected {exp})",
            }
        mtp = folder / "qwen3.5-9b-mtp.bin"
        has_mtp = False
        if mtp.is_file():
            if mtp.stat().st_size != sizes["qwen3.5-9b-mtp.bin"]:
                return {
                    "valid": False,
                    "name": name,
                    "family": "9B",
                    "reason": f"qwen3.5-9b-mtp.bin is {mtp.stat().st_size} B (expected {sizes['qwen3.5-9b-mtp.bin']})",
                }
            has_mtp = True
        idx_reason = _idx_ready()
        if idx_reason:
            return {"valid": False, "name": name, "family": "9B", "reason": idx_reason}
        return _file_summary(has_mtp, "9B")

    return {"valid": False, "name": name, "reason": "missing qwen3.5-9b-q4s.bin or bonsai-2.5-27b-t1.bin"}


def _ftp_port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ftp_listed_files(ftp: ftplib.FTP, remote_dir: str) -> dict[str, int] | None:
    try:
        ftp.cwd(remote_dir)
    except ftplib.all_errors:
        return None
    lines: list[str] = []
    ftp.retrlines("LIST", lines.append)
    files: dict[str, int] = {}
    for ln in lines:
        parts = ln.split(None, 8)
        if len(parts) == 9 and parts[8] not in (".", "..") and not parts[0].startswith("d"):
            try:
                files[parts[8]] = int(parts[4])
            except ValueError:
                pass
    return files


def _probe_ps4_ftp_sync(host: str, port: int) -> dict[str, Any]:
    if not _ftp_port_open(host, port, timeout=0.8):
        return {"ftp_online": False, "remote_models": {}, "remote_pkgs": {}}

    sizes = _expected_sizes()
    remote_models: dict[str, dict[str, Any]] = {}
    remote_pkgs: dict[str, int] = {}
    ftp = ftplib.FTP()
    try:
        ftp.connect(host, port, timeout=6.0)
        ftp.login()
        try:
            ftp.cwd(MODELS_REMOTE_ROOT)
            dir_lines: list[str] = []
            ftp.retrlines("LIST", dir_lines.append)
            subdirs = []
            for ln in dir_lines:
                parts = ln.split(None, 8)
                if len(parts) == 9 and parts[0].startswith("d") and parts[8] not in (".", ".."):
                    subdirs.append(parts[8])
            for sub in sorted(subdirs):
                fmap = _ftp_listed_files(ftp, f"{MODELS_REMOTE_ROOT}/{sub}") or {}
                complete_9b = fmap.get("qwen3.5-9b-q4s.bin") == sizes["qwen3.5-9b-q4s.bin"]
                complete_27b = fmap.get("bonsai-2.5-27b-t1.bin") == sizes["bonsai-2.5-27b-t1.bin"]
                if complete_9b or complete_27b:
                    remote_models[sub] = {
                        "family": "27B" if complete_27b else "9B",
                        "files": fmap,
                        "total_bytes": sum(fmap.values()),
                    }
        except ftplib.all_errors:
            pass

        pkg_files = _ftp_listed_files(ftp, PKGS_REMOTE_ROOT)
        if pkg_files:
            remote_pkgs = {k: v for k, v in pkg_files.items() if k.lower().endswith(".pkg")}
        ftp.quit()
        return {"ftp_online": True, "remote_models": remote_models, "remote_pkgs": remote_pkgs}
    except Exception as exc:
        return {"ftp_online": False, "error": str(exc), "remote_models": {}, "remote_pkgs": {}}


class ModelCatalogService:
    def __init__(self, cfg: ConfigManager, telemetry: TelemetryManager, ps4: PS4Adapter) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self.ps4 = ps4
        self._sync_lock = asyncio.Lock()
        self._watch_task: asyncio.Task[None] | None = None
        self._cache_path = self.cfg.config_dir / "ps4_ftp_inventory.json"
        # Seed known baseline models verified on PS4 Pro during Phase F / live API sessions
        self._known_installed: set[str] = {
            "Qwen3.5-9B-abliterated-wangzhang",
            "Qwen3.5-9B-abliterated-lukey03",
            "Qwen3.5-9B-abliterated-huihui",
        }
        self._known_pkgs: dict[str, int] = {}
        self._load_cached_inventory()

    def _load_cached_inventory(self) -> None:
        if self._cache_path.is_file():
            try:
                data = json.loads(self._cache_path.read_text(encoding="utf-8"))
                for m in data.get("installed_models") or []:
                    if isinstance(m, str) and m:
                        self._known_installed.add(m)
                if isinstance(data.get("installed_pkgs"), dict):
                    self._known_pkgs.update(data["installed_pkgs"])
            except Exception:
                pass

    def _save_cached_inventory(self) -> None:
        try:
            payload = {
                "updated_at": time.time(),
                "installed_models": sorted(self._known_installed),
                "installed_pkgs": self._known_pkgs,
            }
            self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def start_background_watcher(self) -> None:
        if not self.cfg.data["ps4"].get("auto_sync_staged_ftp", True):
            return
        if self._watch_task is None or self._watch_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._watch_task = loop.create_task(self._auto_ftp_watch_loop())
            except RuntimeError:
                pass

    def stop_background_watcher(self) -> None:
        if self._watch_task and not self._watch_task.done():
            self._watch_task.cancel()
        self._watch_task = None

    async def _auto_ftp_watch_loop(self) -> None:
        """Automatically push any newly staged local models to PS4 Pro as soon as GoldHEN FTP (:2121) opens."""
        try:
            while True:
                await asyncio.sleep(15.0)
                if self._sync_lock.locked():
                    continue
                staged = self.scan_local_staging()
                pending_models = [m["name"] for m in staged["models"] if m["valid"] and m["name"] not in self._known_installed]
                pending_pkgs = [
                    p["name"]
                    for p in staged["pkgs"]
                    if p["verified"] and p["install_to_ps4_hdd"] and p["name"] not in self._known_pkgs
                ]
                if not pending_models and not pending_pkgs:
                    continue
                ftp_ok = await asyncio.to_thread(_ftp_port_open, self.cfg.ps4_host, self.cfg.ps4_ftp_port, 0.7)
                if ftp_ok:
                    await self.sync_staged_to_ps4_ftp(upload_pkgs=True)
        except asyncio.CancelledError:
            return

    def scan_local_staging(self) -> dict[str, Any]:
        root = self.cfg.staging_dir
        models_dir = root / "models"
        pkgs_dir = root / "pkgs"

        staged_models: list[dict[str, Any]] = []
        if models_dir.is_dir():
            for sub in sorted(models_dir.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    staged_models.append(validate_local_model_folder(sub))

        staged_pkgs: list[dict[str, Any]] = []
        if pkgs_dir.is_dir():
            for pf in sorted(pkgs_dir.glob("*.pkg")):
                ver_file = pf.with_name(pf.name + ".verified")
                sha = ver_file.read_text(encoding="utf-8").strip() if ver_file.is_file() else ""
                # DarkGarlic 1.20 shares Title ID PSAI00001 with Garlic 9B; its weights are deployed via /data/garlic/models/DarkGarlic-1.20-9B
                # while Garlic-LLM-27B-1.22.pkg has separate Title ID PSAI00027 so it installs side-by-side cleanly!
                is_side_by_side_pkg = "27b" in pf.name.lower() or "dual" in pf.name.lower()
                staged_pkgs.append(
                    {
                        "name": pf.name,
                        "path": str(pf),
                        "size_bytes": pf.stat().st_size,
                        "verified": bool(sha),
                        "sha256": sha,
                        "install_to_ps4_hdd": is_side_by_side_pkg,
                    }
                )

        return {
            "staging_dir": str(root),
            "models": staged_models,
            "pkgs": staged_pkgs,
        }

    async def get_catalog(self, probe_ftp: bool = True) -> dict[str, Any]:
        if self.ps4.online and self.ps4.active_model_id not in ("disconnected", "ps4-local-model", "Qwen3.5-9B", "Ternary Bonsai 2.5 27B"):
            if self.ps4.active_model_id not in self._known_installed:
                self._known_installed.add(self.ps4.active_model_id)
                self._save_cached_inventory()

        ftp_state = {"ftp_online": False, "remote_models": {}, "remote_pkgs": {}}
        if probe_ftp:
            ftp_state = await asyncio.to_thread(_probe_ps4_ftp_sync, self.cfg.ps4_host, self.cfg.ps4_ftp_port)
            if ftp_state.get("ftp_online"):
                # Replace cached custom models with authoritative live FTP listing
                self._known_installed = set(ftp_state["remote_models"].keys())
                self._known_pkgs = dict(ftp_state["remote_pkgs"])
                self._save_cached_inventory()

        staged = self.scan_local_staging()
        staged_by_name = {m["name"]: m for m in staged["models"]}
        live_ids = {str(m.get("id") or "") for m in self.ps4.available_models}

        roster_items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for item in CURATED_ROSTER:
            mid = item["id"]
            seen_ids.add(mid)
            st_info = staged_by_name.get(mid)
            on_ps4 = (
                mid == self.ps4.active_model_id
                or mid in live_ids
                or mid in self._known_installed
                or (item["builtin"] and item["family"] == "9B")
            )
            roster_items.append(
                {
                    **item,
                    "active_now": mid == self.ps4.active_model_id,
                    "advertised_in_api": mid in live_ids,
                    "on_ps4": on_ps4,
                    "staged_locally": bool(st_info and st_info.get("valid")),
                    "staging_detail": st_info,
                    "profile": self.cfg.get_or_create_model_profile(mid),
                }
            )

        # Include any additional staged or FTP-discovered models not in CURATED_ROSTER
        extra_names = (set(staged_by_name.keys()) | self._known_installed | live_ids) - seen_ids - {"", "disconnected"}
        for extra in sorted(extra_names):
            st_info = staged_by_name.get(extra)
            fam = (st_info or {}).get("family") or ("27B" if "27b" in extra.lower() else "9B")
            roster_items.append(
                {
                    "id": extra,
                    "family": fam,
                    "source": "Custom PS4 Model Folder",
                    "builtin": False,
                    "notes": f"Discovered in /data/garlic/models/{extra} or local staging.",
                    "active_now": extra == self.ps4.active_model_id,
                    "advertised_in_api": extra in live_ids,
                    "on_ps4": extra == self.ps4.active_model_id or extra in live_ids or extra in self._known_installed,
                    "staged_locally": bool(st_info and st_info.get("valid")),
                    "staging_detail": st_info,
                    "profile": self.cfg.get_or_create_model_profile(extra),
                }
            )

        pending_sync = [
            m["name"] for m in staged["models"] if m.get("valid") and m["name"] not in self._known_installed
        ]

        return {
            "ps4_host": self.cfg.ps4_host,
            "ps4_api_port": self.cfg.ps4_port,
            "ps4_ftp_port": self.cfg.ps4_ftp_port,
            "ftp_online": bool(ftp_state.get("ftp_online")),
            "sync_in_progress": self._sync_lock.locked(),
            "active_model_id": self.ps4.active_model_id,
            "standby_models": self.ps4.standby_models,
            "pending_ftp_models": pending_sync,
            "staged_pkgs": staged["pkgs"],
            "remote_pkgs": self._known_pkgs,
            "roster": roster_items,
        }

    async def sync_staged_to_ps4_ftp(self, upload_pkgs: bool = True) -> dict[str, Any]:
        """
        Non-destructively upload all valid staged model folders to `/data/garlic/models/<name>/`
        and side-by-side PKGs (e.g. `Garlic-LLM-27B-1.22.pkg`) to `/data/pkg/` over GoldHEN FTP (:2121).
        Existing models on the PS4 Pro are NEVER removed or overwritten if already complete.
        """
        if self._sync_lock.locked():
            return {"ok": False, "busy": True, "error": "An FTP deployment job is already in progress."}

        async with self._sync_lock:
            host = self.cfg.ps4_host
            port = self.cfg.ps4_ftp_port
            ftp_state = await asyncio.to_thread(_probe_ps4_ftp_sync, host, port)
            if not ftp_state.get("ftp_online"):
                return {
                    "ok": False,
                    "ftp_online": False,
                    "error": (
                        f"GoldHEN FTP is not currently listening on {host}:{port}. "
                        "On the PS4 Pro, open Settings -> GoldHEN -> Server Settings -> Enable FTP Server (port 2121); "
                        "the Control Plane will auto-sync staged models (or click 'Sync Staged Models to PS4 FTP' again)."
                    ),
                }

            staged = self.scan_local_staging()
            valid_models = [m for m in staged["models"] if m.get("valid")]
            remote_models = ftp_state.get("remote_models") or {}
            remote_pkgs = ftp_state.get("remote_pkgs") or {}

            job = self.telemetry.start_job(
                kind="ps4_ftp_sync",
                title=f"Sync Staged Models -> PS4 FTP ({host}:{port})",
                command=f"FTP STOR {MODELS_REMOTE_ROOT}/* & {PKGS_REMOTE_ROOT}/*",
            )

            uploaded_models: list[str] = []
            skipped_models: list[str] = []
            uploaded_pkgs: list[str] = []

            def _upload_worker() -> None:
                models_root = self.cfg.staging_dir / "models"
                for m in valid_models:
                    name = m["name"]
                    if name in remote_models:
                        skipped_models.append(name)
                        self.telemetry.append_log(job.job_id, f"[SKIP] {name} already verified on PS4 ({MODELS_REMOTE_ROOT}/{name})")
                        continue

                    folder = models_root / name
                    remote_dir = f"{MODELS_REMOTE_ROOT}/{name}"
                    for fname in m["files"]:
                        fpath = folder / fname
                        expected_sz = fpath.stat().st_size
                        t0 = time.time()
                        self.telemetry.append_log(
                            job.job_id,
                            f"[UPLOAD] {name}/{fname} ({expected_sz / 2**20:.1f} MiB) -> {remote_dir}/{fname}",
                        )
                        ftp = ftplib.FTP()
                        ftp.connect(host, port, timeout=120)
                        ftp.login()
                        for d in ("/data/garlic", MODELS_REMOTE_ROOT, remote_dir):
                            try:
                                ftp.mkd(d)
                            except ftplib.error_perm:
                                pass
                        ftp.cwd(remote_dir)
                        with open(fpath, "rb") as fp:
                            ftp.storbinary(f"STOR {fname}.part", fp, blocksize=4 << 20)
                        fmap = _ftp_listed_files(ftp, remote_dir) or {}
                        got_sz = fmap.get(f"{fname}.part", -1)
                        if got_sz != expected_sz:
                            ftp.quit()
                            raise RuntimeError(f"{name}/{fname}: uploaded {got_sz} B != expected {expected_sz} B")
                        try:
                            ftp.delete(fname)
                        except ftplib.error_perm:
                            pass
                        ftp.rename(f"{fname}.part", fname)
                        ftp.quit()
                        dt = max(0.01, time.time() - t0)
                        self.telemetry.append_log(
                            job.job_id,
                            f"[OK] {name}/{fname} uploaded in {dt:.1f}s ({expected_sz / 2**20 / dt:.1f} MiB/s)",
                        )
                    uploaded_models.append(name)

                if upload_pkgs:
                    for p in staged["pkgs"]:
                        if not (p["verified"] and p["install_to_ps4_hdd"]):
                            continue
                        pname = p["name"]
                        ppath = Path(p["path"])
                        psz = p["size_bytes"]
                        if remote_pkgs.get(pname) == psz:
                            self.telemetry.append_log(job.job_id, f"[SKIP] PKG {pname} already on PS4 ({PKGS_REMOTE_ROOT}/{pname})")
                            continue
                        t0 = time.time()
                        self.telemetry.append_log(
                            job.job_id,
                            f"[UPLOAD PKG] {pname} ({psz / 2**30:.2f} GiB) -> {PKGS_REMOTE_ROOT}/{pname}",
                        )
                        ftp = ftplib.FTP()
                        ftp.connect(host, port, timeout=120)
                        ftp.login()
                        try:
                            ftp.mkd(PKGS_REMOTE_ROOT)
                        except ftplib.error_perm:
                            pass
                        ftp.cwd(PKGS_REMOTE_ROOT)
                        with open(ppath, "rb") as fp:
                            ftp.storbinary(f"STOR {pname}.part", fp, blocksize=4 << 20)
                        pmap = _ftp_listed_files(ftp, PKGS_REMOTE_ROOT) or {}
                        got_sz = pmap.get(f"{pname}.part", -1)
                        if got_sz != psz:
                            ftp.quit()
                            raise RuntimeError(f"PKG {pname}: uploaded {got_sz} B != expected {psz} B")
                        try:
                            ftp.delete(pname)
                        except ftplib.error_perm:
                            pass
                        ftp.rename(f"{pname}.part", pname)
                        ftp.quit()
                        dt = max(0.01, time.time() - t0)
                        self.telemetry.append_log(
                            job.job_id,
                            f"[OK] PKG {pname} uploaded in {dt:.1f}s ({psz / 2**20 / dt:.1f} MiB/s)",
                        )
                        uploaded_pkgs.append(pname)

            try:
                await asyncio.to_thread(_upload_worker)
                # Refresh cached inventory from live FTP
                refreshed = await asyncio.to_thread(_probe_ps4_ftp_sync, host, port)
                if refreshed.get("ftp_online"):
                    self._known_installed = set(refreshed["remote_models"].keys())
                    self._known_pkgs = dict(refreshed["remote_pkgs"])
                    self._save_cached_inventory()
                summary = (
                    f"Uploaded {len(uploaded_models)} model(s) ({', '.join(uploaded_models) or 'none new'}), "
                    f"{len(uploaded_pkgs)} PKG(s); preserved {len(skipped_models)} existing PS4 model(s)."
                )
                self.telemetry.finish_job(job.job_id, status="DONE", exit_code=0, summary_line=summary)
                return {
                    "ok": True,
                    "ftp_online": True,
                    "uploaded_models": uploaded_models,
                    "skipped_existing_models": skipped_models,
                    "uploaded_pkgs": uploaded_pkgs,
                    "summary": summary,
                    "catalog": await self.get_catalog(probe_ftp=False),
                }
            except Exception as exc:
                self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=1, summary_line=str(exc))
                return {"ok": False, "ftp_online": True, "error": str(exc)}
