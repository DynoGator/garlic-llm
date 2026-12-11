#!/usr/bin/env python3
"""Prune stale tmp/run_shell_* overflow files older than 24 hours (configurable)."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def default_tmp_dir() -> Path:
    raw = os.environ.get("GARLIC_LLM_HOME", "").strip()
    base = Path(raw).expanduser() if raw else Path.home() / "Desktop" / "memory"
    return base / "tmp"


def find_old_files(tmp_dir: Path, cutoff_hours: float = 24.0) -> list[Path]:
    if not tmp_dir.is_dir():
        return []
    cutoff = time.time() - cutoff_hours * 3600
    return [p for p in tmp_dir.glob("run_shell_*") if p.is_file() and p.stat().st_mtime < cutoff]


def prune_tmp_files(tmp_dir: Path, cutoff_hours: float = 24.0, dry_run: bool = False) -> list[tuple[Path, float]]:
    now = time.time()
    entries = [(p, (now - p.stat().st_mtime) / 3600) for p in find_old_files(tmp_dir, cutoff_hours=cutoff_hours)]
    entries.sort(key=lambda item: item[0])
    if not dry_run:
        for p, _age_h in entries:
            p.unlink(missing_ok=True)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete old run_shell_* tmp files.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=default_tmp_dir(),
        help="Target tmp directory (default: $GARLIC_LLM_HOME/tmp or ~/Desktop/memory/tmp).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show files that would be deleted without deleting.")
    parser.add_argument("--hours", type=float, default=24.0, help="Age threshold in hours (default 24).")
    args = parser.parse_args()

    entries = prune_tmp_files(args.dir.expanduser(), cutoff_hours=args.hours, dry_run=args.dry_run)
    if not entries:
        print("No old run_shell_* files to prune.")
        return

    print(f"Found {len(entries)} file(s) older than {args.hours}h:")
    for p, age_h in entries:
        print(f"  {p}  ({age_h:.1f}h old)")

    if args.dry_run:
        print("Dry run: no files deleted.")
        return
    print(f"Deleted {len(entries)} file(s).")


if __name__ == "__main__":
    main()
