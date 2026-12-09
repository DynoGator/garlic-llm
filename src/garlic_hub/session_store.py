"""
Session Store & RAG-Safe Markdown Transcript Cleanup Utility.
Provides clean user + final-assistant Markdown rendering (stripping raw ## TOOL dumps,
reasoning traces, and [Output capped ...] blocks) while keeping full JSON history for UI reload.
Run `python -m garlic_hub.session_store` to regenerate all ~/Desktop/memory/sessions/*.md files.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .sessions import (
    MONTHS_UPPER,
    STOPWORDS,
    THREAD_ID_RE,
    SessionManager,
    build_strict_thread_id,
    extract_three_words,
    format_timestamp_prefix,
    is_valid_thread_id,
    rebuild_session_markdowns,
    render_session_markdown,
)

__all__ = [
    "MONTHS_UPPER",
    "STOPWORDS",
    "THREAD_ID_RE",
    "SessionManager",
    "build_strict_thread_id",
    "extract_three_words",
    "format_timestamp_prefix",
    "is_valid_thread_id",
    "rebuild_session_markdowns",
    "render_session_markdown",
]


def main() -> None:
    default_sessions = (
        Path(os.environ.get("GARLIC_LLM_HOME") or (Path.home() / "Desktop" / "memory")).expanduser().resolve()
        / "sessions"
    )
    parser = argparse.ArgumentParser(description="Regenerate clean RAG-safe session .md files from .json files")
    parser.add_argument("--sessions-dir", type=Path, default=default_sessions)
    args = parser.parse_args()
    count = rebuild_session_markdowns(args.sessions_dir)
    print(f"Regenerated {count} clean session Markdown transcript(s) in {args.sessions_dir}")


if __name__ == "__main__":
    main()
