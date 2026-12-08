#!/usr/bin/env python3
"""Lean local RAG & persistent memory CLI using SQLite FTS5 (stdlib only)."""
import argparse
import hashlib
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(
    os.environ.get("GARLIC_LLM_HOME")
    or os.environ.get("LLM_HOME")
    or (Path.home() / "Desktop" / "memory")
).expanduser().resolve()
DB_PATH = BASE_DIR / "rag.db"
DIRS = ("current_events", "research_breakthroughs", "technical_docs", "sessions")
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
MAX_SEARCH_WORDS = 450


def connect() -> sqlite3.Connection:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db(quiet: bool = False) -> None:
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                source TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
                source,
                category,
                tags,
                updated_at UNINDEXED,
                content,
                tokenize='porter unicode61'
            )
        """)
    if not quiet:
        print(f"Initialized DB at {DB_PATH}")


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def extract_tags(text: str) -> str:
    matches = re.findall(r"(?im)^tags:\s*(.+)$", text)
    return ", ".join(m.strip() for m in matches if m.strip())


def cmd_ingest(args: argparse.Namespace) -> None:
    init_db(quiet=True)
    now = datetime.now().isoformat(timespec="seconds")
    seen_sources = set()
    updated_files = 0
    total_new_chunks = 0

    with connect() as conn:
        cur = conn.cursor()
        for category in DIRS:
            folder = BASE_DIR / category
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in (".md", ".txt"):
                    continue
                rel = str(path.relative_to(BASE_DIR))
                seen_sources.add(rel)
                raw = path.read_text(encoding="utf-8", errors="ignore").strip()
                if not raw:
                    continue
                digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                row = cur.execute("SELECT sha256 FROM meta WHERE source = ?", (rel,)).fetchone()
                if row and row[0] == digest:
                    continue

                cur.execute("DELETE FROM chunks WHERE source = ?", (rel,))
                file_tags = extract_tags(raw)[:120]
                for piece in chunk_text(raw):
                    tags = file_tags
                    cur.execute(
                        "INSERT INTO chunks (source, category, tags, updated_at, content) VALUES (?, ?, ?, ?, ?)",
                        (rel, category, tags, now, piece),
                    )
                    total_new_chunks += 1

                cur.execute(
                    "INSERT OR REPLACE INTO meta (source, category, sha256, updated_at) VALUES (?, ?, ?, ?)",
                    (rel, category, digest, now),
                )
                updated_files += 1

        # Prune deleted files
        existing = {r[0] for r in cur.execute("SELECT source FROM meta").fetchall()}
        for stale in existing - seen_sources:
            cur.execute("DELETE FROM chunks WHERE source = ?", (stale,))
            cur.execute("DELETE FROM meta WHERE source = ?", (stale,))

    if not getattr(args, "quiet", False):
        print(f"Ingested {updated_files} updated file(s), {total_new_chunks} chunk(s).")


def cmd_add(args: argparse.Namespace) -> None:
    init_db(quiet=True)
    cat = args.category.strip().lower()
    if cat not in DIRS:
        cat = "technical_docs"
    target = BASE_DIR / cat / "quick_notes.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    tags = args.tags.strip() if args.tags else ""
    entry = f"\n## [{ts}] tags: {tags}\n{args.text.strip()}\n"
    with target.open("a", encoding="utf-8") as f:
        f.write(entry)
    cmd_ingest(argparse.Namespace(quiet=True))
    print(f"Saved note to {target.relative_to(BASE_DIR)} and indexed.")


def build_fts_query(raw: str, use_or: bool = False) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\-\.]+", raw)
    if not tokens:
        return ""
    sep = " OR " if use_or else " "
    return sep.join(f'"{t}"' for t in tokens)


def cmd_search(args: argparse.Namespace) -> None:
    init_db(quiet=True)
    q_and = build_fts_query(args.query, use_or=False)
    if not q_and:
        print("Empty search query.")
        return

    sql = """
        SELECT source, category, tags, content, bm25(chunks) AS rank
        FROM chunks
        WHERE chunks MATCH ?
        ORDER BY rank
        LIMIT ?
    """
    with connect() as conn:
        rows = conn.execute(sql, (q_and, args.limit)).fetchall()
        if not rows:
            q_or = build_fts_query(args.query, use_or=True)
            rows = conn.execute(sql, (q_or, args.limit)).fetchall()

    if not rows:
        print("No matching chunks found.")
        return

    remaining = MAX_SEARCH_WORDS
    for idx, (source, category, tags, content, rank) in enumerate(rows, 1):
        if remaining <= 0:
            break
        words = content.split()
        snippet_words = words[:remaining]
        remaining -= len(snippet_words)
        suffix = " ..." if len(words) > len(snippet_words) else ""
        tag_str = f" | tags: {tags}" if tags else ""
        print(f"[{idx}] {source} ({category}{tag_str}) [score={rank:.2f}]")
        print(" ".join(snippet_words) + suffix)
        print()


def cmd_stats(_: argparse.Namespace) -> None:
    init_db(quiet=True)
    with connect() as conn:
        docs = conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    size_kb = DB_PATH.stat().st_size / 1024 if DB_PATH.exists() else 0.0
    print(f"Docs: {docs} | Chunks: {chunks} | DB: {size_kb:.1f} KB ({DB_PATH})")


def main() -> None:
    p = argparse.ArgumentParser(description="Local SQLite FTS5 RAG CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")
    sub.add_parser("ingest")
    sub.add_parser("stats")

    p_add = sub.add_parser("add")
    p_add.add_argument("--category", default="technical_docs")
    p_add.add_argument("--tags", default="")
    p_add.add_argument("--text", required=True)

    p_search = sub.add_parser("search")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=3)

    args = p.parse_args()
    {
        "init": lambda _: init_db(),
        "ingest": cmd_ingest,
        "add": cmd_add,
        "search": cmd_search,
        "stats": cmd_stats,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
