#!/usr/bin/env python3
"""Lean local RAG & persistent memory CLI using SQLite FTS5 (stdlib only)."""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(
    os.environ.get("GARLIC_LLM_HOME")
    or os.environ.get("LLM_HOME")
    or (Path.home() / "Desktop" / "memory")
).expanduser().resolve()
DB_PATH = BASE_DIR / "rag.db"
DIRS = ("current_events", "research_breakthroughs", "technical_docs", "sessions")
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
MAX_SEARCH_WORDS = 400

THREAD_ID_QUERY_RE = re.compile(
    r"\b\d{4}-(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)-\d{2}(?:-\d{2}:\d{2}_[A-Za-z0-9_]+)?\b",
    re.IGNORECASE,
)
PORTFOLIO_INDEX_SOURCE = "technical_docs/github_profile_index.md"
PORTFOLIO_QUERY_RE = re.compile(r"\b(?:repositor(?:y|ies)|repos|portfolio)\b", re.IGNORECASE)
# Flat bonus so the portfolio index outranks ordinary repo chunks on a
# "GitHub repositories" question, while a filename stem match (-1000) still wins.
PORTFOLIO_INDEX_BOOST = 480.0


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


def _norm_stem(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")


def build_stem_candidates(query: str) -> set[str]:
    raw_tokens = [t.lower().strip(".,:;!?\"'()[]{}") for t in re.findall(r"[A-Za-z0-9_\-\.:]+", query or "")]
    candidates: set[str] = set()
    norm_list: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2:
            candidates.add(tok)
        nt = _norm_stem(tok)
        if len(nt) >= 2:
            candidates.add(nt)
            norm_list.append(nt)
    for span in (2, 3, 4):
        for i in range(0, max(0, len(norm_list) - span + 1)):
            joined = "-".join(norm_list[i : i + span])
            if len(joined) >= 3:
                candidates.add(joined)
    return candidates


def source_matches_query_stem(source: str, stem_candidates: set[str]) -> bool:
    stem_low = Path(source).stem.lower()
    norm_s = _norm_stem(stem_low)
    if len(stem_low) >= 2 and stem_low in stem_candidates:
        return True
    if len(norm_s) >= 2 and norm_s in stem_candidates:
        return True
    return False


def query_requests_portfolio_index(query: str) -> bool:
    return bool(PORTFOLIO_QUERY_RE.search(query or ""))


def select_search_hits(scored: list[dict[str, Any]], limit: int, same_doc: bool) -> list[dict[str, Any]]:
    """Keep one chunk per source unless fewer than `limit` files matched or `--same-doc`."""
    limit = max(1, int(limit))
    if not scored:
        return []
    if same_doc:
        return scored[:limit]
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    overflow: list[dict[str, Any]] = []
    for item in scored:
        src = str(item.get("source") or "")
        if src not in seen:
            seen.add(src)
            chosen.append(item)
        else:
            overflow.append(item)
    if len(chosen) >= limit:
        return chosen[:limit]
    out = list(chosen)
    for item in overflow:
        if len(out) >= limit:
            break
        out.append(item)
    return out


def compute_ranked_score(
    raw_bm25: float,
    source: str,
    category: str,
    content: str,
    matched_all: bool,
    stem_matched: bool,
    prioritize_docs: bool,
    portfolio_query: bool = False,
) -> float:
    """
    Compute weighted search rank (more negative = stronger match, matching SQLite FTS5 bm25()).
    """
    score = float(raw_bm25)
    if matched_all:
        score -= 1.5

    if prioritize_docs:
        if source.startswith("technical_docs/github_repos/"):
            score = score * 2.2 - 14.0
        elif category == "technical_docs":
            score = score * 1.8 - 9.0
        elif category in ("research_breakthroughs", "current_events"):
            score = score * 1.1 - 3.5
        elif category == "sessions":
            score = score * 0.35 + 8.0

    if stem_matched and (not prioritize_docs or category != "sessions"):
        score -= 1050.0 if source.startswith("technical_docs/github_repos/") else 1000.0
        if (content or "").lstrip().startswith("# "):
            score -= 2.0

    if portfolio_query and source.replace("\\", "/").endswith(PORTFOLIO_INDEX_SOURCE):
        score -= PORTFOLIO_INDEX_BOOST

    return score


def build_fts_query(raw: str, use_or: bool = False) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\-\.]+", raw or "")
    if not tokens:
        return ""
    sep = " OR " if use_or else " "
    return sep.join(f'"{t}"' for t in tokens)


def search_ranked_chunks(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 3,
    category: str = "",
    include_sessions: bool = False,
    same_doc: bool = False,
) -> list[dict[str, Any]]:
    q_and = build_fts_query(query, use_or=False)
    if not q_and:
        return []
    q_or = build_fts_query(query, use_or=True)
    fts_token_count = len(re.findall(r"[A-Za-z0-9_\-\.]+", query or ""))

    cat = (category or "").strip().lower()
    is_thread_query = bool(THREAD_ID_QUERY_RE.search(query or ""))
    explicit_sessions = cat == "sessions"
    prioritize_docs = not (is_thread_query or explicit_sessions)

    where_extra = ""
    extra_params: tuple[Any, ...] = ()
    if cat:
        where_extra = " AND category = ?"
        extra_params = (cat,)
    elif not include_sessions and not is_thread_query:
        where_extra = " AND category != 'sessions'"

    pool_limit = max(60, limit * 20)
    sql = f"""
        SELECT rowid, source, category, tags, updated_at, content, bm25(chunks) AS rank
        FROM chunks
        WHERE chunks MATCH ?{where_extra}
        ORDER BY rank
        LIMIT ?
    """

    candidates: dict[int, dict[str, Any]] = {}
    for row in conn.execute(sql, (q_and, *extra_params, pool_limit)).fetchall():
        candidates[int(row[0])] = {
            "rowid": int(row[0]),
            "source": row[1],
            "category": row[2],
            "tags": row[3],
            "updated_at": row[4],
            "content": row[5],
            "raw_bm25": float(row[6]),
            "matched_all": True,
        }

    if fts_token_count > 1 and q_or:
        for row in conn.execute(sql, (q_or, *extra_params, pool_limit)).fetchall():
            rid = int(row[0])
            if rid not in candidates:
                candidates[rid] = {
                    "rowid": rid,
                    "source": row[1],
                    "category": row[2],
                    "tags": row[3],
                    "updated_at": row[4],
                    "content": row[5],
                    "raw_bm25": float(row[6]),
                    "matched_all": False,
                }

    stem_candidates = build_stem_candidates(query)
    if stem_candidates:
        meta_sql = "SELECT source, category FROM meta WHERE 1=1" + where_extra
        for src, _src_cat in conn.execute(meta_sql, extra_params).fetchall():
            if not source_matches_query_stem(src, stem_candidates):
                continue
            # Ensure lead overview chunk(s) of stem-matched documents are always in the candidate pool
            lead_rows = conn.execute(
                "SELECT rowid, source, category, tags, updated_at, content FROM chunks WHERE source = ? ORDER BY rowid ASC LIMIT ?",
                (src, max(4, limit)),
            ).fetchall()
            for idx_lead, lrow in enumerate(lead_rows):
                rid = int(lrow[0])
                if rid not in candidates:
                    candidates[rid] = {
                        "rowid": rid,
                        "source": lrow[1],
                        "category": lrow[2],
                        "tags": lrow[3],
                        "updated_at": lrow[4],
                        "content": lrow[5],
                        "raw_bm25": -4.0 + (idx_lead * 0.25),
                        "matched_all": False,
                    }

    portfolio_query = query_requests_portfolio_index(query)
    if portfolio_query:
        lead_rows = conn.execute(
            "SELECT rowid, source, category, tags, updated_at, content FROM chunks WHERE source = ? ORDER BY rowid ASC LIMIT ?",
            (PORTFOLIO_INDEX_SOURCE, max(2, limit)),
        ).fetchall()
        for idx_lead, lrow in enumerate(lead_rows):
            rid = int(lrow[0])
            if rid not in candidates:
                candidates[rid] = {
                    "rowid": rid,
                    "source": lrow[1],
                    "category": lrow[2],
                    "tags": lrow[3],
                    "updated_at": lrow[4],
                    "content": lrow[5],
                    "raw_bm25": -4.0 + (idx_lead * 0.25),
                    "matched_all": False,
                }

    scored: list[dict[str, Any]] = []
    for item in candidates.values():
        stem_hit = source_matches_query_stem(item["source"], stem_candidates)
        eff = compute_ranked_score(
            raw_bm25=item["raw_bm25"],
            source=item["source"],
            category=item["category"],
            content=item["content"],
            matched_all=item["matched_all"],
            stem_matched=stem_hit,
            prioritize_docs=prioritize_docs,
            portfolio_query=portfolio_query,
        )
        scored.append({**item, "score": round(eff, 3)})

    scored.sort(key=lambda x: (x["score"], x["rowid"]))
    return select_search_hits(scored, limit, same_doc)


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
                    cur.execute(
                        "INSERT INTO chunks (source, category, tags, updated_at, content) VALUES (?, ?, ?, ?, ?)",
                        (rel, category, file_tags, now, piece),
                    )
                    total_new_chunks += 1

                cur.execute(
                    "INSERT OR REPLACE INTO meta (source, category, sha256, updated_at) VALUES (?, ?, ?, ?)",
                    (rel, category, digest, now),
                )
                updated_files += 1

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


def cmd_search(args: argparse.Namespace) -> None:
    init_db(quiet=True)
    if not build_fts_query(args.query, use_or=False):
        print("Empty search query.")
        return

    with connect() as conn:
        rows = search_ranked_chunks(
            conn=conn,
            query=args.query,
            limit=args.limit,
            category=getattr(args, "category", "") or "",
            include_sessions=bool(getattr(args, "include_sessions", False)),
            same_doc=bool(getattr(args, "same_doc", False)),
        )

    if not rows:
        print("No matching chunks found.")
        return

    remaining = MAX_SEARCH_WORDS
    per_hit = max(24, remaining // max(1, len(rows)))
    for idx, hit in enumerate(rows, 1):
        words = str(hit["content"]).split()
        take = min(len(words), per_hit, max(0, remaining))
        snippet_words = words[:take]
        remaining -= take
        suffix = " ..." if len(words) > len(snippet_words) else ""
        tag_str = f" | tags: {hit['tags']}" if hit["tags"] else ""
        print(f"[{idx}] {hit['source']} ({hit['category']}{tag_str}) [score={hit['score']:.2f}]")
        if snippet_words:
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
    p_search.add_argument(
        "--category",
        default="",
        choices=["", "technical_docs", "research_breakthroughs", "current_events", "sessions"],
        help="Filter search to a specific memory category",
    )
    p_search.add_argument(
        "--include-sessions",
        action="store_true",
        help="Include saved chat session transcripts in search results",
    )
    p_search.add_argument(
        "--same-doc",
        action="store_true",
        help="Allow multiple chunks from the same source file",
    )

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
