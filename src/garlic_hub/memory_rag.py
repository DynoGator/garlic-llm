"""
Local SQLite FTS5 Memory (mem.py), arXiv/HN Research Fetcher (fetch_research.py),
and GitHub Portfolio Sync (sync_github.py) integration with full Telemetry tracking.
"""
from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .budget import cap_tool_output
from .config import ConfigManager
from .telemetry import TelemetryManager

MEMORY_CATEGORIES = ("current_events", "research_breakthroughs", "technical_docs", "sessions")
THREAD_ID_QUERY_RE = re.compile(
    r"\b\d{4}-(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)-\d{2}(?:-\d{2}:\d{2}_[A-Za-z0-9_]+)?\b",
    re.IGNORECASE,
)
PORTFOLIO_INDEX_SOURCE = "technical_docs/github_profile_index.md"
PORTFOLIO_QUERY_RE = re.compile(r"\b(?:repositor(?:y|ies)|repos|portfolio)\b", re.IGNORECASE)
PORTFOLIO_INDEX_BOOST = 480.0


def _norm_stem(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")


def _build_stem_candidates(query: str) -> set[str]:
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


def _source_matches_stem(source: str, stem_candidates: set[str]) -> bool:
    stem_low = Path(source).stem.lower()
    norm_s = _norm_stem(stem_low)
    return (len(stem_low) >= 2 and stem_low in stem_candidates) or (
        len(norm_s) >= 2 and norm_s in stem_candidates
    )


def _query_requests_portfolio_index(query: str) -> bool:
    return bool(PORTFOLIO_QUERY_RE.search(query or ""))


def _select_search_hits(scored: list[dict[str, Any]], limit: int, same_doc: bool) -> list[dict[str, Any]]:
    """Keep one chunk per source unless fewer than `limit` files matched or same_doc is set."""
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


def _compute_ranked_score(
    raw_bm25: float,
    source: str,
    category: str,
    content: str,
    matched_all: bool,
    stem_matched: bool,
    prioritize_docs: bool,
    portfolio_query: bool = False,
) -> float:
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


class MemoryRAGService:
    def __init__(self, cfg: ConfigManager, telemetry: TelemetryManager) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self._db_lock = threading.Lock()
        self.ensure_initialized()

    @property
    def base_dir(self) -> Path:
        return self.cfg.llm_home

    @property
    def db_path(self) -> Path:
        return self.base_dir / "rag.db"

    def ensure_initialized(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        for cat in MEMORY_CATEGORIES:
            (self.base_dir / cat).mkdir(parents=True, exist_ok=True)
        with self._db_lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS meta (
                        source TEXT PRIMARY KEY,
                        category TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
                        source,
                        category,
                        tags,
                        updated_at UNINDEXED,
                        content,
                        tokenize='porter unicode61'
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def ingest_sync(self) -> dict[str, Any]:
        """Thread-safe direct SQLite FTS5 incremental ingest matching mem.py schema."""
        import hashlib

        self.ensure_initialized()
        now = datetime.now().isoformat(timespec="seconds")
        seen: set[str] = set()
        updated_files = 0
        new_chunks = 0

        with self._db_lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cur = conn.cursor()
                for category in MEMORY_CATEGORIES:
                    folder = self.base_dir / category
                    if not folder.is_dir():
                        continue
                    for path in sorted(folder.rglob("*")):
                        if not path.is_file() or path.suffix.lower() not in (".md", ".txt"):
                            continue
                        rel = str(path.relative_to(self.base_dir))
                        seen.add(rel)
                        raw = path.read_text(encoding="utf-8", errors="ignore").strip()
                        if not raw:
                            continue
                        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                        row = cur.execute("SELECT sha256 FROM meta WHERE source = ?", (rel,)).fetchone()
                        if row and row[0] == digest:
                            continue

                        cur.execute("DELETE FROM chunks WHERE source = ?", (rel,))
                        tag_matches = re.findall(r"(?im)^tags:\s*(.+)$", raw)
                        file_tags = ", ".join(m.strip() for m in tag_matches if m.strip())[:160]

                        words = raw.split()
                        step = 160
                        for start in range(0, len(words), step):
                            piece = " ".join(words[start : start + 200])
                            cur.execute(
                                "INSERT INTO chunks (source, category, tags, updated_at, content) VALUES (?, ?, ?, ?, ?)",
                                (rel, category, file_tags, now, piece),
                            )
                            new_chunks += 1
                            if start + 200 >= len(words):
                                break

                        cur.execute(
                            "INSERT OR REPLACE INTO meta (source, category, sha256, updated_at) VALUES (?, ?, ?, ?)",
                            (rel, category, digest, now),
                        )
                        updated_files += 1

                existing = {r[0] for r in cur.execute("SELECT source FROM meta").fetchall()}
                pruned = 0
                for stale in existing - seen:
                    cur.execute("DELETE FROM chunks WHERE source = ?", (stale,))
                    cur.execute("DELETE FROM meta WHERE source = ?", (stale,))
                    pruned += 1
                conn.commit()
            finally:
                conn.close()

        return {"ok": True, "updated_files": updated_files, "new_chunks": new_chunks, "pruned": pruned}

    async def ingest_async(self) -> dict[str, Any]:
        """Run thread-safe FTS5 incremental ingest off the asyncio event loop."""
        return await asyncio.to_thread(self.ingest_sync)

    def stats(self) -> dict[str, Any]:
        self.ensure_initialized()
        with self._db_lock:
            conn = sqlite3.connect(self.db_path)
            try:
                docs = conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0]
                chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                by_cat_rows = conn.execute(
                    "SELECT category, COUNT(*) FROM meta GROUP BY category ORDER BY category"
                ).fetchall()
            finally:
                conn.close()

        size_kb = round(self.db_path.stat().st_size / 1024.0, 1) if self.db_path.is_file() else 0.0
        core_md = self.base_dir / "CORE.md"
        return {
            "db_path": str(self.db_path),
            "llm_home": str(self.base_dir),
            "docs": docs,
            "chunks": chunks,
            "size_kb": size_kb,
            "categories": {r[0]: r[1] for r in by_cat_rows},
            "core_md_exists": core_md.is_file(),
            "core_md_words": len(core_md.read_text(encoding="utf-8").split()) if core_md.is_file() else 0,
        }

    def search(
        self,
        query: str,
        limit: int = 4,
        category: str = "",
        include_sessions: bool = False,
        same_doc: bool = False,
    ) -> list[dict[str, Any]]:
        self.ensure_initialized()
        tokens = re.findall(r"[A-Za-z0-9_\-\.]+", query or "")
        if not tokens:
            return []

        q_and = " ".join(f'"{t}"' for t in tokens)
        q_or = " OR ".join(f'"{t}"' for t in tokens)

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
        stem_candidates = _build_stem_candidates(query)
        portfolio_query = _query_requests_portfolio_index(query)

        with self._db_lock:
            conn = sqlite3.connect(self.db_path)
            try:
                for r in conn.execute(sql, (q_and, *extra_params, pool_limit)).fetchall():
                    candidates[int(r[0])] = {
                        "rowid": int(r[0]),
                        "source": r[1],
                        "category": r[2],
                        "tags": r[3],
                        "updated_at": r[4],
                        "content": r[5],
                        "raw_bm25": float(r[6]),
                        "matched_all": True,
                    }
                if len(tokens) > 1:
                    for r in conn.execute(sql, (q_or, *extra_params, pool_limit)).fetchall():
                        rid = int(r[0])
                        if rid not in candidates:
                            candidates[rid] = {
                                "rowid": rid,
                                "source": r[1],
                                "category": r[2],
                                "tags": r[3],
                                "updated_at": r[4],
                                "content": r[5],
                                "raw_bm25": float(r[6]),
                                "matched_all": False,
                            }
                if stem_candidates:
                    meta_sql = "SELECT source, category FROM meta WHERE 1=1" + where_extra
                    for src, _src_cat in conn.execute(meta_sql, extra_params).fetchall():
                        if not _source_matches_stem(src, stem_candidates):
                            continue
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
            finally:
                conn.close()

        scored: list[dict[str, Any]] = []
        for item in candidates.values():
            stem_hit = _source_matches_stem(item["source"], stem_candidates)
            eff = _compute_ranked_score(
                raw_bm25=item["raw_bm25"],
                source=item["source"],
                category=item["category"],
                content=item["content"],
                matched_all=item["matched_all"],
                stem_matched=stem_hit,
                prioritize_docs=prioritize_docs,
                portfolio_query=portfolio_query,
            )
            scored.append(
                {
                    "rowid": item["rowid"],
                    "source": item["source"],
                    "category": item["category"],
                    "tags": item["tags"],
                    "updated_at": item["updated_at"],
                    "content": item["content"],
                    "score": round(eff, 3),
                }
            )
        scored.sort(key=lambda x: (x["score"], x["rowid"]))
        picked = _select_search_hits(scored, limit, same_doc)
        return [{k: v for k, v in h.items() if k != "rowid"} for h in picked]

    def search_formatted(
        self,
        query: str,
        word_cap: int = 400,
        limit: int = 4,
        category: str = "",
        include_sessions: bool = False,
        apply_cap: bool = True,
    ) -> str:
        t0 = time.perf_counter()
        cmd_str = f"mem.py search {query!r} --limit {limit}"
        if category:
            cmd_str += f" --category {category}"
        if include_sessions:
            cmd_str += " --include-sessions"
        job = self.telemetry.start_job(
            kind="rag",
            title=f"RAG FTS5 Search: {query[:48]}",
            command=cmd_str,
        )
        hits = self.search(query=query, limit=limit, category=category, include_sessions=include_sessions)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.telemetry.finish_job(
            job.job_id,
            status="DONE",
            exit_code=0,
            summary_line=f"Found {len(hits)} FTS5 chunk(s) in {elapsed_ms} ms.",
        )
        if not hits:
            return f"No local RAG matches found for '{query}'."

        lines: list[str] = []
        for idx, h in enumerate(hits, 1):
            tag_info = f" | tags: {h['tags']}" if h["tags"] else ""
            lines.append(f"[{idx}] {h['source']} ({h['category']}{tag_info}) [bm25={h['score']}]")
            lines.append(h["content"])
            lines.append("")
        raw_out = "\n".join(lines).strip()
        if not apply_cap:
            return raw_out
        return cap_tool_output(raw_out, word_cap=word_cap, overflow_dir=self.base_dir / "tmp", prefix="rag_search")

    def add_note(self, text: str, category: str = "technical_docs", tags: str = "") -> dict[str, Any]:
        cat = category.strip().lower()
        if cat not in ("current_events", "research_breakthroughs", "technical_docs"):
            cat = "technical_docs"
        target = self.base_dir / cat / "quick_notes.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"\n## [{ts}] tags: {tags.strip()}\n{text.strip()}\n"
        with target.open("a", encoding="utf-8") as f:
            f.write(entry)
        ing = self.ingest_sync()
        return {"ok": True, "file": str(target.relative_to(self.base_dir)), "ingest": ing}

    def list_documents(self, category: str = "") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cats = [category] if category in MEMORY_CATEGORIES else list(MEMORY_CATEGORIES)
        for cat in cats:
            folder = self.base_dir / cat
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
                out.append(
                    {
                        "source": str(p.relative_to(self.base_dir)),
                        "category": cat,
                        "size_bytes": p.stat().st_size,
                        "updated_at": p.stat().st_mtime,
                    }
                )
        return out[:200]

    def read_document(self, rel_source: str) -> str | None:
        candidate = (self.base_dir / rel_source).resolve()
        if not str(candidate).startswith(str(self.base_dir.resolve())) or not candidate.is_file():
            return None
        return candidate.read_text(encoding="utf-8", errors="replace")

    async def run_fetch_research(
        self,
        source: str,
        query: str,
        category: str = "research_breakthroughs",
        tags: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        script = self.base_dir / "fetch_research.py"
        if not script.is_file():
            return {"ok": False, "error": f"fetch_research.py not found in {self.base_dir}"}

        argv = [
            sys.executable,
            str(script),
            source,
            query,
            "--category",
            category,
            "--limit",
            str(max(1, min(20, int(limit)))),
        ]
        if tags.strip():
            argv.extend(["--tags", tags.strip()])

        env = os.environ.copy()
        env["GARLIC_LLM_HOME"] = str(self.base_dir)

        rc, out, job = await self.telemetry.run_tracked_subprocess(
            kind="research",
            title=f"Fetch {source.upper()}: {query[:42]}",
            argv=argv,
            cwd=self.base_dir,
            env=env,
            timeout_sec=45.0,
        )
        ing = await self.ingest_async()
        return {"ok": rc == 0, "exit_code": rc, "output": out, "job_id": job.job_id, "ingest": ing}

    async def run_sync_github(self, username: str = "DynoGator", no_forks: bool = False) -> dict[str, Any]:
        script = self.base_dir / "sync_github.py"
        if not script.is_file():
            return {"ok": False, "error": f"sync_github.py not found in {self.base_dir}"}

        argv = [sys.executable, str(script), username.strip() or "DynoGator"]
        if no_forks:
            argv.append("--no-forks")

        env = os.environ.copy()
        env["GARLIC_LLM_HOME"] = str(self.base_dir)

        rc, out, job = await self.telemetry.run_tracked_subprocess(
            kind="github_sync",
            title=f"Sync GitHub Portfolio: {username}",
            argv=argv,
            cwd=self.base_dir,
            env=env,
            timeout_sec=120.0,
        )
        ing = await self.ingest_async()
        return {"ok": rc == 0, "exit_code": rc, "output": out, "job_id": job.job_id, "ingest": ing}
