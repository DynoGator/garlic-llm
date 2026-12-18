"""
3-Tier Persistent Working Memory Engine (L1/L2/L3).

L1 — Hot Working Memory: epoch-pinned State Vector (<= configured token budget),
     rendered byte-identically between rollovers so the PS4 KV prefix cache hits.
L2 — Warm Session Episodic Store: SQLite WAL + FTS5 over compacted turn bundles,
     tool digests and epoch snapshots; <15 ms surgical snippet lookup per turn.
L3 — Cold Long-Term Promotion: durable verified facts exported to
     <llm_home>/technical_docs/auto_learned/ and re-indexed into rag.db via the
     existing mem.py-compatible ingest (rag.db stays pristine, session noise free).

Also hosts the deterministic NucBox-side fact/artifact extractor (zero PS4 token
cost) and the smart output-hygiene line collapser used by the tool cappers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS wm_meta(
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS wm_facts(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    epoch INTEGER NOT NULL DEFAULT 1,
    turn_index INTEGER NOT NULL DEFAULT 0,
    fact_type TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    source_ref TEXT,
    confidence TEXT NOT NULL DEFAULT 'verified',
    salience_score REAL NOT NULL DEFAULT 0.5,
    created_at REAL NOT NULL,
    UNIQUE(session_id, fact_type, key)
);
CREATE INDEX IF NOT EXISTS idx_wm_facts_session ON wm_facts(session_id, salience_score DESC, id DESC);
CREATE TABLE IF NOT EXISTS wm_episodes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    epoch INTEGER NOT NULL DEFAULT 1,
    turn_index INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'turn',
    content TEXT NOT NULL,
    source_ref TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wm_episodes_session ON wm_episodes(session_id, epoch, id);
CREATE TABLE IF NOT EXISTS wm_epochs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    vector_text TEXT NOT NULL DEFAULT '',
    checkpoint_path TEXT,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    facts_count INTEGER NOT NULL DEFAULT 0,
    anchored_turns INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE(session_id, epoch)
);
CREATE VIRTUAL TABLE IF NOT EXISTS wm_fts USING fts5(
    content,
    source_ref UNINDEXED,
    session_id UNINDEXED,
    epoch UNINDEXED
);
"""

FACT_TYPE_ENDPOINT = "endpoint"
FACT_TYPE_HTTP_STATUS = "http_status"
FACT_TYPE_SCHEMA = "schema"
FACT_TYPE_FILE = "file"
FACT_TYPE_CODE_DEF = "code_def"
FACT_TYPE_VOICE_ID = "voice_id"
FACT_TYPE_ERROR = "error"
FACT_TYPE_SPOOL = "spool"
FACT_TYPE_DECISION = "decision"
FACT_TYPE_GIT = "git"
FACT_TYPE_SERVICE = "service"

DURABLE_FACT_TYPES = {
    FACT_TYPE_ENDPOINT,
    FACT_TYPE_HTTP_STATUS,
    FACT_TYPE_SCHEMA,
    FACT_TYPE_CODE_DEF,
    FACT_TYPE_VOICE_ID,
    FACT_TYPE_DECISION,
    FACT_TYPE_GIT,
    FACT_TYPE_SERVICE,
}

URL_RE = re.compile(r"https?://[^\s'\"<>)\]]+")
PATH_RE = re.compile(r"(?<![\w/])(?:~?/|/)[A-Za-z0-9_./\-]+")
HTTP_STATUS_RE = re.compile(r"\bHTTP[/ ]?(?:\d(?:\.\d)?\s+)?(\d{3})\b", re.IGNORECASE)
# Combined log lines: ... "GET /health HTTP/1.1" 200 45
HTTP_LINE_STATUS_RE = re.compile(r"\bHTTP[/ ][\d.]+[\"']?\s+(\d{3})\b")
JSON_KEYS_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_]{1,40})"\s*:')
PY_DEF_RE = re.compile(r"^\s*(?:class|def|async\s+def)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
PY_FIELD_RE = re.compile(
    r"^\s{4,}([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_\[\]| .,]+?)(?:\s*=\s*(.+?))?\s*$",
    re.MULTILINE,
)
GIT_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
SYSTEMD_STATE_RE = re.compile(r"^([A-Za-z0-9_.@\-]+\.(?:service|socket|timer|target|mount))\s*[─\-]?\s*([a-z]+)", re.MULTILINE)
TRACEBACK_RE = re.compile(r"^(?:Traceback|(?:\w+\.)*\w+(?:Error|Exception|Warning)\b[:\s])", re.MULTILINE)
CAP_FOOTER_RE = re.compile(
    r"\[(?:Output capped at [^\]]*?Full output saved to:|Full output saved to:)\s*([^\]]+)\]"
)
EXIT_ERROR_RE = re.compile(
    r"\b(?:error|failed|failure|fatal|refused|denied|not found|no such file|traceback|exception|timeout)\b",
    re.IGNORECASE,
)


@dataclass
class WorkingMemoryConfig:
    enabled: bool = True
    db_path: Path | None = None
    state_vectors_dir: Path | None = None
    hot_turns: int = 4
    l1_token_budget: int = 1200
    soft_watermark_pct: float = 0.60
    hard_watermark_pct: float = 0.78
    kv_park_floor: int = 16384
    output_reserve: int = 3584
    max_facts_in_vector: int = 40
    max_auto_continue_hops: int = 2
    anti_thrash_reasoning_budget: int = 900
    l2_lookup_max_snippets: int = 2
    l2_min_fact_age_turns: int = 2
    promotion_salience_threshold: float = 0.6

    @classmethod
    def from_config_data(cls, data: dict[str, Any], llm_home: Path) -> WorkingMemoryConfig:
        raw = dict(data.get("working_memory") or {})
        cfg = cls()
        cfg.enabled = bool(raw.get("enabled", True))
        db_raw = str(raw.get("db_path") or "").strip()
        cfg.db_path = Path(db_raw).expanduser() if db_raw else llm_home / "working_memory.db"
        sv_raw = str(raw.get("state_vectors_dir") or "").strip()
        cfg.state_vectors_dir = Path(sv_raw).expanduser() if sv_raw else llm_home / "state_vectors"
        cfg.hot_turns = max(1, int(raw.get("hot_turns", 4)))
        cfg.l1_token_budget = max(200, int(raw.get("l1_token_budget", 1200)))
        cfg.soft_watermark_pct = min(0.95, max(0.3, float(raw.get("soft_watermark_pct", 0.60))))
        cfg.hard_watermark_pct = min(0.98, max(0.4, float(raw.get("hard_watermark_pct", 0.78))))
        cfg.kv_park_floor = int(raw.get("kv_park_floor", 16384))
        cfg.output_reserve = int(raw.get("output_reserve", 3584))
        cfg.max_facts_in_vector = max(5, int(raw.get("max_facts_in_vector", 40)))
        cfg.max_auto_continue_hops = max(0, int(raw.get("max_auto_continue_hops", 2)))
        cfg.anti_thrash_reasoning_budget = max(100, int(raw.get("anti_thrash_reasoning_budget", 900)))
        cfg.l2_lookup_max_snippets = max(0, int(raw.get("l2_lookup_max_snippets", 2)))
        cfg.l2_min_fact_age_turns = max(0, int(raw.get("l2_min_fact_age_turns", 2)))
        cfg.promotion_salience_threshold = float(raw.get("promotion_salience_threshold", 0.6))
        return cfg

    def effective_budget(self, max_context_budget: int) -> int:
        """KV-safe prompt budget: the 27B GDN park floor minus the generation reserve."""
        eff = int(max_context_budget)
        if self.kv_park_floor > 0:
            eff = min(eff, max(2048, self.kv_park_floor - self.output_reserve))
        return eff

    @property
    def soft_watermark(self) -> float:
        return self.soft_watermark_pct

    @property
    def hard_watermark(self) -> float:
        return self.hard_watermark_pct


# ---------------------------------------------------------------------------
# Smart output hygiene: collapse repetitive log lines before any char cap.
# ---------------------------------------------------------------------------

def _line_signature(line: str) -> str:
    """Normalize a log line so near-identical spam lines group together."""
    sig = re.sub(r"\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "<TS>", line)
    sig = re.sub(r"\b\d+\b", "<N>", sig)
    return sig.strip()


def _is_high_entropy_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if TRACEBACK_RE.search(s):
        return True
    if s.startswith(("{", "[", "<")) and s.endswith(("}", "]", ">")):
        return True
    if PY_DEF_RE.match(s):
        return True
    if "class " in s or "def " in s:
        return True
    if URL_RE.search(s):
        return True
    if "Traceback" in s or "File \"" in s:
        return True
    return False


def collapse_repeated_lines(
    text: str,
    min_repeat: int = 4,
    spool_ref: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Collapse runs of >= min_repeat near-identical lines into one + a notice.

    High-entropy lines (tracebacks, JSON/code definitions, URLs) are never collapsed.
    Returns (collapsed_text, stats).
    """
    if not text:
        return text, {"runs_collapsed": 0, "lines_collapsed": 0}
    lines = text.split("\n")
    out: list[str] = []
    runs = 0
    collapsed = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if _is_high_entropy_line(line):
            out.append(line)
            i += 1
            continue
        sig = _line_signature(line)
        j = i + 1
        while j < n and _line_signature(lines[j]) == sig and not _is_high_entropy_line(lines[j]):
            j += 1
        run_len = j - i
        if sig and run_len >= min_repeat:
            out.append(line)
            ref = spool_ref or "full output spool"
            out.append(f"[... {run_len - 1} similar lines collapsed; full log at {ref} ...]")
            runs += 1
            collapsed += run_len - 1
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out), {"runs_collapsed": runs, "lines_collapsed": collapsed}


# ---------------------------------------------------------------------------
# Deterministic fact & artifact extractor (zero PS4 token cost).
# ---------------------------------------------------------------------------

def _short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def _extract_json_top_keys(text: str, limit: int = 12) -> list[str]:
    keys: list[str] = []
    for k in JSON_KEYS_RE.findall(text):
        if k not in keys:
            keys.append(k)
        if len(keys) >= limit:
            break
    return keys


def _looks_like_json(text: str) -> bool:
    s = text.lstrip()
    return s.startswith("{") or s.startswith("[")


def _salience(fact_type: str, key: str, value: str) -> float:
    score = 0.5
    if fact_type in (FACT_TYPE_ERROR, FACT_TYPE_HTTP_STATUS):
        score += 0.35
    if fact_type in (FACT_TYPE_ENDPOINT, FACT_TYPE_SCHEMA, FACT_TYPE_CODE_DEF, FACT_TYPE_VOICE_ID):
        score += 0.25
    if fact_type == FACT_TYPE_SERVICE:
        score += 0.15
    joined = f"{key} {value}".lower()
    for kw in ("error", "failed", "status", "port", "url", "id:", "path", "class ", "def ", "voice"):
        if kw in joined:
            score += 0.05
    if len(value) > 400:
        score -= 0.1
    return round(min(1.0, max(0.05, score)), 4)


def extract_tool_facts(
    tool_name: str,
    args: dict[str, Any] | str | None,
    stdout: str,
    exit_code: int = 0,
    spool_path: str | None = None,
) -> list[dict[str, Any]]:
    """Parse a tool result into structured [VERIFIED] facts. Pure CPU, no LLM.

    Covers: endpoints & HTTP states, JSON schemas, code/schema discoveries,
    voice/service registries, ruled-out dead ends, and spool pointers.
    """
    facts: list[dict[str, Any]] = []
    text = stdout or ""
    now = time.time()

    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except Exception:
            args = {"_raw": args}
    args = args if isinstance(args, dict) else {}
    arg_str = json.dumps(args, ensure_ascii=False)

    def add(fact_type: str, key: str, value: str, source: str) -> None:
        key = key.strip()[:200]
        value = value.strip()[:600]
        if not key or not value:
            return
        facts.append(
            {
                "fact_type": fact_type,
                "key": key,
                "value": value,
                "source_ref": source,
                "confidence": "verified",
                "salience_score": _salience(fact_type, key, value),
                "created_at": now,
            }
        )

    src = f"{tool_name}({_short_hash(arg_str)})"

    # 1. Spool pointer with a deterministic 1-2 line summary + key matches.
    m_spool = CAP_FOOTER_RE.search(text)
    spool = (spool_path or "").strip() or (m_spool.group(1).strip() if m_spool else "")
    if spool:
        body = CAP_FOOTER_RE.sub("", text).strip()
        head_lines = [ln for ln in body.split("\n") if ln.strip()][:2]
        summary = " | ".join(ln.strip()[:140] for ln in head_lines) or "(see spool)"
        keys = _extract_json_top_keys(body, limit=6)
        if keys:
            summary += f" | json keys: {', '.join(keys)}"
        add(FACT_TYPE_SPOOL, spool, summary, src)

    # 2. Endpoints & URLs (from args and output).
    seen_urls: set[str] = set()
    for url in URL_RE.findall(f"{arg_str}\n{text}"):
        url = url.rstrip(".,;)]}")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        add(FACT_TYPE_ENDPOINT, url, f"observed via {tool_name}", src)

    # 3. HTTP status codes -> per-URL state where attributable, else global.
    statuses = HTTP_STATUS_RE.findall(text) + HTTP_LINE_STATUS_RE.findall(text)
    if statuses:
        worst = max(int(s) for s in statuses)
        detail = f"status {worst} seen ({len(statuses)} response line(s)) via {tool_name}"
        target = next(iter(seen_urls), "request")
        add(FACT_TYPE_HTTP_STATUS, str(target), detail, src)
        if worst >= 400:
            add(FACT_TYPE_ERROR, f"{target} http {worst}", f"HTTP {worst} from {target} (ruled-out path)", src)

    # 4. JSON top-level schemas.
    if _looks_like_json(text):
        keys = _extract_json_top_keys(text)
        if keys:
            add(FACT_TYPE_SCHEMA, f"json:{_short_hash(','.join(keys), 8)}", f"top-level keys: {', '.join(keys)}", src)

    # 5. Voice / service registries.
    if '"voices"' in text or "/v1/audio/voices" in arg_str or tool_name in ("voice_list", "tts"):
        for vid in re.findall(r'"id"\s*:\s*"([^"]{2,64})"', text):
            add(FACT_TYPE_VOICE_ID, vid, f"valid voice id observed via {tool_name}", src)
    for unit, state in SYSTEMD_STATE_RE.findall(text):
        add(FACT_TYPE_SERVICE, unit, f"systemd state: {state}", src)

    # 6. Code & schema discoveries. `grep -n` style output gets its
    #    line-number prefixes stripped first so class/def/field patterns match
    #    (the lookahead keeps the line's own indentation intact).
    norm_text = re.sub(r"(?m)^\s*\d+[:-](?=\s*\S)", "", text)
    for m_def in PY_DEF_RE.finditer(norm_text):
        kind = "class" if "class" in m_def.group(0) else "def"
        add(FACT_TYPE_CODE_DEF, f"{kind} {m_def.group(1)}", f"{kind} `{m_def.group(1)}` defined (from {tool_name} output)", src)
    fields = PY_FIELD_RE.findall(norm_text)
    if fields and "class" in norm_text:
        cls = PY_DEF_RE.search(norm_text)
        cls_name = cls.group(1) if cls else "?"
        parts: list[str] = []
        for name, type_name, default in fields[:8]:
            type_name = type_name.strip()
            default = (default or "").strip().rstrip(",")
            if len(default) > 64:
                default = default[:61] + "..."
            parts.append(f"{name}: {type_name} = {default}" if default else f"{name}: {type_name}")
        add(FACT_TYPE_SCHEMA, f"pydantic:{cls_name}", f"fields: {', '.join(parts)}", src)
    paths_text = URL_RE.sub(" ", text)
    paths_args = URL_RE.sub(" ", arg_str)
    for path in dict.fromkeys(PATH_RE.findall(paths_args) + PATH_RE.findall(paths_text)):
        if path.count("/") < 2 and not path.startswith("~/"):
            continue
        add(FACT_TYPE_FILE, path, f"touched via {tool_name}", src)
    if tool_name in ("read_file", "write_file", "edit_file"):
        for key in ("path", "file_path", "target_file"):
            p = str(args.get(key) or "").strip()
            if p:
                rng = f" lines {args.get('line_start')}-{args.get('line_end')}" if args.get("line_start") else ""
                h = _short_hash(text) if text else "empty"
                add(FACT_TYPE_FILE, p, f"{tool_name}{rng} | content sha256:{h} | {len(text)} chars", src)

    # 7. Git discoveries.
    if tool_name == "run_shell" and ("git log" in arg_str or "git show" in arg_str or "commit" in text[:200].lower()):
        for h in GIT_HASH_RE.findall(text)[:5]:
            line = next((ln.strip() for ln in text.split("\n") if h in ln), "")
            add(FACT_TYPE_GIT, h, line[:200] or f"commit {h}", src)

    # 8. Errors & ruled-out dead ends.
    if exit_code != 0:
        first_err = next((ln.strip() for ln in text.split("\n") if EXIT_ERROR_RE.search(ln)), text.strip().split("\n")[0] if text.strip() else "")
        add(FACT_TYPE_ERROR, f"{tool_name} exit {exit_code}", f"exit_code={exit_code}: {first_err[:220]}", src)
    elif EXIT_ERROR_RE.search(text) and not _looks_like_json(text):
        err_lines = [ln.strip() for ln in text.split("\n") if EXIT_ERROR_RE.search(ln)][:2]
        add(FACT_TYPE_ERROR, f"{tool_name} signal", " | ".join(err_lines)[:240], src)

    # 9. Dedupe by (fact_type, key) keeping highest salience.
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for f in facts:
        k = (f["fact_type"], f["key"])
        if k not in best or f["salience_score"] > best[k]["salience_score"]:
            best[k] = f
    return list(best.values())


# ---------------------------------------------------------------------------
# SQLite WAL + FTS5 store.
# ---------------------------------------------------------------------------

class WorkingMemoryDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR REPLACE INTO wm_meta(k, v) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Additive migrations for DBs created by earlier builds."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(wm_facts)").fetchall()}
        if "turn_index" not in cols:
            self._conn.execute(
                "ALTER TABLE wm_facts ADD COLUMN turn_index INTEGER NOT NULL DEFAULT 0"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wm_facts_turn ON wm_facts(session_id, turn_index)"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def integrity_check(self) -> str:
        # Fresh short-lived connection: an external VACUUM/checkpoint must not
        # wedge the health signal via a stale long-lived connection.
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            try:
                row = conn.execute("PRAGMA integrity_check").fetchone()
                return str(row[0]) if row else "unknown"
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - defensive
            return f"error: {exc}"

    # -- facts ------------------------------------------------------------
    def add_facts(self, session_id: str, epoch: int, facts: list[dict[str, Any]], turn_index: int = 0) -> int:
        if not facts:
            return 0
        with self._lock:
            cur = self._conn.cursor()
            for f in facts:
                cur.execute(
                    """INSERT INTO wm_facts(session_id, epoch, turn_index, fact_type, key, value, source_ref,
                                            confidence, salience_score, created_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(session_id, fact_type, key)
                       DO UPDATE SET value=excluded.value, salience_score=excluded.salience_score,
                                     source_ref=excluded.source_ref, epoch=excluded.epoch""",
                    (
                        session_id,
                        epoch,
                        int(f.get("turn_index", turn_index)),
                        f["fact_type"],
                        f["key"],
                        f["value"],
                        f.get("source_ref"),
                        f.get("confidence", "verified"),
                        float(f.get("salience_score", 0.5)),
                        float(f.get("created_at", time.time())),
                    ),
                )
                cur.execute(
                    "INSERT INTO wm_fts(content, source_ref, session_id, epoch) VALUES(?,?,?,?)",
                    (f"{f['fact_type']}: {f['key']} = {f['value']}", f.get("source_ref"), session_id, epoch),
                )
            self._conn.commit()
        return len(facts)

    def facts_for_turn(self, session_id: str, turn_index: int, limit: int = 8) -> list[dict[str, Any]]:
        """Facts extracted during one specific turn (deterministic delta source)."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT fact_type, key, value, salience_score FROM wm_facts
                   WHERE session_id = ? AND turn_index = ?
                   ORDER BY salience_score DESC, id DESC LIMIT ?""",
                (session_id, turn_index, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def facts_for_vector(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT fact_type, key, value, source_ref, salience_score, epoch FROM wm_facts
                   WHERE session_id = ? ORDER BY salience_score DESC, id DESC LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def all_facts(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM wm_facts WHERE session_id = ? ORDER BY salience_score DESC, id DESC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def facts_count(self, session_id: str | None = None) -> int:
        with self._lock:
            if session_id:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM wm_facts WHERE session_id = ?", (session_id,)
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) FROM wm_facts").fetchone()
        return int(row[0]) if row else 0

    def error_facts(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT key, value, source_ref FROM wm_facts
                   WHERE session_id = ? AND fact_type = ? ORDER BY id DESC LIMIT ?""",
                (session_id, FACT_TYPE_ERROR, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- L2 FTS5 ----------------------------------------------------------
    def save_episode(
        self,
        session_id: str,
        epoch: int,
        kind: str,
        content: str,
        source_ref: str | None = None,
        turn_index: int = 0,
    ) -> int:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO wm_episodes(session_id, epoch, turn_index, kind, content, source_ref, created_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (session_id, epoch, turn_index, kind, content[:4000], source_ref, time.time()),
            )
            cur.execute(
                "INSERT INTO wm_fts(content, source_ref, session_id, epoch) VALUES(?,?,?,?)",
                (content[:4000], source_ref, session_id, epoch),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def search_l2(self, session_id: str, query: str, limit: int = 2, min_chars: int = 3) -> list[dict[str, Any]]:
        """Fast FTS5 lookup for surgical snippets absent from L1. Target <15 ms."""
        terms = [t for t in re.findall(r"[A-Za-z0-9_]{3,}", query or "")][:8]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        t0 = time.perf_counter()
        with self._lock:
            rows = self._conn.execute(
                """SELECT e.content, e.source_ref, e.kind, e.epoch, e.turn_index
                   FROM wm_fts f JOIN wm_episodes e ON e.rowid = f.rowid
                   WHERE wm_fts MATCH ? AND f.session_id = ?
                   ORDER BY e.id DESC LIMIT ?""",
                (match, session_id, limit * 3),
            ).fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = [dict(r) for r in rows[:limit]]
        for r in out:
            r["lookup_ms"] = round(elapsed_ms, 2)
        return out

    # -- epochs ------------------------------------------------------------
    def current_epoch(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(epoch) AS e FROM wm_epochs WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row["e"]) if row and row["e"] else 1

    def epoch_record(self, session_id: str, epoch: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM wm_epochs WHERE session_id = ? AND epoch = ?", (session_id, epoch)
            ).fetchone()
        return dict(row) if row else None

    def latest_epoch_record(self, session_id: str) -> dict[str, Any] | None:
        ep = self.current_epoch(session_id)
        return self.epoch_record(session_id, ep)

    def save_epoch(
        self,
        session_id: str,
        epoch: int,
        vector_text: str,
        checkpoint_path: str | None,
        token_estimate: int,
        facts_count: int,
        anchored_turns: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO wm_epochs(session_id, epoch, vector_text, checkpoint_path, token_estimate,
                                          facts_count, anchored_turns, created_at)
                   VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(session_id, epoch) DO UPDATE SET
                       vector_text=excluded.vector_text, checkpoint_path=excluded.checkpoint_path,
                       token_estimate=excluded.token_estimate, facts_count=excluded.facts_count,
                       anchored_turns=excluded.anchored_turns""",
                (session_id, epoch, vector_text, checkpoint_path, token_estimate, facts_count, anchored_turns, time.time()),
            )
            self._conn.execute(
                "INSERT INTO wm_fts(content, source_ref, session_id, epoch) VALUES(?,?,?,?)",
                (vector_text[:4000], checkpoint_path, session_id, epoch),
            )
            self._conn.commit()

    # -- stats -------------------------------------------------------------
    def stats(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            def one(sql: str, params: tuple[Any, ...] = ()) -> int:
                row = self._conn.execute(sql, params).fetchone()
                return int(row[0]) if row and row[0] is not None else 0

            epochs = one("SELECT COUNT(*) FROM wm_epochs") if not session_id else one(
                "SELECT COUNT(*) FROM wm_epochs WHERE session_id = ?", (session_id,)
            )
            episodes = one("SELECT COUNT(*) FROM wm_episodes") if not session_id else one(
                "SELECT COUNT(*) FROM wm_episodes WHERE session_id = ?", (session_id,)
            )
        return {
            "db_path": str(self.db_path),
            "facts_count": self.facts_count(session_id),
            "epochs": epochs,
            "episodes": episodes,
            "integrity": self.integrity_check(),
        }


# ---------------------------------------------------------------------------
# L1 State Vector compiler (deterministic Stage A; YAML-lite tagged blocks).
# ---------------------------------------------------------------------------

STATE_DELTA_RE = re.compile(r"\n*<STATE_DELTA>[\s\S]*?</STATE_DELTA>\s*$")


def _strip_state_delta(content: str) -> str:
    return STATE_DELTA_RE.sub("", content).rstrip()


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 3)


def compile_state_vector(
    db: WorkingMemoryDB,
    session_id: str,
    epoch: int,
    objective: str | None = None,
    next_step_cursor: str | None = None,
    decisions_locked: list[str] | None = None,
    max_facts: int = 40,
    token_budget: int = 1200,
    extra_sections: dict[str, list[str]] | None = None,
) -> str:
    """Stage A deterministic State Vector compile from SQLite (<50 ms).

    Sections: OBJECTIVE, VERIFIED_FACTS, FILES_AND_ARTIFACTS, RULED_OUT,
    DECISIONS_LOCKED, NEXT_STEP_CURSOR. Ultra-compact tagged blocks, no JSON bloat.
    """
    facts = db.facts_for_vector(session_id, limit=max_facts * 2)
    lines: list[str] = [f'<WORKING_MEMORY_STATE_VECTOR epoch="{epoch}">']

    def emit(section: str, items: list[str], cap_tokens: int) -> None:
        if not items:
            return
        lines.append(f"[{section}]")
        used = 0
        for it in items:
            t = _est_tokens(it)
            if used + t > cap_tokens:
                break
            lines.append(it)
            used += t
        lines.append(f"[/{section}]")

    emit("OBJECTIVE", [objective.strip()] if objective else [], 120)

    vf: list[str] = []
    files: list[str] = []
    ruled: list[str] = []
    for f in facts:
        tag = f"[VERIFIED] {f['fact_type']}: {f['key']} = {f['value']}"
        if f["fact_type"] == FACT_TYPE_ERROR:
            ruled.append(tag)
        elif f["fact_type"] in (FACT_TYPE_FILE, FACT_TYPE_SPOOL):
            files.append(tag)
        else:
            vf.append(tag)
    emit("VERIFIED_FACTS", vf, int(token_budget * 0.55))
    emit("FILES_AND_ARTIFACTS", files, int(token_budget * 0.2))
    emit("RULED_OUT", ruled, int(token_budget * 0.15))
    emit(
        "DECISIONS_LOCKED",
        [d.strip() for d in (decisions_locked or []) if d.strip()],
        int(token_budget * 0.15),
    )
    emit("NEXT_STEP_CURSOR", [next_step_cursor.strip()] if next_step_cursor else [], 120)

    if extra_sections:
        for name, items in extra_sections.items():
            emit(name, items, 150)

    lines.append("</WORKING_MEMORY_STATE_VECTOR>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Service facade (used by app.py, context_refresh.py and the CLI).
# ---------------------------------------------------------------------------

class WorkingMemoryService:
    def __init__(self, cfg: WorkingMemoryConfig) -> None:
        self.cfg = cfg
        self._db: WorkingMemoryDB | None = None
        self._db_lock = threading.Lock()
        self.last_error: str = ""
        self.turn_counter: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled and self._db is not None

    def open(self) -> bool:
        if not self.cfg.enabled:
            return False
        try:
            with self._db_lock:
                if self._db is None:
                    assert self.cfg.db_path is not None
                    self._db = WorkingMemoryDB(self.cfg.db_path)
            return True
        except Exception as exc:  # pragma: no cover - defensive
            self.last_error = str(exc)
            log.warning("working memory db unavailable: %s", exc)
            return False

    def begin_turn(self, session_id: str) -> int:
        """Reserve the next per-session turn index (monotonic across rollovers)."""
        n = self.turn_counter.get(session_id, 0) + 1
        self.turn_counter[session_id] = n
        return n

    @property
    def db(self) -> WorkingMemoryDB | None:
        return self._db

    def close(self) -> None:
        with self._db_lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # -- ingestion ---------------------------------------------------------
    def ingest_tool_result(
        self,
        session_id: str,
        tool_name: str,
        args: dict[str, Any] | str | None,
        result_text: str,
        exit_code: int = 0,
        spool_path: str | None = None,
        turn_index: int = 0,
    ) -> int:
        if not self.open() or self._db is None:
            return 0
        facts = extract_tool_facts(tool_name, args, result_text, exit_code, spool_path)
        if not facts:
            return 0
        epoch = self._db.current_epoch(session_id)
        return self._db.add_facts(session_id, epoch, facts, turn_index=turn_index)

    def ingest_conversation_turns(
        self,
        session_id: str,
        turns: list[list[dict[str, Any]]],
        turn_offset: int = 0,
    ) -> int:
        """Deterministically extract facts and L2 episodic digests from conversational
        and tool turns so non-tool chat sessions retain key specs, constraints, and
        decisions across compactions and epoch rollovers."""
        if not self.open() or self._db is None or not turns:
            return 0
        epoch = self._db.current_epoch(session_id)
        now = time.time()
        extracted: list[dict[str, Any]] = []

        for idx, block in enumerate(turns):
            t_idx = turn_offset + idx + 1
            user_texts: list[str] = []
            asst_texts: list[str] = []
            for m in block:
                role = str(m.get("role") or "")
                content = str(m.get("content") or "").strip()
                if not content:
                    continue
                if role == "tool":
                    t_name = str(m.get("name") or "tool")
                    tool_facts = extract_tool_facts(t_name, None, content, 0, None)
                    extracted.extend(tool_facts)
                elif role == "user" and not content.startswith("/"):
                    clean_u = re.sub(r"<STATE_DELTA>[\s\S]*?</STATE_DELTA>", "", content).strip()
                    if clean_u:
                        user_texts.append(clean_u)
                elif role == "assistant":
                    asst_texts.append(content)

            u_join = " ".join(" ".join(u.split()) for u in user_texts)[:320]
            a_join = " ".join(" ".join(a.split()) for a in asst_texts)[:360]
            if u_join or a_join:
                digest = f"Turn {t_idx}: U: {u_join[:180]}" + (f" -> A: {a_join[:200]}" if a_join else "")
                self._db.save_episode(session_id, epoch, "turn", digest, f"turn:{t_idx}", t_idx)

            if u_join:
                extracted.append(
                    {
                        "fact_type": FACT_TYPE_DECISION,
                        "key": f"turn_{t_idx}_context",
                        "value": (f"User: {u_join[:180]}" + (f" | Reply: {a_join[:180]}" if a_join else ""))[:420],
                        "source_ref": f"chat_turn:{t_idx}",
                        "confidence": "verified",
                        "salience_score": 0.65,
                        "created_at": now,
                    }
                )

            combined = f"{u_join}\n{a_join}"
            for url in URL_RE.findall(combined)[:3]:
                extracted.append(
                    {
                        "fact_type": FACT_TYPE_ENDPOINT,
                        "key": url[:180],
                        "value": "referenced in conversation",
                        "source_ref": f"chat_turn:{t_idx}",
                        "confidence": "verified",
                        "salience_score": 0.7,
                        "created_at": now,
                    }
                )
            for pth in PATH_RE.findall(combined)[:3]:
                if len(pth) > 4 and not pth.startswith("//"):
                    extracted.append(
                        {
                            "fact_type": FACT_TYPE_FILE,
                            "key": pth[:180],
                            "value": "referenced path",
                            "source_ref": f"chat_turn:{t_idx}",
                            "confidence": "verified",
                            "salience_score": 0.6,
                            "created_at": now,
                        }
                    )

        if not extracted:
            return 0
        return self._db.add_facts(session_id, epoch, extracted, turn_index=turn_offset + len(turns))

    def record_turn(self, session_id: str, digest: str, source_ref: str | None = None) -> int:
        """Store a compacted turn bundle/digest as an L2 episode (no counter bump:
        turn indexes are reserved by begin_turn)."""
        if not self.open() or self._db is None or not digest.strip():
            return 0
        epoch = self._db.current_epoch(session_id)
        n = self.turn_counter.get(session_id, 0)
        return self._db.save_episode(session_id, epoch, "turn", digest, source_ref, n)

    # -- Zone 1 rendering ---------------------------------------------------
    def render_zone1(self, session_id: str, objective: str | None = None) -> str:
        """Epoch-pinned L1 vector. Byte-identical between rollovers by construction:
        rendered from the frozen epoch record when one exists, else compiled and frozen."""
        if not self.open() or self._db is None:
            return ""
        rec = self._db.latest_epoch_record(session_id)
        if rec and rec.get("vector_text"):
            return str(rec["vector_text"])
        epoch = self._db.current_epoch(session_id)
        vector = compile_state_vector(
            self._db,
            session_id,
            epoch,
            objective=objective,
            max_facts=self.cfg.max_facts_in_vector,
            token_budget=self.cfg.l1_token_budget,
        )
        if self._db.facts_count(session_id) > 0 or epoch > 1:
            self._db.save_epoch(
                session_id, epoch, vector, None, _est_tokens(vector), self._db.facts_count(session_id), 0
            )
        return vector

    def anchored_turns(self, session_id: str) -> int:
        if not self.open() or self._db is None:
            return 0
        rec = self._db.latest_epoch_record(session_id)
        return int(rec.get("anchored_turns") or 0) if rec else 0

    # -- Zone 2 delta ---------------------------------------------------------
    def build_state_delta(self, session_id: str, turn_index: int, latest_user_text: str = "") -> str:
        """Tiny volatile tail for ONE user turn: facts extracted during that turn
        (deterministic per turn index => byte-stable across re-renders, which the
        PS4 KV prefix cache requires) plus up to 2 L2 surgical snippets."""
        if not self.open() or self._db is None:
            return ""
        items: list[str] = []
        for f in self._db.facts_for_turn(session_id, turn_index, limit=8):
            items.append(f"[VERIFIED] {f['fact_type']}: {f['key']} = {f['value']}")
        if self.cfg.l2_lookup_max_snippets > 0 and latest_user_text:
            for hit in self._db.search_l2(session_id, latest_user_text, self.cfg.l2_lookup_max_snippets):
                if hit.get("turn_index") == turn_index:
                    continue
                snippet = " ".join(str(hit["content"]).split())[:220]
                items.append(f"[L2-RECALL] {snippet}")
        if not items:
            return ""
        return "<STATE_DELTA>\n" + "\n".join(items[:8]) + "\n</STATE_DELTA>"

    def attach_turn_deltas(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
        current_turn_index: int,
    ) -> list[dict[str, Any]]:
        """Attach a deterministic per-turn <STATE_DELTA> footer to every user message
        in the window: the message k turns back gets the delta of the turn k turns
        back. Re-rendering the same window therefore yields byte-identical output,
        so previously cached KV prefixes stay valid."""
        copied = [dict(m) for m in messages]
        user_positions = [i for i, m in enumerate(copied) if m.get("role") == "user" and isinstance(m.get("content"), str)]
        total_users = self.turn_counter.get(session_id, current_turn_index)
        for pos in user_positions:
            users_after = sum(1 for j in user_positions if j > pos)
            turn_idx = total_users - users_after
            content = _strip_state_delta(str(copied[pos]["content"]))
            delta = self.build_state_delta(session_id, turn_idx, content)
            copied[pos]["content"] = f"{content}\n\n{delta}" if delta else content
        return copied

    # -- L3 promotion -----------------------------------------------------------
    def promote_to_rag(
        self,
        llm_home: Path,
        ingest_fn: Any | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Export durable verified facts to technical_docs/auto_learned/ and re-index rag.db."""
        if not self.open() or self._db is None:
            return {"ok": False, "error": "working memory disabled or db unavailable"}
        sessions = [session_id] if session_id else self._all_sessions()
        out_dir = llm_home / "technical_docs" / "auto_learned"
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        total_facts = 0
        for sid in sessions:
            facts = [
                f
                for f in self._db.all_facts(sid)
                if f["fact_type"] in DURABLE_FACT_TYPES
                and float(f.get("salience_score") or 0) >= self.cfg.promotion_salience_threshold
            ]
            if not facts:
                continue
            total_facts += len(facts)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            safe_sid = re.sub(r"[^A-Za-z0-9_.\-]+", "_", sid)[:48] or "session"
            path = out_dir / f"wm_promoted_{safe_sid}_{stamp}.md"
            lines = [
                f"# Auto-learned durable facts (session {sid})",
                "",
                f"Promoted by garlic-hub Working Memory engine at {time.strftime('%Y-%m-%d %H:%M:%S')}.",
                "",
            ]
            for f in facts:
                lines.append(f"- **[{f['fact_type']}]** `{f['key']}` — {f['value']} (source: {f.get('source_ref') or 'n/a'})")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(str(path))
        ingest_result: dict[str, Any] = {}
        if ingest_fn is not None and written:
            try:
                ingest_result = ingest_fn()
            except Exception as exc:  # pragma: no cover - defensive
                ingest_result = {"ok": False, "error": str(exc)}
        return {"ok": True, "files": written, "facts_promoted": total_facts, "ingest": ingest_result}

    def _all_sessions(self) -> list[str]:
        if self._db is None:
            return []
        with self._db._lock:
            rows = self._db._conn.execute("SELECT DISTINCT session_id FROM wm_facts").fetchall()
        return [str(r[0]) for r in rows]

    def health(self) -> dict[str, Any]:
        if not self.cfg.enabled:
            return {"active": False, "db_ok": False, "epochs": 0, "facts_count": 0, "error": "disabled"}
        ok = self.open()
        stats = self._db.stats() if ok and self._db else {}
        return {
            "active": ok,
            "db_ok": ok and stats.get("integrity") == "ok",
            "epochs": stats.get("epochs", 0),
            "facts_count": stats.get("facts_count", 0),
            "episodes": stats.get("episodes", 0),
            "db_path": stats.get("db_path"),
            "error": self.last_error if not ok else "",
        }
