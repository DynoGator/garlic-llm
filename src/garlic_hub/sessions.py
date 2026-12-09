"""
Per-Turn Session Autosave & Strict Thread ID Manager.
Strict Thread ID Format: YYYY-MON-DD-HH:MM_THREE_WORD_DESCRIPTION
(e.g., 2026-DEC-07-16:51_LLM_DEV_WORK)
Saves both <thread_id>.json and <thread_id>.md into LLM_HOME/sessions/
and triggers non-blocking SQLite FTS5 indexing into rag.db.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

MONTHS_UPPER = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")

THREAD_ID_RE = re.compile(
    r"^\d{4}-(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)-\d{2}-\d{2}:\d{2}_[A-Z0-9]+_[A-Z0-9]+_[A-Z0-9]+$"
)

STOPWORDS = {
    "A", "AN", "AND", "ARE", "AS", "AT", "BE", "BUT", "BY", "CAN", "DO", "FOR", "FROM",
    "GET", "GIVE", "HAVE", "HELLO", "HELP", "HEY", "HI", "HOW", "I", "IF", "IN", "INTO",
    "IS", "IT", "ITS", "LET", "MAKE", "ME", "MY", "OF", "ON", "OR", "OUR", "PLEASE", "RUN",
    "SHOW", "SO", "TELL", "THAT", "THE", "THIS", "TO", "UP", "US", "USE", "USING", "WE",
    "WHAT", "WHEN", "WHERE", "WHICH", "WHO", "WHY", "WILL", "WITH", "WOULD", "YOU", "YOUR",
}


def is_valid_thread_id(thread_id: str) -> bool:
    return bool(THREAD_ID_RE.match(thread_id or ""))


def extract_three_words(subject_text: str) -> tuple[str, str, str]:
    tokens = [t.upper() for t in re.findall(r"[A-Za-z0-9]+", subject_text or "")]
    meaningful = [t[:18] for t in tokens if len(t) >= 2 and t not in STOPWORDS]
    if len(meaningful) < 3:
        for t in tokens:
            up = t[:18]
            if up and up not in meaningful:
                meaningful.append(up)
            if len(meaningful) >= 3:
                break
    defaults = ["LOCAL", "AGENT", "SESSION"]
    while len(meaningful) < 3:
        meaningful.append(defaults[len(meaningful)])
    return meaningful[0], meaningful[1], meaningful[2]


def format_timestamp_prefix(dt: datetime | None = None) -> str:
    now = dt or datetime.now()
    mon = MONTHS_UPPER[now.month - 1]
    return f"{now.year:04d}-{mon}-{now.day:02d}-{now.hour:02d}:{now.minute:02d}"


def build_strict_thread_id(
    subject_text: str,
    sessions_dir: Path | None = None,
    dt: datetime | None = None,
) -> str:
    prefix = format_timestamp_prefix(dt)
    w1, w2, w3 = extract_three_words(subject_text)
    candidate = f"{prefix}_{w1}_{w2}_{w3}"
    if sessions_dir and (sessions_dir / f"{candidate}.json").exists():
        n = 2
        while (sessions_dir / f"{prefix}_{w1}_{w2}_{w3}{n}.json").exists():
            n += 1
        candidate = f"{prefix}_{w1}_{w2}_{w3}{n}"
    return candidate


_REASONING_DETAILS_RE = re.compile(r"<details>\s*<summary>\s*Reasoning\s*</summary>[\s\S]*?</details>", re.IGNORECASE)
_INLINE_THINK_RE = re.compile(r"<(?:think|thought)\b[^>]*>[\s\S]*?</(?:think|thought)\s*>", re.IGNORECASE)
_CAPPED_BLOCK_RE = re.compile(
    r"\[(?:Output capped|Full (?:raw )?output saved to:|Tool result shortened|Output truncated at max_tokens)[^\]]*\]",
    re.IGNORECASE,
)


def _sanitize_markdown_content(raw_text: str) -> str:
    """Strip reasoning blocks and tool-capping/truncation notices from RAG Markdown transcripts."""
    if not raw_text:
        return ""
    cleaned = _REASONING_DETAILS_RE.sub("", raw_text)
    cleaned = _INLINE_THINK_RE.sub("", cleaned)
    cleaned = _CAPPED_BLOCK_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def render_session_markdown(doc: dict[str, Any]) -> str:
    """
    Render a clean RAG-safe Markdown transcript containing ONLY user messages and final
    assistant answers (no ## TOOL dumps, reasoning traces, tool_calls, or [Output capped ...] noise).
    Full tool calls/outputs remain preserved in <thread_id>.json for UI reload.
    """
    tid = str(doc.get("id") or "UNKNOWN_SESSION")
    title = doc.get("title") or tid
    slug_words = [w.lower() for w in tid.split("_")[1:4]]
    models_used = doc.get("models_used") or ([doc["model"]] if doc.get("model") else [])
    tags = ["session", tid] + slug_words + [re.sub(r"[^a-zA-Z0-9._-]+", "-", m.lower()) for m in models_used if m]
    dedup_tags = ", ".join(dict.fromkeys(t for t in tags if t))

    lines = [
        f"# Session {tid}",
        f"tags: {dedup_tags}",
        f"title: {title}",
        f"updated_at: {datetime.fromtimestamp(doc.get('updated_at', time.time())).isoformat(timespec='seconds')}",
        f"models: {', '.join(models_used) if models_used else 'unknown'}",
        "",
    ]
    for msg in doc.get("messages") or []:
        role_low = str(msg.get("role") or "").strip().lower()
        if role_low not in ("user", "assistant"):
            continue

        raw_content = str(msg.get("content") or "")
        if role_low == "user" and raw_content.lstrip().startswith("[Tool Output for "):
            continue
        if role_low == "assistant":
            # Exclude intermediate tool-invocation turns and raw fallback tool dumps from RAG .md
            if msg.get("tool_calls"):
                continue
            if raw_content.lstrip().startswith("Findings collected from the tool results in this turn:"):
                continue

        clean_body = _sanitize_markdown_content(raw_content)
        if not clean_body:
            continue

        model_tag = f" ({msg['model']})" if (role_low == "assistant" and msg.get("model")) else ""
        lines.append(f"## {role_low.upper()}{model_tag}")
        lines.append(clean_body)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def rebuild_session_markdowns(sessions_dir: Path | str) -> int:
    """Regenerate all <thread_id>.md transcripts from their authoritative <thread_id>.json files."""
    target_dir = Path(sessions_dir).expanduser().resolve()
    if not target_dir.is_dir():
        return 0
    rebuilt = 0
    for jf in sorted(target_dir.glob("*.json")):
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        doc.setdefault("id", jf.stem)
        md_path = target_dir / f"{jf.stem}.md"
        md_path.write_text(render_session_markdown(doc), encoding="utf-8")
        rebuilt += 1
    return rebuilt


class SessionManager:
    def __init__(self, sessions_dir: Path, on_index_trigger: Callable[[], None] | None = None) -> None:
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.on_index_trigger = on_index_trigger
        self._index_state_lock = threading.Lock()
        self._index_running = False
        self._index_pending = False

    def _validate_or_create_id(self, requested_id: str | None, fallback_subject: str) -> str:
        if requested_id and is_valid_thread_id(requested_id):
            return requested_id
        return build_strict_thread_id(fallback_subject, sessions_dir=self.sessions_dir)

    def save_session(
        self,
        messages: list[dict[str, Any]],
        thread_id: str | None = None,
        title: str | None = None,
        active_model_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        first_user_text = ""
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
                first_user_text = m["content"].strip()
                break

        subject_seed = (title or "").strip() or first_user_text or "LOCAL AGENT SESSION"
        tid = self._validate_or_create_id(thread_id, subject_seed)

        json_path = self.sessions_dir / f"{tid}.json"
        md_path = self.sessions_dir / f"{tid}.md"

        existing_models: list[str] = []
        created_at = time.time()
        if json_path.is_file():
            try:
                old = json.loads(json_path.read_text(encoding="utf-8"))
                created_at = float(old.get("created_at", created_at))
                existing_models = list(old.get("models_used") or [])
            except Exception:
                pass

        for m in messages:
            m_mod = m.get("model")
            if isinstance(m_mod, str) and m_mod and m_mod != "disconnected" and m_mod not in existing_models:
                existing_models.append(m_mod)
        if active_model_id and active_model_id != "disconnected" and active_model_id not in existing_models:
            existing_models.append(active_model_id)

        display_title = (title or "").strip()
        if not display_title:
            display_title = first_user_text.splitlines()[0][:72] if first_user_text else " ".join(tid.split("_")[1:])

        now = time.time()
        doc: dict[str, Any] = {
            "id": tid,
            "title": display_title,
            "created_at": created_at,
            "updated_at": now,
            "active_model_id": active_model_id or (existing_models[-1] if existing_models else "unknown"),
            "models_used": existing_models,
            "message_count": len(messages),
            "metadata": metadata or {},
            "messages": messages,
        }

        json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(render_session_markdown(doc), encoding="utf-8")

        self._trigger_async_index()
        return doc

    def _run_coalesced_index(self) -> None:
        if not self.on_index_trigger:
            return
        while True:
            try:
                self.on_index_trigger()
            except Exception:
                pass
            with self._index_state_lock:
                if self._index_pending:
                    self._index_pending = False
                    continue
                self._index_running = False
                return

    def _trigger_async_index(self) -> None:
        if not self.on_index_trigger:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.on_index_trigger()
            return
        with self._index_state_lock:
            if self._index_running:
                self._index_pending = True
                return
            self._index_running = True
        loop.run_in_executor(None, self._run_coalesced_index)

    def list_sessions(self, query: str = "") -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        results: list[dict[str, Any]] = []
        for jf in self.sessions_dir.glob("*.json"):
            try:
                doc = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            tid = str(doc.get("id") or jf.stem)
            title = str(doc.get("title") or tid)
            models_used = doc.get("models_used") or []
            if q:
                haystack_parts = [tid.lower(), title.lower(), " ".join(str(x).lower() for x in models_used)]
                for m in doc.get("messages") or []:
                    if isinstance(m.get("content"), str):
                        haystack_parts.append(m["content"][:400].lower())
                if q not in " ".join(haystack_parts):
                    continue
            results.append(
                {
                    "id": tid,
                    "title": title,
                    "created_at": doc.get("created_at", jf.stat().st_mtime),
                    "updated_at": doc.get("updated_at", jf.stat().st_mtime),
                    "active_model_id": doc.get("active_model_id", ""),
                    "models_used": models_used,
                    "message_count": len(doc.get("messages") or []),
                }
            )
        results.sort(key=lambda x: float(x.get("updated_at") or 0), reverse=True)
        return results

    def get_session(self, thread_id: str) -> dict[str, Any] | None:
        if not is_valid_thread_id(thread_id):
            return None
        jf = self.sessions_dir / f"{thread_id}.json"
        if not jf.is_file():
            return None
        return json.loads(jf.read_text(encoding="utf-8"))

    def get_session_markdown(self, thread_id: str) -> str | None:
        doc = self.get_session(thread_id)
        if not doc:
            return None
        mf = self.sessions_dir / f"{thread_id}.md"
        if mf.is_file():
            return mf.read_text(encoding="utf-8")
        return render_session_markdown(doc)

    def rename_session(self, thread_id: str, new_three_words_or_title: str) -> dict[str, Any] | None:
        doc = self.get_session(thread_id)
        if not doc:
            return None
        prefix = thread_id.split("_", 1)[0]
        w1, w2, w3 = extract_three_words(new_three_words_or_title)
        new_id = f"{prefix}_{w1}_{w2}_{w3}"
        if new_id != thread_id and (self.sessions_dir / f"{new_id}.json").exists():
            n = 2
            while (self.sessions_dir / f"{prefix}_{w1}_{w2}_{w3}{n}.json").exists():
                n += 1
            new_id = f"{prefix}_{w1}_{w2}_{w3}{n}"

        old_json = self.sessions_dir / f"{thread_id}.json"
        old_md = self.sessions_dir / f"{thread_id}.md"
        if new_id != thread_id:
            old_json.unlink(missing_ok=True)
            old_md.unlink(missing_ok=True)

        return self.save_session(
            messages=doc.get("messages") or [],
            thread_id=new_id,
            title=new_three_words_or_title.strip(),
            active_model_id=doc.get("active_model_id"),
            metadata=doc.get("metadata"),
        )

    def delete_session(self, thread_id: str) -> bool:
        if not is_valid_thread_id(thread_id):
            return False
        jf = self.sessions_dir / f"{thread_id}.json"
        mf = self.sessions_dir / f"{thread_id}.md"
        existed = jf.exists() or mf.exists()
        jf.unlink(missing_ok=True)
        mf.unlink(missing_ok=True)
        if existed:
            self._trigger_async_index()
        return existed

    def rebuild_markdown_transcripts(self) -> int:
        count = rebuild_session_markdowns(self.sessions_dir)
        if count > 0:
            self._trigger_async_index()
        return count

    def import_legacy_threads(self, legacy_dir: Path) -> int:
        """Non-destructively migrate any legacy thr_*.json conversations into strict session IDs."""
        if not legacy_dir.is_dir():
            return 0
        existing_legacy_ids = set()
        for jf in self.sessions_dir.glob("*.json"):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                leg = (d.get("metadata") or {}).get("legacy_id")
                if leg:
                    existing_legacy_ids.add(leg)
            except Exception:
                pass

        imported = 0
        for lf in sorted(legacy_dir.glob("*.json")):
            try:
                raw = json.loads(lf.read_text(encoding="utf-8"))
            except Exception:
                continue
            old_id = str(raw.get("id") or lf.stem)
            if old_id in existing_legacy_ids:
                continue
            msgs = raw.get("messages") or []
            if not msgs:
                continue
            ts = float(raw.get("updated_at") or lf.stat().st_mtime)
            dt = datetime.fromtimestamp(ts)
            title = str(raw.get("title") or "IMPORTED CHAT SESSION")
            new_tid = build_strict_thread_id(title, sessions_dir=self.sessions_dir, dt=dt)
            doc = self.save_session(
                messages=msgs,
                thread_id=new_tid,
                title=title,
                metadata={"legacy_id": old_id, "migrated_from": str(lf)},
            )
            # Preserve original updated_at timestamp
            doc["updated_at"] = ts
            (self.sessions_dir / f"{new_tid}.json").write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            imported += 1
        return imported
