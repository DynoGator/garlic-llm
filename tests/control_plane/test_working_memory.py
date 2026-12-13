"""
Working Memory Engine & Auto-Context Refresh — comprehensive gate.

Covers: deterministic fact/schema extraction (SpeechRequest + /v1/audio/voices),
log-spam dedup in tool capping, Zone 0 byte-stability across turns (KV cache),
soft compaction + hard rollover + State Vector persistence (JSON + SQLite),
context_refresh CLI inspect/refresh/handoff, L2 FTS5 recall, L3 rag.db
promotion without corruption, and anti-thrash fallback when PS4 is busy.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from garlic_hub.budget import cap_tool_output
from garlic_hub.context_refresh import (
    AntiThrashGuard,
    ContextGovernor,
    attach_delta_to_latest_user,
    forced_refresh_command,
    nudge_latest_user,
    split_turns,
    strip_refresh_command,
)
from garlic_hub.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryService,
    collapse_repeated_lines,
    extract_tool_facts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = REPO_ROOT / "scripts" / "context_refresh.py"


def _svc(tmp_path: Path, **over: Any) -> WorkingMemoryService:
    cfg = WorkingMemoryConfig(db_path=tmp_path / "wm.db", state_vectors_dir=tmp_path / "sv", **over)
    svc = WorkingMemoryService(cfg)
    assert svc.open()
    return svc


# ---------------------------------------------------------------------------
# Deterministic fact & schema extraction
# ---------------------------------------------------------------------------

def test_extract_speech_request_schema_and_fields() -> None:
    src = (
        "class SpeechRequest(BaseModel):\n"
        "    input: str\n"
        "    voice: str = \"piper:en_lessac\"\n"
        "    response_format: str = \"wav\"\n"
        "    speed: float = 1.0\n"
    )
    facts = extract_tool_facts("read_file", {"path": "/home/dynogator/nucbox-voice/voice_server.py"}, src, 0)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for f in facts:
        by_type.setdefault(f["fact_type"], []).append(f)
    assert any("SpeechRequest" in f["key"] for f in by_type.get("code_def", []))
    schema = [f for f in by_type.get("schema", []) if f["key"] == "pydantic:SpeechRequest"]
    assert schema, f"missing pydantic schema fact: {facts}"
    for field in ("input: str", 'voice: str = "piper:en_lessac"', "response_format: str = \"wav\"", "speed: float = 1.0"):
        assert field in schema[0]["value"]
    assert any("/home/dynogator/nucbox-voice/voice_server.py" == f["key"] for f in by_type.get("file", []))


def test_extract_grep_numbered_output() -> None:
    """grep -n line prefixes must not block class/field extraction."""
    grep_out = (
        "237:class SpeechRequest(BaseModel):\n"
        "238-    input: str = Field(..., min_length=1)\n"
        "239-    voice: str = Field(default=\"default\")\n"
    )
    facts = extract_tool_facts("run_shell", {"command": "grep -n -A6 'class SpeechRequest' /x/voice_server.py"}, grep_out, 0)
    assert any(f["fact_type"] == "code_def" and "SpeechRequest" in f["key"] for f in facts)
    schema = [f for f in facts if f["fact_type"] == "schema" and f["key"] == "pydantic:SpeechRequest"]
    assert schema and "input: str = Field(..., min_length=1)" in schema[0]["value"]
    assert "voice: str = Field(default=\"default\")" in schema[0]["value"]


def test_extract_voice_registry_ids() -> None:
    payload = json.dumps(
        {
            "voices": [
                {"id": "atlas_deep", "engine": "chatterbox"},
                {"id": "piper:en_lessac", "engine": "piper"},
            ]
        }
    )
    facts = extract_tool_facts("run_shell", {"command": "curl http://127.0.0.1:8788/v1/audio/voices"}, payload, 0)
    voice_ids = {f["key"] for f in facts if f["fact_type"] == "voice_id"}
    assert {"atlas_deep", "piper:en_lessac"} <= voice_ids


def test_extract_endpoints_status_and_ruled_out_errors() -> None:
    log = '\n'.join(['127.0.0.1 - - "GET /health HTTP/1.1" 200 45'] * 3)
    facts = extract_tool_facts("run_shell", {"command": "curl -s http://127.0.0.1:8787/api/health"}, log, 0)
    types = {f["fact_type"] for f in facts}
    assert "endpoint" in types
    assert "http_status" in types

    facts_fail = extract_tool_facts("run_shell", {"command": "curl http://badhost/x"}, "HTTP 404 not found", 0)
    assert any(f["fact_type"] == "error" and "404" in f["key"] for f in facts_fail)

    facts_exit = extract_tool_facts("run_shell", {"command": "false"}, "bash: line 1: false: command failed", 1)
    assert any(f["fact_type"] == "error" and "exit 1" in f["key"] for f in facts_exit)


def test_extract_spool_pointer_summary() -> None:
    out = "voice_server.log.1 HTTP 200\n" * 10 + "\n[Full output saved to: /home/dynogator/Desktop/memory/tmp/spool_1.txt]"
    facts = extract_tool_facts("run_shell", {"command": "journalctl -u nucbox-voice"}, out, 0)
    spool = [f for f in facts if f["fact_type"] == "spool"]
    assert spool and spool[0]["key"] == "/home/dynogator/Desktop/memory/tmp/spool_1.txt"
    assert "HTTP 200" in spool[0]["value"]


def test_extraction_is_deterministic() -> None:
    out = 'class A(BaseModel):\n    x: int = 1\n{"id": "v1"}\nHTTP 200'
    a = extract_tool_facts("run_shell", {"command": "cat /tmp/x.py"}, out, 0)
    b = extract_tool_facts("run_shell", {"command": "cat /tmp/x.py"}, out, 0)
    strip_ts = lambda facts: [{k: v for k, v in f.items() if k != "created_at"} for f in facts]  # noqa: E731
    assert strip_ts(a) == strip_ts(b)


# ---------------------------------------------------------------------------
# Log-spam dedup in tool output capping
# ---------------------------------------------------------------------------

def test_collapse_repeated_lines() -> None:
    spam = "\n".join(["voice_server.log.1 HTTP 200 - GET /health"] * 25)
    collapsed, stats = collapse_repeated_lines(spam, min_repeat=4, spool_ref="/tmp/spool.txt")
    assert "24 similar lines collapsed" in collapsed
    assert collapsed.count("voice_server.log.1") == 1
    assert stats["lines_collapsed"] == 24
    # High-entropy lines survive
    mixed = spam + "\nTraceback (most recent call last):\n  File \"x.py\", line 1\n" + spam
    collapsed2, _ = collapse_repeated_lines(mixed)
    assert "Traceback (most recent call last):" in collapsed2


def test_cap_tool_output_collapses_before_char_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path))
    spam = "\n".join(["identical log line HTTP 200"] * 40)
    capped = cap_tool_output(spam, 400, "run_shell", overflow_dir=tmp_path / "tmp")
    assert "similar lines collapsed" in capped
    assert "[Full output saved to:" in capped
    assert len(capped) < len(spam) // 2


# ---------------------------------------------------------------------------
# L1/L2 store, epoch pinning, Zone stability
# ---------------------------------------------------------------------------

def test_zone1_byte_stable_between_rollovers(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    sid = "sess-zone"
    t1 = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "curl http://h/v1/audio/voices"}, '{"id": "atlas_deep"}', 0, None, t1)
    z1 = svc.render_zone1(sid)
    z2 = svc.render_zone1(sid)
    assert z1 == z2 and z1.startswith("<WORKING_MEMORY_STATE_VECTOR")
    t2 = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "echo 2"}, "class Foo:\n    pass", 0, None, t2)
    z3 = svc.render_zone1(sid)  # same epoch: must stay frozen
    assert z3 == z1


def test_turn_deltas_deterministic_across_renders(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    sid = "sess-delta"
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "turn one"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "turn two"},
    ]
    t1 = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "curl http://h"}, "HTTP 200", 0, None, t1)
    t2 = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "curl http://h2"}, "HTTP 404", 0, None, t2)
    render_a = svc.attach_turn_deltas(msgs, sid, t2)
    render_b = svc.attach_turn_deltas(msgs, sid, t2)
    assert render_a == render_b, "re-render must be byte-identical for KV cache"
    assert "<STATE_DELTA>" in render_a[0]["content"]  # turn-1 delta on turn-1 message
    assert "<STATE_DELTA>" in render_a[2]["content"]  # turn-2 delta on turn-2 message
    # Old deltas stripped + replaced, never duplicated
    render_c = svc.attach_turn_deltas(render_a, sid, t2)
    assert render_c[0]["content"].count("<STATE_DELTA>") == 1


def test_l2_fts5_lookup_fast(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    sid = "sess-l2"
    assert svc.db is not None
    svc.db.save_episode(sid, 1, "turn", "class SpeechRequest fields input voice response_format", "read_file:voice_server.py", 1)
    hits = svc.db.search_l2(sid, "SpeechRequest voice", limit=2)
    assert hits and "SpeechRequest" in hits[0]["content"]
    assert hits[0]["lookup_ms"] < 15.0


def test_integrity_check(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    assert svc.db is not None
    assert svc.db.integrity_check() == "ok"


# ---------------------------------------------------------------------------
# Governor: watermarks, soft compaction, hard rollover
# ---------------------------------------------------------------------------

def test_watermarks_kv_safe_budget(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    gov = ContextGovernor(svc)
    wm = gov.watermarks(28835)
    # park floor 16384 - reserve 3584 = 12800
    assert wm.effective_budget == 12800
    assert wm.soft == int(12800 * 0.60)
    assert wm.hard == int(12800 * 0.78)
    d = gov.decide("s", wm.soft + 1, 28835, 3)
    assert d.action == "soft_compact"
    d = gov.decide("s", wm.hard + 1, 28835, 3)
    assert d.action == "hard_refresh"
    d = gov.decide("s", 100, 28835, 3, force="refresh")
    assert d.action == "hard_refresh" and "explicit" in d.reason


def test_soft_compaction_digests_old_tool_blocks(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    gov = ContextGovernor(svc)
    sid = "sess-soft"
    big = "TOOL OUTPUT " + "x" * 3000 + "\n[Full output saved to: /tmp/spool_a.txt]"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "run_shell", "content": big},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
    out, digested = gov.soft_compact(sid, msgs)
    assert digested >= 1
    tool_msgs = [m for m in out if m.get("role") == "tool"]
    assert tool_msgs and "[spool_ref: /tmp/spool_a.txt" in tool_msgs[0]["content"]
    assert len(tool_msgs[0]["content"]) < 400
    # user + assistant untouched
    assert [m for m in out if m.get("role") == "user"][0]["content"] == "q1"


def test_hot_window_append_only(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    gov = ContextGovernor(svc)
    msgs = [{"role": "user", "content": f"q{i}"} for i in range(8)]
    out, dropped = gov.apply_hot_window(msgs, anchored_turns=0)
    assert dropped == 0 and len(out) == 8
    out2, dropped2 = gov.apply_hot_window(msgs, anchored_turns=5)
    assert dropped2 == 5 and [m["content"] for m in out2] == ["q5", "q6", "q7"]


@pytest.mark.asyncio
async def test_rollover_persists_json_and_sqlite(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    gov = ContextGovernor(svc)
    sid = "sess-roll"
    t = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "curl http://h"}, "HTTP 200 ok", 0, None, t)
    msgs = [
        {"role": "system", "content": "zone0"},
        {"role": "user", "content": "do the task"},
        {"role": "assistant", "content": "working on it"},
    ]
    roll = await gov.rollover(sid, msgs, objective="test objective", stage_b_fn=None, state_vectors_dir=svc.cfg.state_vectors_dir)
    assert roll.ok and roll.epoch == 2
    assert roll.checkpoint_path and Path(roll.checkpoint_path).is_file()
    payload = json.loads(Path(roll.checkpoint_path).read_text())
    assert payload["session_id"] == sid and payload["epoch"] == 2
    assert payload["state_vector"].startswith("<WORKING_MEMORY_STATE_VECTOR")
    md = Path(roll.checkpoint_path).with_suffix(".md")
    assert md.is_file()
    rec = svc.db.latest_epoch_record(sid)  # type: ignore[union-attr]
    assert rec and rec["epoch"] == 2 and rec["vector_text"] == roll.vector_text
    # zone1 now frozen at the new epoch
    assert svc.render_zone1(sid) == roll.vector_text


@pytest.mark.asyncio
async def test_rollover_stage_b_fallback_on_busy_ps4(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    gov = ContextGovernor(svc)
    sid = "sess-stageb"

    async def _busy(_text: str) -> dict[str, Any] | None:
        await asyncio.sleep(30)  # simulates a busy/timed-out PS4
        return {"ok": True}

    t = svc.begin_turn(sid)
    svc.ingest_tool_result(sid, "run_shell", {"command": "echo hi"}, "HTTP 200", 0, None, t)
    msgs = [{"role": "user", "content": "q"}]
    roll = await asyncio.wait_for(
        gov.rollover(sid, msgs, objective="o", stage_b_fn=_busy, state_vectors_dir=svc.cfg.state_vectors_dir),
        timeout=30,
    )
    assert roll.ok, "rollover must not stall when Stage B times out"
    assert roll.stage_b_used is False, "Stage A fallback expected"


# ---------------------------------------------------------------------------
# Anti-thrash
# ---------------------------------------------------------------------------

def test_anti_thrash_single_shot_nudge(tmp_path: Path) -> None:
    guard = AntiThrashGuard(reasoning_budget=100)
    reasoning = "Let me think " * 80  # > 100 chars
    nudge = guard.should_nudge("s1", reasoning, tool_calls_pending=True, close_tools=False)
    assert nudge and "emit the exact tool call now" in nudge
    # single shot
    assert guard.should_nudge("s1", reasoning, True, False) is None
    # not when answer round or short reasoning
    guard2 = AntiThrashGuard(reasoning_budget=100)
    assert guard2.should_nudge("s2", "short", True, False) is None
    assert guard2.should_nudge("s2", reasoning, True, True) is None


def test_nudge_and_forced_helpers() -> None:
    msgs = [{"role": "user", "content": "hello"}]
    out = nudge_latest_user(msgs, "DO IT")
    assert out[0]["content"].endswith("DO IT")
    assert forced_refresh_command("/refresh now") == "refresh"
    assert forced_refresh_command("/compact") == "compact"
    assert forced_refresh_command("hello") == ""
    assert strip_refresh_command("/refresh do the thing") == "do the thing"
    framed = attach_delta_to_latest_user(msgs, "FRAMING")
    assert "FRAMING" in framed[0]["content"]


def test_split_turns_grouping() -> None:
    msgs = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "t1"},
        {"role": "user", "content": "u2"},
    ]
    turns = split_turns(msgs)
    assert len(turns) == 2 and len(turns[0]) == 3 and len(turns[1]) == 1


# ---------------------------------------------------------------------------
# L3 promotion: durable facts -> auto_learned -> rag.db integrity preserved
# ---------------------------------------------------------------------------

def test_l3_promotion_preserves_ragdb(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    sid = "sess-l3"
    t = svc.begin_turn(sid)
    svc.ingest_tool_result(
        sid,
        "run_shell",
        {"command": "curl http://127.0.0.1:8788/v1/audio/voices"},
        json.dumps({"voices": [{"id": "atlas_deep"}]}),
        0,
        None,
        t,
    )
    svc.ingest_tool_result(sid, "run_shell", {"command": "curl http://h"}, "HTTP 404 missing", 0, None, t)

    rag_db = tmp_path / "rag.db"
    _make_minimal_ragdb(rag_db)

    def fake_ingest() -> dict[str, Any]:
        conn = sqlite3.connect(rag_db)
        try:
            before = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            conn.close()
        return {"ok": True, "chunks_before": before}

    res = svc.promote_to_rag(tmp_path, ingest_fn=fake_ingest, session_id=sid)
    assert res["ok"] and res["facts_promoted"] >= 1
    files = res["files"]
    assert files and Path(files[0]).is_file()
    body = Path(files[0]).read_text()
    assert "atlas_deep" in body and "HTTP" not in body.split("\n")[-1]  # durable only
    # rag.db untouched & intact
    conn = sqlite3.connect(rag_db)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()


def _make_minimal_ragdb(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE meta(path TEXT PRIMARY KEY, category TEXT, title TEXT, size INTEGER, mtime REAL);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, chunk_index INTEGER,
                                content TEXT, category TEXT, source TEXT, ts TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(content, source UNINDEXED);
            INSERT INTO meta(path, category, title, size, mtime) VALUES ('a.md', 'technical_docs', 'a', 1, 0.0);
            INSERT INTO chunks(doc_id, chunk_index, content, category, source, ts) VALUES ('a.md', 0, 'hello', 'technical_docs', 'a.md', 't');
            """
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI: inspect / refresh / handoff against a live hub
# ---------------------------------------------------------------------------

def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cli_help_runs() -> None:
    res = _run_cli(["--help"])
    assert res.returncode == 0 and "inspect" in res.stdout and "handoff" in res.stdout


def test_cli_inspect_refresh_handoff_live_hub(tmp_path: Path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    import socket
    import threading

    from garlic_hub.app import create_app

    app = create_app(config_dir=tmp_path / "cfg")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        import time

        time.sleep(0.05)
    assert server.started

    hub = f"http://127.0.0.1:{port}"
    try:
        # Seed a session through the real API surface.
        sid = "2026-DEC-13-06:00_cli-test"
        res = _run_cli(["--hub", hub, "inspect", "--session", sid])
        assert res.returncode == 0, res.stderr
        data = json.loads(res.stdout)
        assert data["hub_ok"] and "token_pressure" in data

        res = _run_cli(["--hub", hub, "refresh", "--session", sid])
        assert res.returncode == 0, res.stderr
        data = json.loads(res.stdout)
        assert data["ok"] and data["epoch"] >= 2

        out_file = tmp_path / "handoff.json"
        res = _run_cli(["--hub", hub, "handoff", "--session", sid, "--out", str(out_file)])
        assert res.returncode == 0 and out_file.is_file()
        payload = json.loads(out_file.read_text())
        assert payload["source_session_id"] == sid and "state_vector" in payload
    finally:
        server.should_exit = True
        thread.join(timeout=10)
