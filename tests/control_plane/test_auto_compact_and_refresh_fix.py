"""
Regression tests for Auto-Compact & Refresh Memory root-cause fixes:
1. Conversational fact & turn-summary extraction so non-tool chat sessions
   preserve context across rollovers instead of compiling empty vectors.
2. Stage B fields (objective, decisions_locked, next_step_cursor) are compiled
   into the persisted State Vector even when stage_b_fn returns metadata only.
3. /api/sessions/{sid}/refresh-context and /api/sessions/{sid}/compact load
   persisted session messages from disk when body.messages is omitted (fixing
   anchored_turns=0 in UI Refresh button), and cap post-rollover hot-window tokens.
4. /api/chat/stream NEVER calls the single-slot PS4 inference engine for Stage B
   state-vector compilation (which wiped PS4's KV prefix cache and triggered
   180s ReadTimeout -> 'PS4 stream connection error: ').
5. Standalone /compact and /refresh commands execute cleanly on the control plane
   even when PS4 is offline, never failing with a PS4 stream error.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from garlic_hub.app import create_app
from garlic_hub.context_refresh import ContextGovernor
from garlic_hub.working_memory import WorkingMemoryConfig, WorkingMemoryService


def _svc(tmp_path: Path, **over: Any) -> WorkingMemoryService:
    cfg = WorkingMemoryConfig(db_path=tmp_path / "wm.db", state_vectors_dir=tmp_path / "sv", **over)
    svc = WorkingMemoryService(cfg)
    assert svc.open()
    return svc


def _parse_sse_events(raw_sse: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw_sse.splitlines():
        ln = line.strip()
        if ln.startswith("data:"):
            payload = ln[5:].strip()
            if payload and payload != "[DONE]":
                events.append(json.loads(payload))
    return events


@pytest.mark.asyncio
async def test_rollover_extracts_conversational_facts_and_compiles_stage_b_fields(tmp_path: Path) -> None:
    svc = _svc(tmp_path, hot_turns=2)
    gov = ContextGovernor(svc)
    sid = "2026-DEC-17-14:32_WORKSTATION"

    msgs = [
        {"role": "user", "content": "I have a Lenovo ThinkStation P520 with a 900W Platinum PSU and 256GB NVMe."},
        {"role": "assistant", "content": "Solid foundation. Pair a Xeon W-2135 with 32GB RDIMM 2666 DDR4 ECC."},
        {"role": "user", "content": "Target is 48GB VRAM for 40B local LLMs and Vivado builds on a tight budget."},
        {"role": "assistant", "content": "Recommended combo: Tesla P40 (24GB) + used RTX 3090 (24GB) for $650-$850."},
        {"role": "user", "content": "Budget is dirt cheap, lock in the cheapest working plan."},
    ]

    async def _lan_stage_b(_stage_a: str) -> dict[str, Any]:
        return {
            "ok": True,
            "objective": "Build budget Lenovo P520 workstation with 48GB VRAM",
            "decisions_locked": ["Use 900W Platinum PSU", "Use RDIMM 2666 DDR4 ECC"],
            "next_step_cursor": "Source Xeon W-2135 and 32GB RDIMM stick",
        }

    roll = await gov.rollover(
        sid,
        msgs,
        objective="workstation build",
        stage_b_fn=_lan_stage_b,
        state_vectors_dir=svc.cfg.state_vectors_dir,
    )
    assert roll.ok is True
    assert roll.anchored_turns >= 1
    assert roll.facts_count >= 1, "conversational turns must extract durable facts into working memory"
    assert "Build budget Lenovo P520 workstation with 48GB VRAM" in roll.vector_text
    assert "[DECISIONS_LOCKED]" in roll.vector_text
    assert "Use 900W Platinum PSU" in roll.vector_text
    assert "[NEXT_STEP_CURSOR]" in roll.vector_text
    assert "Source Xeon W-2135" in roll.vector_text


@pytest.mark.asyncio
async def test_refresh_context_and_compact_load_persisted_session_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59991")

    app = create_app(config_dir=tmp_path / "cfg")
    big_tool = "RESULT " + ("x" * 2400) + "\n[Full output saved to: /tmp/spool_test.txt]"
    messages = [
        {"role": "user", "content": "Turn 1 inspect radio"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc1", "name": "run_shell", "content": big_tool},
        {"role": "assistant", "content": "Radio found."},
        {"role": "user", "content": "Turn 2 check memory"},
        {"role": "assistant", "content": "Memory ok."},
        {"role": "user", "content": "Turn 3 check disk"},
        {"role": "assistant", "content": "Disk ok."},
        {"role": "user", "content": "Turn 4 check cpu"},
        {"role": "assistant", "content": "CPU ok."},
        {"role": "user", "content": "Turn 5 check network"},
        {"role": "assistant", "content": "Network ok."},
        {"role": "user", "content": "Turn 6 summary"},
        {"role": "assistant", "content": "All green."},
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        created = (await client.post("/api/sessions", json={"title": "WM Persistence Test", "messages": messages})).json()
        sid = created["session"]["id"]

        # 1. Compact WITHOUT passing messages in body -> loads persisted session, shrinks old tool output, saves!
        comp = (await client.post(f"/api/sessions/{sid}/compact", json={})).json()
        assert comp["ok"] is True
        assert comp["digested_blocks"] >= 1

        saved_after_compact = (await client.get(f"/api/sessions/{sid}")).json()
        tool_msg = next(m for m in saved_after_compact["messages"] if m.get("role") == "tool")
        assert "[spool_ref: /tmp/spool_test.txt" in tool_msg["content"]
        assert len(tool_msg["content"]) < 500

        # 2. Refresh-context WITHOUT passing messages in body -> loads persisted session, anchors older turns!
        ref = (await client.post(f"/api/sessions/{sid}/refresh-context", json={"objective": "Keep fleet healthy"})).json()
        assert ref["ok"] is True
        assert ref["anchored_turns"] >= 2, f"expected anchored_turns >= 2, got {ref}"
        assert ref["facts_count"] >= 1


@pytest.mark.asyncio
async def test_standalone_compact_and_refresh_succeed_without_ps4_stream_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Typing /compact or /refresh alone in chat must NEVER fail with a PS4 stream error,
    even when the PS4 Pro is completely offline."""
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59992")  # unreachable PS4

    app = create_app(config_dir=tmp_path / "cfg")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        seed_msgs = [
            {"role": "user", "content": f"Question {i}: explain subsystem {i} in detail."}
            if i % 2 == 0
            else {"role": "assistant", "content": f"Answer {i}: subsystem {i} runs on port {8700 + i}."}
            for i in range(10)
        ]
        created = (await client.post("/api/sessions", json={"title": "Offline Refresh Test", "messages": seed_msgs})).json()
        sid = created["session"]["id"]

        # Send standalone /compact command
        resp_compact = await client.post(
            "/api/chat/stream",
            json={"thread_id": sid, "title": "Offline Refresh Test", "messages": [*seed_msgs, {"role": "user", "content": "/compact"}]},
        )
        assert resp_compact.status_code == 200
        evts_compact = _parse_sse_events(resp_compact.text)
        assert not any(e.get("type") == "error" for e in evts_compact), f"Unexpected error SSE: {evts_compact}"
        deltas_compact = "".join(e.get("text", "") for e in evts_compact if e.get("type") == "content_delta")
        assert "compact" in deltas_compact.lower()

        # Send standalone /refresh command
        resp_refresh = await client.post(
            "/api/chat/stream",
            json={"thread_id": sid, "title": "Offline Refresh Test", "messages": [*seed_msgs, {"role": "user", "content": "/refresh"}]},
        )
        assert resp_refresh.status_code == 200
        evts_refresh = _parse_sse_events(resp_refresh.text)
        assert not any(e.get("type") == "error" for e in evts_refresh), f"Unexpected error SSE: {evts_refresh}"
        deltas_refresh = "".join(e.get("text", "") for e in evts_refresh if e.get("type") == "content_delta")
        assert "epoch" in deltas_refresh.lower()


@pytest.mark.asyncio
async def test_hard_refresh_during_chat_never_pollutes_ps4_single_kv_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When hard_refresh triggers during a normal chat turn, the PS4 /v1/chat/completions
    endpoint must ONLY receive the actual chat request (preserving Zone 0 KV prefix cache),
    NEVER a separate Stage B 'state-vector compiler' request that wipes PS4 KV cache."""
    import socket
    import uvicorn

    ps4_requests: list[dict[str, Any]] = []
    mock_ps4 = FastAPI()

    @mock_ps4.get("/health")
    async def ps4_health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock_ps4.get("/v1/models")
    async def ps4_models() -> dict[str, Any]:
        return {"data": [{"id": "Bonsai-2.5-27B-Heretic", "context_length": 16384}]}

    @mock_ps4.post("/v1/chat/completions")
    async def ps4_chat(req: Request) -> StreamingResponse:
        body = await req.json()
        ps4_requests.append(body)

        async def _gen():
            chunk = {
                "id": "chatcmpl-1",
                "model": "Bonsai-2.5-27B-Heretic",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Continuing smoothly after rollover."}}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    srv = uvicorn.Server(uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error"))
    import asyncio

    srv_task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)

    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=tmp_path / "cfg")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            msgs = [
                {"role": "user", "content": "We are building a P520 server with 900W PSU."},
                {"role": "assistant", "content": "Noted: Lenovo P520 + 900W PSU."},
                {"role": "user", "content": "/refresh What CPU should we buy next?"},
            ]
            created = (await client.post("/api/sessions", json={"title": "KV Safe Rollover", "messages": msgs[:-1]})).json()
            sid = created["session"]["id"]

            resp = await client.post(
                "/api/chat/stream",
                json={"thread_id": sid, "title": "KV Safe Rollover", "messages": msgs},
            )
            assert resp.status_code == 200
            evts = _parse_sse_events(resp.text)
            assert any(e.get("type") == "working_memory" and e.get("event") == "rollover_done" for e in evts)
            assert len(ps4_requests) == 1, f"PS4 must only receive 1 chat request (no KV-wiping Stage B), got {len(ps4_requests)}"
            sys_msg = ps4_requests[0]["messages"][0]["content"]
            assert "state-vector compiler" not in sys_msg
            assert "<WORKING_MEMORY_STATE_VECTOR" in sys_msg
    finally:
        srv.should_exit = True
        await srv_task
