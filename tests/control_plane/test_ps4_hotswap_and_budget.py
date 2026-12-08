"""
Gate 2 Tests: Seamless Model-Agnostic PS4 Pro Hot-Swapping, Dynamic Context Budgets,
Reasoning Tag Streaming (<think> & <thought>), and JSON Tool-Calling Fallback.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from garlic_hub.app import create_app


def _build_mock_ps4_server(state: dict[str, Any]) -> FastAPI:
    mock = FastAPI()

    @mock.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": state["model_id"],
                    "object": "model",
                    "owned_by": "garlic-llm",
                    "context_length": state["context_length"],
                }
            ],
        }

    @mock.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        state["last_request"] = body

        # Simulate a model whose chat template rejects native OpenAI `tools` array
        if state.get("reject_native_tools") and "tools" in body:
            raise HTTPException(status_code=400, detail="Model chat template does not support native tools")

        msgs = body.get("messages") or []
        last_content = str(msgs[-1].get("content") or "")

        async def _stream():
            if state.get("emit_json_tool_call") and "[Tool Output for" not in last_content:
                chunks = [
                    "<thought>Need to check local RAG memory first.</thought>",
                    '```json\n{"tool_call": {"name": "rag_search", "arguments": {"query": "hotswapmarker"}}}\n```',
                ]
            else:
                chunks = [
                    f"<{state['tag']}>Analyzing with {state['model_id']}</{state['tag']}>",
                    f"Confirmed answer from {state['model_id']}.",
                ]
            for piece in chunks:
                pkt = {
                    "id": "chatcmpl-mock",
                    "model": state["model_id"],
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(pkt)}\n\n"
                await asyncio.sleep(0.01)
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    return mock


@pytest.mark.asyncio
async def test_live_ps4_model_hotswap_and_json_tool_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ps4_state: dict[str, Any] = {
        "model_id": "Alpha-Compact-7B-Q4",
        "context_length": 8192,
        "tag": "think",
        "reject_native_tools": False,
        "emit_json_tool_call": False,
    }
    mock_ps4 = _build_mock_ps4_server(ps4_state)

    # Bind mock PS4 server on ephemeral localhost port
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_cfg = uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error")
    uv_srv = uvicorn.Server(uv_cfg)
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    try:
        llm_home = tmp_path / "memory"
        cfg_dir = tmp_path / "cfg"
        monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=cfg_dir)
        # Seed a RAG note for the JSON fallback tool call to find
        app.state.memory.add_note("hotswapmarker secret verification payload", category="technical_docs", tags="test")
        await app.state.ps4.probe(force=True)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Verify initial Model A discovery (8192 context)
            st1 = (await client.get("/api/ps4/status")).json()
            assert st1["online"] is True
            assert st1["active_model_id"] == "Alpha-Compact-7B-Q4"
            assert st1["context_length"] == 8192
            assert st1["max_context_budget"] == int(8192 * 0.88)

            # 2. Stream Turn 1 on Model A -> verify <think> separation + autosaved thread_id
            r1 = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Test initial model alpha response"}]},
            )
            assert r1.status_code == 200
            evts1 = [
                json.loads(ln[5:].strip())
                for ln in r1.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            assert any(e["type"] == "reasoning_delta" and "Analyzing with Alpha-Compact-7B-Q4" in e["text"] for e in evts1)
            assert any(e["type"] == "content_delta" and "Confirmed answer from Alpha-Compact-7B-Q4" in e["text"] for e in evts1)
            saved_evt1 = next(e for e in evts1 if e["type"] == "session_saved")
            thread_id = saved_evt1["session"]["id"]

            # 3. HOT-SWAP PS4 PRO MODEL LIVE (NO CONTROL PLANE RESTART!)
            # Switch to a 65536-ctx model that rejects native tools, uses <thought>, and calls rag_search via JSON fallback
            ps4_state.update(
                {
                    "model_id": "Omega-Reasoning-32B-Q5",
                    "context_length": 65536,
                    "tag": "thought",
                    "reject_native_tools": True,
                    "emit_json_tool_call": True,
                }
            )

            resync = (await client.post("/api/ps4/resync")).json()
            assert resync["active_model_id"] == "Omega-Reasoning-32B-Q5"
            assert resync["context_length"] == 65536
            assert resync["max_context_budget"] == int(65536 * 0.88)
            assert resync["swap_count"] == 1

            # 4. Continue the EXACT SAME SESSION on Model B
            existing_doc = (await client.get(f"/api/sessions/{quote(thread_id, safe='')}")).json()
            msgs_turn2 = existing_doc["messages"] + [
                {"role": "user", "content": "Now query hotswapmarker using our swapped model"}
            ]
            r2 = await client.post(
                "/api/chat/stream",
                json={"thread_id": thread_id, "messages": msgs_turn2},
            )
            assert r2.status_code == 200
            evts2 = [
                json.loads(ln[5:].strip())
                for ln in r2.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            # Verify JSON fallback tool call ran rag_search and returned final answer
            assert any(e["type"] == "tool_start" and e["name"] == "rag_search" for e in evts2)
            assert any(e["type"] == "tool_end" and "hotswapmarker" in e.get("result", "") for e in evts2)
            assert any(e["type"] == "content_delta" and "Confirmed answer from Omega-Reasoning-32B-Q5" in e["text"] for e in evts2)

            # 5. Confirm persisted session records BOTH models seamlessly
            updated_doc = (await client.get(f"/api/sessions/{quote(thread_id, safe='')}")).json()
            assert updated_doc["models_used"] == ["Alpha-Compact-7B-Q4", "Omega-Reasoning-32B-Q5"]
            assert len(updated_doc["messages"]) >= 5
    finally:
        uv_srv.should_exit = True
        await srv_task
