"""
Regression & Unit Tests for v1.0.1 Hotfix:
- Qwen XML <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call> parsing
- Graceful stripping + partial execution on mid-<tool_call> max_tokens truncation (zero UI XML leak)
- sync_github return format & guidance + web_interact ~350-word cap with temp-file overflow
- Default max_tokens >= 2048 (configurable per model profile) & tightened system prompt / CORE.md rules
"""
from __future__ import annotations

import asyncio
import json
import re
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from garlic_hub.agy_bridge import AgyBridge
from garlic_hub.app import FINDINGS_FALLBACK_PREFIX, MAX_TOOL_ROUNDS, create_app, findings_from_tool_results
from garlic_hub.browser_escalation import BrowserEscalationService
from garlic_hub.budget import (
    TRUNCATED_TOOL_CALL_NOTICE,
    ToolCallStreamFilter,
    extract_qwen_xml_tool_calls,
    trim_conversation_to_budget,
)
from garlic_hub.config import ConfigManager
from garlic_hub.memory_rag import MemoryRAGService
from garlic_hub.telemetry import TelemetryManager
from garlic_hub.tools import ALLOWED_TOOL_NAMES, OPENAI_TOOLS_SCHEMA, ToolDispatcher


def test_qwen_xml_tool_call_parsing_multiline_and_singleline() -> None:
    raw = (
        "Let me search local memory first.\n"
        "<tool_call>\n"
        "<function=rag_search>\n"
        "<parameter=query>\n"
        "garlic-llm control plane\n"
        "</parameter>\n"
        "<parameter=limit>\n"
        "3\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call><function=sync_github></function></tool_call>"
    )
    calls, cleaned, truncated = extract_qwen_xml_tool_calls(
        raw,
        allowed_names=ALLOWED_TOOL_NAMES,
        tools_schema=OPENAI_TOOLS_SCHEMA,
    )
    assert truncated is False
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "rag_search"
    args0 = json.loads(calls[0]["function"]["arguments"])
    assert args0 == {"query": "garlic-llm control plane", "limit": 3}
    assert calls[1]["function"]["name"] == "sync_github"
    assert json.loads(calls[1]["function"]["arguments"]) == {}
    assert cleaned == "Let me search local memory first."
    assert "<tool_call" not in cleaned
    assert "<function=" not in cleaned


def test_qwen_xml_boolean_and_string_type_coercion() -> None:
    raw = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>~/Desktop/memory/tmp/out.txt</parameter>\n"
        "<parameter=content>hello world</parameter>\n"
        "<parameter=append>false</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls, cleaned, truncated = extract_qwen_xml_tool_calls(
        raw,
        allowed_names=ALLOWED_TOOL_NAMES,
        tools_schema=OPENAI_TOOLS_SCHEMA,
    )
    assert truncated is False
    assert len(calls) == 1
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["path"] == "~/Desktop/memory/tmp/out.txt"
    assert args["content"] == "hello world"
    assert args["append"] is False
    assert cleaned == ""


def test_qwen_xml_truncation_executes_complete_and_drops_partial() -> None:
    raw = (
        "Checking repository details now.\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>\n"
        "~/Desktop/memory/technical_docs/github_profile_index.md\n"
        "</parameter>\n"
        "<parameter=max_lines>\n"
        "50\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=rag_add_note>\n"
        "<parameter=category>\n"
        "technical_docs\n"
        "</parameter>\n"
        "<parameter=text>\n"
        "Cut off mid-stream when hitting max_tokens"
    )
    calls, cleaned, truncated = extract_qwen_xml_tool_calls(
        raw,
        allowed_names=ALLOWED_TOOL_NAMES,
        tools_schema=OPENAI_TOOLS_SCHEMA,
    )
    assert truncated is True
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "path": "~/Desktop/memory/technical_docs/github_profile_index.md",
        "max_lines": 50,
    }
    assert "<tool_call" not in cleaned
    assert "<function=" not in cleaned
    assert "<parameter=" not in cleaned
    assert "Cut off mid-stream" not in cleaned
    assert "Checking repository details now." in cleaned
    assert TRUNCATED_TOOL_CALL_NOTICE in cleaned


def test_qwen_xml_truncation_with_zero_complete_calls() -> None:
    raw = (
        "Starting note save:\n"
        "<tool_call>\n"
        "<function=rag_add_note>\n"
        "<parameter=text>Incomplete note never closed"
    )
    calls, cleaned, truncated = extract_qwen_xml_tool_calls(
        raw,
        allowed_names=ALLOWED_TOOL_NAMES,
        tools_schema=OPENAI_TOOLS_SCHEMA,
    )
    assert truncated is True
    assert calls == []
    assert "<tool_call" not in cleaned
    assert "<function=" not in cleaned
    assert "Incomplete note never closed" not in cleaned
    assert cleaned.endswith(TRUNCATED_TOOL_CALL_NOTICE)


def _build_xml_mock_ps4(state: dict[str, Any]) -> FastAPI:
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
        state["requests"].append(body)
        msgs = body.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)

        async def _stream():
            if not has_tool_result:
                pieces = state["first_round_chunks"]
                finish = state.get("first_round_finish", "stop")
            else:
                pieces = ["Tool results verified cleanly."]
                finish = "stop"

            for idx, piece in enumerate(pieces):
                is_last = idx == len(pieces) - 1
                pkt = {
                    "id": "chatcmpl-xml-mock",
                    "model": state["model_id"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": finish if is_last else None,
                        }
                    ],
                }
                yield f"data: {json.dumps(pkt)}\n\n"
                await asyncio.sleep(0.005)
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    return mock


@pytest.mark.asyncio
async def test_chat_stream_qwen_xml_truncation_partial_execution_and_no_ui_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {
        "model_id": "Qwen3.5-9B-Mock",
        "context_length": 16384,
        "requests": [],
        "first_round_finish": "length",
        # Streamed in realistic fragmented chunks across tag boundaries
        "first_round_chunks": [
            "Searching local memory first.\n",
            "<tool",
            "_call>\n<function=rag_search>\n<parameter=query>",
            "xml_marker_token",
            "</parameter>\n<parameter=limit>2</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=rag_add_note>\n<parameter=text>truncated_partial_arg",
        ],
    }
    mock_ps4 = _build_xml_mock_ps4(state)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error"))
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
        app.state.memory.add_note("xml_marker_token verification note", category="technical_docs", tags="xml")
        await app.state.ps4.probe(force=True)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Look up xml_marker_token"}]},
            )
            assert resp.status_code == 200
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]

            # Complete first call executed; truncated second call dropped
            tool_starts = [e for e in evts if e["type"] == "tool_start"]
            assert [e["name"] for e in tool_starts] == ["rag_search"]
            assert any(e["type"] == "tool_end" and "xml_marker_token" in e.get("result", "") for e in evts)

            # Raw XML must NEVER leak into SSE content_delta events
            streamed_content = "".join(e["text"] for e in evts if e["type"] == "content_delta")
            assert "<tool_call" not in streamed_content
            assert "<function=" not in streamed_content
            assert "<parameter=" not in streamed_content
            assert "truncated_partial_arg" not in streamed_content
            assert TRUNCATED_TOOL_CALL_NOTICE in streamed_content
            assert "Tool results verified cleanly." in streamed_content

            # Default max_tokens >= 2048 and system prompt contains operational rules
            first_req = state["requests"][0]
            assert first_req["max_tokens"] >= 2048
            sys_msg = first_req["messages"][0]["content"]
            assert "github_profile_index.md" in sys_msg
            assert "1–3 tool calls" in sys_msg or "1-3 tool calls" in sys_msg
            assert "rag_add_note" in sys_msg
            assert "systemctl --user" in sys_msg
            assert f"http://127.0.0.1:{ps4_port}" in sys_msg
            assert "does not serve /v1/models" in sys_msg

            # Saved session also has zero leaked XML and preserves truncation notice
            saved_evt = next(e for e in evts if e["type"] == "session_saved")
            tid = saved_evt["session"]["id"]
            saved_doc = app.state.sessions.get_session(tid)
            assert saved_doc is not None
            assistant_msgs = [m for m in saved_doc["messages"] if m.get("role") == "assistant"]
            for am in assistant_msgs:
                assert "<tool_call" not in (am.get("content") or "")
                assert "<function=" not in (am.get("content") or "")
            assert any(TRUNCATED_TOOL_CALL_NOTICE in (am.get("content") or "") for am in assistant_msgs)
    finally:
        uv_srv.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_chat_stream_zero_complete_calls_truncated_drops_fragment_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {
        "model_id": "Qwen3.5-9B-Mock",
        "context_length": 16384,
        "requests": [],
        "first_round_finish": "length",
        "first_round_chunks": [
            "Attempting update:\n<tool_call>\n<function=write_file>\n<parameter=path>foo.md</parameter>\n<parameter=content>incomplete",
        ],
    }
    mock_ps4 = _build_xml_mock_ps4(state)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=tmp_path / "cfg")
        await app.state.ps4.probe(force=True)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Write foo.md"}]},
            )
            assert resp.status_code == 200
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            assert not any(e["type"] == "tool_start" for e in evts)
            streamed = "".join(e["text"] for e in evts if e["type"] == "content_delta")
            assert "<tool_call" not in streamed
            assert "<function=" not in streamed
            assert TRUNCATED_TOOL_CALL_NOTICE in streamed
    finally:
        uv_srv.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_sync_github_return_format_lists_exact_paths_and_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GARLIC_LLM_HOME", raising=False)
    monkeypatch.setattr(MemoryRAGService, "ensure_initialized", lambda self: None)
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    tm = TelemetryManager(enabled=False)
    mem = MemoryRAGService(cfg=cfg, telemetry=tm)
    browser = BrowserEscalationService(cfg=cfg, telemetry=tm)
    agy = AgyBridge(cfg=cfg, telemetry=tm)
    dispatcher = ToolDispatcher(cfg=cfg, telemetry=tm, memory=mem, browser=browser, agy=agy)

    # Simulate a long multi-repo sync output (>450 words) to verify guidance is never truncated off
    long_repo_lines = "\n".join(f"  + repo-{i} (Python, 10 files, README: yes)" for i in range(120))

    async def _fake_sync(username: str = "DynoGator", no_forks: bool = False) -> dict[str, Any]:
        return {
            "ok": True,
            "exit_code": 0,
            "output": f"{long_repo_lines}\nSynced 120 repo(s)",
        }

    monkeypatch.setattr(mem, "run_sync_github", _fake_sync)
    out = await dispatcher.execute("sync_github", {"username": "DynoGator"}, word_cap=450)

    assert "~/Desktop/memory/technical_docs/github_profile_index.md" in out
    assert "~/Desktop/memory/technical_docs/github_repos/<repo_name>.md" in out
    assert "NO <repo>/README.md" in out
    assert (
        "Already indexed in rag.db. Use rag_search or read_file on these .md files—do NOT scrape GitHub with web_interact or re-save with rag_add_note."
        in out
    )


@pytest.mark.asyncio
async def test_web_interact_word_cap_truncation_saves_full_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_words = " ".join(f"spectrometer_token_{i}" for i in range(900))
    site = FastAPI()

    @site.get("/long", response_class=HTMLResponse)
    async def long_page() -> str:
        return f"""
        <!DOCTYPE html>
        <html>
          <head><title>Long Technical Spec</title></head>
          <body>
            <main>
              <h1>RF Metrology Whitepaper</h1>
              <p>{long_words}</p>
            </main>
          </body>
        </html>
        """

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(site, host="127.0.0.1", port=port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    try:
        llm_home = tmp_path / "mem"
        monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", "59994")

        app = create_app(config_dir=tmp_path / "cfg")
        # Even when active model has tool_word_cap=524 (16K ctx), web_interact caps at <=350 words
        result = await app.state.tools.execute(
            "web_interact",
            {"url": f"http://127.0.0.1:{port}/long", "action": "extract"},
            word_cap=524,
        )

        assert "[Output capped at 350/" in result
        assert "spectrometer_token_899" not in result
        # Total returned words = 350 capped body words + ~15 notice words (< 385 total)
        assert len(result.split()) <= 385

        m = re.search(r"Full output saved to:\s*(.+?)\]", result)
        assert m is not None
        saved_file = Path(m.group(1).strip())
        assert saved_file.is_file()
        full_saved = saved_file.read_text(encoding="utf-8")
        assert "spectrometer_token_899" in full_saved
    finally:
        uv_srv.should_exit = True
        await srv_task


def test_models_toml_default_max_output_and_override(tmp_path: Path) -> None:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    prof = cfg.get_or_create_model_profile("Qwen3.5-9B-Test", reported_ctx=16384)
    assert prof["max_output"] >= 2048

    # Per-model override in models.toml remains configurable
    updated = cfg.update_model_profile("Qwen3.5-9B-Test", {"max_output": 3072})
    assert updated["max_output"] == 3072

    cfg_reloaded = ConfigManager(config_dir=tmp_path / "cfg")
    prof2 = cfg_reloaded.get_or_create_model_profile("Qwen3.5-9B-Test", reported_ctx=16384)
    assert prof2["max_output"] == 3072


def test_core_md_contains_operational_rules() -> None:
    core_md = Path.home() / "Desktop" / "memory" / "CORE.md"
    if not core_md.is_file():
        pytest.skip("~/Desktop/memory/CORE.md not present on this host")
    txt = core_md.read_text(encoding="utf-8")
    assert "github_profile_index.md" in txt
    assert "sync_github" in txt
    assert "rag_add_note" in txt
    assert "1–3 tool calls" in txt or "1-3 tool calls" in txt


def test_qwen_xml_prefix_cut_before_underscore_is_truncated() -> None:
    """A max_tokens cut before `_` or `=` must not survive as visible `<tool` / `<to>` / `<func`."""
    complete = "<tool_call><function=rag_search><parameter=query>q</parameter></function></tool_call>"
    for fragment in ("<tool", "<to", "<to>", "<func"):
        raw = f"ok\n{complete}\n{fragment}"
        calls, cleaned, truncated = extract_qwen_xml_tool_calls(
            raw,
            allowed_names=ALLOWED_TOOL_NAMES,
            tools_schema=OPENAI_TOOLS_SCHEMA,
        )
        assert truncated is True
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "rag_search"
        assert fragment not in cleaned
        assert "<tool_call" not in cleaned
        assert "ok" in cleaned
        assert TRUNCATED_TOOL_CALL_NOTICE in cleaned

        stream = ToolCallStreamFilter(ALLOWED_TOOL_NAMES)
        visible = stream.feed("ok\n") + stream.feed(complete + "\n") + stream.feed(fragment) + stream.flush()
        assert fragment not in visible
        assert "<tool_call" not in visible
        assert "ok" in visible


def test_qwen_xml_mid_opening_tag_and_bare_function_recovery() -> None:
    raw = (
        "Checking memory.\n"
        "<function=rag_search><parameter=query>alpha</parameter></function>\n"
        "<tool_ca"
    )
    calls, cleaned, truncated = extract_qwen_xml_tool_calls(
        raw,
        allowed_names=ALLOWED_TOOL_NAMES,
        tools_schema=OPENAI_TOOLS_SCHEMA,
    )
    assert truncated is True
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "rag_search"
    assert "<tool_ca" not in cleaned
    assert "<function=" not in cleaned
    assert TRUNCATED_TOOL_CALL_NOTICE in cleaned


@pytest.mark.asyncio
async def test_chat_stream_drops_prefix_cut_before_tool_call_underscore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive /api/chat/stream: a finished rag_search call plus a final `<tool` chunk must not leak."""
    state: dict[str, Any] = {
        "model_id": "Qwen3.5-9B-Mock",
        "context_length": 16384,
        "requests": [],
        "first_round_finish": "length",
        "first_round_chunks": [
            "ok\n",
            "<tool_call>\n<function=rag_search>\n<parameter=query>",
            "prefix_cut_marker",
            "</parameter>\n</function>\n</tool_call>\n",
            "<tool",
        ],
    }
    mock_ps4 = _build_xml_mock_ps4(state)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=tmp_path / "cfg")
        app.state.memory.add_note("prefix_cut_marker verification note", category="technical_docs", tags="xml")
        await app.state.ps4.probe(force=True)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Look up prefix_cut_marker"}]},
            )
            assert resp.status_code == 200
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            tool_starts = [e for e in evts if e["type"] == "tool_start"]
            assert [e["name"] for e in tool_starts] == ["rag_search"]
            streamed_content = "".join(e["text"] for e in evts if e["type"] == "content_delta")
            assert "<tool" not in streamed_content
            assert "<to>" not in streamed_content
            assert "<func" not in streamed_content
            assert "<tool_call" not in streamed_content
            assert "<function=" not in streamed_content
            assert TRUNCATED_TOOL_CALL_NOTICE in streamed_content
            assert "ok" in streamed_content
    finally:
        uv_srv.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_native_openai_tool_calls_and_models_toml_max_tokens_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, Any]] = []
    mock = FastAPI()

    @mock.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "Custom-Qwen-27B", "object": "model", "context_length": 32768}],
        }

    @mock.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        requests.append(body)
        msgs = body.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)

        async def _stream():
            if not has_tool_result:
                pkt1 = {
                    "id": "chatcmpl-native",
                    "model": "Custom-Qwen-27B",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_native_1",
                                        "function": {
                                            "name": "rag_search",
                                            "arguments": '{"query": "native_probe_token"}',
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
                yield f"data: {json.dumps(pkt1)}\n\n"
            else:
                pkt2 = {
                    "id": "chatcmpl-native",
                    "model": "Custom-Qwen-27B",
                    "choices": [
                        {"index": 0, "delta": {"content": "Native tool call succeeded."}, "finish_reason": "stop"}
                    ],
                }
                yield f"data: {json.dumps(pkt2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock, host="127.0.0.1", port=ps4_port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    try:
        cfg_dir = tmp_path / "cfg"
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=cfg_dir)
        app.state.memory.add_note("native_probe_token verified", category="technical_docs", tags="native")
        await app.state.ps4.probe(force=True)
        # Configure per-model max_output in models.toml via ConfigManager
        updated_prof = app.state.cfg.update_model_profile("Custom-Qwen-27B", {"max_output": 3584})
        app.state.ps4.active_profile = updated_prof

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Test native tool call"}]},
            )
            assert resp.status_code == 200
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            assert any(e["type"] == "tool_start" and e["name"] == "rag_search" for e in evts)
            assert any(e["type"] == "tool_end" and "native_probe_token" in e.get("result", "") for e in evts)
            streamed_text = "".join(e.get("text", "") for e in evts if e["type"] == "content_delta")
            assert "Native tool call succeeded." in streamed_text
            assert requests[0]["max_tokens"] == 3584
    finally:
        uv_srv.should_exit = True
        await srv_task


def test_trim_shrinks_newest_tool_block_without_mutating_the_transcript() -> None:
    original = "word " * 8000
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do a systems check and report"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{"id": "call_1", "function": {"name": "run_shell", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "run_shell", "content": original},
    ]
    trimmed, _used = trim_conversation_to_budget(
        messages=messages,
        tools=None,
        max_output_units=200,
        budget_units=2000,
    )
    tool_msgs = [m for m in trimmed if m.get("role") == "tool"]
    assert tool_msgs
    assert "shortened to fit the model context budget" in tool_msgs[-1]["content"]
    assert len(tool_msgs[-1]["content"]) < len(original)
    assert messages[-1]["content"] == original


def test_findings_fallback_quotes_each_tool_result() -> None:
    text = findings_from_tool_results(
        [
            {"role": "user", "content": "do a systems check and report"},
            {"role": "assistant", "content": "Checking.", "tool_calls": [{"id": "call_1"}]},
            {"role": "tool", "name": "run_shell", "content": "Docs: 54 | Chunks: 313"},
        ],
        error="PS4 HTTP 400: context_length_exceeded",
    )
    assert text.startswith(FINDINGS_FALLBACK_PREFIX)
    assert "### 1. run_shell" in text
    assert "Docs: 54 | Chunks: 313" in text
    assert "PS4 HTTP 400" in text
    long = findings_from_tool_results(
        [{"role": "tool", "name": "run_shell", "content": "x" * 900}],
    )
    assert "…(trimmed)" in long
    assert len(long) < 900


_RAG_TOOL_XML = (
    "<tool_call>\n<function=rag_search>\n"
    "<parameter=query>systems_check_marker</parameter>\n"
    "<parameter=limit>1</parameter>\n"
    "</function>\n</tool_call>"
)


def _report_loop_mock(state: dict[str, Any], *, answer_status: int = 200, answer_pieces: list[str]) -> FastAPI:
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
    async def completions(request: Request) -> Response:
        body = await request.json()
        state["requests"].append(body)
        # Answer round keeps the tool schema (prefix cache) and carries the
        # close instruction on a later message, not by deleting `tools`.
        closed = "Tool use is closed" in json.dumps(body.get("messages") or [])
        if closed:
            if answer_status >= 400:
                return Response(status_code=answer_status, content='{"error":"context_length_exceeded"}')
            pieces = answer_pieces
        else:
            pieces = ["Still probing.\n", _RAG_TOOL_XML]

        async def _stream():
            for idx, piece in enumerate(pieces):
                pkt = {
                    "id": "chatcmpl-report",
                    "model": state["model_id"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": "stop" if idx == len(pieces) - 1 else None,
                        }
                    ],
                }
                yield f"data: {json.dumps(pkt)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    return mock


async def _post_report_chat(
    mock: FastAPI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    user_text: str,
    mode: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()
    uv_srv = uvicorn.Server(uvicorn.Config(mock, host="127.0.0.1", port=ps4_port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)
    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))
        app = create_app(config_dir=tmp_path / "cfg")
        app.state.memory.add_note("systems_check_marker is on disk", category="technical_docs", tags="check")
        await app.state.ps4.probe(force=True)
        transport = httpx.ASGITransport(app=app)
        body: dict[str, Any] = {"messages": [{"role": "user", "content": user_text}]}
        if mode is not None:
            body["mode"] = mode
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/api/chat/stream", json=body)
        assert resp.status_code == 200
        evts = [
            json.loads(ln[5:].strip())
            for ln in resp.text.splitlines()
            if ln.startswith("data:") and ln[5:].strip()
        ]
        streamed = "".join(e.get("text", "") for e in evts if e["type"] == "content_delta")
        return app.state.sessions.get_session(
            next(e["session"]["id"] for e in evts if e["type"] == "session_saved")
        ), evts, streamed
    finally:
        uv_srv.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_chat_stream_answers_directly_after_tool_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {"model_id": "Bonsai-2.5-27B-Mock", "context_length": 32768, "requests": []}
    report = "Findings: systems_check_marker is present in local memory. Hub health was not probed further."
    mock = _report_loop_mock(state, answer_pieces=[report])
    saved, evts, streamed = await _post_report_chat(
        mock,
        tmp_path,
        monkeypatch,
        user_text="do a systems check and report the findings",
    )
    assert len(state["requests"]) == MAX_TOOL_ROUNDS + 1
    assert all(req.get("tools") for req in state["requests"][:MAX_TOOL_ROUNDS])
    answer_req = state["requests"][-1]
    assert json.dumps(answer_req.get("tools")) == json.dumps(state["requests"][0].get("tools"))
    assert answer_req["messages"][0]["content"] == state["requests"][0]["messages"][0]["content"]
    assert "Tool use is closed" not in answer_req["messages"][0]["content"]
    assert "Tool use is closed" in json.dumps(answer_req["messages"][1:])
    # Normal chat: the close instruction asks for a direct answer, never a findings template.
    assert "write the findings report" not in json.dumps(answer_req["messages"][1:]).lower()
    assert "write the findings" not in answer_req["messages"][0]["content"].lower()
    assert "systemctl --user" in state["requests"][0]["messages"][0]["content"]
    assert [e["name"] for e in evts if e["type"] == "tool_start"] == ["rag_search"] * MAX_TOOL_ROUNDS
    assert report in streamed
    assert FINDINGS_FALLBACK_PREFIX not in streamed
    assert "<tool_call" not in streamed
    assert "<function=" not in streamed
    assert saved is not None
    last = saved["messages"][-1]
    assert last["role"] == "assistant"
    assert report in last["content"]
    assert "<tool_call" not in (last.get("content") or "")


@pytest.mark.asyncio
async def test_forge_mode_forces_a_findings_report_after_tool_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diagnostic/FORGE-CODE mode keeps the strict findings-report contract."""
    state: dict[str, Any] = {"model_id": "Bonsai-2.5-27B-Mock", "context_length": 32768, "requests": []}
    mock = _report_loop_mock(state, answer_status=400, answer_pieces=[])
    saved, evts, streamed = await _post_report_chat(
        mock,
        tmp_path,
        monkeypatch,
        user_text="do a systems check and report the findings",
        mode="forge_code",
    )
    assert len(state["requests"]) == MAX_TOOL_ROUNDS + 1
    answer_req = state["requests"][-1]
    assert "write the findings report" in json.dumps(answer_req["messages"][1:]).lower()
    assert "DIAGNOSTIC TOOL RULES" in answer_req["messages"][0]["content"]
    assert FINDINGS_FALLBACK_PREFIX in streamed
    assert "systems_check_marker is on disk" in streamed
    assert "PS4 HTTP 400" in streamed
    assert saved is not None
    assert FINDINGS_FALLBACK_PREFIX in saved["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_chat_stream_tool_only_answer_round_saves_a_short_note_not_tool_dumps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {"model_id": "Bonsai-2.5-27B-Mock", "context_length": 32768, "requests": []}
    mock = _report_loop_mock(state, answer_status=400, answer_pieces=[])
    saved, evts, streamed = await _post_report_chat(
        mock,
        tmp_path,
        monkeypatch,
        user_text="do a systems check and report the findings",
    )
    assert len(state["requests"]) == MAX_TOOL_ROUNDS + 1
    assert json.dumps(state["requests"][-1].get("tools")) == json.dumps(state["requests"][0].get("tools"))
    assert "Tool use is closed" not in state["requests"][-1]["messages"][0]["content"]
    assert len([e for e in evts if e["type"] == "tool_start"]) == MAX_TOOL_ROUNDS
    # Normal chat never sprays the mechanical findings report or raw tool dumps.
    assert FINDINGS_FALLBACK_PREFIX not in streamed
    assert "systems_check_marker is on disk" not in streamed
    assert "PS4 HTTP 400" in streamed
    assert "<tool_call" not in streamed
    assert saved is not None
    assert saved["messages"][-1]["role"] == "assistant"
    assert FINDINGS_FALLBACK_PREFIX not in saved["messages"][-1]["content"]
    assert "systems_check_marker is on disk" not in saved["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_chat_stream_strips_tool_xml_on_the_closed_answer_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {"model_id": "Bonsai-2.5-27B-Mock", "context_length": 32768, "requests": []}
    mock = _report_loop_mock(state, answer_pieces=[_RAG_TOOL_XML])
    saved, evts, streamed = await _post_report_chat(
        mock,
        tmp_path,
        monkeypatch,
        user_text="do a systems check and report the findings",
    )
    assert len(state["requests"]) == MAX_TOOL_ROUNDS + 1
    assert len([e for e in evts if e["type"] == "tool_start"]) == MAX_TOOL_ROUNDS
    # Chat mode: tool-only answer round ends with an honest short note, not a findings dump.
    assert FINDINGS_FALLBACK_PREFIX not in streamed
    assert "<tool_call" not in streamed
    assert "<function=" not in streamed
    assert saved is not None
    assert "<tool_call" not in saved["messages"][-1]["content"]
    assert "systems_check_marker is on disk" not in saved["messages"][-1]["content"]
