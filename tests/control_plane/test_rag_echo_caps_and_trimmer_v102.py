"""
Regression Tests for v1.0.2:
  a. mem.py search "picto-sight-h8 project" ranks technical_docs/github_repos/picto-sight-h8.md #1
     even when multiple sessions/*.md files mention picto-sight-h8 (plus --category & --include-sessions).
  b. session_store / sessions strips raw ## TOOL dumps, reasoning traces, and [Output capped ...] blocks
     from .md while preserving full tool calls/outputs in .json, plus batch markdown cleanup pass.
  c. Universal cap_tool_output(text, max_words, label) guard across all tools + fetch_url GitHub
     repo/tree JSON compaction + strict word/char cap + always saving raw output to tmp/<label>_<ts>.txt.
  d. Pre-flight 80% context-window safety trimmer compacts older tool outputs in-memory to 1-line
     summaries before calling PS4 /v1/chat/completions while leaving persisted session .json untouched.
  e. Sharpened rag_search schema, CORE.md, and dynamic system prompt rules for local github_repos/<repo>.md.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from garlic_hub.agy_bridge import AgyBridge
from garlic_hub.app import create_app
from garlic_hub.browser_escalation import BrowserEscalationService
from garlic_hub.budget import cap_tool_output, estimate_units
from garlic_hub.config import REPO_ROOT, ConfigManager
from garlic_hub.memory_rag import MemoryRAGService
from garlic_hub.sessions import SessionManager, render_session_markdown
from garlic_hub.telemetry import TelemetryManager
from garlic_hub.tools import OPENAI_TOOLS_SCHEMA, ToolDispatcher


# ---------------------------------------------------------------------------
# (b) Session Store Echo Chamber Elimination & Cleanup Pass
# ---------------------------------------------------------------------------
def test_session_store_strips_tool_dumps_reasoning_and_caps_from_md_preserving_json(tmp_path: Path) -> None:
    from garlic_hub import session_store

    sessions_dir = tmp_path / "sessions"
    sm = session_store.SessionManager(sessions_dir=sessions_dir)

    raw_tool_dump = (
        "[1] sessions/2026-DEC-08-02:23_HUB_VERIFY_CHAT.md [bm25=-4.64]\n"
        "RAW_TOOL_ECHO_CHAMBER_PAYLOAD_TOKEN\n\n"
        "[Output capped at 400/1659 words for active model context safety. "
        "Full output saved to: /tmp/rag_20261208.txt]"
    )
    messages = [
        {"role": "user", "content": "Evaluate my picto-sight-h8 project and recommend next steps."},
        {
            "role": "assistant",
            "model": "Bonsai-2.5-27B-Uncensored",
            "reasoning_content": "SECRET_REASONING_TRACE_1: Let me run rag_search and find / first.",
            "content": "Let me inspect local memory.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "rag_search", "arguments": '{"query":"picto-sight-h8 project"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "rag_search",
            "content": raw_tool_dump,
        },
        {
            "role": "assistant",
            "model": "Bonsai-2.5-27B-Uncensored",
            "reasoning_content": "SECRET_REASONING_TRACE_2: Synthesizing final evaluation.",
            "content": (
                "<think>INLINE_THINK_TRACE_SECRET</think>\n"
                "Picto-Sight H8 is a Pi 5 + Hailo-8 RF scanner. Next step: add automated IQ recording tests.\n\n"
                "[Output capped at 400/900 words for active model context safety. Full output saved to: /tmp/x.txt]"
            ),
        },
    ]

    saved = sm.save_session(
        messages=messages,
        thread_id="2026-DEC-09-01:15_EVALUATE_PICTO_SIGHT",
        title="Evaluate picto-sight-h8",
        active_model_id="Bonsai-2.5-27B-Uncensored",
    )
    tid = saved["id"]
    json_path = sessions_dir / f"{tid}.json"
    md_path = sessions_dir / f"{tid}.md"

    # 1. Full JSON transcript MUST preserve tool calls, tool outputs, and reasoning for UI reload
    persisted_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(persisted_json["messages"]) == 4
    assert any(m.get("role") == "tool" and "RAW_TOOL_ECHO_CHAMBER_PAYLOAD_TOKEN" in m["content"] for m in persisted_json["messages"])
    assert any(m.get("tool_calls") for m in persisted_json["messages"])
    assert any("SECRET_REASONING_TRACE_1" in (m.get("reasoning_content") or "") for m in persisted_json["messages"])

    # 2. Markdown transcript for RAG MUST contain ONLY user messages and final assistant answers
    md_text = md_path.read_text(encoding="utf-8")
    assert "## USER" in md_text
    assert "Evaluate my picto-sight-h8 project and recommend next steps." in md_text
    assert "## ASSISTANT" in md_text
    assert "Picto-Sight H8 is a Pi 5 + Hailo-8 RF scanner." in md_text

    assert "## TOOL" not in md_text
    assert "RAW_TOOL_ECHO_CHAMBER_PAYLOAD_TOKEN" not in md_text
    assert "- Tool `" not in md_text
    assert "Let me inspect local memory." not in md_text  # intermediate tool-calling turn excluded
    assert "<details><summary>Reasoning</summary>" not in md_text
    assert "SECRET_REASONING_TRACE_1" not in md_text
    assert "SECRET_REASONING_TRACE_2" not in md_text
    assert "INLINE_THINK_TRACE_SECRET" not in md_text
    assert "[Output capped" not in md_text


def test_session_store_cleanup_pass_regenerates_dirty_existing_md_files(tmp_path: Path) -> None:
    from garlic_hub.session_store import rebuild_session_markdowns

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True)
    tid = "2026-DEC-08-11:04_EVALUATE_PICTO_SIGHT"
    doc = {
        "id": tid,
        "title": "evaluate picto-sight-h8",
        "created_at": 1765190000.0,
        "updated_at": 1765190060.0,
        "active_model_id": "Qwen3.5-9B",
        "models_used": ["Qwen3.5-9B"],
        "messages": [
            {"role": "user", "content": "Summarize picto-sight-h8 architecture"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "OLD_DIRTY_REASONING",
                "tool_calls": [{"id": "c1", "function": {"name": "fetch_url", "arguments": "{}"}}],
            },
            {"role": "tool", "name": "fetch_url", "content": "DIRTY_GITHUB_TREE_JSON_DUMP [Output capped at 400/2000]"},
            {"role": "assistant", "content": "Dual-node Raspberry Pi 5 + Pixel 9 Pro XL GrapheneOS handset."},
        ],
    }
    (sessions_dir / f"{tid}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    (sessions_dir / f"{tid}.md").write_text(
        "# Dirty Legacy MD\n## TOOL\nDIRTY_GITHUB_TREE_JSON_DUMP\n[Output capped at 400/2000]\n",
        encoding="utf-8",
    )

    rebuilt_count = rebuild_session_markdowns(sessions_dir)
    assert rebuilt_count == 1

    cleaned_md = (sessions_dir / f"{tid}.md").read_text(encoding="utf-8")
    assert "## TOOL" not in cleaned_md
    assert "DIRTY_GITHUB_TREE_JSON_DUMP" not in cleaned_md
    assert "OLD_DIRTY_REASONING" not in cleaned_md
    assert "[Output capped" not in cleaned_md
    assert "Summarize picto-sight-h8 architecture" in cleaned_md
    assert "Dual-node Raspberry Pi 5 + Pixel 9 Pro XL GrapheneOS handset." in cleaned_md
    assert render_session_markdown(doc) == cleaned_md


# ---------------------------------------------------------------------------
# (a) RAG Ranking, Category Priority, Stem Boost & --category / --include-sessions
# ---------------------------------------------------------------------------
def test_mem_py_search_ranks_picto_sight_h8_repo_first_over_multiple_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_home = tmp_path / "memory"
    for cat in ("current_events", "research_breakthroughs", "technical_docs", "sessions"):
        (llm_home / cat).mkdir(parents=True, exist_ok=True)
    (llm_home / "technical_docs" / "github_repos").mkdir(parents=True, exist_ok=True)

    # Authoritative repo doc intentionally omits the word "project" (matching real picto-sight-h8.md!)
    (llm_home / "technical_docs" / "github_repos" / "picto-sight-h8.md").write_text(
        "# GitHub Repo: DynoGator/picto-sight-h8\n"
        "tags: github, dynogator, picto-sight-h8, python\n"
        "description: AI infused RF scanner, visual pictogram classifier for Pi 5 Hailo-8 26 TOPS.\n\n"
        "## README\n"
        "Picto-Sight H8 (`picto-sight-h8`) is a dual-node hardware-accelerated RF smart scanner.\n",
        encoding="utf-8",
    )
    # Profile index mentions BOTH "picto-sight-h8" AND "project"
    (llm_home / "technical_docs" / "github_profile_index.md").write_text(
        "# GitHub Portfolio Index: DynoGator\n"
        "Active hardware project listing including picto-sight-h8 and garlic-llm project repos.\n",
        encoding="utf-8",
    )
    # Research & current events also mention both terms
    (llm_home / "research_breakthroughs" / "rf_ml.md").write_text(
        "# RF Spectrogram Classification\npicto-sight-h8 project benchmark comparisons on NPU.\n",
        encoding="utf-8",
    )
    (llm_home / "current_events" / "hn_rf.md").write_text(
        "# HN Discussion\npicto-sight-h8 project discussion thread.\n",
        encoding="utf-8",
    )
    # Four noisy session transcripts heavily repeating "picto-sight-h8 project"
    for i in range(1, 5):
        tid = f"2026-DEC-08-1{i}:04_EVALUATE_PICTO_SIGHT"
        (llm_home / "sessions" / f"{tid}.md").write_text(
            f"# Session {tid}\n"
            f"tags: session, {tid}, evaluate, picto, sight\n"
            "## USER\n"
            "evaluate my picto-sight-h8 project and recommend next steps for picto-sight-h8 project\n"
            "## ASSISTANT\n"
            "Reviewing picto-sight-h8 project details and picto-sight-h8 project roadmap.\n",
            encoding="utf-8",
        )

    mem_script = REPO_ROOT / "scripts" / "memory_tools" / "mem.py"
    env = os.environ.copy()
    env["GARLIC_LLM_HOME"] = str(llm_home)

    ing = subprocess.run([sys.executable, str(mem_script), "ingest"], env=env, capture_output=True, text=True, check=True)
    assert "Ingested" in ing.stdout

    # 1. Default search: #1 MUST be technical_docs/github_repos/picto-sight-h8.md, zero sessions polluting results
    res_default = subprocess.run(
        [sys.executable, str(mem_script), "search", "picto-sight-h8 project", "--limit", "3"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in res_default.stdout.splitlines() if ln.strip().startswith("[")]
    assert lines, f"Expected search hits, got: {res_default.stdout}"
    assert lines[0].startswith("[1] technical_docs/github_repos/picto-sight-h8.md ")
    assert all("sessions/" not in ln for ln in lines)

    # 2. Even WITH --include-sessions, #1 MUST STILL be technical_docs/github_repos/picto-sight-h8.md,
    #    and technical_docs > research_breakthroughs/current_events > sessions!
    res_inc = subprocess.run(
        [sys.executable, str(mem_script), "search", "picto-sight-h8 project", "--include-sessions", "--limit", "8"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    inc_headers = [ln.strip() for ln in res_inc.stdout.splitlines() if ln.strip().startswith("[")]
    assert inc_headers[0].startswith("[1] technical_docs/github_repos/picto-sight-h8.md ")

    # 3. Explicit --category sessions returns session hits
    res_cat = subprocess.run(
        [sys.executable, str(mem_script), "search", "picto-sight-h8 project", "--category", "sessions", "--limit", "3"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cat_headers = [ln.strip() for ln in res_cat.stdout.splitlines() if ln.strip().startswith("[")]
    assert len(cat_headers) == 3
    assert all("sessions/" in ln for ln in cat_headers)

    # 4. Thread ID pattern query automatically searches sessions without needing --include-sessions
    res_tid = subprocess.run(
        [sys.executable, str(mem_script), "search", "2026-DEC-08-12:04_EVALUATE_PICTO_SIGHT", "--limit", "2"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[1] sessions/2026-DEC-08-12:04_EVALUATE_PICTO_SIGHT.md" in res_tid.stdout

    # 5. MemoryRAGService (used by rag_search tool) matches identical ranking
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    svc = MemoryRAGService(cfg=cfg, telemetry=TelemetryManager(enabled=False))
    svc_hits = svc.search("picto-sight-h8 project", limit=3)
    assert svc_hits[0]["source"] == "technical_docs/github_repos/picto-sight-h8.md"
    formatted = svc.search_formatted("picto-sight-h8 project", word_cap=400, limit=3)
    assert formatted.startswith("[1] technical_docs/github_repos/picto-sight-h8.md")


# ---------------------------------------------------------------------------
# (c) Universal cap_tool_output + fetch_url GitHub Repo/Tree JSON Compaction
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_universal_cap_tool_output_and_fetch_url_github_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_home = tmp_path / "memory"
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    tm = TelemetryManager(enabled=False)
    mem = MemoryRAGService(cfg=cfg, telemetry=tm)
    browser = BrowserEscalationService(cfg=cfg, telemetry=tm)
    agy = AgyBridge(cfg=cfg, telemetry=tm)
    dispatcher = ToolDispatcher(cfg=cfg, telemetry=tm, memory=mem, browser=browser, agy=agy)

    # 1. Direct cap_tool_output(text, max_words, label) enforces BOTH word cap and ~2,600 char cap
    #    even on 20,000-char space-free minified JSON, and ALWAYS writes tmp/<label>_<timestamp>.txt
    minified_blob = '{"sha":"' + ("a" * 20000) + '"}'
    capped_blob = cap_tool_output(minified_blob, 400, "minified_test")
    assert len(capped_blob) <= 2900  # <= 2600 preview chars + notice
    m_blob = re.search(r"saved to:\s*(.+?)\]", capped_blob, re.IGNORECASE)
    assert m_blob is not None
    blob_file = Path(m_blob.group(1).strip())
    assert blob_file.is_file()
    assert blob_file.parent == llm_home / "tmp"
    assert blob_file.name.startswith("minified_test_")
    assert blob_file.read_text(encoding="utf-8") == minified_blob

    # Short output ALSO saves full raw output to tmp/<label>_<timestamp>.txt and includes path
    short_out = cap_tool_output("hello concise output", 400, "short_label")
    m_short = re.search(r"saved to:\s*(.+?)\]", short_out, re.IGNORECASE)
    assert m_short is not None
    short_file = Path(m_short.group(1).strip())
    assert short_file.is_file()
    assert short_file.name.startswith("short_label_")
    assert "hello concise output" in short_file.read_text(encoding="utf-8")

    # 2. Dynamic tool_word_cap scaling across PS4 model context sizes (default ~400 words at 16K)
    prof_8k = cfg.get_or_create_model_profile("Small-8K", reported_ctx=8192)
    prof_16k = cfg.get_or_create_model_profile("Default-16K", reported_ctx=16384)
    prof_32k = cfg.get_or_create_model_profile("Large-32K", reported_ctx=32768)
    assert prof_8k["tool_word_cap"] < prof_16k["tool_word_cap"] <= 420
    assert 380 <= prof_16k["tool_word_cap"] <= 420
    assert prof_16k["tool_word_cap"] < prof_32k["tool_word_cap"] <= 550

    # 3. Mock api.github.com repo metadata & git/trees endpoints for fetch_url
    tree_entries = [
        {
            "path": f"core/module_{i:03d}_signal_processor.py",
            "mode": "100644",
            "type": "blob",
            "sha": f"{i:040x}",
            "size": 4096 + i,
            "url": f"https://api.github.com/repos/DynoGator/picto-sight-h8/git/blobs/{i:040x}",
        }
        for i in range(450)
    ]
    repo_payload = {
        "id": 999,
        "full_name": "DynoGator/picto-sight-h8",
        "description": "AI infused rf scanner for Pi 5 Hailo-8",
        "language": "Python",
        "pushed_at": "2026-12-07T18:00:00Z",
        "default_branch": "main",
        "topics": ["hailo-8", "raspberry-pi-5", "sdr"],
        "license": {"key": "gpl-3.0", "name": "GNU General Public License v3.0", "spdx_id": "GPL-3.0"},
        "open_issues_count": 2,
        # Noise URL fields that MUST be stripped:
        "forks_url": "https://api.github.com/repos/DynoGator/picto-sight-h8/forks",
        "keys_url": "https://api.github.com/repos/DynoGator/picto-sight-h8/keys{/key_id}",
        "collaborators_url": "https://api.github.com/repos/DynoGator/picto-sight-h8/collaborators{/collaborator}",
        "hooks_url": "https://api.github.com/repos/DynoGator/picto-sight-h8/hooks",
        "git_tags_url": "https://api.github.com/repos/DynoGator/picto-sight-h8/git/tags{/sha}",
    }

    real_async_client = httpx.AsyncClient

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "/git/trees/" in request.url.path:
            return httpx.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                content=json.dumps({"sha": "rootsha123", "url": str(request.url), "tree": tree_entries, "truncated": False}),
            )
        if request.url.path == "/repos/DynoGator/picto-sight-h8":
            return httpx.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                content=json.dumps(repo_payload),
            )
        return httpx.Response(404, text="not found")

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(_mock_handler), **{k: v for k, v in kw.items() if k != "transport"}),
    )

    tree_out = await dispatcher.execute(
        "fetch_url",
        {"url": "https://api.github.com/repos/DynoGator/picto-sight-h8/git/trees/main?recursive=1"},
        word_cap=400,
    )
    assert "core/module_000_signal_processor.py" in tree_out
    assert "100644" not in tree_out
    assert "/git/blobs/" not in tree_out
    assert "0000000000000000000000000" not in tree_out
    assert len(tree_out) <= 2950
    assert len(tree_out.split()) <= 430
    assert re.search(r"saved to:\s*.+/tmp/fetch_url_", tree_out)

    repo_out = await dispatcher.execute(
        "fetch_url",
        {"url": "https://api.github.com/repos/DynoGator/picto-sight-h8"},
        word_cap=400,
    )
    assert "DynoGator/picto-sight-h8" in repo_out
    assert "AI infused rf scanner for Pi 5 Hailo-8" in repo_out
    assert "Python" in repo_out
    assert "GPL-3.0" in repo_out
    assert "forks_url" not in repo_out
    assert "collaborators_url" not in repo_out
    assert "hooks_url" not in repo_out
    assert re.search(r"saved to:\s*.+/tmp/fetch_url_", repo_out)

    # 4. Verify read_file, run_shell, rag_search, sync_github, and web_interact ALL route through central cap_tool_output
    sample_file = tmp_path / "big_code.py"
    sample_file.write_text("\n".join(f"line_{i} = '{'x' * 90}'" for i in range(150)), encoding="utf-8")
    rf_out = await dispatcher.execute("read_file", {"path": str(sample_file), "max_lines": 150}, word_cap=400)
    assert len(rf_out) <= 2950
    assert re.search(r"saved to:\s*.+/tmp/read_file_", rf_out)

    sh_out = await dispatcher.execute("run_shell", {"command": "python3 -c \"print('Z' * 9000)\""}, word_cap=400)
    assert len(sh_out) <= 2950
    assert re.search(r"saved to:\s*.+/tmp/run_shell_", sh_out)

    mem.add_note("picto-sight-h8 local rag cap check " + ("signal_word " * 500), category="technical_docs", tags="rf")
    rag_out = await dispatcher.execute("rag_search", {"query": "signal_word", "limit": 4}, word_cap=400)
    assert len(rag_out) <= 2950
    assert re.search(r"saved to:\s*.+/tmp/rag_search_", rag_out)

    async def _fake_sync_gh(username: str = "DynoGator", no_forks: bool = False) -> dict[str, Any]:
        return {"ok": True, "exit_code": 0, "output": "\n".join(f"+ repo_{i} synced" for i in range(200))}

    monkeypatch.setattr(mem, "run_sync_github", _fake_sync_gh)
    gh_out = await dispatcher.execute("sync_github", {"username": "DynoGator"}, word_cap=400)
    assert len(gh_out) <= 2950
    assert re.search(r"saved to:\s*.+/tmp/sync_github_", gh_out)

    async def _fake_web_interact(**kwargs: Any) -> dict[str, Any]:
        big_dom = "URL: https://example.com\nTitle: Demo\n\n" + ("dom_word " * 600)
        return {"ok": True, "raw_text": big_dom, "summary": big_dom}

    monkeypatch.setattr(browser, "web_interact", _fake_web_interact)
    wi_out = await dispatcher.execute("web_interact", {"url": "https://example.com"}, word_cap=400)
    assert "[Output capped at 350/" in wi_out
    assert re.search(r"saved to:\s*.+/tmp/web_interact_", wi_out)


# ---------------------------------------------------------------------------
# (d) Pre-Flight 80% Context-Window Safety Trimmer & (e) Prompt/Schema Rules
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_preflight_80pct_context_trimmer_compacts_older_tools_to_one_line_leaving_json_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_requests: list[dict[str, Any]] = []
    mock_ps4 = FastAPI()

    @mock_ps4.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock_ps4.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "Compact-PS4-4K", "object": "model", "context_length": 4096}],
        }

    @mock_ps4.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        captured_requests.append(body)

        async def _stream():
            pkt = {
                "id": "chatcmpl-trim",
                "model": "Compact-PS4-4K",
                "choices": [{"index": 0, "delta": {"content": "Answered safely under 80% context."}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(pkt)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    ps4_port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock_ps4, host="127.0.0.1", port=ps4_port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.03)

    try:
        llm_home = tmp_path / "memory"
        monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))

        app = create_app(config_dir=tmp_path / "cfg")
        await app.state.ps4.probe(force=True)

        big_older_tool_1 = "OLDER_TOOL_ONE_LINE_1\n" + ("alpha_data_segment " * 260)
        big_older_tool_2 = "OLDER_TOOL_ONE_LINE_2\n" + ("beta_data_segment " * 260)
        history = [
            {"role": "user", "content": "Inspect older logs first"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "old_1", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}},
                    {"id": "old_2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "old_1", "name": "run_shell", "content": big_older_tool_1},
            {"role": "tool", "tool_call_id": "old_2", "name": "read_file", "content": big_older_tool_2},
            {"role": "assistant", "content": "Older logs inspected."},
            {"role": "user", "content": "Now summarize the key takeaway."},
        ]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": history, "tools_enabled": False, "max_tokens": 512},
            )
            assert resp.status_code == 200
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]

        assert len(captured_requests) == 1
        sent_msgs = captured_requests[0]["messages"]
        # Estimated prompt tokens sent to PS4 MUST be <= 80% of 4096 (3276)
        assert estimate_units(sent_msgs) <= int(4096 * 0.80)

        sent_tools = [m for m in sent_msgs if m.get("role") == "tool"]
        assert len(sent_tools) >= 1
        for st in sent_tools:
            assert "\n" not in st["content"], f"Expected 1-line compacted tool summary, got: {st['content']!r}"
            assert len(st["content"]) < 260

        # Meanwhile, the saved session .json MUST retain the full untouched older tool outputs!
        saved_evt = next(e for e in evts if e["type"] == "session_saved")
        tid = saved_evt["session"]["id"]
        saved_json = app.state.sessions.get_session(tid)
        assert saved_json is not None
        persisted_tools = [m for m in saved_json["messages"] if m.get("role") == "tool"]
        assert persisted_tools[0]["content"] == big_older_tool_1
        assert persisted_tools[1]["content"] == big_older_tool_2
    finally:
        await app.state.ps4.aclose()
        uv_srv.should_exit = True
        await srv_task


def test_rag_search_tool_description_and_core_md_enforce_github_repos_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rag_tool = next(t["function"] for t in OPENAI_TOOLS_SCHEMA if t["function"]["name"] == "rag_search")
    desc = rag_tool["description"]
    assert "~/Desktop/memory/technical_docs/github_repos/<repo>.md" in desc
    assert "github_profile_index.md" in desc
    assert "find /" in desc
    assert "ls ~/" in desc

    core_md = Path.home() / "Desktop" / "memory" / "CORE.md"
    if core_md.is_file():
        core_txt = core_md.read_text(encoding="utf-8")
        assert "~/Desktop/memory/technical_docs/github_repos/<repo>.md" in core_txt
        assert "github_profile_index.md" in core_txt
        assert "find /" in core_txt
        assert "ls ~/" in core_txt
