"""
Regression Tests for v1.0.3:
  (a) Cascading multi-backend `web_search` router (Tier 1 HTTP cascade + Tier 2 Playwright fallback + Bing URL unwrap).
  (b) Byte-identical system prompt + tool schema prefix stability across turns & PS4 KV prefix cache hit simulation.
  (c) Per-document diversity in `mem.py` & `MemoryRAGService` (`max 1 chunk per source` by default, `--same-doc` opt-in,
      and `DynoGator GitHub repositories` returning `github_profile_index.md` + distinct repo docs).
  (d) `cap_tool_output` char-cap vs. word-cap notice formatting (never printing inverted `520/250 words`).
"""
from __future__ import annotations

import asyncio
import base64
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
from fastapi.responses import StreamingResponse

from garlic_hub import __version__
from garlic_hub.agy_bridge import AgyBridge
from garlic_hub.app import create_app
from garlic_hub.browser_escalation import BrowserEscalationService
from garlic_hub.budget import cap_tool_output
from garlic_hub.config import REPO_ROOT, ConfigManager
from garlic_hub.memory_rag import MemoryRAGService
from garlic_hub.telemetry import TelemetryManager
from garlic_hub.tools import ToolDispatcher


# ---------------------------------------------------------------------------
# (a) Cascading Multi-Backend web_search (Tier 1 HTTP -> Tier 2 Playwright)
# ---------------------------------------------------------------------------
def test_unwrap_bing_redirect_url() -> None:
    from garlic_hub.tools import _unwrap_bing_url

    target = "https://www.sqlite.org/fts5.html"
    enc = "a1" + base64.urlsafe_b64encode(target.encode("utf-8")).decode("ascii").rstrip("=")
    wrapped = f"https://www.bing.com/ck/a?!&&p=deadbeef&u={enc}&ntb=1"
    assert _unwrap_bing_url(wrapped) == target
    assert _unwrap_bing_url("https://www.python.org/") == "https://www.python.org/"


@pytest.mark.asyncio
async def test_cascading_web_search_tier1_failover_and_tier2_playwright_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_home = tmp_path / "memory"
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    tm = TelemetryManager(enabled=True)
    mem = MemoryRAGService(cfg=cfg, telemetry=tm)
    browser = BrowserEscalationService(cfg=cfg, telemetry=tm)
    agy = AgyBridge(cfg=cfg, telemetry=tm)
    dispatcher = ToolDispatcher(cfg=cfg, telemetry=tm, memory=mem, browser=browser, agy=agy)

    real_async_client = httpx.AsyncClient

    # Case 1: DDG returns HTTP 202 empty interstitial, Bing RSS fails 429, Wikipedia JSON API succeeds!
    def _tier1_cascade_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host or ""
        if "duckduckgo.com" in host:
            return httpx.Response(202, text="<html><title>DuckDuckGo</title><body></body></html>")
        if "bing.com" in host:
            return httpx.Response(429, text="rate limited")
        if "wikipedia.org" in host:
            payload = {
                "query": {
                    "search": [
                        {
                            "title": "Python (programming language)",
                            "snippet": "<span>Python</span> is a high-level general-purpose programming language.",
                        }
                    ]
                }
            }
            return httpx.Response(200, json=payload)
        return httpx.Response(503, text="unavailable")

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(
            transport=httpx.MockTransport(_tier1_cascade_handler),
            **{k: v for k, v in kw.items() if k != "transport"},
        ),
    )

    out_tier1 = await dispatcher.execute("web_search", {"query": "Python programming", "limit": 3}, word_cap=400)
    assert "Python (programming language)" in out_tier1
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)" in out_tier1
    assert re.search(r"saved to:\s*.+/tmp/web_search_", out_tier1)

    # Case 2: ALL Tier 1 HTTP backends return 0 results / 429 -> escalates to Tier 2 Playwright fallback!
    def _all_tier1_blocked_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="too many requests")

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(
            transport=httpx.MockTransport(_all_tier1_blocked_handler),
            **{k: v for k, v in kw.items() if k != "transport"},
        ),
    )

    pw_called: list[tuple[str, int]] = []

    async def _fake_pw_fallback(query: str, limit: int = 5) -> dict[str, Any]:
        pw_called.append((query, limit))
        return {
            "ok": True,
            "backend": "tier2:playwright_bing",
            "results": [
                {
                    "title": "SQLite FTS5 Extension",
                    "url": "https://www.sqlite.org/fts5.html",
                    "snippet": "FTS5 is an SQLite virtual table module providing full-text search.",
                }
            ],
        }

    monkeypatch.setattr(browser, "web_search_fallback", _fake_pw_fallback)
    out_tier2 = await dispatcher.execute(
        "web_search",
        {"query": "SQLite FTS5 full-text search", "limit": 3},
        word_cap=400,
    )
    assert pw_called == [("SQLite FTS5 full-text search", 3)]
    assert "SQLite FTS5 Extension" in out_tier2
    assert "https://www.sqlite.org/fts5.html" in out_tier2
    assert "tier2:playwright_bing" in out_tier2


def test_search_relevance_drops_portals_and_keeps_token_hits() -> None:
    from garlic_hub.tools import _anchor_query, _filter_search_hits

    query = "Hailo-8 spectrogram classification"
    junk = [
        {"title": "YouTube", "url": "https://www.youtube.com/", "snippet": "YouTube Music"},
        {"title": "Sign in | Yahoo", "url": "https://login.yahoo.com/", "snippet": "Sign in"},
        {"title": "Facebook", "url": "https://www.facebook.com/", "snippet": ""},
    ]
    assert _filter_search_hits(query, junk) == []
    taxi = {
        "title": "Hailo",
        "url": "https://en.wikipedia.org/wiki/Hailo",
        "snippet": "Hailo was a British technology platform that matched taxi drivers and passengers.",
    }
    assert _filter_search_hits(query, [taxi]) == []
    good = {
        "title": "Hailo-8 M.2 AI Acceleration Module",
        "url": "https://hailo.ai/products/hailo-8/",
        "snippet": "26 TOPS edge inference module",
    }
    assert _filter_search_hits(query, [good]) == [good]
    assert _anchor_query(query) == "hailo-8"


@pytest.mark.asyncio
async def test_bing_rss_portal_feed_is_not_a_successful_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_home = tmp_path / "memory"
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    tm = TelemetryManager(enabled=True)
    mem = MemoryRAGService(cfg=cfg, telemetry=tm)
    browser = BrowserEscalationService(cfg=cfg, telemetry=tm)
    agy = AgyBridge(cfg=cfg, telemetry=tm)
    dispatcher = ToolDispatcher(cfg=cfg, telemetry=tm, memory=mem, browser=browser, agy=agy)
    real_async_client = httpx.AsyncClient

    def _rss(title: str, link: str) -> str:
        return (
            "<?xml version='1.0'?><rss version='2.0'><channel>"
            f"<item><title>{title}</title><link>{link}</link><description>portal</description></item>"
            "</channel></rss>"
        )

    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host or ""
        q = request.url.params.get("q", "")
        if "bing.com" in host and request.url.params.get("format") == "rss":
            if q == "hailo-8":
                return httpx.Response(
                    200,
                    text=_rss("Hailo-8 M.2 AI Acceleration Module", "https://hailo.ai/products/hailo-8/"),
                )
            return httpx.Response(200, text=_rss("YouTube", "https://www.youtube.com/"))
        if "bing.com" in host:
            return httpx.Response(200, text="<html><body>no organic results</body></html>")
        return httpx.Response(503, text="unavailable")

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(
            transport=httpx.MockTransport(_handler),
            **{k: v for k, v in kw.items() if k != "transport"},
        ),
    )
    out = await dispatcher.execute(
        "web_search",
        {"query": "Hailo-8 spectrogram classification", "limit": 3},
        word_cap=400,
    )
    assert "https://hailo.ai/products/hailo-8/" in out
    assert "youtube.com" not in out
    assert "tier1:bing_rss" in out


# ---------------------------------------------------------------------------
# (b) Byte-Identical System Prompt + Tool Schema Prefix Stability Across Turns
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ps4_prefix_kv_cache_byte_identical_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Simulate Garlic LLM PS4 Pro `chat/api_run.inc` exact prefix caching across Turn 1 and Turn 2,
    even when wall-clock time advances across minutes between turns.
    """
    ps4_requests: list[dict[str, Any]] = []
    snap_state: dict[str, str] = {"prefix": ""}

    mock_ps4 = FastAPI()

    @mock_ps4.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock_ps4.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "Bonsai-2.5-27B-Uncensored", "object": "model", "context_length": 32768}],
        }

    @mock_ps4.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        ps4_requests.append(body)
        tools_blob = json.dumps(body.get("tools") or [], ensure_ascii=False, separators=(",", ":"))
        msgs = body.get("messages") or []
        # Serialize up to the start of the latest assistant generation (matching api_run.inc head snapshot)
        full_serialized = tools_blob + "\n" + "\n".join(f"{m.get('role')}:{m.get('content')}" for m in msgs)

        prev = snap_state["prefix"]
        cached_toks = len(prev) // 4 if (prev and full_serialized.startswith(prev)) else 0
        # Save prefix up through everything sent in this request up to the first assistant turn boundary
        snap_state["prefix"] = tools_blob + "\n" + "\n".join(
            f"{m.get('role')}:{m.get('content')}" for m in msgs[:2]
        )
        prompt_toks = max(cached_toks + 20, len(full_serialized) // 4)

        async def _stream():
            pkt = {
                "id": f"chatcmpl-{len(ps4_requests)}",
                "model": "Bonsai-2.5-27B-Uncensored",
                "choices": [{"index": 0, "delta": {"content": f"Turn {len(ps4_requests)} OK."}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(pkt)}\n\n"
            usage_pkt = {
                "id": f"chatcmpl-{len(ps4_requests)}",
                "model": "Bonsai-2.5-27B-Uncensored",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": 8,
                    "total_tokens": prompt_toks + 8,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
            yield f"data: {json.dumps(usage_pkt)}\n\n"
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

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r1 = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Explain Vulkan wave64 subgroup reductions."}]},
            )
            assert r1.status_code == 200

            # Simulate wall-clock advancing to a later minute before Turn 2!
            import garlic_hub.app as app_mod

            class _FakeLaterDatetime:
                @staticmethod
                def now():
                    from datetime import datetime as _dt

                    return _dt(2099, 12, 31, 23, 59, 59)

            monkeypatch.setattr(app_mod, "datetime", _FakeLaterDatetime, raising=False)

            r2 = await client.post(
                "/api/chat/stream",
                json={
                    "messages": [
                        {"role": "user", "content": "Explain Vulkan wave64 subgroup reductions."},
                        {"role": "assistant", "content": "Turn 1 OK."},
                        {"role": "user", "content": "Now compare wave64 vs wave32."},
                    ]
                },
            )
            assert r2.status_code == 200
            evts2 = [
                json.loads(ln[5:].strip())
                for ln in r2.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]

        assert len(ps4_requests) == 2
        # System prompt and tools MUST be 100% byte-identical across Turn 1 and Turn 2!
        assert ps4_requests[0]["messages"][0]["content"] == ps4_requests[1]["messages"][0]["content"]
        assert json.dumps(ps4_requests[0]["tools"]) == json.dumps(ps4_requests[1]["tools"])
        assert "Host Time:" not in ps4_requests[0]["messages"][0]["content"]
        assert ps4_requests[0].get("cache_prompt") is True
        assert ps4_requests[1].get("cache_prompt") is True

        m_evt2 = next(e for e in evts2 if e["type"] == "metrics")
        assert m_evt2["cached_tokens"] > 0
        assert app.state.ps4.last_cached_tokens > 0
    finally:
        await app.state.ps4.aclose()
        uv_srv.should_exit = True
        await srv_task


# ---------------------------------------------------------------------------
# (c) RAG Per-Document Diversity (`max 1 chunk per source` by default, `--same-doc`)
# ---------------------------------------------------------------------------
def test_rag_per_document_diversity_and_same_doc_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_home = tmp_path / "memory"
    (llm_home / "technical_docs" / "github_repos").mkdir(parents=True, exist_ok=True)
    for cat in ("current_events", "research_breakthroughs", "sessions"):
        (llm_home / cat).mkdir(parents=True, exist_ok=True)

    # Multi-chunk DynoGator.md (3 chunks all mentioning DynoGator + GitHub + repositories)
    long_chunk_a = "DynoGator GitHub repositories engineering profile " + ("metrology " * 195)
    long_chunk_b = "DynoGator GitHub repositories hardware architecture " + ("telemetry " * 195)
    long_chunk_c = "DynoGator GitHub repositories plasma instrumentation " + ("calibration " * 195)
    (llm_home / "technical_docs" / "github_repos" / "DynoGator.md").write_text(
        f"# GitHub Repo: DynoGator/DynoGator\ntags: github, dynogator\n{long_chunk_a}\n{long_chunk_b}\n{long_chunk_c}\n",
        encoding="utf-8",
    )
    (llm_home / "technical_docs" / "github_profile_index.md").write_text(
        "# GitHub Portfolio: DynoGator\n"
        "tags: github, dynogator, repos, portfolio, projects\n"
        "- **garlic-llm**: PS4 Pro inference engine\n"
        "- **picto-sight-h8**: Pi 5 Hailo-8 RF scanner\n",
        encoding="utf-8",
    )
    (llm_home / "technical_docs" / "github_repos" / "garlic-llm.md").write_text(
        "# GitHub Repo: DynoGator/garlic-llm\ntags: github, dynogator, c, python\n"
        "PS4 Pro Garlic LLM repository and NucBox Control Plane.\n",
        encoding="utf-8",
    )

    mem_script = REPO_ROOT / "scripts" / "memory_tools" / "mem.py"
    env = os.environ.copy()
    env["GARLIC_LLM_HOME"] = str(llm_home)

    subprocess.run([sys.executable, str(mem_script), "ingest"], env=env, check=True, capture_output=True)

    # 1. Default search (--limit 3): MUST return 3 DISTINCT source files including github_profile_index.md!
    res = subprocess.run(
        [sys.executable, str(mem_script), "search", "DynoGator GitHub repositories", "--limit", "3"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    headers = [ln.strip() for ln in res.stdout.splitlines() if re.match(r"^\[\d+\]\s+", ln.strip())]
    sources = [ln.split()[1] for ln in headers]
    assert len(sources) == 3
    assert len(set(sources)) == 3, f"Expected 3 distinct source files, got: {sources}"
    assert "technical_docs/github_profile_index.md" in sources

    # 2. Passing --same-doc allows multiple chunks from the same file
    res_same = subprocess.run(
        [sys.executable, str(mem_script), "search", "DynoGator GitHub repositories metrology telemetry", "--limit", "3", "--same-doc"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    same_headers = [ln.strip() for ln in res_same.stdout.splitlines() if re.match(r"^\[\d+\]\s+", ln.strip())]
    same_sources = [ln.split()[1] for ln in same_headers]
    assert same_sources.count("technical_docs/github_repos/DynoGator.md") >= 2

    # 3. MemoryRAGService.search also enforces per-source diversity by default
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    svc = MemoryRAGService(cfg=cfg, telemetry=TelemetryManager(enabled=False))
    svc_hits = svc.search("DynoGator GitHub repositories", limit=3)
    svc_sources = [h["source"] for h in svc_hits]
    assert len(svc_sources) == 3
    assert len(set(svc_sources)) == 3
    assert "technical_docs/github_profile_index.md" in svc_sources


# ---------------------------------------------------------------------------
# (d) cap_tool_output Char-Cap vs. Word-Cap Notice Formatting & Version Check
# ---------------------------------------------------------------------------
def test_cap_tool_output_char_cap_vs_word_cap_notice_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))

    # 1. Char-capped BEFORE word cap (250 long tokens = 9,000 chars, max_words=520, max_chars=3380):
    #    MUST report chars (3380/...) and NEVER print inverted "520/250 words"!
    long_tokens_250 = " ".join("X" * 35 for _ in range(250))
    char_capped = cap_tool_output(long_tokens_250, 520, "char_cap_test")
    assert "520/250 words" not in char_capped
    assert re.search(r"\[Output capped at 3380/\d+ chars", char_capped)

    # 2. Word-capped BEFORE char cap (120 short 2-char words = 359 chars, max_words=50, max_chars=325 -> wait: 50*3=150 chars <= 325):
    short_words_120 = " ".join("ok" for _ in range(120))
    word_capped = cap_tool_output(short_words_120, 50, "word_cap_test")
    assert "[Output capped at 50/120 words" in word_capped

    import tomllib

    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    assert __version__ == pyproject["project"]["version"] == "1.3.0"
