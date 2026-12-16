"""Tests for the streaming repetition watchdog and web_search result hygiene.

Covers the two failure modes seen on the Bonsai-2.5-27B-Heretic backend in thread
2026-DEC-16-04:35_ISNT_EMPTY_TIME:
  (a) sampler degeneration ("FXBRL, FXBRL, ...") burning the whole context, and
  (b) tier1:bing_rss returning Bank of Canada CSV dumps / vacuum-cleaner shopping
      pages that poisoned the context and triggered the loop in the first place.
"""
from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from garlic_hub.budget import RepetitionWatchdog
from garlic_hub.tools import (
    _anchor_query,
    _filter_search_hits,
    _strict_relevance_hits,
    sanitize_search_snippet,
)


# ---------------------------------------------------------------------------
# RepetitionWatchdog
# ---------------------------------------------------------------------------
def test_watchdog_aborts_single_word_loop_and_strips_tail() -> None:
    wd = RepetitionWatchdog()
    out: list[str] = []
    for piece in ["FXBRL, "] * 30:
        out.append(wd.feed(piece))
        if wd.aborted:
            break
    assert wd.aborted
    assert wd.loop_unit == ("FXBRL,",)
    joined = "".join(out)
    assert "FXBRL," in joined  # the first occurrence is kept
    assert joined.count("FXBRL,") < 20  # the run was cut early, not at 30
    assert wd.feed("more text") == ""  # everything after abort is dropped


def test_watchdog_aborts_multiword_loop() -> None:
    wd = RepetitionWatchdog()
    piece = "alpha beta " * 20
    out = wd.feed(piece)
    assert wd.aborted
    assert wd.loop_unit == ("alpha", "beta")
    assert out.count("alpha beta") < 20


def test_watchdog_allows_normal_repetition_below_threshold() -> None:
    wd = RepetitionWatchdog()
    prose = (
        "The cache hit rate stayed high. The cache hit rate stayed high because the prefix "
        "matched. The cache hit rate stayed high again. "
    )
    assert wd.feed(prose) == prose[:-1]  # trailing space is carried, returned by flush()
    assert wd.flush() == " "
    assert not wd.aborted
    # 12 consecutive repeats is exactly at the cap (needs > 12)
    wd2 = RepetitionWatchdog()
    twelve = "ha " * 12
    assert wd2.feed(twelve) == twelve[:-1]
    assert wd2.flush() == " "
    assert not wd2.aborted


def test_watchdog_streams_pieces_without_splitting_words() -> None:
    wd = RepetitionWatchdog()
    assert wd.feed("Hel") == "Hel"
    assert wd.feed("lo world ") == "lo world"
    assert wd.flush() == " "
    assert not wd.aborted


def test_watchdog_keeps_whitespace_fidelity() -> None:
    wd = RepetitionWatchdog()
    text = "line one\nline two\tline three"
    assert wd.feed(text) == text


# ---------------------------------------------------------------------------
# web_search snippet sanitizer
# ---------------------------------------------------------------------------
def test_sanitizer_strips_csv_dumps() -> None:
    snippet = 'Observations "2023-01-01","5.2","0.5","3.9" "2024-01-01","4.6","0.7","3.7" Real analysis here.'
    out = sanitize_search_snippet(snippet)
    assert "2023-01-01" not in out
    assert "5.2" not in out
    assert "Real analysis here." in out


def test_sanitizer_strips_long_number_lists() -> None:
    snippet = "Rates 0.9178, 0.2424, 1.5965, 0.1942, 1.4917, 1.7908, 0.1781 and more text."
    out = sanitize_search_snippet(snippet)
    assert "0.9178" not in out
    assert "more text" in out


def test_sanitizer_collapses_repeated_token_runs() -> None:
    snippet = "Values FXBRL, FXBRL, FXBRL, FXBRL, FXBRL, FXBRL, FXBRL, FXBRL, FXBRL then done."
    out = sanitize_search_snippet(snippet)
    assert out.count("FXBRL") == 1
    assert "done" in out


def test_sanitizer_clips_long_snippets() -> None:
    out = sanitize_search_snippet(" ".join(f"word{i:03d}" for i in range(300)))
    assert len(out) <= 482
    assert out.endswith("…")


# ---------------------------------------------------------------------------
# web_search relevance filters (year tokens, shopping hosts, strict RSS gate)
# ---------------------------------------------------------------------------
def test_year_tokens_no_longer_qualify_garbage_urls() -> None:
    """Bank of Canada CSV links matched '2024'/'2025' and poisoned the context."""
    query = "quantum consciousness research breakthrough 2024 2025 decoherence Penrose"
    hits = [
        {
            "title": "Bank of Canada Valet API",
            "url": "https://www.bankofcanada.ca/valet/observations/MPR_2024M10_GEG_US_GDP_YOY/csv",
            "snippet": '"2023-01-01","5.2","0.5","3.9"',
        },
        {
            "title": "Quantum consciousness (Wikipedia)",
            "url": "https://en.wikipedia.org/wiki/Quantum_consciousness",
            "snippet": "Quantum consciousness is a hypothesis...",
        },
    ]
    kept = _filter_search_hits(query, hits)
    assert kept == [hits[1]]


def test_anchor_query_ignores_bare_years() -> None:
    assert _anchor_query("quantum breakthrough 2024 2025") == "breakthrough"
    assert _anchor_query("Hailo-8 spectrogram classification") == "hailo-8"


def test_shopping_hosts_dropped_without_shopping_intent() -> None:
    query = "vacuum energy zero point fluctuations casimir effect"
    shopping = {
        "title": "Household Vacuum Cleaners",
        "url": "https://www.amazon.com/vacuums/b?node=3743521",
        "snippet": "Amazon.com has a wide selection at great prices.",
    }
    assert _filter_search_hits(query, [shopping]) == []
    intent_query = "best vacuum cleaner 2026 review"
    assert _filter_search_hits(intent_query, [shopping]) == [shopping]


def test_strict_rss_gate_drops_dictionary_disambiguation() -> None:
    query = "quantum consciousness research breakthrough 2024 2025 decoherence Penrose"
    noise = [
        {
            "title": "Quantum - Wikipedia",
            "url": "https://en.wikipedia.org/wiki/Quantum",
            "snippet": "In physics, a quantum is the minimum amount of any physical entity...",
        },
        {
            "title": "QUANTUM Definition & Meaning",
            "url": "https://www.merriam-webster.com/dictionary/quantum",
            "snippet": "The meaning of QUANTUM is quantity, amount.",
        },
        {
            "title": "Get Blazing Fast Fiber Internet",
            "url": "https://www.quantumfiber.com/",
            "snippet": "Quantum Fiber 360 WiFi uses the most advanced Wi-Fi 7 technology...",
        },
    ]
    assert _strict_relevance_hits(query, noise) == []
    coded = {
        "title": "Hailo-8 M.2 AI Acceleration Module",
        "url": "https://hailo.ai/products/hailo-8/",
        "snippet": "26 TOPS edge inference module",
    }
    assert _strict_relevance_hits("Hailo-8 spectrogram classification", [coded]) == [coded]
    # Short queries keep the normal one-token behavior.
    short = {
        "title": "Python",
        "url": "https://www.python.org/",
        "snippet": "Python is a programming language.",
    }
    assert _strict_relevance_hits("Python", [short]) == [short]


# ---------------------------------------------------------------------------
# End-to-end: watchdog aborts a degenerating PS4 stream
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_chat_stream_watchdog_aborts_repetition_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = FastAPI()

    @mock.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "Bonsai-2.5-27B-Mock", "context_length": 32768}]}

    @mock.post("/v1/chat/completions")
    async def completions(request: Request) -> StreamingResponse:
        async def _stream():
            # Token-aligned pieces, mirroring the PS4's per-token detokenized deltas.
            tokens = ["Intro. "] + ["FXBRL, "] * 400
            for tok in tokens:
                pkt = {
                    "model": "Bonsai-2.5-27B-Mock",
                    "choices": [{"index": 0, "delta": {"content": tok}}],
                }
                yield f"data: {json.dumps(pkt)}\n\n"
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
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))
        from garlic_hub.app import create_app

        app = create_app(config_dir=tmp_path / "cfg")
        await app.state.ps4.probe(force=True)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "what is FXBRL?"}]},
            )
        assert resp.status_code == 200
        evts = [
            json.loads(ln[5:].strip())
            for ln in resp.text.splitlines()
            if ln.startswith("data:") and ln[5:].strip()
        ]
        assert evts[-1]["type"] == "done"
        metrics = next(e for e in evts if e["type"] == "metrics")
        assert metrics["watchdog_tripped"] is True
        streamed = "".join(e.get("text", "") for e in evts if e["type"] == "content_delta")
        assert streamed.count("FXBRL") < 60  # the 400-token run was cut, not relayed
        saved_id = next(e["session"]["id"] for e in evts if e["type"] == "session_saved")
        saved = app.state.sessions.get_session(saved_id)
        assert saved is not None
        last = saved["messages"][-1]
        assert last["role"] == "assistant"
        assert last["content"].count("FXBRL") < 60
    finally:
        uv_srv.should_exit = True
        await srv_task
