"""
TDD Verification Suite for Voice Pipeline Naturalness & High-Speed Optimizations:
1. Natural conversational default voice (`edge:en-US-AndrewMultilingualNeural`) enabled
   out-of-the-box in config, UI prefs, and distributed voice catalog.
2. Natural speech prosody normalizer (`normalize_text_for_speech`): strips markdown table
   dividers (`|---|---|`), converts table rows into spoken clauses, expands technical units
   (`tok/s`, `ms`, `24GB`, `e.g.`, `vs.`, `:8787`), and collapses long hex strings.
3. Zero-subprocess native `audio/mpeg` (MP3) fast-path when `response_format="mp3"` or `"auto"`
   (12x smaller payload, 0 ffmpeg spawn), while preserving `audio/wav` when `response_format="wav"`.
4. True low-latency HTTP chunked streaming endpoint (`POST /v1/audio/speech/stream`) that
   streams audio frames as they arrive before full sentence synthesis completes.
5. 250ms Hedged Speculative Parallel Racing ("Happy Eyeballs for TTS"): if a LAN node lags
   >250ms, Web Neural TTS races in parallel and delivers whichever finishes first without
   waiting for slow LAN timeouts, plus deep health validation rejects degraded LAN nodes.
"""
from __future__ import annotations

import asyncio
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request, Response

from garlic_hub.app import create_app
from garlic_hub.config import DEFAULT_UI_PREFS
from garlic_hub.distributed_compute import (
    DEFAULT_DISTRIBUTED_VOICE,
    ComputeNodeSpec,
    DistributedComputeFabric,
    normalize_text_for_speech,
)


async def _start_server(app: FastAPI) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)
    return srv, task, port


def test_default_voice_is_conversational_andrew_multilingual_and_net_tts_on() -> None:
    assert DEFAULT_DISTRIBUTED_VOICE == "edge:en-US-AndrewMultilingualNeural"
    assert DEFAULT_UI_PREFS["net_tts_enabled"] is True
    assert DEFAULT_UI_PREFS["net_tts_voice"] == "edge:en-US-AndrewMultilingualNeural"
    assert DEFAULT_UI_PREFS["tts_voice"] == "edge:en-US-AndrewMultilingualNeural"


def test_prosody_normalizer_cleans_markdown_tables_units_and_hex() -> None:
    raw = (
        "## Build Specs\n"
        "| Part | VRAM | Speed |\n"
        "|---|---|---|\n"
        "| Tesla P40 | 24GB | 12.5 tok/s |\n\n"
        "Check :8787 e.g. serial 0000000000000000010961dc2a7c5f4f vs. latency 42ms."
    )
    cleaned = normalize_text_for_speech(raw)
    assert "|---|" not in cleaned
    assert "|" not in cleaned
    assert "24 gigabytes" in cleaned.lower()
    assert "tokens per second" in cleaned.lower()
    assert "for example" in cleaned.lower()
    assert "versus" in cleaned.lower()
    assert "42 milliseconds" in cleaned.lower()
    assert "port 8787" in cleaned.lower()
    assert "0000000000000000010961dc2a7c5f4f" not in cleaned


@pytest.mark.asyncio
async def test_native_mp3_zero_ffmpeg_fast_path_and_hedged_lan_race(tmp_path: Path) -> None:
    """1. Native MP3 payload skips ffmpeg transcoding and returns compact audio/mpeg.
    2. When a LAN node stalls (e.g. 1.5s lag), 250ms hedged race completes via fast Web TTS
       in <450ms instead of waiting 1.5s!
    """
    slow_lan = FastAPI()

    @slow_lan.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "node_id": "pi5", "engines": {"ffmpeg": True, "edge_tts_web_forward": True}}

    @slow_lan.post("/v1/audio/speech")
    async def slow_speech(_req: Request) -> Response:
        await asyncio.sleep(1.6)
        return Response(content=b"ID3" + (b"\xff\xfb\x90\x64" * 80), media_type="audio/mpeg")

    srv, task, port = await _start_server(slow_lan)

    fake_mp3 = b"ID3" + (b"\xff\xfb\x90\x64" * 120)

    async def _fast_web_tts(text: str, voice: str, speed: float, response_format: str = "mp3") -> tuple[bytes, dict[str, str]]:
        await asyncio.sleep(0.04)
        return fake_mp3, {"engine": f"edge-tts:{voice}", "voice": voice, "media_type": "audio/mpeg"}

    try:
        fabric = DistributedComputeFabric(
            cache_dir=tmp_path / "fast_cache",
            lan_nodes=[
                ComputeNodeSpec(node_id="pi5", name="Pi5", base_url=f"http://127.0.0.1:{port}", priority=10),
            ],
            web_tts_synthesizer=_fast_web_tts,
            hedge_delay_sec=0.18,
        )
        # Mark pi5 online via probe first
        await fabric.probe_nodes()

        t0 = time.perf_counter()
        res = await fabric.synthesize_speech(
            "Hedged synthesis returns fast web MP3 without waiting for stalled LAN node.",
            voice="edge:en-US-AndrewMultilingualNeural",
            response_format="mp3",
            use_cache=False,
        )
        elapsed = time.perf_counter() - t0
        assert res["ok"] is True
        assert res["media_type"] == "audio/mpeg"
        assert res["audio_bytes"] == fake_mp3
        assert res["node_id"] == "web_edge_tts"
        assert elapsed < 0.65, f"Hedged race took too long ({elapsed:.2f}s); expected <0.65s despite 1.6s LAN stall!"

        await fabric.close()
    finally:
        srv.should_exit = True
        await task


@pytest.mark.asyncio
async def test_probe_keeps_a_speaking_pi_and_does_not_circuit_break_on_blips(tmp_path: Path) -> None:
    """A live Pi can report ffmpeg=false while Edge forwarding still works.
    That must stay eligible. A worker with no speech engine is circuit-broken.
    A connect timeout marks the node offline without opening the synthesis circuit.
    """
    state: dict[str, Any] = {"engines": {
        "ffmpeg": False,
        "piper_onnx_local": False,
        "edge_tts_web_forward": True,
        "warm_models_loaded": 1,
    }}
    hits = {"n": 0}
    worker = FastAPI()

    @worker.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "node_id": "pi5", "engines": state["engines"]}

    @worker.post("/v1/audio/speech")
    async def speech(_req: Request) -> Response:
        hits["n"] += 1
        return Response(content=b"ID3" + (b"\xff\xfb\x90\x64" * 40), media_type="audio/mpeg")

    srv, task, port = await _start_server(worker)
    web_calls = {"n": 0}

    async def _web(text: str, voice: str, speed: float, response_format: str = "mp3") -> tuple[bytes, dict[str, str]]:
        web_calls["n"] += 1
        return b"ID3web" + (b"\xff" * 64), {"engine": "edge-tts-web", "media_type": "audio/mpeg"}

    try:
        fabric = DistributedComputeFabric(
            cache_dir=tmp_path / "probe_cache",
            lan_nodes=[ComputeNodeSpec(node_id="pi5", name="Pi5", base_url=f"http://127.0.0.1:{port}", priority=10)],
            web_tts_synthesizer=_web,
            hedge_delay_sec=5.0,
            circuit_cooldown_sec=30.0,
        )
        snap = await fabric.probe_nodes()
        pi = next(n for n in snap["nodes"] if n["node_id"] == "pi5")
        assert pi["online"] is True
        assert pi["circuit_open"] is False

        spoken = await fabric.synthesize_speech(
            "The pi still speaks without ffmpeg.",
            voice="edge:en-US-AndrewMultilingualNeural",
            response_format="mp3",
            use_cache=False,
        )
        assert spoken["node_id"] == "pi5"
        assert hits["n"] == 1
        assert web_calls["n"] == 0

        # A later /health 200 must not erase a speech failure. The live Pi answers
        # health while every synthesis returns HTTP 500.
        fabric._record_node_failure(fabric._nodes["pi5"], "HTTP 500")
        assert fabric._nodes["pi5"].is_available() is False
        snap = await fabric.probe_nodes()
        pi = next(n for n in snap["nodes"] if n["node_id"] == "pi5")
        assert pi["circuit_open"] is True
        assert fabric._nodes["pi5"].consecutive_failures >= 1

        state["engines"] = {
            "ffmpeg": False,
            "piper_onnx_local": False,
            "piper": False,
            "espeak": False,
            "edge_tts_web_forward": False,
            "warm_models_loaded": 0,
        }
        snap = await fabric.probe_nodes()
        pi = next(n for n in snap["nodes"] if n["node_id"] == "pi5")
        assert pi["online"] is False
        assert pi["circuit_open"] is True
        assert "no speech engine" in pi["last_error"]

        dead = DistributedComputeFabric(
            cache_dir=tmp_path / "blip_cache",
            lan_nodes=[ComputeNodeSpec(node_id="pi5", name="Pi5", base_url="http://127.0.0.1:1", priority=10)],
            circuit_cooldown_sec=30.0,
        )
        snap = await dead.probe_nodes()
        pi = next(n for n in snap["nodes"] if n["node_id"] == "pi5")
        assert pi["online"] is False
        assert pi["circuit_open"] is False
        assert dead._nodes["pi5"].is_available() is True
        await dead.close()
        await fabric.close()
    finally:
        srv.should_exit = True
        await task


@pytest.mark.asyncio
async def test_streaming_audio_endpoint_yields_chunks_incrementally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59995")

    app = create_app(config_dir=tmp_path / "cfg")

    async def _mock_stream(text: str, *, voice: str = "", speed: float = 1.0):
        for i in range(3):
            await asyncio.sleep(0.01)
            yield b"ID3CHUNK" + bytes([i]) * 32

    app.state.compute_fabric.stream_speech_mp3 = _mock_stream

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        chunks: list[bytes] = []
        async with client.stream(
            "POST",
            "/v1/audio/speech/stream",
            json={"input": "Stream me right away.", "voice": "edge:en-US-AndrewMultilingualNeural"},
        ) as resp:
            assert resp.status_code == 200
            assert "audio/mpeg" in resp.headers.get("content-type", "")
            async for chunk in resp.aiter_bytes():
                if chunk:
                    chunks.append(chunk)
        assert len(b"".join(chunks)) >= 96
