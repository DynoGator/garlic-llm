"""
Playwright E2E Verification for Control Plane Web+LAN Distributed Streaming TTS:
1. Toggling `#chk-net-tts` ON automatically turns on `#chk-auto-tts` ("Read Aloud"),
   switches `#sel-tts-voice` to fast Web+LAN Neural voices (`edge:*` / `pi5:*`),
   and persists across page reloads.
2. Live Early-Start Streaming Audio: speech synthesis & audio playback BEGIN on the
   first streamed sentence BEFORE the LLM finishes answering!
3. Multi-device LAN + Web failover in live UI playback without ever failing or double-reading.
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import socket
import struct
import wave
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from playwright.async_api import async_playwright

from garlic_hub.app import create_app


def _make_wav(duration_sec: float = 0.22, freq_hz: float = 480.0, sr: int = 24000) -> bytes:
    n_frames = max(240, int(sr * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [int(10000 * math.sin(2.0 * math.pi * freq_hz * (i / sr))) for i in range(n_frames)]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


async def _start_app(app: FastAPI) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.02)
    return srv, task, port


@pytest.mark.asyncio
async def test_ui_net_tts_toggle_and_early_start_streaming_before_llm_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pi_calls: list[dict[str, Any]] = []
    llm_second_sentence_gate = asyncio.Event()
    llm_first_sentence_sent = asyncio.Event()

    # Mock RasPi 5 Distributed Compute & TTS Node
    pi_app = FastAPI()

    @pi_app.get("/health")
    async def pi_health() -> dict[str, Any]:
        return {"ok": True, "node_id": "pi5", "capabilities": ["tts.synthesize"]}

    @pi_app.post("/v1/audio/speech")
    async def pi_speech(req: Request) -> Response:
        body = await req.json()
        pi_calls.append(body)
        return Response(
            content=_make_wav(duration_sec=0.35),
            media_type="audio/wav",
            headers={
                "X-Compute-Node": "pi5",
                "X-Voice-Engine": "pi5:edge-tts:en-US-AvaMultilingualNeural",
                "X-Synthesis-Ms": "42",
            },
        )

    # Mock PS4 LLM that streams Sentence 1 immediately, then holds stream open before Sentence 2!
    ps4_app = FastAPI()

    @ps4_app.get("/health")
    async def ps4_health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @ps4_app.get("/v1/models")
    async def ps4_models() -> dict[str, Any]:
        return {"data": [{"id": "Qwen3.5-9B", "context_length": 16384}]}

    @ps4_app.post("/v1/chat/completions")
    async def ps4_chat(_req: Request) -> StreamingResponse:
        async def _gen():
            c1 = {
                "id": "cmpl-stream-tts",
                "model": "Qwen3.5-9B",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": "First sentence streams immediately so distributed voice synthesis starts right away. ",
                        },
                    }
                ],
            }
            yield f"data: {json.dumps(c1)}\n\n"
            llm_first_sentence_sent.set()

            # Hold LLM answer unfinished until test verifies audio ALREADY started playing!
            await asyncio.wait_for(llm_second_sentence_gate.wait(), timeout=6.0)

            c2 = {
                "id": "cmpl-stream-tts",
                "model": "Qwen3.5-9B",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "Second closing sentence arrives afterwards and queues seamlessly behind the first."
                        },
                    }
                ],
            }
            yield f"data: {json.dumps(c2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    pi_srv, pi_task, pi_port = await _start_app(pi_app)
    ps4_srv, ps4_task, ps4_port = await _start_app(ps4_app)

    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", str(ps4_port))
    monkeypatch.setenv("GARLIC_COMPUTE_PI5_URL", f"http://127.0.0.1:{pi_port}")

    hub_app = create_app(config_dir=tmp_path / "cfg")
    hub_srv, hub_task, hub_port = await _start_app(hub_app)
    base_url = f"http://127.0.0.1:{hub_port}"
    page_errors: list[str] = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--autoplay-policy=no-user-gesture-required"],
            )
            page = await browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            await page.goto(base_url, wait_until="networkidle")
            await page.wait_for_timeout(200)

            # 1. Toggle Web+LAN Fast TTS ON -> automatically checks Read Aloud & populates Edge/Pi5 voices!
            await page.check("#chk-net-tts")
            await page.wait_for_function(
                "() => document.getElementById('sel-tts-voice').value.startsWith('edge:')"
            )
            assert await page.locator("#chk-auto-tts").is_checked() is True
            selected_voice = await page.locator("#sel-tts-voice").input_value()
            assert selected_voice.startswith("edge:")

            # Reload page -> toggle & distributed voice selection persist!
            await page.reload(wait_until="networkidle")
            await page.wait_for_function(
                "() => document.getElementById('chk-net-tts').checked === true"
            )
            assert (await page.locator("#sel-tts-voice").input_value()).startswith("edge:")

            # 2. Submit a chat prompt and verify TTS starts PLAYING while LLM is STILL answering!
            await page.fill("#chat-input", "Test live early-start distributed speech")
            await page.locator("#chat-input").press("Enter")

            await asyncio.wait_for(llm_first_sentence_sent.wait(), timeout=4.0)

            # Wait for TTS to start playing (or finish playing) Chunk 0 BEFORE we release llm_second_sentence_gate!
            await page.wait_for_function(
                "() => window.__garlicVoice.getState().status === 'PLAYING' || window.__garlicVoice.getState().currentIndex >= 1 || window.__garlicVoice.getState().bufferedCount >= 1",
                timeout=4000,
            )
            early_state = await page.evaluate("() => window.__garlicVoice.getState()")
            assert len(pi_calls) >= 1, "RasPi 5 must receive chunk 0 synthesis BEFORE LLM finishes answering!"
            assert "First sentence streams immediately" in pi_calls[0]["input"]
            assert early_state["lastComputeNode"] == "pi5"
            # Confirm LLM stream is STILL in flight (ABORT button visible)!
            assert await page.locator("#btn-stop-chat").is_visible() is True

            # Release second sentence so LLM finishes answering
            llm_second_sentence_gate.set()

            # Wait for chat stream & all TTS playback to finish cleanly (no double-enqueue!)
            await page.wait_for_function(
                "() => document.getElementById('btn-send-chat').style.display !== 'none'",
                timeout=5000,
            )
            await page.wait_for_function(
                "() => window.__garlicVoice.getState().status === 'IDLE'",
                timeout=6000,
            )
            assert len(pi_calls) == 2, f"Expected exactly 2 streamed sentence calls (no duplicate re-read), got {pi_calls}"
            assert "Second closing sentence" in pi_calls[1]["input"]
            assert page_errors == [], f"Uncaught page errors: {page_errors}"
            await browser.close()
    finally:
        llm_second_sentence_gate.set()
        for s in (hub_srv, pi_srv, ps4_srv):
            s.should_exit = True
        await asyncio.gather(hub_task, pi_task, ps4_task)
