"""
End-to-End Tests for the NucBox Neural Voice Stack & Carbon CRT Voice UI Integration:
  1. Control Plane (:8787) -> NucBox Voice Backend (:8788) HTTP proxy (/api/voice/health, /v1/audio/*)
  2. Single-key AltRight (AltGr) Push-to-Talk (keydown/keyup, e.preventDefault, repeat-ignore, EN/ES STT)
  3. Adaptive Pre-Playback Buffer Gate (25% realtime Piper/Kokoro, 75% CPU Chatterbox clone),
     2x Auto-Retry, Pause/Resume/Skip/Stop & localStorage persistence
  4. Voice Selector dropdown persistence & Floating Selection ("Read Selection" / "Read From Here -> End")
"""
from __future__ import annotations

import asyncio
import io
import math
import socket
import struct
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request, Response
from playwright.async_api import async_playwright

from garlic_hub.app import create_app


def _make_valid_wav_bytes(duration_sec: float = 0.18, freq_hz: float = 440.0, sr: int = 24000) -> bytes:
    """Synthesize a clean PCM_16 mono WAV so Chromium HTMLAudioElement plays & fires `onended` reliably."""
    n_frames = max(240, int(sr * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [
            int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


def _build_mock_voice_server(state: dict[str, Any]) -> FastAPI:
    vapp = FastAPI()

    @vapp.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": True,
            "stt_model": "nemo-parakeet-tdt-0.6b-v3 (int8)",
            "tts_engines": {"piper_realtime_cpu": True, "kokoro_realtime_cpu": True, "chatterbox_multilingual_cpu": True},
            "buffer_threshold_pct": 75,
        }

    @vapp.get("/v1/audio/voices")
    async def voices() -> dict[str, Any]:
        return {
            "default_voice": "piper:en_lessac",
            "buffer_threshold_pct": 75,
            "voices": [
                {
                    "id": "piper:en_lessac",
                    "name": "Lessac — Instant Real-Time CPU (EN/ES)",
                    "engine": "piper",
                    "realtime": True,
                    "languages": ["en", "es"],
                    "recommended_buffer_pct": 25,
                },
                {
                    "id": "kokoro:af_heart",
                    "name": "Heart — Expressive ONNX CPU (EN/ES)",
                    "engine": "kokoro",
                    "realtime": True,
                    "languages": ["en", "es"],
                    "recommended_buffer_pct": 25,
                },
                {
                    "id": "nova_warm",
                    "name": "Nova Warm — Chatterbox Cloned WAV",
                    "engine": "chatterbox",
                    "realtime": False,
                    "reference_wav": "nova_warm.wav",
                    "languages": ["en", "es"],
                    "recommended_buffer_pct": 75,
                },
            ],
        }

    @vapp.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request) -> dict[str, Any]:
        raw = await request.body()
        ctype = request.headers.get("content-type", "")
        assert "multipart/form-data" in ctype
        assert b"ptt_capture" in raw
        state["stt_uploads"].append({"content_type": ctype, "size": len(raw)})
        next_tx = state["stt_responses"].pop(0) if state["stt_responses"] else "Hello from AltGr push to talk"
        lang = "es" if any(ch in next_tx for ch in ("Hola", "español", "¿")) else "en"
        return {"text": next_tx, "language": lang, "duration_sec": 1.4, "latency_ms": 42}

    @vapp.post("/v1/audio/speech")
    async def speech(request: Request) -> Response:
        body = await request.json()
        text = str(body.get("input") or "")
        voice = str(body.get("voice") or "default")
        call_idx = len(state["tts_calls"])
        state["tts_calls"].append({"index": call_idx, "input": text, "voice": voice, "ts": asyncio.get_running_loop().time()})

        if state.get("fail_next_tts_count", 0) > 0:
            state["fail_next_tts_count"] -= 1
            return Response(content='{"detail":"simulated transient synthesis glitch"}', status_code=500, media_type="application/json")

        delay = float(state.get("tts_delay_sec", 0.05))
        if delay > 0:
            await asyncio.sleep(delay)

        wav_bytes = _make_valid_wav_bytes(duration_sec=float(state.get("wav_duration_sec", 0.16)))
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Voice-Engine": voice,
                "X-Voice-Id": voice,
                "X-Voice-Language": "es" if " español " in f" {text.lower()} " else "en",
            },
        )

    return vapp


@pytest.mark.asyncio
async def test_voice_proxy_altgr_ptt_75pct_buffer_retry_and_selection_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voice_state: dict[str, Any] = {
        "stt_uploads": [],
        "stt_responses": [
            "Diagnostic check in English via AltGr key.",
            "Hola, prueba de reconocimiento de voz en español.",
        ],
        "tts_calls": [],
        "tts_delay_sec": 0.22,
        "wav_duration_sec": 0.16,
        "fail_next_tts_count": 0,
    }
    mock_voice = _build_mock_voice_server(voice_state)

    vsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    vsock.bind(("127.0.0.1", 0))
    voice_port = vsock.getsockname()[1]
    vsock.close()

    v_srv = uvicorn.Server(uvicorn.Config(mock_voice, host="127.0.0.1", port=voice_port, log_level="error"))
    v_task = asyncio.create_task(v_srv.serve())
    while not v_srv.started:
        await asyncio.sleep(0.03)

    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59994")
    monkeypatch.setenv("GARLIC_VOICE_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_VOICE_PORT", str(voice_port))

    app = create_app(config_dir=tmp_path / "cfg")

    hsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    hsock.bind(("127.0.0.1", 0))
    hub_port = hsock.getsockname()[1]
    hsock.close()

    h_srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=hub_port, log_level="error"))
    h_task = asyncio.create_task(h_srv.serve())
    while not h_srv.started:
        await asyncio.sleep(0.03)

    base_url = f"http://127.0.0.1:{hub_port}"
    page_errors: list[str] = []

    try:
        # 1. Verify backend proxy endpoints directly via httpx
        async with httpx.AsyncClient(base_url=base_url) as client:
            vh = (await client.get("/api/voice/health")).json()
            assert vh["online"] is True
            assert "parakeet" in vh["stt_model"]

            vl = (await client.get("/v1/audio/voices")).json()
            assert len(vl["voices"]) == 3

            sys_st = (await client.get("/api/system/status")).json()
            assert sys_st["services"]["voice"]["port"] == voice_port
            assert sys_st["services"]["voice"]["listening"] is True

        # 2. Full Headless Chromium E2E Verification with Fake MediaStream Mic & Audio Output
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                permissions=["microphone"],
            )
            page = await context.new_page()
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            await page.goto(base_url, wait_until="networkidle")
            await page.wait_for_timeout(300)

            # A. Verify Voice Dropdown populated & selection persists across reload
            opts = await page.locator("#sel-tts-voice option").all_inner_texts()
            assert any("Nova Warm" in o for o in opts)
            await page.select_option("#sel-tts-voice", "nova_warm")
            await page.reload(wait_until="networkidle")
            await page.wait_for_timeout(250)
            assert await page.locator("#sel-tts-voice").input_value() == "nova_warm"

            # B. Verify Single-Key AltRight (AltGr) Hold-to-Talk (EN + ES) & repeat-ignore
            await page.locator("#chat-input").focus()
            prevented = await page.evaluate(
                """() => {
                const ev = new KeyboardEvent('keydown', { code: 'AltRight', key: 'AltGraph', bubbles: true, cancelable: true });
                window.dispatchEvent(ev);
                return ev.defaultPrevented;
            }"""
            )
            assert prevented is True
            await page.wait_for_function("() => window.__garlicVoice.getState().pttRecording === true")
            assert await page.locator("#btn-voice-input").evaluate("(el) => el.classList.contains('recording')")

            # Dispatching repeated AltRight keydown while held must be ignored cleanly
            await page.evaluate(
                """() => {
                window.dispatchEvent(new KeyboardEvent('keydown', { code: 'AltRight', key: 'AltGraph', repeat: true, bubbles: true, cancelable: true }));
            }"""
            )
            await page.wait_for_timeout(260)
            await page.evaluate(
                """() => {
                window.dispatchEvent(new KeyboardEvent('keyup', { code: 'AltRight', key: 'AltGraph', bubbles: true, cancelable: true }));
            }"""
            )
            await page.wait_for_function(
                "() => document.getElementById('chat-input').value.includes('Diagnostic check in English')"
            )
            assert len(voice_state["stt_uploads"]) == 1

            # Second AltGr press/release -> Spanish transcript appended cleanly
            await page.evaluate(
                "() => window.dispatchEvent(new KeyboardEvent('keydown', { code: 'AltRight', key: 'AltGraph', bubbles: true, cancelable: true }))"
            )
            await page.wait_for_function("() => window.__garlicVoice.getState().pttRecording === true")
            await page.wait_for_timeout(260)
            await page.evaluate(
                "() => window.dispatchEvent(new KeyboardEvent('keyup', { code: 'AltRight', key: 'AltGraph', bubbles: true, cancelable: true }))"
            )
            await page.wait_for_function(
                "() => document.getElementById('chat-input').value.includes('reconocimiento de voz en español')"
            )
            assert len(voice_state["stt_uploads"]) == 2
            await page.fill("#chat-input", "")

            # C. Verify 75% Pre-Playback Buffer Gate + 2x Automatic Retry
            # Build a 4-chunk passage (~210 chars per chunk so each sentence becomes its own chunk -> 4 chunks: 25%, 50%, 75%, 100%)
            four_chunk_passage = "\n\n".join(
                [
                    "First paragraph sentence explains the primary architecture of the local control plane running on Debian thirteen hardware with complete memory isolation.",
                    "Second paragraph sentence verifies that seventy five percent of the requested speech passage is buffered into memory before audio output begins playing.",
                    "Third paragraph sentence crosses the seventy five percent pre-playback threshold so continuous fluid human speech begins without any mid-paragraph stutter.",
                    "Fourth paragraph sentence finishes synthesizing seamlessly in the background while the listener hears the earlier buffered sentences play smoothly.",
                ]
            )
            # Inject 1 transient HTTP 500 glitch on chunk 0 to prove automatic retry recovers seamlessly!
            voice_state["tts_calls"].clear()
            voice_state["fail_next_tts_count"] = 1
            voice_state["tts_delay_sec"] = 0.25
            voice_state["wav_duration_sec"] = 0.18

            await page.evaluate(
                "(txt) => { window.__ttsDone = window.__garlicVoice.enqueueTtsPassage(txt, { messageId: 'welcome' }); }",
                four_chunk_passage,
            )

            # After ~0.35s, <3 chunks are synthesized (<75%), so status MUST still be BUFFERING (not PLAYING!)
            await page.wait_for_timeout(320)
            mid_state = await page.evaluate("() => window.__garlicVoice.getState()")
            assert len(mid_state["chunks"]) == 4
            assert mid_state["status"] == "BUFFERING"
            assert mid_state["bufferedPct"] < 75

            # Once >= 75% (3 of 4 chunks) finishes synthesizing, status transitions to PLAYING automatically!
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'PLAYING'", timeout=5000)
            playing_state = await page.evaluate("() => window.__garlicVoice.getState()")
            assert playing_state["bufferedPct"] >= 75

            # Test Pause & Resume mid-queue
            await page.click("#btn-tts-pause-resume")
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'PAUSED'")
            saved_snap = await page.evaluate("() => JSON.parse(localStorage.getItem('garlic_tts_queue_state') || '{}')")
            assert saved_snap.get("status") == "PAUSED"
            assert isinstance(saved_snap.get("currentIndex"), int)

            await page.click("#btn-tts-pause-resume")
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'IDLE'", timeout=6000)
            # 4 chunks + 1 retried transient failure = 5 total calls to /v1/audio/speech, all using selected 'nova_warm'
            assert len(voice_state["tts_calls"]) == 5
            assert all(c["voice"] == "nova_warm" for c in voice_state["tts_calls"])

            # C2. Realtime engines (Piper/Kokoro) get a 25% pre-buffer target: speech must start
            # as soon as ~1 chunk is ready instead of waiting for 75% of the passage.
            await page.select_option("#sel-tts-voice", "piper:en_lessac")
            voice_state["tts_calls"].clear()
            voice_state["tts_delay_sec"] = 0.7
            voice_state["wav_duration_sec"] = 0.10
            await page.evaluate(
                "(txt) => { window.__ttsDone = window.__garlicVoice.enqueueTtsPassage(txt, { messageId: 'fast-lane' }); }",
                four_chunk_passage,
            )
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'PLAYING'", timeout=5000)
            fast_state = await page.evaluate("() => window.__garlicVoice.getState()")
            assert fast_state["voice"] == "piper:en_lessac"
            assert fast_state["bufferPctTarget"] == 25
            assert fast_state["bufferedPct"] < 75  # started speaking well before the old 75% gate
            await page.evaluate("() => window.__garlicVoice.stopTtsQueue()")
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'IDLE'", timeout=6000)
            await page.select_option("#sel-tts-voice", "nova_warm")

            # D. Verify Floating Selection Toolbar ("Read Selection" & "Read From Here -> End")
            # Seed a multi-sentence message card in the chat view
            await client_seed_session_and_load(page, base_url)
            voice_state["tts_calls"].clear()
            voice_state["tts_delay_sec"] = 0.03
            voice_state["wav_duration_sec"] = 0.10

            # Select the middle word/phrase "MARKER_TWO" inside the assistant message body
            await page.evaluate(
                """() => {
                const body = document.querySelectorAll('#chat-messages .msg-body')[1];
                const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
                let targetNode = null;
                let idx = -1;
                while (walker.nextNode()) {
                  const pos = walker.currentNode.nodeValue.indexOf('Second target sentence');
                  if (pos !== -1) {
                    targetNode = walker.currentNode;
                    idx = pos;
                    break;
                  }
                }
                const range = document.createRange();
                range.setStart(targetNode, idx);
                range.setEnd(targetNode, idx + 'Second target sentence.'.length);
                const sel = window.getSelection();
                sel.removeAllRanges();
                sel.addRange(range);
                window.__garlicVoice.evaluateChatTextSelection();
            }"""
            )
            popover = page.locator("#tts-selection-popover")
            assert await popover.is_visible()

            # Click "Read From Here -> End": should synthesize Sentence 2 + Sentence 3, omitting Sentence 1!
            await page.click("#btn-tts-read-from-here")
            await page.wait_for_function("() => window.__garlicVoice.getState().status === 'IDLE'", timeout=5000)
            combined_spoken = " ".join(c["input"] for c in voice_state["tts_calls"])
            assert "First opening sentence" not in combined_spoken
            assert "Second target sentence" in combined_spoken
            assert "Third closing sentence" in combined_spoken

            assert page_errors == [], f"Unexpected uncaught page errors: {page_errors}"
            await browser.close()
    finally:
        h_srv.should_exit = True
        v_srv.should_exit = True
        await h_task
        await v_task


async def client_seed_session_and_load(page: Any, base_url: str) -> None:
    async with httpx.AsyncClient(base_url=base_url) as client:
        res = (
            await client.post(
                "/api/sessions",
                json={
                    "title": "VOICE SELECTION TEST",
                    "messages": [
                        {"role": "user", "content": "Read test message"},
                        {
                            "role": "assistant",
                            "model": "Qwen3.5-9B",
                            "content": (
                                "First opening sentence before selection.\n\n"
                                "Second target sentence. Third closing sentence at the end."
                            ),
                        },
                    ],
                },
            )
        ).json()
        tid = res["session"]["id"]

    await page.evaluate("() => document.querySelector('#session-search').dispatchEvent(new Event('input'))")
    await page.wait_for_timeout(200)
    await page.locator(".session-card", has_text=tid).first.click()
    await page.wait_for_timeout(200)
