"""
TDD Test Suite for Distributed Compute Offload Fabric & Multi-Source Fault-Tolerant TTS:
1. Priority routing: RasPi 5 LAN node + Pixel LAN node FIRST -> Web Neural TTS -> Local fallback.
2. Parallel multi-device load distribution across RasPi 5 and Pixel when both are online.
3. Fault tolerance: never fails if ANY 1, ANY 2, or ALL 3 speech synthesis sources fail
   (pi5 fails -> pixel9; pi5 + pixel9 fail -> web neural TTS; pi5 + pixel9 + web fail -> local/tone fallback).
4. Circuit breaker & SHA-256 content-addressed audio cache for sub-5ms repeat phrase synthesis.
5. Extensible task hooks (`register_task`, `register_hook`, `/api/compute/status`, `/api/compute/dispatch`)
   for offloading arbitrary compute tasks (`memory.compact_summarize`, `web.fetch_extract`, custom tasks)
   to LAN nodes and web services.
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

from garlic_hub.app import create_app
from garlic_hub.distributed_compute import ComputeNodeSpec, DistributedComputeFabric


def _make_wav(duration_sec: float = 0.12, freq_hz: float = 520.0, sr: int = 24000) -> bytes:
    n_frames = max(240, int(sr * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [int(10000 * math.sin(2.0 * math.pi * freq_hz * (i / sr))) for i in range(n_frames)]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


def _build_mock_lan_worker(node_id: str, state: dict[str, Any]) -> FastAPI:
    wapp = FastAPI()

    @wapp.get("/health")
    async def health() -> dict[str, Any]:
        if state.get("offline"):
            raise RuntimeError("node offline")
        return {
            "ok": True,
            "node_id": node_id,
            "capabilities": ["tts.synthesize", "memory.compact_summarize", "web.fetch_extract", "custom.echo"],
            "engines": {"piper": True, "edge_tts_web_forward": True, "ollama": True},
        }

    @wapp.post("/v1/audio/speech")
    async def speech(req: Request) -> Response:
        body = await req.json()
        state["tts_hits"] = state.get("tts_hits", 0) + 1
        state.setdefault("inputs", []).append(body.get("input"))
        if state.get("fail_tts"):
            return Response(content='{"error":"lan tts failure"}', status_code=503, media_type="application/json")
        delay = float(state.get("delay_sec", 0.02))
        if delay > 0:
            await asyncio.sleep(delay)
        engine = "pi5-edge-web-forward" if str(body.get("voice", "")).startswith("edge:") else f"{node_id}-piper"
        return Response(
            content=_make_wav(),
            media_type="audio/wav",
            headers={
                "X-Compute-Node": node_id,
                "X-Voice-Engine": engine,
                "X-Voice-Id": str(body.get("voice") or "default"),
            },
        )

    @wapp.post("/v1/compute/execute")
    async def compute_exec(req: Request) -> dict[str, Any]:
        body = await req.json()
        task = str(body.get("task") or "")
        payload = body.get("payload") or {}
        state["compute_hits"] = state.get("compute_hits", 0) + 1
        if state.get("fail_compute"):
            return {"ok": False, "error": "simulated compute error"}
        if task == "memory.compact_summarize":
            return {
                "ok": True,
                "node_id": node_id,
                "result": {
                    "objective": "LAN summarized objective",
                    "decisions_locked": ["Offload compute to Pi 5"],
                    "next_step_cursor": "Verify multi-node failover",
                },
            }
        return {"ok": True, "node_id": node_id, "result": {"echo": payload, "handled_by": node_id}}

    return wapp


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


@pytest.mark.asyncio
async def test_multi_source_tts_failover_survives_any_or_all_three_source_failures(tmp_path: Path) -> None:
    """Prove TTS succeeds seamlessly when:
    - All online -> uses LAN node (pi5 / pixel9) first
    - Source 1 (pi5) fails -> fails over to Source 2 (pixel9)
    - Source 1 (pi5) + Source 2 (pixel9) fail -> fails over to Source 3 (Web Neural TTS)
    - Source 1 + Source 2 + Source 3 ALL fail -> fails over to Local fallback without throwing!
    """
    pi_state: dict[str, Any] = {}
    px_state: dict[str, Any] = {}
    local_state: dict[str, Any] = {}

    pi_srv, pi_task, pi_port = await _start_server(_build_mock_lan_worker("pi5", pi_state))
    px_srv, px_task, px_port = await _start_server(_build_mock_lan_worker("pixel9", px_state))
    loc_srv, loc_task, loc_port = await _start_server(_build_mock_lan_worker("local_nucbox", local_state))

    web_calls = {"count": 0, "fail": False}

    async def _fake_web_tts(text: str, voice: str, speed: float) -> tuple[bytes, dict[str, str]]:
        web_calls["count"] += 1
        if web_calls["fail"]:
            raise RuntimeError("simulated web internet outage")
        return _make_wav(freq_hz=660.0), {"engine": "edge-tts-web", "voice": voice}

    try:
        fabric = DistributedComputeFabric(
            cache_dir=tmp_path / "tts_cache",
            lan_nodes=[
                ComputeNodeSpec(node_id="pi5", name="Raspberry Pi 5", base_url=f"http://127.0.0.1:{pi_port}", priority=10),
                ComputeNodeSpec(node_id="pixel9", name="Pixel 9 Pro", base_url=f"http://127.0.0.1:{px_port}", priority=20),
            ],
            local_voice_url=f"http://127.0.0.1:{loc_port}",
            web_tts_synthesizer=_fake_web_tts,
            circuit_cooldown_sec=0.25,
        )

        # Case 1: RasPi 5 online -> handled by pi5 first!
        r1 = await fabric.synthesize_speech("Sentence one via Pi five.", voice="edge:en-US-AvaMultilingualNeural", use_cache=False)
        assert r1["ok"] is True and r1["audio_bytes"][:4] == b"RIFF"
        assert r1["node_id"] == "pi5"

        # Case 2: RasPi 5 fails -> seamlessly handled by Pixel 9 LAN node!
        pi_state["fail_tts"] = True
        r2 = await fabric.synthesize_speech("Sentence two fails over to Pixel.", voice="edge:en-US-AvaMultilingualNeural", use_cache=False)
        assert r2["ok"] is True and r2["audio_bytes"][:4] == b"RIFF"
        assert r2["node_id"] == "pixel9"
        assert "pi5" in r2["failed_nodes"]

        # Case 3: Both RasPi 5 AND Pixel 9 fail -> seamlessly forwarded to Web Neural TTS!
        px_state["fail_tts"] = True
        r3 = await fabric.synthesize_speech("Sentence three fails over to Web.", voice="edge:en-US-AvaMultilingualNeural", use_cache=False)
        assert r3["ok"] is True and r3["audio_bytes"][:4] == b"RIFF"
        assert r3["node_id"] == "web_edge_tts"
        assert web_calls["count"] == 1

        # Case 4: RasPi 5 + Pixel 9 + Web Neural TTS ALL 3 FAIL -> Local fallback still delivers valid WAV!
        web_calls["fail"] = True
        r4 = await fabric.synthesize_speech("Sentence four survives triple failure.", voice="edge:en-US-AvaMultilingualNeural", use_cache=False)
        assert r4["ok"] is True and r4["audio_bytes"][:4] == b"RIFF"
        assert r4["node_id"] in ("local_voice", "local_emergency_synth")

        # Case 5: Even if local_nucbox ALSO fails, emergency local synthesizer guarantees non-failing WAV!
        local_state["fail_tts"] = True
        r5 = await fabric.synthesize_speech("Sentence five survives total outage.", voice="edge:en-US-AvaMultilingualNeural", use_cache=False)
        assert r5["ok"] is True and r5["audio_bytes"][:4] == b"RIFF"

        await fabric.close()
    finally:
        for s in (pi_srv, px_srv, loc_srv):
            s.should_exit = True
        await asyncio.gather(pi_task, px_task, loc_task)


@pytest.mark.asyncio
async def test_parallel_lan_distribution_and_cache_and_extensible_hooks(tmp_path: Path) -> None:
    """When multiple chunks are synthesized concurrently while Pi 5 and Pixel are online,
    compute is distributed across BOTH LAN devices, repeat chunks hit SHA-256 cache, and
    custom task hooks offload cleanly."""
    pi_state: dict[str, Any] = {"delay_sec": 0.08}
    px_state: dict[str, Any] = {"delay_sec": 0.08}

    pi_srv, pi_task, pi_port = await _start_server(_build_mock_lan_worker("pi5", pi_state))
    px_srv, px_task, px_port = await _start_server(_build_mock_lan_worker("pixel9", px_state))

    hook_events: list[tuple[str, str]] = []

    try:
        fabric = DistributedComputeFabric(
            cache_dir=tmp_path / "cache2",
            lan_nodes=[
                ComputeNodeSpec(node_id="pi5", name="Raspberry Pi 5", base_url=f"http://127.0.0.1:{pi_port}", priority=10),
                ComputeNodeSpec(node_id="pixel9", name="Pixel 9 Pro", base_url=f"http://127.0.0.1:{px_port}", priority=15),
            ],
        )
        fabric.register_hook("after_complete", lambda evt: hook_events.append((evt["task"], evt["node_id"])))

        # Register a custom distributed compute task
        fabric.register_task(
            "custom.echo",
            prefer_lan=True,
            local_fallback=lambda payload: {"echo": payload, "handled_by": "local_cpu"},
        )

        # Dispatch 4 concurrent sentence chunks -> least-inflight load balancer uses BOTH pi5 and pixel9!
        chunks = [f"Concurrent sentence number {i} distributed over LAN." for i in range(4)]
        results = await asyncio.gather(
            *[fabric.synthesize_speech(c, voice="edge:en-US-AndrewMultilingualNeural") for c in chunks]
        )
        assert all(r["ok"] for r in results)
        assert (pi_state.get("tts_hits", 0) >= 1) and (px_state.get("tts_hits", 0) >= 1), (
            f"Expected both pi5 and pixel9 to share parallel TTS load: pi={pi_state}, px={px_state}"
        )

        # Repeat chunk 0 -> instant cache hit!
        cached = await fabric.synthesize_speech(chunks[0], voice="edge:en-US-AndrewMultilingualNeural")
        assert cached["ok"] is True and cached["cache_hit"] is True

        # Dispatch custom offloaded compute task -> executes on LAN node!
        c_res = await fabric.dispatch("custom.echo", {"msg": "offload-test"})
        assert c_res["ok"] is True
        assert c_res["node_id"] in ("pi5", "pixel9")
        assert c_res["result"]["echo"] == {"msg": "offload-test"}
        assert any(t == "custom.echo" for t, _n in hook_events)

        await fabric.close()
    finally:
        pi_srv.should_exit = True
        px_srv.should_exit = True
        await asyncio.gather(pi_task, px_task)


@pytest.mark.asyncio
async def test_control_plane_compute_and_distributed_tts_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pi_state: dict[str, Any] = {}
    pi_srv, pi_task, pi_port = await _start_server(_build_mock_lan_worker("pi5", pi_state))

    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", "59993")
        monkeypatch.setenv("GARLIC_COMPUTE_PI5_URL", f"http://127.0.0.1:{pi_port}")

        app = create_app(config_dir=tmp_path / "cfg")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            st = (await client.get("/api/compute/status")).json()
            assert st["ok"] is True
            assert "tts.synthesize" in st["registered_tasks"]
            assert any(n["node_id"] == "pi5" for n in st["nodes"])

            voices = (await client.get("/api/tts/voices")).json()
            assert voices["ok"] is True
            assert any(v["id"].startswith("edge:") for v in voices["voices"])
            assert any(v["id"].startswith("pi5:") for v in voices["voices"])

            speech_resp = await client.post(
                "/v1/audio/speech",
                json={"input": "Testing distributed control plane speech.", "voice": "edge:en-US-AvaMultilingualNeural", "net_tts": True},
            )
            assert speech_resp.status_code == 200
            assert speech_resp.content[:4] == b"RIFF"
            assert speech_resp.headers.get("x-compute-node") == "pi5"

            disp = (
                await client.post(
                    "/api/compute/dispatch",
                    json={"task": "memory.compact_summarize", "payload": {"state_vector": "<WORKING_MEMORY_STATE_VECTOR/>"}},
                )
            ).json()
            assert disp["ok"] is True
            assert disp["node_id"] == "pi5"
    finally:
        pi_srv.should_exit = True
        await pi_task
