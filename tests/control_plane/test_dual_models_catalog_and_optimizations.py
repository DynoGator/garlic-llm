"""
Regression & Optimization Verification Suite:
1. Garlic 1.22+ Dual-package `/v1/models` `loaded: true/false` selection & `/api/ps4/switch`
2. Accurate decode `tok/s` (excluding prefill TTFT) + `stream_options.include_usage` & `cached_tokens`
3. DuckDuckGo `uddg=` redirect URL unwrapping
4. `LifecycleService` port-listening accuracy (no `or True` mask)
5. Single-shard `model.safetensors` + nested VLM prefix support in `pc/checkpoint.py`
6. `pc/fpkg_read.py` pure-Python PS4 Fake PKG reader & `ModelCatalogService` `/api/ps4/catalog`
"""
from __future__ import annotations

import asyncio
import json
import socket
import struct
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from garlic_hub.app import create_app
from garlic_hub.lifecycle import _port_listening
from garlic_hub.model_catalog import validate_local_model_folder
from garlic_hub.tools import _unwrap_ddg_url


def test_unwrap_ddg_redirect_url() -> None:
    wrapped = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fhuggingface.co%2FAtomicChat%2FTernary-Bonsai-2.5-27B-Uncensored-GGUF&rut=deadbeef"
    assert _unwrap_ddg_url(wrapped) == "https://huggingface.co/AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF"
    assert _unwrap_ddg_url("https://garlicllm.dev/docs") == "https://garlicllm.dev/docs"
    assert _unwrap_ddg_url("") == ""


def test_lifecycle_port_listening_reports_closed_port_accurately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Find an guaranteed unused ephemeral port
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    closed_port = s.getsockname()[1]
    s.close()

    assert _port_listening(closed_port) is False
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_HUB_PORT", str(closed_port))
    app = create_app(config_dir=tmp_path / "cfg")
    st = app.state.lifecycle.status()
    assert st["services"]["control_plane"]["port"] == closed_port
    assert st["services"]["control_plane"]["listening"] is False


def test_single_shard_and_nested_prefix_checkpoint_support(tmp_path: Path) -> None:
    pc_dir = Path(__file__).resolve().parents[2] / "pc"
    if str(pc_dir) not in sys.path:
        sys.path.insert(0, str(pc_dir))
    from checkpoint import Checkpoint

    # Build a minimal synthetic single-file model.safetensors header with nested language_model prefix
    ck_dir = tmp_path / "heretic_ckpt"
    ck_dir.mkdir()
    (ck_dir / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": 32, "hidden_size": 4096}}),
        encoding="utf-8",
    )
    hdr_obj = {
        "__metadata__": {"format": "pt"},
        "model.language_model.language_model.language_model.embed_tokens.weight": {
            "dtype": "BF16",
            "shape": [248320, 4096],
            "data_offsets": [0, 16],
        },
        "lm_head.weight": {
            "dtype": "BF16",
            "shape": [248320, 4096],
            "data_offsets": [16, 32],
        },
    }
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    (ck_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(32))

    ck = Checkpoint(str(ck_dir))
    assert ck.prefix == "model.language_model.language_model.language_model."
    assert ck.weight_map["lm_head.weight"] == "model.safetensors"


def test_model_catalog_validator_rejects_bad_names_and_sizes(tmp_path: Path) -> None:
    too_long = tmp_path / ("A" * 33)
    too_long.mkdir()
    res = validate_local_model_folder(too_long)
    assert res["valid"] is False
    assert "1..32" in res["reason"]

    bad_sz = tmp_path / "Bonsai-2.5-27B-Uncensored"
    bad_sz.mkdir()
    (bad_sz / "bonsai-2.5-27b-t1.bin").write_bytes(b"short")
    res2 = validate_local_model_folder(bad_sz)
    assert res2["valid"] is False
    assert res2["family"] == "27B"


@pytest.mark.asyncio
async def test_dual_model_loaded_selection_switch_and_decode_tps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {
        "active": "Bonsai-2.5-27B-Uncensored",
        "ctx": 32768,
        "other": "Qwen3.5-9B-Uncensored-bowman",
    }

    mock = FastAPI()

    @mock.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "busy": False, "waiting": 0}

    @mock.get("/v1/models")
    async def models() -> dict[str, Any]:
        # Intentionally put unloaded 9B FIRST and loaded 27B SECOND to verify Bug #1 fix
        return {
            "object": "list",
            "data": [
                {"id": state["other"], "object": "model", "owned_by": "garlic-llm", "loaded": False},
                {
                    "id": state["active"],
                    "object": "model",
                    "owned_by": "garlic-llm",
                    "context_length": state["ctx"],
                    "loaded": True,
                },
            ],
        }

    @mock.post("/v1/chat/completions")
    async def completions(request: Request):
        body = await request.json()
        state["last_body"] = body
        asked = str(body.get("model") or "")
        if asked == state["other"]:
            # Simulate Garlic 1.22 Dual 503 model_loading + fast swap
            old_active = state["active"]
            state["active"] = state["other"]
            state["other"] = old_active
            state["ctx"] = 65536
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "1"},
                content={
                    "error": {
                        "message": f"Garlic is switching to {state['active']}.",
                        "type": "server_error",
                        "code": "model_loading",
                    }
                },
            )

        async def _stream():
            # Simulate 220ms prompt prefill latency (TTFT), then fast 40ms decode of 50 tokens
            await asyncio.sleep(0.22)
            for idx in range(5):
                pkt = {
                    "id": "chatcmpl-27b",
                    "model": state["active"],
                    "choices": [{"index": 0, "delta": {"content": f"tok{idx} "}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(pkt)}\n\n"
                await asyncio.sleep(0.01)
            if (body.get("stream_options") or {}).get("include_usage"):
                usage_pkt = {
                    "id": "chatcmpl-27b",
                    "model": state["active"],
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 4200,
                        "completion_tokens": 50,
                        "total_tokens": 4250,
                        "prompt_tokens_details": {"cached_tokens": 3800},
                    },
                }
                yield f"data: {json.dumps(usage_pkt)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    uv_srv = uvicorn.Server(uvicorn.Config(mock, host="127.0.0.1", port=port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.03)

    try:
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
        monkeypatch.setenv("GARLIC_STAGING_DIR", str(tmp_path / "staging"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", str(port))
        monkeypatch.setenv("GARLIC_PS4_FTP_PORT", "65530")

        app = create_app(config_dir=tmp_path / "cfg")
        await app.state.ps4.probe(force=True)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Verify loaded=True entry (index 1) was chosen instead of unloaded index 0
            st = (await client.get("/api/ps4/status")).json()
            assert st["active_model_id"] == "Bonsai-2.5-27B-Uncensored"
            assert st["context_length"] == 32768
            assert st["standby_models"] == ["Qwen3.5-9B-Uncensored-bowman"]

            # 2. Verify catalog endpoint lists curated 9B & 27B models
            cat = (await client.get("/api/ps4/catalog?probe_ftp=false")).json()
            roster_ids = {m["id"] for m in cat["roster"]}
            assert "Bonsai-2.5-27B-Uncensored" in roster_ids
            assert "Qwen3.5-9B-abliterated-huihui" in roster_ids
            assert "Qwen3.5-9B-Uncensored-bowman" in roster_ids
            assert "DarkGarlic-1.20-9B" in roster_ids

            # 3. Verify stream_options.include_usage, cached_tokens, and prefill-excluded decode TPS
            resp = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "Solve differential equation"}], "tools_enabled": False},
            )
            assert resp.status_code == 200
            assert state["last_body"]["stream_options"] == {"include_usage": True}
            evts = [
                json.loads(ln[5:].strip())
                for ln in resp.text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            m_evt = next(e for e in evts if e["type"] == "metrics")
            assert m_evt["prompt_tokens"] == 4200
            assert m_evt["cached_tokens"] == 3800
            assert m_evt["completion_tokens"] == 50
            assert m_evt["context_used"] == 4200
            # Total wall time is ~270ms (50/0.27 = 185), whereas decode after 220ms TTFT is ~50ms (49/0.05 > 350 tok/s)
            assert m_evt["tps"] > 250.0

            # 4. Trigger Dual 9B<->27B switch via POST /api/ps4/switch
            sw = (await client.post("/api/ps4/switch", json={"model": "Qwen3.5-9B-Uncensored-bowman"})).json()
            assert sw["ok"] is True
            assert sw["switching"] is True
            resynced = (await client.post("/api/ps4/resync")).json()
            assert resynced["active_model_id"] == "Qwen3.5-9B-Uncensored-bowman"
            assert resynced["context_length"] == 65536
    finally:
        await app.state.ps4.aclose()
        uv_srv.should_exit = True
        await srv_task
