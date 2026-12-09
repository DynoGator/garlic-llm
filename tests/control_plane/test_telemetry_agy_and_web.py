"""
Gate 2 Tests: Telemetry Process-Group Kill & Resource-Saving Pause,
Playwright web_interact against a local HTTP test server, and live delegate_agy CLI bridge.
"""
from __future__ import annotations

import asyncio
import shutil
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from garlic_hub.app import create_app


@pytest.mark.asyncio
async def test_telemetry_kill_and_resource_saving_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59998")

    app = create_app(config_dir=tmp_path / "cfg")
    tm = app.state.telemetry

    # 1. Start a long-running background subprocess and kill it via /api/telemetry/jobs/{id}/kill
    bg_task = asyncio.create_task(
        tm.run_tracked_subprocess(
            kind="shell",
            title="Long Sleep Test",
            shell_cmd="echo START_MARKER && sleep 30",
            timeout_sec=45.0,
        )
    )
    # Wait until job registers RUNNING with a PID
    job_id = None
    for _ in range(30):
        snap = tm.snapshot()
        if snap["jobs"] and snap["jobs"][0]["pid"]:
            job_id = snap["jobs"][0]["job_id"]
            break
        await asyncio.sleep(0.05)
    assert job_id is not None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        kill_res = await client.post(f"/api/telemetry/jobs/{job_id}/kill")
        assert kill_res.status_code == 200
        assert kill_res.json()["ok"] is True

        rc, _out, finished_job = await asyncio.wait_for(bg_task, timeout=4.0)
        assert finished_job.status == "KILLED"

        # 2. Verify resource-saving toggle OFF disconnects subscribers immediately
        sub_q = tm.subscribe()
        assert len(tm._subscribers) == 1
        off_res = await client.post("/api/telemetry/toggle", json={"enabled": False})
        assert off_res.status_code == 200
        assert off_res.json()["enabled"] is False
        assert off_res.json()["subscriber_count"] == 0
        evt = sub_q.get_nowait()
        assert evt["type"] == "telemetry_paused"

        # Re-enable
        on_res = await client.post("/api/telemetry/toggle", json={"enabled": True})
        assert on_res.json()["enabled"] is True


@pytest.mark.asyncio
async def test_playwright_web_interact_local_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = FastAPI()

    @site.get("/demo", response_class=HTMLResponse)
    async def demo_page() -> str:
        return """
        <!DOCTYPE html>
        <html>
          <head><title>Cyberpunk Local Test Node</title></head>
          <body>
            <main>
              <h1>Garlic Playwright Probe</h1>
              <p>Telemetry extraction payload verified 100%.</p>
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
        monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
        monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
        monkeypatch.setenv("GARLIC_PS4_PORT", "59997")
        app = create_app(config_dir=tmp_path / "cfg")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.post(
                "/api/web/interact",
                json={"url": f"http://127.0.0.1:{port}/demo", "action": "screenshot"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["ok"] is True
            assert data["title"] == "Cyberpunk Local Test Node"
            assert "Garlic Playwright Probe" in data["headings"]
            assert "Telemetry extraction payload verified" in data["summary"]
            assert data["screenshot_url"]

            img_resp = await client.get(data["screenshot_url"])
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"] == "image/png"
    finally:
        uv_srv.should_exit = True
        await srv_task


@pytest.mark.asyncio
async def test_live_agy_cli_bridge_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not shutil.which("agy"):
        pytest.skip("agy CLI not installed on this host")

    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59996")
    app = create_app(config_dir=tmp_path / "cfg")

    res = await app.state.agy.delegate(
        task="Do not run any tools. Reply with the exact single token AGY_BRIDGE_OK and nothing else.",
        mode="plan",
        workspace=str(tmp_path),
        output_format="json",
    )
    summary = str(res.get("summary") or "")
    quota_hit = any(marker in summary.lower() for marker in ("resource_exhausted", "quota", "rate limit"))
    if not res.get("ok") and quota_hit:
        pytest.skip("agy upstream quota exhausted; the bridge returned the provider error")
    assert res["ok"] is True, summary[:500]
    assert "AGY_BRIDGE_OK" in summary
