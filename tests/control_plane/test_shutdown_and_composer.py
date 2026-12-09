"""Shutdown stays bounded, an abort releases the model stream, and the composer keeps drafts."""

from __future__ import annotations

import asyncio
import socket
import time
from pathlib import Path

import pytest
import uvicorn
from playwright.async_api import async_playwright

from garlic_hub.app import create_app, next_upstream_line
from garlic_hub.config import ConfigManager
from garlic_hub.ps4_adapter import PS4Adapter
from garlic_hub.telemetry import TelemetryManager


class _Request:
    def __init__(self, gone: bool = False) -> None:
        self.gone = gone

    async def is_disconnected(self) -> bool:
        return self.gone


class _Lines:
    def __init__(self, delay: float, line: str) -> None:
        self.delay = delay
        self.line = line
        self.reads = 0

    def __aiter__(self) -> _Lines:
        return self

    async def __anext__(self) -> str:
        self.reads += 1
        await asyncio.sleep(self.delay)
        if self.reads > 1:
            raise StopAsyncIteration
        return self.line


class _StuckClient:
    def __init__(self) -> None:
        self.is_closed = False

    async def aclose(self) -> None:
        await asyncio.sleep(30)
        self.is_closed = True


@pytest.mark.asyncio
async def test_next_upstream_line_stops_when_the_browser_disconnects() -> None:
    lines = _Lines(delay=5.0, line="data: late")
    started = time.perf_counter()
    got = await next_upstream_line(lines, _Request(gone=True), poll_s=0.05)
    elapsed = time.perf_counter() - started
    assert got is None
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_next_upstream_line_returns_a_live_line() -> None:
    lines = _Lines(delay=0.01, line="data: hi")
    got = await next_upstream_line(lines, _Request(gone=False), poll_s=0.05)
    assert got == "data: hi"


@pytest.mark.asyncio
async def test_ps4_aclose_does_not_wait_out_a_stuck_client(tmp_path: Path) -> None:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    ps4 = PS4Adapter(cfg=cfg, telemetry=TelemetryManager(enabled=False))

    async def _stuck() -> None:
        await asyncio.sleep(30)

    ps4._poll_task = asyncio.create_task(_stuck())
    ps4._http_client = _StuckClient()
    started = time.perf_counter()
    await ps4.aclose()
    assert time.perf_counter() - started < 3.5
    assert ps4._http_client is None


@pytest.mark.asyncio
async def test_composer_keeps_a_busy_draft_and_restores_it_on_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "9")
    app = create_app(config_dir=tmp_path / "cfg")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    serve_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)

    release = asyncio.Event()

    async def _hang(route) -> None:
        try:
            await asyncio.wait_for(release.wait(), timeout=15)
        except TimeoutError:
            pass
        try:
            await route.abort()
        except Exception:
            return

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page(viewport={"width": 412, "height": 915})
            await page.route("**/api/chat/stream", _hang)
            await page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")

            box = page.locator("#chat-input")
            await box.fill("   ")
            await page.locator("#chat-composer").evaluate("form => form.requestSubmit()")
            await page.wait_for_timeout(50)
            assert await box.input_value() == "   "

            layout = await page.evaluate(
                """() => {
                  const input = document.getElementById('chat-input').getBoundingClientRect();
                  const send = document.getElementById('btn-send-chat').getBoundingClientRect();
                  return {
                    inputRight: input.right,
                    sendRight: send.right,
                    view: window.innerWidth,
                  };
                }"""
            )
            assert layout["inputRight"] <= layout["view"] + 1
            assert layout["sendRight"] <= layout["view"] + 1

            await box.fill("keep this draft")
            await page.locator("#btn-send-chat").click()
            await page.wait_for_selector("#btn-stop-chat", state="visible")
            assert await box.input_value() == ""

            await box.fill("still typing")
            await page.locator("#chat-composer").evaluate("form => form.requestSubmit()")
            await page.wait_for_timeout(80)
            assert await box.input_value() == "still typing"
            assert "still streaming" in (await page.locator("#toast-stack").inner_text()).lower()

            await box.fill("")
            await page.locator("#btn-stop-chat").click()
            await page.wait_for_function("() => document.getElementById('chat-input').value === 'keep this draft'")
            assert "STREAMING" not in await page.locator("#chat-messages").inner_text()
            release.set()
            await browser.close()
    finally:
        release.set()
        server.should_exit = True
        await serve_task
