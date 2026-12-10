"""Grok delegation uses the official CLI session instead of scraping grok.com."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from garlic_hub.browser_escalation import BrowserEscalationService
from garlic_hub.config import ConfigManager
from garlic_hub.telemetry import TelemetryManager


@pytest.mark.asyncio
async def test_delegate_grok_uses_cli_and_returns_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    browser = BrowserEscalationService(cfg=cfg, telemetry=TelemetryManager(enabled=True))
    seen: dict[str, list[str]] = {}

    class _Proc:
        returncode = 0
        pid = 4242

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"SUCCESS 2026-12-09T23:40:00Z\n", b""

    async def _fake_exec(*argv: str, **kwargs: object) -> _Proc:
        seen["argv"] = list(argv)
        seen["cwd"] = [str(kwargs.get("cwd"))]
        assert kwargs.get("env") is not None
        assert "GROK_AGENT" not in kwargs["env"]  # type: ignore[operator]
        return _Proc()

    monkeypatch.setattr(
        "garlic_hub.browser_escalation.resolve_grok_cli_bin",
        lambda spec: Path("/home/dynogator/.grok/bin/grok"),
    )
    monkeypatch.setattr("garlic_hub.browser_escalation.grok_cli_session_ready", lambda path: True)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    res = await browser.delegate_llm(
        provider="grok",
        prompt="Reply with the single word: SUCCESS and the current UTC timestamp",
    )
    assert res["ok"] is True
    assert res["transport"] == "grok-cli"
    assert "SUCCESS 2026-12-09T23:40:00Z" in res["summary"]
    assert seen["argv"][0].endswith("/grok")
    assert "--prompt-file" in seen["argv"]
    assert "--verbatim" in seen["argv"]
    assert "https://grok.com/" not in seen["argv"]


@pytest.mark.asyncio
async def test_delegate_grok_reports_missing_cli_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    browser = BrowserEscalationService(cfg=cfg, telemetry=TelemetryManager(enabled=True))
    monkeypatch.setattr(
        "garlic_hub.browser_escalation.resolve_grok_cli_bin",
        lambda spec: Path("/home/dynogator/.grok/bin/grok"),
    )
    monkeypatch.setattr("garlic_hub.browser_escalation.grok_cli_session_ready", lambda path: False)

    res = await browser.delegate_llm(provider="grok", prompt="ping")
    assert res["ok"] is False
    assert res["needs_login"] is True
    assert "grok login" in res["error"]
