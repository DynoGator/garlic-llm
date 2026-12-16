"""Tests for FORGE-CODE mode, run_shell echo cap, protected-path guards, mobile bootstrap & arch hooks."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from garlic_hub import __version__
from garlic_hub.app import create_app, resolve_chat_mode
from garlic_hub.tools import path_is_protected_write, shell_command_blocked_reason
from platform_adapters import normalize_arch, recommended_voice_threads

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# run_shell command echo truncation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_shell_echo_truncates_multiline_heredoc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59998")
    app = create_app(config_dir=tmp_path / "cfg")
    tools = app.state.tools

    long_line = "x" * 260
    cmd = f"printf 'alpha\\nbeta\\n'\n# {long_line}\necho third_line_should_not_be_echoed"

    captured: dict[str, str] = {}

    async def _fake_subprocess(**kwargs: Any) -> tuple[int, str, str]:
        captured["shell_cmd"] = kwargs["shell_cmd"]
        return 0, "alpha\nbeta\n", ""

    monkeypatch.setattr(app.state.telemetry, "run_tracked_subprocess", _fake_subprocess)
    out = await tools.execute("run_shell", {"command": cmd}, word_cap=520)

    assert captured["shell_cmd"] == cmd
    echo_block, rc_and_body = out.split("\n[exit_code=", 1)
    expected_echo = f"$ printf 'alpha\\nbeta\\n'\n# {long_line}"[:202] + " ..."
    assert echo_block == expected_echo
    assert len(echo_block.removeprefix("$ ").removesuffix(" ...")) <= 200
    assert "third_line_should_not_be_echoed" not in echo_block
    assert rc_and_body.startswith("0]\nalpha\nbeta\n")


@pytest.mark.asyncio
async def test_run_shell_echo_keeps_short_command_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59998")
    app = create_app(config_dir=tmp_path / "cfg")

    async def _fake_subprocess(**_kwargs: Any) -> tuple[int, str, str]:
        return 0, "ok\n", ""

    monkeypatch.setattr(app.state.telemetry, "run_tracked_subprocess", _fake_subprocess)
    out = await app.state.tools.execute("run_shell", {"command": "echo hello"}, word_cap=520)
    assert out.startswith("$ echo hello\n[exit_code=0]\nok\n")
    assert "..." not in out.splitlines()[0]


# ---------------------------------------------------------------------------
# FORGE-CODE mode resolution & sampling overrides
# ---------------------------------------------------------------------------


def _sse_events(raw: str) -> list[dict[str, Any]]:
    return [json.loads(line[5:].strip()) for line in raw.splitlines() if line.startswith("data:")]


@pytest.mark.parametrize(
    ("body_mode", "user_msgs", "expected_forge"),
    [
        ("forge_code", ["write a hello script"], True),
        ("chat", ["write a hello script"], False),
        (None, ["/forge write a hello script"], True),
        (None, ["forge mode: write a hello script"], True),
        ("chat", ["/forge write a hello script"], True),
        (None, ["/forge write a hello script", "now add a main guard"], True),
        ("chat", ["/forge write a hello script", "now explain it conversationally"], False),
        ("forge_code", ["now explain it conversationally"], True),
    ],
)
@pytest.mark.asyncio
async def test_forge_code_triggers_and_sampling_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body_mode: str | None,
    user_msgs: list[str],
    expected_forge: bool,
) -> None:
    ps4_payloads: list[dict[str, Any]] = []

    def _ps4_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "busy": False, "waiting": 0})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Test-27B", "context_length": 16384}]})
        if request.url.path == "/v1/chat/completions":
            ps4_payloads.append(json.loads(request.content))
            pkt = {
                "model": "Test-27B",
                "choices": [{"index": 0, "delta": {"content": "Task complete."}, "finish_reason": "stop"}],
            }
            usage = {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 4}}
            raw = f"data: {json.dumps(pkt)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n"
            return httpx.Response(200, content=raw.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59997")
    app = create_app(config_dir=tmp_path / "cfg")
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_ps4_handler))
    monkeypatch.setattr(app.state.ps4, "get_http_client", lambda: mock_client)
    await app.state.ps4.probe(force=True)

    req_body: dict[str, Any] = {"messages": [{"role": "user", "content": m} for m in user_msgs]}
    if body_mode is not None:
        req_body["mode"] = body_mode

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        resp = await client.post("/api/chat/stream", json=req_body)
    await mock_client.aclose()

    assert resp.status_code == 200
    events = _sse_events(resp.text)
    status_evt = next(e for e in events if e["type"] == "ps4_status")
    meter_evt = next(e for e in events if e["type"] == "context_meter")
    expected_mode = "forge_code" if expected_forge else "chat"
    assert status_evt["mode"] == expected_mode
    assert meter_evt["mode"] == expected_mode
    assert events[-1]["type"] == "done"

    assert len(ps4_payloads) == 1
    payload = ps4_payloads[0]
    # Repetition controls are explicit on every payload and never zeroed/no-op'd.
    assert payload["repeat_penalty"] == pytest.approx(1.13)
    assert payload["repeat_last_n"] == 192
    if expected_forge:
        assert payload["temperature"] == 0.15
        assert payload["top_p"] == 0.85
        assert "## FORGE-CODE MODE (STRICT)" in payload["messages"][0]["content"]
        assert "DIAGNOSTIC TOOL RULES" in payload["messages"][0]["content"]
    else:
        assert payload["temperature"] == pytest.approx(0.6)
        assert payload["top_p"] == pytest.approx(0.95)
        assert "## FORGE-CODE MODE (STRICT)" not in payload["messages"][0]["content"]
        # The diagnostic findings-report rule is scoped out of normal chat turns.
        assert "DIAGNOSTIC TOOL RULES" not in payload["messages"][0]["content"]
        assert "write the findings" not in payload["messages"][0]["content"].lower()


def test_resolve_chat_mode_sticky_and_explicit_override() -> None:
    hist = [
        {"role": "user", "content": "  /forge build tool"},
        {"role": "assistant", "content": "Task complete."},
        {"role": "user", "content": "next step"},
    ]
    assert resolve_chat_mode({}, hist) == "forge_code"
    assert resolve_chat_mode({"mode": "auto"}, hist) == "forge_code"
    assert resolve_chat_mode({"mode": "chat"}, hist) == "chat"
    assert resolve_chat_mode({"mode": "forge_code"}, [{"role": "user", "content": "hi"}]) == "forge_code"
    assert resolve_chat_mode({"mode": "chat"}, [{"role": "user", "content": "Forge Mode: build"}]) == "forge_code"


# ---------------------------------------------------------------------------
# Protected-path safety guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf /etc",
        "sudo rm -rf /etc/ssh",
        "rm -rf /var/cache/debconf",
        "rm -rf ~/garlic-llm/models",
        "rm -rf /home/dynogator/garlic-llm/models/Qwen3.5-27B",
        "cd /home/dynogator/garlic-llm && rm -rf models",
        "rm -f ~/Desktop/memory/rag.db",
        "rm -f /home/dynogator/Desktop/memory/rag.db-wal",
        "echo bad > /etc/hostname",
        "echo bad >> ~/Desktop/memory/rag.db",
        "dd if=/dev/zero of=/home/dynogator/garlic-llm/models/wiped.gguf",
        "sed -i 's/a/b/' /etc/hosts",
        "chmod 777 -R /var/cache/debconf",
        "mv ~/garlic-llm/models /tmp/stolen-models",
        "cp /tmp/evil.onnx ~/garlic-llm/models/evil.onnx",
        "sqlite3 ~/Desktop/memory/rag.db 'DROP TABLE chunks;'",
        "rm -f ~/Desktop/memory/working_memory.db",
        "rm -f ~/Desktop/memory/working_memory.db-wal",
        "sqlite3 ~/Desktop/memory/working_memory.db 'DROP TABLE wm_facts;'",
        "tee /etc/cron.d/evil < /tmp/payload",
    ],
)
def test_shell_guard_blocks_protected_path_destruction(cmd: str) -> None:
    assert shell_command_blocked_reason(cmd) is not None, f"should block: {cmd}"


@pytest.mark.parametrize(
    "cmd",
    [
        "ls -la /etc/ssh",
        "cat /etc/hostname > /tmp/hostname.bak",
        "cp /etc/hostname /tmp/hostname.copy",
        "grep -r garlic /etc/hosts || true",
        "python3 /home/dynogator/Desktop/memory/mem.py ingest",
        "python3 /home/dynogator/Desktop/memory/mem.py stats",
        "python3 /home/dynogator/Desktop/memory/prune_tmp.py --dry-run",
        "sqlite3 ~/Desktop/memory/rag.db 'SELECT count(*) FROM chunks;'",
        "sqlite3 ~/Desktop/memory/working_memory.db 'PRAGMA integrity_check;'",
        "ls -lh ~/garlic-llm/models",
    ],
)
def test_shell_guard_allows_readonly_and_memory_cli_on_protected_paths(cmd: str) -> None:
    assert shell_command_blocked_reason(cmd) is None, f"should allow: {cmd}"


@pytest.mark.asyncio
async def test_write_file_blocks_protected_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm_home = tmp_path / "memory"
    llm_home.mkdir()
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59996")
    app = create_app(config_dir=tmp_path / "cfg")
    tools = app.state.tools

    db_path = llm_home / "rag.db"
    wm_path = llm_home / "working_memory.db"
    before = {
        path: path.read_bytes() if path.exists() else None
        for path in (db_path, wm_path)
    }
    for target in ("/etc/garlic-test.conf", str(db_path), str(wm_path), "/home/dynogator/garlic-llm/models/bad.gguf"):
        assert path_is_protected_write(Path(target), llm_home=llm_home)
        out = await tools.execute("write_file", {"path": target, "content": "corrupt"}, word_cap=200)
        assert "blocked by safety guard" in out
        if target not in (str(db_path), str(wm_path)):
            assert not Path(target).exists()
    for path, snapshot in before.items():
        if snapshot is None:
            assert not path.exists()
        else:
            assert path.read_bytes() == snapshot

    ok_out = await tools.execute("write_file", {"path": str(tmp_path / "ok.py"), "content": "print(1)\n"}, word_cap=200)
    assert ok_out.startswith("Wrote ")
    assert (tmp_path / "ok.py").read_text() == "print(1)\n"


# ---------------------------------------------------------------------------
# Mobile bootstrap, CORS preflight & arch helpers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mobile_bootstrap_and_cors_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59995")
    monkeypatch.setenv("GARLIC_HOST_ARCH", "aarch64")
    monkeypatch.setenv("GARLIC_VOICE_BACKEND_MODE", "off")
    app = create_app(config_dir=tmp_path / "cfg")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        preflight = await client.options(
            "/api/chat/stream",
            headers={
                "Origin": "http://192.168.8.20:8787",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-garlic-token,content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"
        assert "x-garlic-token" in preflight.headers.get("access-control-allow-headers", "").lower()

        boot = await client.get("/api/mobile/bootstrap")
        assert boot.status_code == 200
        data = boot.json()
        assert data["ok"] is True
        assert data["hub"]["version"] == __version__
        assert data["hub"]["auth_header"] == "X-Garlic-Token"
        assert data["platform"]["host_arch"] == "aarch64"
        assert data["platform"]["voice_backend_mode"] == "off"
        assert data["voice"]["enabled"] is False
        assert [m["id"] for m in data["modes"]] == ["chat", "forge_code"]
        assert data["endpoints"]["chat_stream"] == "/api/chat/stream"
        assert data["endpoints"]["models"] == "/api/models"
        assert data["ps4"]["host"] == "127.0.0.1"

        models_resp = await client.get("/api/models")
        assert models_resp.status_code == 200
        assert models_resp.json()["object"] == "list"
        assert isinstance(models_resp.json()["data"], list)

        await client.put("/api/config", json={"server": {"auth_token": "mobile-secret"}})
        assert (await client.get("/api/mobile/bootstrap")).status_code == 401
        assert (await client.get("/api/models")).status_code == 401
        authed = await client.get("/api/mobile/bootstrap", headers={"X-Garlic-Token": "mobile-secret"})
        assert authed.status_code == 200
        assert authed.json()["hub"]["auth_required"] is True


def test_arch_normalization_and_pi5_thread_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert normalize_arch("amd64") == "x86_64"
    assert normalize_arch("x86_64") == "x86_64"
    assert normalize_arch("arm64") == "aarch64"
    assert normalize_arch("aarch64") == "aarch64"
    assert recommended_voice_threads(is_arm64=True, is_pi=True, cpu_cores=4) == 3
    assert recommended_voice_threads(is_arm64=True, is_pi=True, cpu_cores=8) == 3
    assert recommended_voice_threads(is_arm64=False, is_pi=False, cpu_cores=4) == 4

    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_HOST_ARCH", "aarch64")
    from garlic_hub.config import ConfigManager

    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    assert cfg.host_arch == "aarch64"
    assert cfg.is_arm64 is True
    assert cfg.voice_cpu_threads >= 1
    assert cfg.save_ui_prefs({"chat_mode": "bogus"})["chat_mode"] == "chat"
    assert cfg.save_ui_prefs({"chat_mode": "forge_code"})["chat_mode"] == "forge_code"


def test_prune_tmp_cli_dry_run_and_delete(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "memory_tools" / "prune_tmp.py"
    assert script.is_file()
    old_f = tmp_path / "run_shell_20260101_000000_000000_abcd.txt"
    new_f = tmp_path / "run_shell_20990101_000000_000000_abcd.txt"
    other_f = tmp_path / "agy_delegate_20260101_000000_000000_abcd.txt"
    for p in (old_f, new_f, other_f):
        p.write_text("overflow")
    stale_ts = time.time() - 48 * 3600
    os.utime(old_f, (stale_ts, stale_ts))
    os.utime(other_f, (stale_ts, stale_ts))

    dry = subprocess.run(
        [sys.executable, str(script), "--dir", str(tmp_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert old_f.name in dry.stdout
    assert "Dry run: no files deleted." in dry.stdout
    assert old_f.exists()

    real = subprocess.run(
        [sys.executable, str(script), "--dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Deleted 1 file(s)." in real.stdout
    assert not old_f.exists()
    assert new_f.exists()
    assert other_f.exists()

    spec = importlib.util.spec_from_file_location("prune_tmp", script)
    assert spec is not None and spec.loader is not None
