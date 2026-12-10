"""v1.0.6 Tests: Optional LAN auth token middleware + model tool safety guards."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from garlic_hub.app import create_app
from garlic_hub.tools import path_is_sensitive, shell_command_blocked_reason


# ---------------------------------------------------------------------------
# shell_command_blocked_reason
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf /",
        "rm -rf / --no-preserve-root",
        "rm -rf ~",
        "sudo rm -rf /home/dynogator/*",
        "rm -rf $HOME",
        ":(){ :|:& };:",
        "mkfs.ext4 /dev/sda1",
        "wipefs -a /dev/sda",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "shutdown -h now",
        "sudo reboot",
        "pkill -9 -f uvicorn",
        "killall voice_server",
        "systemctl --user stop garlic-ps4-hub.service",
    ],
)
def test_shell_guard_blocks_destructive_commands(cmd: str) -> None:
    assert shell_command_blocked_reason(cmd) is not None, f"should block: {cmd}"


@pytest.mark.parametrize(
    "cmd",
    [
        "ls -la ~/Desktop/memory",
        "df -h /",
        "rm -f /tmp/garlic_stale_lockfile",
        "systemctl --user status garlic-ps4-hub.service",
        "journalctl --user -u nucbox-voice.service -n 20",
        "curl -fsS -H \"X-Garlic-Token: $GARLIC_HUB_TOKEN\" http://127.0.0.1:8787/api/health",
        "bash scripts/doctor.sh",
        "git -C ~/garlic-llm status -sb",
    ],
)
def test_shell_guard_allows_normal_commands(cmd: str) -> None:
    assert shell_command_blocked_reason(cmd) is None, f"should allow: {cmd}"


# ---------------------------------------------------------------------------
# path_is_sensitive
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw",
    [
        "/home/dynogator/.ssh/id_rsa",
        "/home/dynogator/.gnupg/private-keys-v1.d/x.key",
        "/home/dynogator/.aws/credentials",
        "/home/dynogator/.config/garlic-hub/browser_profile/Default/Cookies",
        "/home/dynogator/.config/garlic-hub/config.toml",
        "/home/dynogator/Desktop/gitauthtokendynogator.md",
        "/home/dynogator/.grok/auth.json",
        "/home/dynogator/.env",
        "/home/dynogator/certs/server.pem",
        "/home/dynogator/.netrc",
    ],
)
def test_path_guard_blocks_sensitive_paths(raw: str) -> None:
    assert path_is_sensitive(Path(raw)), f"should block: {raw}"


@pytest.mark.parametrize(
    "raw",
    [
        "/home/dynogator/Desktop/memory/CORE.md",
        "/home/dynogator/Desktop/memory/sessions/2026-DEC-07-16:51_LLM_DEV_WORK.json",
        "/home/dynogator/garlic-llm/src/garlic_hub/app.py",
        "/home/dynogator/garlic-llm/config/default.toml",
        "/home/dynogator/nucbox-voice/voices/nova_warm.wav",
    ],
)
def test_path_guard_allows_normal_paths(raw: str) -> None:
    assert not path_is_sensitive(Path(raw)), f"should allow: {raw}"


# ---------------------------------------------------------------------------
# LAN auth middleware (auth disabled by default; enabled via config token)
# ---------------------------------------------------------------------------

def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> httpx.AsyncClient:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59999")
    app = create_app(config_dir=tmp_path / "cfg")
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


@pytest.mark.asyncio
async def test_hub_open_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _make_client(tmp_path, monkeypatch) as client:
        resp = await client.get("/api/ps4/status")
        assert resp.status_code == 200
        resp = await client.get("/api/sessions")
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_auth_token_enforced_on_api_and_audio_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _make_client(tmp_path, monkeypatch) as client:
        # Arm the token through the public config API (hub starts open).
        arm = await client.put("/api/config", json={"server": {"auth_token": "s3cret-token"}})
        assert arm.status_code == 200

        missing = await client.get("/api/ps4/status")
        assert missing.status_code == 401
        wrong = await client.get("/api/ps4/status", headers={"X-Garlic-Token": "nope"})
        assert wrong.status_code == 401
        q_wrong = await client.get("/api/ps4/status?token=nope")
        assert q_wrong.status_code == 401

        via_header = await client.get("/api/ps4/status", headers={"X-Garlic-Token": "s3cret-token"})
        assert via_header.status_code == 200
        via_query = await client.get("/api/ps4/status?token=s3cret-token")
        assert via_query.status_code == 200
        audio = await client.get("/v1/audio/voices", headers={"X-Garlic-Token": "s3cret-token"})
        assert audio.status_code == 200


@pytest.mark.asyncio
async def test_auth_token_leaves_shell_health_and_static_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _make_client(tmp_path, monkeypatch) as client:
        await client.put("/api/config", json={"server": {"auth_token": "s3cret-token"}})

        # PWA shell + static assets must stay reachable so the UI can boot and prompt.
        assert (await client.get("/")).status_code == 200
        static_resp = await client.get("/static/app.js")
        assert static_resp.status_code == 200

        # Health probes (install.sh, doctor) stay open.
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_auth_token_can_be_cleared_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _make_client(tmp_path, monkeypatch) as client:
        await client.put("/api/config", json={"server": {"auth_token": "s3cret-token"}})
        assert (await client.get("/api/ps4/status")).status_code == 401

        # Clearing requires presenting the current token (only token holders reconfigure).
        cleared = await client.put(
            "/api/config",
            json={"server": {"auth_token": ""}},
            headers={"X-Garlic-Token": "s3cret-token"},
        )
        assert cleared.status_code == 200
        assert (await client.get("/api/ps4/status")).status_code == 200
