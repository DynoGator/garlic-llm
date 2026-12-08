"""
Gate 2 Tests: Strict Session Autosave (YYYY-MON-DD-HH:MM_THREE_WORD_DESC),
Colon (%3A) URL-Encoding Roundtrips, Legacy Thread Import, and SQLite FTS5 RAG.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest

from garlic_hub.app import create_app
from garlic_hub.sessions import THREAD_ID_RE, build_strict_thread_id, is_valid_thread_id


def test_strict_thread_id_format(tmp_path: Path) -> None:
    dt = datetime(2026, 12, 7, 16, 51)
    tid = build_strict_thread_id("Help me debug Vulkan shader pipeline!", sessions_dir=tmp_path, dt=dt)
    assert tid == "2026-DEC-07-16:51_DEBUG_VULKAN_SHADER"
    assert is_valid_thread_id(tid)
    assert THREAD_ID_RE.match(tid)


@pytest.mark.asyncio
async def test_colon_encoded_session_crud_and_fts5_rag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm_home = tmp_path / "memory"
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("GARLIC_LLM_HOME", str(llm_home))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59999")

    app = create_app(config_dir=cfg_dir)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Create autosaved session
        create_resp = await client.post(
            "/api/sessions",
            json={
                "messages": [
                    {"role": "user", "content": "Optimize SPIRV matrix multiplication kernel"},
                    {"role": "assistant", "content": "Use subgroup shuffle reductions.", "model": "Mock-Model-A"},
                ]
            },
        )
        assert create_resp.status_code == 200
        session = create_resp.json()["session"]
        tid = session["id"]
        assert is_valid_thread_id(tid)
        assert ":" in tid
        assert (llm_home / "sessions" / f"{tid}.json").is_file()
        assert (llm_home / "sessions" / f"{tid}.md").is_file()

        # 2. Fetch via %3A URL-encoded colon path
        encoded_tid = quote(tid, safe="")
        assert "%3A" in encoded_tid
        get_resp = await client.get(f"/api/sessions/{encoded_tid}")
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == tid

        md_resp = await client.get(f"/api/sessions/{encoded_tid}/export.md")
        assert md_resp.status_code == 200
        assert "tags: session" in md_resp.text

        # 3. Trigger FTS5 ingest & verify session + custom note are searchable via BM25
        note_resp = await client.post(
            "/api/memory/add",
            json={
                "text": "Leo Bodnar GPSDO outputs 10MHz reference clock to LibreSDR.",
                "category": "technical_docs",
                "tags": "sdr, gpsdo",
            },
        )
        assert note_resp.status_code == 200

        s1 = await client.get("/api/memory/search", params={"q": "subgroup shuffle"})
        assert s1.status_code == 200
        assert s1.json()["count"] >= 1
        assert any("sessions/" in r["source"] for r in s1.json()["results"])

        s2 = await client.get("/api/memory/search", params={"q": "Bodnar GPSDO"})
        assert s2.status_code == 200
        assert s2.json()["count"] >= 1

        # 4. Rename session (updates 3-word suffix while preserving timestamp prefix)
        ren_resp = await client.put(
            f"/api/sessions/{encoded_tid}/rename",
            json={"title": "VULKAN MATRIX KERNEL"},
        )
        assert ren_resp.status_code == 200
        new_tid = ren_resp.json()["session"]["id"]
        assert new_tid.endswith("_VULKAN_MATRIX_KERNEL")
        assert is_valid_thread_id(new_tid)

        # 5. Delete renamed session
        del_resp = await client.delete(f"/api/sessions/{quote(new_tid, safe='')}")
        assert del_resp.status_code == 200
        assert not (llm_home / "sessions" / f"{new_tid}.json").exists()


def test_non_destructive_legacy_thread_import(tmp_path: Path) -> None:
    from garlic_hub.sessions import SessionManager

    legacy_dir = tmp_path / "legacy_threads"
    legacy_dir.mkdir()
    sample = {
        "id": "thr_1776000001",
        "title": "Legacy PS4 Shader Benchmark",
        "updated_at": 1776000001.0,
        "messages": [
            {"role": "user", "content": "Benchmark PS4 tok/s"},
            {"role": "assistant", "content": "Achieved 14.2 tok/s"},
        ],
    }
    (legacy_dir / "thr_1776000001.json").write_text(json.dumps(sample), encoding="utf-8")

    sm = SessionManager(sessions_dir=tmp_path / "sessions")
    count1 = sm.import_legacy_threads(legacy_dir)
    count2 = sm.import_legacy_threads(legacy_dir)  # Idempotent second run
    assert count1 == 1
    assert count2 == 0
    assert (legacy_dir / "thr_1776000001.json").is_file()  # Original untouched
    listed = sm.list_sessions()
    assert len(listed) == 1
    assert is_valid_thread_id(listed[0]["id"])
