"""
Garlic LLM Host Control Plane — FastAPI Application & Model-Agnostic SSE Router.
Connects to any model running on the PS4 Pro's OpenAI-compatible inference engine,
orchestrating local SQLite FTS5 RAG, strict per-turn session autosave, live /proc
telemetry, Playwright webpage interaction, zero-key web LLM escalation, and AGY CLI.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from platform_adapters import detect_platform, get_accelerator

from . import __version__
from .agy_bridge import AgyBridge
from .browser_escalation import BrowserEscalationService
from .budget import (
    TRUNCATED_TOOL_CALL_NOTICE,
    ReasoningStreamParser,
    RepetitionWatchdog,
    ToolCallStreamFilter,
    build_json_fallback_tool_prompt,
    cap_tool_output,
    estimate_units,
    extract_json_tool_calls,
    extract_qwen_xml_tool_calls,
    trim_conversation_to_budget,
)
from .config import ConfigManager, expand_path
from .context_refresh import (
    CONTINUATION_FRAMING,
    AntiThrashGuard,
    ContextGovernor,
    attach_delta_to_latest_user,
    forced_refresh_command,
    nudge_latest_user,
    split_turns,
    strip_refresh_command,
)
from .distributed_compute import (
    DEFAULT_DISTRIBUTED_VOICE,
    DISTRIBUTED_VOICE_CATALOG,
    DistributedComputeFabric,
    is_distributed_voice,
)
from .edge_node import probe_pi5_edge
from .lan_fleet import endpoint_map, exec_device, pi5_action, probe_fleet, public_fleet
from .lifecycle import LifecycleService
from .memory_rag import MemoryRAGService
from .model_catalog import ModelCatalogService
from .ps4_adapter import PS4Adapter
from .radio_platform import probe_radio_platform
from .sessions import SessionManager, is_valid_thread_id
from .speech_compat import coerce_speech_payload
from .telemetry import TelemetryManager
from .tools import ALLOWED_TOOL_NAMES, OPENAI_TOOLS_SCHEMA, ToolDispatcher
from .working_memory import WorkingMemoryConfig, WorkingMemoryService

STATIC_DIR = Path(__file__).resolve().parent / "static"
REF_SESSION_RE = re.compile(r"\[Ref Session:\s*([A-Za-z0-9_:\-]+)\]")
log = logging.getLogger(__name__)


class _StatusPollAccessFilter(logging.Filter):
    """Silence the UI's 12s lightweight status poll so the access log stays actionable."""

    def filter(self, record: logging.LogRecord) -> bool:
        return '"GET /api/ps4/status' not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_StatusPollAccessFilter())

# Two tool batches are enough to gather evidence. The next model call must answer.
MAX_TOOL_ROUNDS = 2
FINDINGS_FALLBACK_PREFIX = "Findings collected from the tool results in this turn:"
ANSWER_ROUND_INSTRUCTION = (
    "Tool use is closed for this turn. Answer the user's latest message directly using the tool "
    "results already in the conversation. Do not emit tool calls, XML tags, or further commands."
)
FINDINGS_ROUND_INSTRUCTION = (
    "Tool use is closed for this turn. Write the findings report now from the tool results already "
    "in the conversation. Be specific. Do not emit tool calls, XML tags, or further diagnostic commands."
)
DIAGNOSTIC_TOOL_RULE_SUFFIX = (
    "\n\n## DIAGNOSTIC TOOL RULES\n"
    "After at most one diagnostic tool batch, stop calling tools and write the findings. "
    "A request to check or report is read-only: do not change files."
)
CHAT_MODES = ("chat", "forge_code")
FORGE_MODE_PREFIXES = ("/forge", "forge mode")
FORGE_CODE_SYSTEM_SUFFIX = (
    "\n\n## FORGE-CODE MODE (STRICT)\n"
    "- Zero conversational filler, greetings, or explanations.\n"
    "- Prefer `write_file` and `read_file` over `run_shell` heredocs.\n"
    "- Verify code/commands before reporting.\n"
    "- Final reply must be ONLY one of: `Task complete.` + brief usage command, "
    "or `Not feasible: <reason>. Alternative: <option>?`"
)


def resolve_chat_mode(body: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """Resolve 'chat' vs 'forge_code'.

    Explicit body['mode'] == 'forge_code' always engages forge mode. An explicit
    'chat' selection lets the operator leave forge mode on later turns while still
    honoring a fresh '/forge ...' or voice 'forge mode ...' command on the latest
    user message. Clients that omit 'mode' (or pass 'auto') get sticky forge mode
    across the session history.
    """
    explicit = str(body.get("mode") or "").strip().lower()
    if explicit == "forge_code":
        return "forge_code"
    user_texts = [
        str(m.get("content") or "").lstrip().lower()
        for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    if user_texts and user_texts[-1].startswith(FORGE_MODE_PREFIXES):
        return "forge_code"
    if explicit not in CHAT_MODES and any(t.startswith(FORGE_MODE_PREFIXES) for t in user_texts):
        return "forge_code"
    return "chat"


def _append_unprefixed_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    """Attach a one-turn instruction to the latest non-system message.

    The PS4 KV cache reuses a request only when the leading tokens match exactly.
    Round-specific text stays off the system message and the tool schema.
    """
    if not instruction:
        return messages
    copied = [dict(m) for m in messages]
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "system":
            continue
        content = copied[idx].get("content")
        if isinstance(content, str):
            copied[idx]["content"] = f"{content}\n\n{instruction}" if content else instruction
            return copied
    copied.append({"role": "user", "content": instruction})
    return copied


def _assistant_prose_is_thin(text: str) -> bool:
    body = (text or "").replace(TRUNCATED_TOOL_CALL_NOTICE, "").strip()
    return body == ""


def findings_from_tool_results(messages: list[dict[str, Any]], error: str | None = None) -> str:
    """Specific report used when tool results exist and the model never wrote one."""
    lines = [FINDINGS_FALLBACK_PREFIX]
    if error:
        lines.append(f"The model did not finish a report ({error}).")
    count = 0
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "")
        name = ""
        body = ""
        if role == "tool":
            name = str(msg.get("name") or "tool")
            body = content.strip() or "(no output)"
        elif role == "user" and content.startswith("[Tool Output for "):
            head, _, rest = content.partition("\n")
            name = head.removeprefix("[Tool Output for ").split("]", 1)[0].strip() or "tool"
            body = (rest or "").strip() or "(no output)"
        else:
            continue
        count += 1
        clip = body[:700]
        if len(body) > 700:
            clip = clip.rstrip() + "\n…(trimmed)"
        lines.append(f"\n### {count}. {name}\n{clip}")
    if count == 0:
        lines.append("(no tool output was captured)")
    return "\n".join(lines)


def _sse_pack(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def next_upstream_line(line_iter: Any, request: Request, poll_s: float = 0.25) -> str | None:
    """Next line from the model stream, or None when the browser has disconnected.

    The in-flight read is left running across disconnect polls so a slow first token
    is not cancelled. A disconnect cancels that read so the inference lock can drop.
    """
    pending: asyncio.Task[str] = asyncio.ensure_future(line_iter.__anext__())
    try:
        while True:
            if await request.is_disconnected():
                return None
            done, _pending = await asyncio.wait({pending}, timeout=poll_s)
            if pending in done:
                return pending.result()
    finally:
        if not pending.done():
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass


def create_app(config_dir: Path | None = None) -> FastAPI:
    cfg = ConfigManager(config_dir=config_dir)
    ui_prefs = cfg.load_ui_prefs()
    telemetry_default = bool(ui_prefs.get("telemetry_enabled", cfg.data["telemetry"].get("enabled_by_default", True)))

    telemetry = TelemetryManager(
        enabled=telemetry_default,
        poll_ms=int(cfg.data["telemetry"].get("proc_poll_ms", 750)),
        max_jobs=int(cfg.data["telemetry"].get("max_jobs", 150)),
        max_logs=int(cfg.data["telemetry"].get("max_log_lines", 400)),
    )
    memory = MemoryRAGService(cfg=cfg, telemetry=telemetry)
    sessions = SessionManager(sessions_dir=cfg.sessions_dir, on_index_trigger=lambda: memory.ingest_sync())
    ps4 = PS4Adapter(cfg=cfg, telemetry=telemetry)
    catalog = ModelCatalogService(cfg=cfg, telemetry=telemetry, ps4=ps4)
    browser = BrowserEscalationService(cfg=cfg, telemetry=telemetry)
    agy = AgyBridge(cfg=cfg, telemetry=telemetry)
    tools = ToolDispatcher(cfg=cfg, telemetry=telemetry, memory=memory, browser=browser, agy=agy)
    lifecycle = LifecycleService(cfg=cfg, telemetry=telemetry, ps4=ps4, memory=memory)

    # 3-Tier Working Memory engine (L1 state vector / L2 FTS5 / L3 rag.db promotion)
    # + dual-watermark context governor & anti-thrash guard (KV-cache-locked 3-zone prompt layout).
    wm_cfg = WorkingMemoryConfig.from_config_data(cfg.data, cfg.llm_home)
    working_memory = WorkingMemoryService(wm_cfg)
    working_memory.open()
    governor = ContextGovernor(working_memory)
    anti_thrash = AntiThrashGuard(wm_cfg.anti_thrash_reasoning_budget)

    def _wm_cursor_provider(session_id: str) -> str | None:
        rec = working_memory.db.latest_epoch_record(session_id) if working_memory.db else None
        if rec:
            vec = str(rec.get("vector_text") or "")
            m = re.search(r"\[NEXT_STEP_CURSOR\]\n([^\n]+)", vec)
            if m:
                return m.group(1).strip()[:160]
        return None

    anti_thrash.wm_cursor_provider = _wm_cursor_provider
    compute_fabric = DistributedComputeFabric.from_config(cfg)
    voice_http: dict[str, httpx.AsyncClient | None] = {"client": None, "loop": None}

    def _get_voice_client() -> httpx.AsyncClient:
        cur_loop = asyncio.get_running_loop()
        client = voice_http["client"]
        if client is None or client.is_closed or voice_http["loop"] is not cur_loop:
            timeout_s = float(cfg.data.get("voice", {}).get("request_timeout_sec", 240.0))
            client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=12, max_keepalive_connections=6, keepalive_expiry=30.0),
                timeout=httpx.Timeout(timeout_s, connect=3.0),
            )
            voice_http["client"] = client
            voice_http["loop"] = cur_loop
        return client

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Non-destructive migration of legacy thr_*.json sessions if running against default user home
        legacy_threads = expand_path("~/garlic-llm-tools/nukbox-hub/threads")
        if config_dir is None and legacy_threads.is_dir():
            try:
                sessions.import_legacy_threads(legacy_threads)
            except Exception:
                pass
        try:
            await memory.ingest_async()
        except Exception:
            pass
        await ps4.probe(force=True, emit_swap_job=True)
        ps4.start_background_monitor()
        catalog.start_background_watcher()
        compute_fabric.start_background_maintenance()
        try:
            yield
        finally:
            catalog.stop_background_watcher()
            await compute_fabric.close()
            await ps4.aclose()
            working_memory.close()
            if voice_http["client"] and not voice_http["client"].is_closed:
                await voice_http["client"].aclose()

    app = FastAPI(
        title="Garlic LLM Control Plane",
        version=__version__,
        lifespan=lifespan,
    )

    app.state.cfg = cfg
    app.state.telemetry = telemetry
    app.state.memory = memory
    app.state.sessions = sessions
    app.state.ps4 = ps4
    app.state.catalog = catalog
    app.state.browser = browser
    app.state.agy = agy
    app.state.tools = tools
    app.state.lifecycle = lifecycle
    app.state.working_memory = working_memory
    app.state.context_governor = governor
    app.state.compute_fabric = compute_fabric

    # ------------------------------------------------------------------
    # Optional shared LAN auth token (empty = open hub). Protects every
    # /api/* and /v1/audio/* route; static UI assets & /api/health stay open
    # so the PWA shell and health probes (install.sh, doctor) still work.
    # ------------------------------------------------------------------
    def _configured_auth_token() -> str:
        return str(cfg.data.get("server", {}).get("auth_token") or "").strip()

    @app.middleware("http")
    async def lan_token_guard(request: Request, call_next: Any) -> Response:
        token = _configured_auth_token()
        if not token or request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path
        if path in ("/", "/manifest.json", "/api/health") or path.startswith("/static"):
            return await call_next(request)
        presented = (request.headers.get("x-garlic-token") or request.query_params.get("token") or "").strip()
        if presented and presented == token:
            return await call_next(request)
        return JSONResponse(
            status_code=401,
            content={"detail": "LAN auth token required. Pass the X-Garlic-Token header or ?token= query param."},
        )

    raw_origins = cfg.data.get("server", {}).get("cors_origins", ["*"])
    if isinstance(raw_origins, str):
        cors_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    elif isinstance(raw_origins, list):
        cors_origins = [str(o).strip() for o in raw_origins if str(o).strip()] or ["*"]
    else:
        cors_origins = ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Voice-Engine", "X-Voice-Id", "X-Voice-Language", "X-Synthesis-Ms"],
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # PWA Frontend Routes
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def index_page() -> Response:
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>Garlic LLM Control Plane</h1><p>Static UI missing.</p>", status_code=200)
        return FileResponse(idx, media_type="text/html")

    @app.get("/manifest.json")
    async def pwa_manifest() -> FileResponse:
        mf = STATIC_DIR / "manifest.json"
        if not mf.is_file():
            raise HTTPException(status_code=404, detail="manifest.json not found")
        return FileResponse(mf, media_type="application/manifest+json")

    # ------------------------------------------------------------------
    # Health, Platform, Configuration & UI Theme Preferences
    # ------------------------------------------------------------------
    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        wm_health = working_memory.health()
        wm_health["last_cache_hit_ratio"] = round(
            ps4.last_cached_tokens / max(1, ps4.last_prompt_tokens), 4
        )
        return {
            "status": "ok",
            "version": __version__,
            "ps4": ps4.status_dict(),
            "telemetry_enabled": telemetry.enabled,
            "running_jobs": telemetry.running_count,
            "working_memory": wm_health,
            "edge": {"pi5": probe_pi5_edge(cfg.data)},
        }

    @app.get("/api/platform")
    async def api_platform() -> dict[str, Any]:
        caps = detect_platform()
        accel = get_accelerator()
        return {
            "capabilities": caps.to_dict(),
            "accelerator": accel.status(),
            "host_arch": cfg.host_arch,
            "voice_backend_mode": cfg.voice_backend_mode,
            "voice_cpu_threads": cfg.voice_cpu_threads,
            "edge": {"pi5": probe_pi5_edge(cfg.data)},
        }

    async def _fetch_voice_health() -> dict[str, Any]:
        if cfg.voice_backend_mode == "off":
            return {"online": False, "disabled": True, "url": cfg.voice_root_url, "error": "voice_backend_mode=off"}
        target = f"{cfg.voice_root_url}/health"
        try:
            client = _get_voice_client()
            resp = await client.get(target, timeout=httpx.Timeout(2.5, connect=1.2))
            if resp.status_code == 200:
                payload = resp.json() if resp.content else {}
                return {"online": True, "url": cfg.voice_root_url, **payload}
            return {"online": False, "url": cfg.voice_root_url, "error": f"HTTP {resp.status_code}"}
        except Exception as exc:
            return {"online": False, "url": cfg.voice_root_url, "error": str(exc)}

    @app.get("/api/mobile/bootstrap")
    async def api_mobile_bootstrap() -> dict[str, Any]:
        """Single lightweight handshake for native mobile clients (model, modes, voice & endpoints)."""
        ps4_state = await ps4.probe(force=False, emit_swap_job=False)
        voice_mode = cfg.voice_backend_mode
        default_voice = str(cfg.data.get("voice", {}).get("default_voice", "piper:auto_bilingual"))
        if voice_mode == "off":
            voice_info: dict[str, Any] = {
                "enabled": False,
                "online": False,
                "ready": False,
                "mode": "off",
                "default_voice": default_voice,
                "tts_engines": {},
            }
        else:
            vh = await _fetch_voice_health()
            voice_info = {
                "enabled": True,
                "online": bool(vh.get("online")),
                "ready": bool(vh.get("ready", vh.get("online", False))),
                "mode": voice_mode,
                "stt_model": vh.get("stt_model"),
                "tts_engines": vh.get("tts_engines") or {},
                "default_voice": default_voice,
                "buffer_threshold_pct": vh.get(
                    "buffer_threshold_pct", cfg.data.get("voice", {}).get("buffer_threshold_pct", 75)
                ),
                "error": vh.get("error"),
            }
        caps = detect_platform()
        return {
            "ok": True,
            "hub": {
                "name": "garlic-llm-control-plane",
                "version": __version__,
                "api_version": "1",
                "auth_required": bool(_configured_auth_token()),
                "auth_header": "X-Garlic-Token",
            },
            "platform": {
                "host_arch": cfg.host_arch,
                "distro": caps.distro,
                "is_raspberry_pi": caps.is_raspberry_pi,
                "voice_backend_mode": voice_mode,
                "voice_cpu_threads": cfg.voice_cpu_threads,
                "accelerator": caps.accelerator,
            },
            "ps4": {
                "online": ps4_state["online"],
                "busy": ps4_state["busy"],
                "host": ps4_state["host"],
                "port": ps4_state["port"],
                "base_url": ps4_state["base_url"],
                "active_model_id": ps4_state["active_model_id"],
                "standby_models": ps4_state["standby_models"],
                "switching_to": ps4_state["switching_to"],
                "switch_eta_sec": ps4_state["switch_eta_sec"],
                "context_length": ps4_state["context_length"],
                "max_context_budget": ps4_state["max_context_budget"],
                "tool_calling_mode": ps4_state["tool_calling_mode"],
                "last_tps": ps4_state["last_tps"],
                "last_cached_tokens": ps4_state["last_cached_tokens"],
                "last_error": ps4_state["last_error"],
            },
            "modes": [
                {
                    "id": "chat",
                    "label": "Chat",
                    "temperature": float(ps4.active_profile.get("temperature", 0.6)),
                    "top_p": float(ps4.active_profile.get("top_p", 0.95)),
                },
                {"id": "forge_code", "label": "FORGE-CODE", "temperature": 0.15, "top_p": 0.85},
            ],
            "active_mode": "chat",
            "voice": voice_info,
            "endpoints": {
                "health": "/api/health",
                "bootstrap": "/api/mobile/bootstrap",
                "chat_stream": "/api/chat/stream",
                "models": "/api/models",
                "sessions": "/api/sessions",
                "memory_search": "/api/memory/search",
                "voice_health": "/api/voice/health",
                "voices": "/v1/audio/voices",
                "stt": "/v1/audio/transcriptions",
                "tts": "/v1/audio/speech",
                "telemetry_stream": "/api/telemetry/stream",
                "edge_pi5": "/api/edge/pi5",
            },
            "edge": {"pi5": probe_pi5_edge(cfg.data)},
            "lan": endpoint_map(cfg.data),
        }

    @app.get("/api/lan/fleet")
    async def api_lan_fleet(refresh: bool = Query(default=False)) -> dict[str, Any]:
        """Live readings from the travel-router LAN. No placeholder devices."""
        payload = await asyncio.to_thread(probe_fleet, cfg, refresh=refresh)
        return public_fleet(payload)

    @app.post("/api/lan/pi5/action")
    async def api_lan_pi5_action(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        return await asyncio.to_thread(pi5_action, cfg, body)

    @app.post("/api/lan/exec")
    async def api_lan_exec(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        return await asyncio.to_thread(exec_device, cfg, body)

    @app.get("/api/radio/platform")
    async def api_radio_platform(host: str = Query(default="both")) -> dict[str, Any]:
        """Live radio and Picto-Sight feature probe. Does not tune, scan, or transmit."""
        if host not in {"local", "pi5", "nucbox", "both"}:
            raise HTTPException(status_code=400, detail="host must be local, pi5, nucbox, or both")
        payload = await asyncio.to_thread(probe_radio_platform, cfg, host)
        return public_fleet(payload)

    @app.get("/api/edge/pi5")
    async def api_edge_pi5() -> dict[str, Any]:
        """Read-only status for the Pi 5 Hailo-8 + HackRF deck on the travel LAN."""
        return probe_pi5_edge(cfg.data)

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return {
            "config": cfg.data,
            "models": cfg.models_cfg,
            "ps4_status": ps4.status_dict(),
            "agy": agy.status(),
        }

    @app.put("/api/config")
    async def api_update_config(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")

        ps4_patch = body.get("ps4")
        if isinstance(ps4_patch, dict):
            host = str(ps4_patch.get("host", cfg.ps4_host)).strip()
            port = int(ps4_patch.get("port", cfg.ps4_port))
            cfg.update_ps4_endpoint(host, port)
            if "poll_interval_sec" in ps4_patch:
                cfg.data["ps4"]["poll_interval_sec"] = max(2.5, float(ps4_patch["poll_interval_sec"]))
                cfg.save_config()

        paths_patch = body.get("paths")
        if isinstance(paths_patch, dict) and paths_patch.get("llm_home"):
            cfg.data["paths"]["llm_home"] = str(paths_patch["llm_home"]).strip()
            cfg.save_config()
            sessions.sessions_dir = cfg.sessions_dir
            memory.ensure_initialized()

        agy_patch = body.get("agy")
        if isinstance(agy_patch, dict):
            for k in ("default_mode", "workspace", "summary_word_cap", "timeout_sec"):
                if k in agy_patch:
                    cfg.data["agy"][k] = agy_patch[k]
            cfg.save_config()

        browser_patch = body.get("browser")
        if isinstance(browser_patch, dict):
            for k in ("headless_for_tools", "cdp_url", "navigation_timeout_ms"):
                if k in browser_patch:
                    cfg.data["browser"][k] = browser_patch[k]
            cfg.save_config()

        server_patch = body.get("server")
        if isinstance(server_patch, dict) and "auth_token" in server_patch:
            cfg.data.setdefault("server", {})["auth_token"] = str(server_patch["auth_token"]).strip()
            cfg.save_config()

        new_ps4 = await ps4.probe(force=True, emit_swap_job=True)
        return {"ok": True, "config": cfg.data, "ps4_status": new_ps4}

    @app.get("/api/ui-prefs")
    async def api_get_ui_prefs() -> dict[str, Any]:
        prefs = cfg.load_ui_prefs()
        prefs["telemetry_enabled"] = telemetry.enabled
        return prefs

    @app.put("/api/ui-prefs")
    async def api_put_ui_prefs(request: Request) -> dict[str, Any]:
        patch = await request.json()
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        if "telemetry_enabled" in patch:
            telemetry.set_enabled(bool(patch["telemetry_enabled"]))
        saved = cfg.save_ui_prefs(patch)
        saved["telemetry_enabled"] = telemetry.enabled
        return saved

    @app.post("/api/ui-prefs/reset")
    async def api_reset_ui_prefs() -> dict[str, Any]:
        prefs = cfg.reset_ui_prefs()
        telemetry.set_enabled(bool(prefs.get("telemetry_enabled", True)))
        return prefs

    # ------------------------------------------------------------------
    # Model-Agnostic PS4 Pro Status, Resync & Per-Model Profile Controls
    # ------------------------------------------------------------------
    @app.get("/api/ps4/status")
    async def api_ps4_status() -> dict[str, Any]:
        return ps4.status_dict()

    @app.get("/api/models")
    async def api_models() -> dict[str, Any]:
        """Mobile-friendly OpenAI-style model list from the live PS4 adapter (no PS4 restart required)."""
        st = ps4.status_dict()
        active_id = st["active_model_id"]
        items: list[dict[str, Any]] = []
        for m in st["available_models"]:
            if isinstance(m, dict) and m.get("id"):
                items.append({**m, "loaded": str(m.get("id")) == active_id})
        if not items and st["online"] and active_id != "disconnected":
            items.append({"id": active_id, "object": "model", "context_length": st["context_length"], "loaded": True})
        return {
            "object": "list",
            "online": st["online"],
            "active_model_id": active_id,
            "switching_to": st["switching_to"],
            "standby_models": st["standby_models"],
            "data": items,
        }

    @app.post("/api/ps4/resync")
    async def api_ps4_resync() -> dict[str, Any]:
        return await ps4.probe(force=True, emit_swap_job=True)

    @app.put("/api/ps4/profile")
    async def api_ps4_update_profile(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        model_id = str(body.get("model_id") or ps4.active_model_id).strip()
        if not model_id or model_id == "disconnected":
            raise HTTPException(status_code=400, detail="No active PS4 model ID to update.")
        updated_prof = cfg.update_model_profile(model_id, body)
        if model_id == ps4.active_model_id:
            ps4.active_profile = updated_prof
        return {"ok": True, "model_id": model_id, "profile": updated_prof, "ps4": ps4.status_dict()}

    @app.get("/api/ps4/catalog")
    async def api_ps4_catalog(probe_ftp: bool = Query(default=True)) -> dict[str, Any]:
        return await catalog.get_catalog(probe_ftp=probe_ftp)

    @app.post("/api/ps4/switch")
    async def api_ps4_switch_model(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        target_model = str(body.get("model") or body.get("target_model") or "").strip()
        if not target_model:
            raise HTTPException(status_code=400, detail="Missing 'model'")
        return await ps4.request_model_switch(target_model)

    @app.post("/api/ps4/sync-ftp")
    async def api_ps4_sync_ftp(request: Request) -> dict[str, Any]:
        body = {}
        try:
            body = await request.json()
        except Exception:
            body = {}
        upload_pkgs = bool((body or {}).get("upload_pkgs", True))
        return await catalog.sync_staged_to_ps4_ftp(upload_pkgs=upload_pkgs)

    # ------------------------------------------------------------------
    # Per-Turn Session Autosave & History Management (Colon-Safe IDs)
    # ------------------------------------------------------------------
    @app.get("/api/sessions")
    async def api_list_sessions(q: str = Query(default="")) -> dict[str, Any]:
        return {"sessions": sessions.list_sessions(query=q)}

    @app.post("/api/sessions")
    async def api_save_session(request: Request) -> dict[str, Any]:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        raw_tid = body.get("id") or body.get("thread_id")
        tid = unquote(str(raw_tid)) if raw_tid else None
        doc = sessions.save_session(
            messages=body.get("messages") or [],
            thread_id=tid,
            title=body.get("title"),
            active_model_id=body.get("active_model_id") or ps4.active_model_id,
            metadata=body.get("metadata"),
        )
        return {"ok": True, "session": doc}

    # ------------------------------------------------------------------
    # Working Memory & Auto-Context Refresh API (L1 state vector / governor).
    # Registered BEFORE /api/sessions/{thread_id:path} so the greedy path
    # parameter cannot swallow the /memory, /compact and /refresh-context suffixes.
    # ------------------------------------------------------------------
    def _session_wm_payload(session_id: str) -> dict[str, Any]:
        if not working_memory.enabled or working_memory.db is None:
            return {"ok": False, "error": "working memory disabled or unavailable"}
        wm_budget = governor.watermarks(int(ps4.active_profile.get("max_context_budget", 0) or 0))
        epoch_rec = working_memory.db.latest_epoch_record(session_id)
        return {
            "ok": True,
            "session_id": session_id,
            "epoch": working_memory.db.current_epoch(session_id),
            "vector_text": (epoch_rec or {}).get("vector_text") or working_memory.render_zone1(session_id),
            "checkpoint_path": (epoch_rec or {}).get("checkpoint_path"),
            "facts_count": working_memory.db.facts_count(session_id),
            "episodes": working_memory.db.stats(session_id).get("episodes", 0),
            "anchored_turns": working_memory.anchored_turns(session_id),
            "turn_index": working_memory.turn_counter.get(session_id, 0),
            "token_pressure": {
                "effective_budget": wm_budget.effective_budget,
                "soft": wm_budget.soft,
                "hard": wm_budget.hard,
                "last_prompt_tokens": ps4.last_prompt_tokens,
                "last_cached_tokens": ps4.last_cached_tokens,
                "kv_efficiency": round(ps4.last_cached_tokens / max(1, ps4.last_prompt_tokens), 4),
            },
        }

    @app.get("/api/sessions/{session_id:path}/memory")
    async def api_session_memory(session_id: str) -> dict[str, Any]:
        return _session_wm_payload(unquote(session_id))

    @app.post("/api/sessions/{session_id:path}/compact")
    async def api_session_compact(request: Request, session_id: str) -> dict[str, Any]:
        sid = unquote(session_id)
        if not working_memory.enabled:
            return {"ok": False, "error": "working memory disabled"}
        body = await request.json() if (request.headers.get("content-length") or "0") not in ("", "0") else {}
        saved_doc = sessions.get_session(sid) if is_valid_thread_id(sid) else None
        msgs = list((body or {}).get("messages") or (saved_doc or {}).get("messages") or [])
        before_tokens = estimate_units(msgs)
        digested = 0
        compacted_msgs = msgs
        if msgs:
            compacted_msgs, digested = governor.soft_compact(sid, msgs, compact_old_prose=True)
            if saved_doc is not None and digested > 0:
                sessions.save_session(
                    messages=compacted_msgs,
                    thread_id=sid,
                    title=saved_doc.get("title"),
                    active_model_id=saved_doc.get("active_model_id") or ps4.active_model_id,
                )
        after_tokens = estimate_units(compacted_msgs)
        facts_count = working_memory.db.facts_count(sid) if working_memory.db else 0
        return {
            "ok": True,
            "session_id": sid,
            "digested_blocks": digested,
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "facts_count": facts_count,
            "epoch": working_memory.db.current_epoch(sid) if working_memory.db else 1,
            "mode": "soft_compact",
        }

    async def _lan_stage_b_summarizer(stage_a_text: str) -> dict[str, Any] | None:
        """Offload optional Stage B semantic state-vector refinement to the Distributed
        Compute Fabric (e.g. Raspberry Pi 5 local Ollama worker) — NEVER to the single-slot
        PS4 inference engine, preserving the PS4's Zone 0 KV prefix cache."""
        fabric = getattr(app.state, "compute_fabric", None)
        if fabric is None:
            return None
        try:
            res = await fabric.dispatch(
                "memory.compact_summarize",
                {"state_vector": stage_a_text[-5000:]},
                timeout=4.5,
            )
            if isinstance(res, dict) and res.get("ok") and isinstance(res.get("result"), dict):
                return {"ok": True, **res["result"]}
        except Exception as exc:
            log.debug("Distributed Stage B summarizer skipped: %s", exc)
        return None

    @app.post("/api/sessions/{session_id:path}/refresh-context")
    async def api_session_refresh_context(request: Request, session_id: str) -> dict[str, Any]:
        sid = unquote(session_id)
        if not working_memory.enabled or working_memory.db is None:
            return {"ok": False, "error": "working memory disabled"}
        body = await request.json() if (request.headers.get("content-length") or "0") not in ("", "0") else {}
        inject_continuation = bool((body or {}).get("inject_continuation", False))
        saved_doc = sessions.get_session(sid) if is_valid_thread_id(sid) else None
        raw_msgs = list((body or {}).get("messages") or (saved_doc or {}).get("messages") or [])
        objective = (
            str((body or {}).get("objective") or (saved_doc or {}).get("title") or "").strip() or None
        )
        if raw_msgs:
            compacted_msgs, digested = governor.soft_compact(sid, raw_msgs, compact_old_prose=False)
            if saved_doc is not None and digested > 0:
                sessions.save_session(
                    messages=compacted_msgs,
                    thread_id=sid,
                    title=saved_doc.get("title"),
                    active_model_id=saved_doc.get("active_model_id") or ps4.active_model_id,
                )
            raw_msgs = compacted_msgs
        ps4_state = await ps4.probe(force=False, emit_swap_job=False)
        roll = await governor.rollover(
            sid,
            raw_msgs,
            objective=objective,
            stage_b_fn=_lan_stage_b_summarizer,
            state_vectors_dir=wm_cfg.state_vectors_dir,
        )
        visible_msgs, _dropped = governor.apply_hot_window(raw_msgs, roll.anchored_turns)
        result = {
            "ok": roll.ok,
            "session_id": sid,
            "epoch": roll.epoch,
            "checkpoint_path": roll.checkpoint_path,
            "token_estimate": roll.token_estimate,
            "window_tokens": estimate_units(visible_msgs),
            "anchored_turns": roll.anchored_turns,
            "facts_count": roll.facts_count,
            "stage_b_used": roll.stage_b_used,
            "inject_continuation": inject_continuation,
            "ps4_online": ps4_state["online"],
        }
        if inject_continuation and roll.ok:
            cursor = roll.next_step_cursor or "continue the pending NEXT_STEP_CURSOR from the State Vector"
            result["continuation"] = {
                "hops": 1,
                "cursor": cursor[:200],
                "max_hops": wm_cfg.max_auto_continue_hops,
                "message": f"Continuation queued: {cursor[:200]}",
            }
        return result

    @app.post("/api/sessions/{session_id:path}/memory/promote")
    async def api_session_memory_promote(session_id: str) -> dict[str, Any]:
        if not working_memory.enabled:
            return {"ok": False, "error": "working memory disabled"}
        return working_memory.promote_to_rag(cfg.llm_home, ingest_fn=memory.ingest_sync, session_id=unquote(session_id))

    @app.get("/api/sessions/{thread_id:path}/export.md", response_class=PlainTextResponse)
    async def api_export_session_md(thread_id: str) -> PlainTextResponse:
        tid = unquote(thread_id)
        md = sessions.get_session_markdown(tid)
        if md is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {tid}")
        return PlainTextResponse(
            content=md,
            headers={"Content-Disposition": f'attachment; filename="{tid}.md"'},
        )

    @app.get("/api/sessions/{thread_id:path}/export.json")
    async def api_export_session_json(thread_id: str) -> dict[str, Any]:
        tid = unquote(thread_id)
        doc = sessions.get_session(tid)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {tid}")
        return doc

    @app.put("/api/sessions/{thread_id:path}/rename")
    async def api_rename_session(thread_id: str, request: Request) -> dict[str, Any]:
        tid = unquote(thread_id)
        body = await request.json()
        new_title = str((body or {}).get("title") or "").strip()
        if not new_title:
            raise HTTPException(status_code=400, detail="Missing 'title'")
        renamed = sessions.rename_session(tid, new_title)
        if renamed is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {tid}")
        return {"ok": True, "old_id": tid, "session": renamed}

    @app.delete("/api/sessions/{thread_id:path}")
    async def api_delete_session(thread_id: str) -> dict[str, Any]:
        tid = unquote(thread_id)
        ok = sessions.delete_session(tid)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Session not found: {tid}")
        return {"ok": True, "deleted": tid}

    @app.get("/api/sessions/{thread_id:path}")
    async def api_get_session(thread_id: str) -> dict[str, Any]:
        tid = unquote(thread_id)
        doc = sessions.get_session(tid)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {tid}")
        return doc

    # ------------------------------------------------------------------
    # Live Agent Operations Telemetry API & SSE Stream
    # ------------------------------------------------------------------
    @app.get("/api/telemetry")
    async def api_telemetry_snapshot(logs: bool = Query(default=True)) -> dict[str, Any]:
        return telemetry.snapshot(include_logs=logs)

    @app.post("/api/telemetry/toggle")
    async def api_telemetry_toggle(request: Request) -> dict[str, Any]:
        body = await request.json()
        enabled = bool((body or {}).get("enabled", not telemetry.enabled))
        snap = telemetry.set_enabled(enabled)
        cfg.save_ui_prefs({"telemetry_enabled": enabled})
        return snap

    @app.post("/api/telemetry/jobs/{job_id}/kill")
    async def api_telemetry_kill(job_id: str) -> dict[str, Any]:
        return await telemetry.kill_job(job_id)

    @app.post("/api/telemetry/clear")
    async def api_telemetry_clear() -> dict[str, Any]:
        removed = telemetry.clear_finished()
        return {"ok": True, "removed": removed, "snapshot": telemetry.snapshot(include_logs=False)}

    @app.get("/api/telemetry/stream")
    async def api_telemetry_stream(request: Request) -> StreamingResponse:
        async def _gen() -> AsyncIterator[str]:
            if not telemetry.enabled:
                yield _sse_pack({"type": "telemetry_paused", "enabled": False})
                return

            q = telemetry.subscribe()
            try:
                yield _sse_pack({"type": "init", "snapshot": telemetry.snapshot(include_logs=True)})
                while telemetry.enabled:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=10.0)
                        if evt is None:
                            break
                        yield _sse_pack(evt)
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                telemetry.unsubscribe(q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Memory (mem.py), Research (fetch_research.py) & GitHub (sync_github.py)
    # ------------------------------------------------------------------
    @app.get("/api/memory/stats")
    async def api_memory_stats() -> dict[str, Any]:
        return memory.stats()

    @app.get("/api/memory/search")
    async def api_memory_search(
        q: str = Query(default=""),
        limit: int = Query(default=6),
        category: str = Query(default=""),
        include_sessions: bool = Query(default=True),
    ) -> dict[str, Any]:
        hits = memory.search(
            query=q,
            limit=max(1, min(25, limit)),
            category=category,
            include_sessions=include_sessions,
        )
        return {"query": q, "count": len(hits), "results": hits}

    @app.post("/api/memory/add")
    async def api_memory_add(request: Request) -> dict[str, Any]:
        body = await request.json()
        text = str((body or {}).get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Note 'text' cannot be empty.")
        return await asyncio.to_thread(
            memory.add_note,
            text,
            str(body.get("category") or "technical_docs"),
            str(body.get("tags") or ""),
        )

    @app.post("/api/memory/ingest")
    async def api_memory_ingest() -> dict[str, Any]:
        job = telemetry.start_job(kind="rag_ingest", title="SQLite FTS5 Incremental Ingest", command="mem.py ingest")
        res = await memory.ingest_async()
        telemetry.finish_job(
            job.job_id,
            status="DONE",
            exit_code=0,
            summary_line=f"Updated {res['updated_files']} file(s), {res['new_chunks']} chunk(s), pruned {res['pruned']}.",
        )
        return {**res, "stats": memory.stats()}

    @app.get("/api/memory/docs")
    async def api_memory_docs(category: str = Query(default="")) -> dict[str, Any]:
        return {"documents": memory.list_documents(category=category)}

    @app.get("/api/memory/doc")
    async def api_memory_read_doc(source: str = Query(...)) -> dict[str, Any]:
        content = memory.read_document(source)
        if content is None:
            raise HTTPException(status_code=404, detail=f"Document not found: {source}")
        return {"source": source, "content": content}

    @app.post("/api/research/fetch")
    async def api_research_fetch(request: Request) -> dict[str, Any]:
        body = await request.json()
        src = str((body or {}).get("source") or "arxiv").strip().lower()
        if src not in ("arxiv", "hn"):
            raise HTTPException(status_code=400, detail="source must be 'arxiv' or 'hn'")
        query = str((body or {}).get("query") or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="query is required")
        return await memory.run_fetch_research(
            source=src,
            query=query,
            category=str(body.get("category") or ("research_breakthroughs" if src == "arxiv" else "current_events")),
            tags=str(body.get("tags") or ""),
            limit=int(body.get("limit") or 5),
        )

    @app.post("/api/research/sync-github")
    async def api_research_sync_github(request: Request) -> dict[str, Any]:
        body = await request.json()
        username = str((body or {}).get("username") or "DynoGator").strip()
        no_forks = bool((body or {}).get("no_forks", False))
        return await memory.run_sync_github(username=username, no_forks=no_forks)

    # ------------------------------------------------------------------
    # Webpage Automation & Frontier Agent Escalation (Kimi/Gemini/Grok + AGY)
    # ------------------------------------------------------------------
    @app.post("/api/web/interact")
    async def api_web_interact(request: Request) -> dict[str, Any]:
        body = await request.json()
        url = str((body or {}).get("url") or "").strip()
        if not url:
            raise HTTPException(status_code=400, detail="url is required")
        return await browser.web_interact(
            url=url,
            action=str(body.get("action") or "extract"),
            selector=str(body.get("selector") or ""),
            value=str(body.get("value") or ""),
            word_cap=min(350, int(body.get("word_cap") or ps4.active_profile.get("tool_word_cap", 350))),
        )

    @app.get("/api/web/screenshots/{filename}")
    async def api_web_screenshot(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = browser.screenshots_dir / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Screenshot not found")
        return FileResponse(target, media_type="image/png")

    @app.get("/api/escalation/providers")
    async def api_escalation_providers() -> dict[str, Any]:
        return {
            "browser": browser.providers_status(),
            "agy": agy.status(),
        }

    @app.post("/api/escalation/login/{provider}")
    async def api_escalation_login(provider: str) -> dict[str, Any]:
        return browser.open_login_window(provider=provider)

    @app.post("/api/escalation/llm")
    async def api_escalation_llm(request: Request) -> dict[str, Any]:
        body = await request.json()
        provider = str((body or {}).get("provider") or "kimi").strip().lower()
        prompt = str((body or {}).get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        return await browser.delegate_llm(
            provider=provider,
            prompt=prompt,
            word_cap=int(body.get("word_cap") or ps4.active_profile.get("tool_word_cap", 450)),
        )

    @app.post("/api/escalation/agy")
    async def api_escalation_agy(request: Request) -> dict[str, Any]:
        body = await request.json()
        task = str((body or {}).get("task") or "").strip()
        if not task:
            raise HTTPException(status_code=400, detail="task is required")
        return await agy.delegate(
            task=task,
            mode=body.get("mode"),
            workspace=body.get("workspace"),
            word_cap=body.get("word_cap"),
        )

    # ------------------------------------------------------------------
    # Server & Diagnostics API
    # ------------------------------------------------------------------
    @app.get("/api/system/status")
    async def api_system_status() -> dict[str, Any]:
        status = lifecycle.status()
        status["edge"] = {"pi5": probe_pi5_edge(cfg.data)}
        return status

    @app.post("/api/system/doctor")
    async def api_system_doctor() -> dict[str, Any]:
        return await lifecycle.run_doctor()

    @app.get("/api/system/logs")
    async def api_system_logs(
        lines: int = Query(default=120),
        unit: str = Query(default="garlic-ps4-hub.service"),
    ) -> dict[str, Any]:
        return lifecycle.read_logs(lines=lines, unit=unit)

    @app.post("/api/system/service/{action}")
    async def api_system_service_action(action: str) -> dict[str, Any]:
        return await lifecycle.control_service(action=action)

    # ------------------------------------------------------------------
    # Distributed Compute Offload Fabric & Multi-Device / Web TTS Router
    # ------------------------------------------------------------------
    @app.get("/api/compute/status")
    async def api_compute_status() -> dict[str, Any]:
        return compute_fabric.status_snapshot()

    @app.post("/api/compute/probe")
    async def api_compute_probe() -> dict[str, Any]:
        return await compute_fabric.probe_nodes()

    @app.post("/api/compute/dispatch")
    async def api_compute_dispatch(request: Request) -> dict[str, Any]:
        body = await request.json()
        task_name = str((body or {}).get("task") or "").strip()
        if not task_name:
            raise HTTPException(status_code=400, detail="'task' is required")
        payload = (body or {}).get("payload") or {}
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="'payload' must be a JSON object")
        timeout_val = (body or {}).get("timeout")
        job = telemetry.start_job(
            kind="distributed_compute",
            title=f"Distributed Compute ({task_name})",
            command=f"dispatch {task_name}",
        )
        res = await compute_fabric.dispatch(
            task_name,
            payload,
            timeout=float(timeout_val) if timeout_val else None,
        )
        telemetry.finish_job(
            job.job_id,
            status="DONE" if res.get("ok") else "FAILED",
            exit_code=0 if res.get("ok") else 1,
            summary_line=f"node={res.get('node_id', 'none')} elapsed={res.get('elapsed_ms', 0)}ms",
        )
        return res

    async def _merged_tts_voices_payload() -> dict[str, Any]:
        local_voices: list[dict[str, Any]] = []
        if cfg.voice_backend_mode != "off":
            try:
                client = _get_voice_client()
                resp = await client.get(f"{cfg.voice_root_url}/v1/audio/voices", timeout=httpx.Timeout(2.0, connect=0.8))
                if resp.status_code == 200:
                    raw = resp.json()
                    if isinstance(raw, dict) and isinstance(raw.get("voices"), list):
                        local_voices = list(raw["voices"])
            except Exception:
                pass
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for v in [*DISTRIBUTED_VOICE_CATALOG, *local_voices]:
            vid = str(v.get("id") or "")
            if vid and vid not in seen:
                seen.add(vid)
                merged.append(v)
        return {
            "ok": True,
            "online": True,
            "default_voice": DEFAULT_DISTRIBUTED_VOICE,
            "voices": merged,
            "compute": compute_fabric.status_snapshot(),
        }

    @app.get("/api/tts/voices")
    async def api_distributed_tts_voices() -> dict[str, Any]:
        return await _merged_tts_voices_payload()

    # ------------------------------------------------------------------
    # Local NucBox Neural Voice Backend Proxy (127.0.0.1:8788 — Parakeet STT + Kokoro/Chatterbox TTS)
    # Zero PS4 Pro overhead; Afterglow remains untouched on :8000.
    # ------------------------------------------------------------------
    @app.get("/api/voice/health")
    async def api_voice_health() -> dict[str, Any]:
        base = await _fetch_voice_health()
        base["distributed_compute"] = compute_fabric.status_snapshot()
        return base

    @app.get("/v1/audio/voices")
    async def api_voice_list(distributed: bool = Query(default=False)) -> Response:
        if distributed:
            return JSONResponse(await _merged_tts_voices_payload())
        if cfg.voice_backend_mode == "off":
            return JSONResponse(
                {
                    "online": False,
                    "default_voice": str(cfg.data.get("voice", {}).get("default_voice", "piper:auto_bilingual")),
                    "voices": [],
                    "error": "Voice backend disabled (platform.voice_backend_mode=off)",
                }
            )
        target = f"{cfg.voice_root_url}/v1/audio/voices"
        default_v = str(cfg.data.get("voice", {}).get("default_voice", "piper:auto_bilingual"))
        try:
            client = _get_voice_client()
            resp = await client.get(target, timeout=httpx.Timeout(6.0, connect=1.5))
            if resp.status_code == 200:
                return Response(
                    content=resp.content,
                    status_code=200,
                    media_type=resp.headers.get("content-type", "application/json"),
                )
            return Response(
                content=json.dumps(
                    {
                        "online": False,
                        "default_voice": default_v,
                        "voices": [],
                        "error": f"Voice backend returned HTTP {resp.status_code}",
                    }
                ),
                status_code=200,
                media_type="application/json",
            )
        except Exception as exc:
            return Response(
                content=json.dumps(
                    {
                        "online": False,
                        "default_voice": default_v,
                        "voices": [],
                        "error": f"NucBox Neural Voice service unreachable at {cfg.voice_root_url} ({exc})",
                    }
                ),
                status_code=200,
                media_type="application/json",
            )

    @app.post("/v1/audio/transcriptions")
    async def api_voice_transcriptions(request: Request) -> Response:
        if cfg.voice_backend_mode == "off":
            raise HTTPException(status_code=503, detail="Voice backend disabled (platform.voice_backend_mode=off)")
        target = f"{cfg.voice_root_url}/v1/audio/transcriptions"
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty audio upload payload")
        ctype = request.headers.get("content-type", "application/octet-stream")
        job = telemetry.start_job(
            kind="voice_stt",
            title=f"Neural STT (Parakeet INT8): {len(raw_body) // 1024} KB audio",
            command=f"POST {target}",
        )
        try:
            client = _get_voice_client()
            resp = await client.post(
                target,
                content=raw_body,
                headers={"Content-Type": ctype},
            )
            if resp.status_code == 200:
                summary = "Transcribed audio"
                try:
                    txt_preview = str((resp.json() or {}).get("text") or "").strip()[:80]
                    if txt_preview:
                        summary = f"Transcript: {txt_preview!r}"
                except Exception:
                    pass
                telemetry.finish_job(job.job_id, status="DONE", exit_code=0, summary_line=summary)
            else:
                telemetry.finish_job(job.job_id, status="FAILED", exit_code=resp.status_code, summary_line=resp.text[:140])
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except Exception as exc:
            telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            raise HTTPException(
                status_code=503,
                detail=f"NucBox STT service unreachable at {cfg.voice_root_url} ({exc})",
            ) from exc

    @app.post("/v1/audio/speech/stream")
    async def api_voice_speech_stream(request: Request) -> StreamingResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Expected JSON body for /v1/audio/speech/stream") from exc
        body = coerce_speech_payload(body)
        if not isinstance(body, dict) or not str(body.get("input") or "").strip():
            raise HTTPException(status_code=400, detail="Non-empty 'input' field is required")
        raw_voice = str(body.get("voice") or DEFAULT_DISTRIBUTED_VOICE)
        eff_voice = raw_voice if is_distributed_voice(raw_voice) else DEFAULT_DISTRIBUTED_VOICE
        speed = float(body.get("speed") or 1.0)
        return StreamingResponse(
            compute_fabric.stream_speech_mp3(str(body["input"]), voice=eff_voice, speed=speed),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Compute-Node": "web_edge_tts_stream",
                "X-Voice-Id": eff_voice,
            },
        )

    @app.post("/v1/audio/speech")
    async def api_voice_speech(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Expected JSON body for /v1/audio/speech") from exc
        body = coerce_speech_payload(body)
        if not isinstance(body, dict) or not str(body.get("input") or "").strip():
            raise HTTPException(status_code=400, detail="Non-empty 'input' field is required")

        voice_id = str(body.get("voice") or cfg.data.get("voice", {}).get("default_voice", "default"))
        use_distributed = bool(body.get("net_tts")) or is_distributed_voice(voice_id)
        # Explicit response_format wins. Callers that omit it keep WAV so existing
        # clients stay compatible; the control-plane UI requests mp3 on the fast path.
        resp_fmt = str(body.get("response_format") or "wav").strip().lower() or "wav"
        snippet = str(body.get("input") or "").strip().replace("\n", " ")[:48]

        if use_distributed:
            eff_voice = voice_id if is_distributed_voice(voice_id) else DEFAULT_DISTRIBUTED_VOICE
            job = telemetry.start_job(
                kind="voice_tts_distributed",
                title=f"Distributed TTS ({eff_voice}): {snippet}",
                command=f"DistributedComputeFabric.synthesize_speech voice={eff_voice!r} fmt={resp_fmt}",
            )
            res = await compute_fabric.synthesize_speech(
                str(body["input"]),
                voice=eff_voice,
                speed=float(body.get("speed") or 1.0),
                language=str(body.get("language") or "auto"),
                response_format=resp_fmt,
            )
            audio_bytes = res["audio_bytes"]
            node_used = str(res.get("node_id") or "distributed")
            engine_used = str(res.get("engine") or eff_voice)
            synth_ms = str(res.get("synthesis_ms") or 0)
            cache_hit = "true" if res.get("cache_hit") else "false"
            failover_str = ",".join(res.get("failover_chain") or [])
            telemetry.finish_job(
                job.job_id,
                status="DONE",
                exit_code=0,
                summary_line=(
                    f"Synthesized {len(audio_bytes) // 1024} KB {str(res.get('media_type') or 'audio/wav').split('/')[-1]}"
                    f" on {node_used} ({engine_used}) in {synth_ms}ms"
                    + (" [CACHE]" if res.get("cache_hit") else "")
                ),
            )
            return Response(
                content=audio_bytes,
                status_code=200,
                media_type=res.get("media_type", "audio/wav"),
                headers={
                    "X-Compute-Node": node_used,
                    "X-Voice-Engine": engine_used,
                    "X-Voice-Id": eff_voice,
                    "X-Synthesis-Ms": synth_ms,
                    "X-Cache-Hit": cache_hit,
                    "X-Failover-Chain": failover_str,
                },
            )

        if cfg.voice_backend_mode == "off":
            raise HTTPException(status_code=503, detail="Voice backend disabled (platform.voice_backend_mode=off)")
        target = f"{cfg.voice_root_url}/v1/audio/speech"
        job = telemetry.start_job(
            kind="voice_tts",
            title=f"Neural TTS ({voice_id}): {snippet}",
            command=f"POST {target} voice={voice_id!r}",
        )
        try:
            client = _get_voice_client()
            resp = await client.post(target, json=body)
            if resp.status_code == 200:
                engine_hdr = resp.headers.get("x-voice-engine", voice_id)
                telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"Synthesized {len(resp.content) // 1024} KB WAV via {engine_hdr}",
                )
            else:
                telemetry.finish_job(
                    job.job_id,
                    status="FAILED",
                    exit_code=resp.status_code,
                    summary_line=resp.text[:140],
                )
            fwd_headers: dict[str, str] = {}
            for hk in ("x-voice-engine", "x-voice-id", "x-voice-language", "x-synthesis-ms"):
                if hk in resp.headers:
                    fwd_headers[hk] = resp.headers[hk]
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "audio/wav"),
                headers=fwd_headers,
            )
        except Exception as exc:
            telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            raise HTTPException(
                status_code=503,
                detail=f"NucBox TTS service unreachable at {cfg.voice_root_url} ({exc})",
            ) from exc

    # ------------------------------------------------------------------
    # Model-Agnostic PS4 Chat Streaming + Tool Loop + Per-Turn Autosave
    # ------------------------------------------------------------------
    def _build_dynamic_system_prompt(
        active_model: str,
        profile: dict[str, Any],
        json_fallback: bool,
    ) -> str:
        """Stable prefix: no clock, counters, or per-turn instructions.

        PS4 prefix KV reuse (`chat/api_run.inc`) requires this text and the tool
        schema to be byte-identical across turns. Volatile notes belong on the
        latest user message, never in this string.
        """
        core_path = cfg.llm_home / "CORE.md"
        core_text = (
            core_path.read_text(encoding="utf-8", errors="ignore").strip()
            if core_path.is_file()
            else "You are a local AI engineering assistant orchestrated by the Garlic LLM Host Control Plane."
        )
        operational_rules = (
            "## Operational Tool Rules\n"
            "1. All DynoGator GitHub repos are already synced locally at `~/Desktop/memory/technical_docs/github_repos/<repo>.md` "
            "(with index at `~/Desktop/memory/technical_docs/github_profile_index.md`). "
            "For ANY question about a DynoGator project, ALWAYS call `rag_search` or `read_file` on "
            "`~/Desktop/memory/technical_docs/github_repos/<repo>.md` FIRST—do NOT run `find /`, `ls ~/`, or raw GitHub API "
            "tree fetches unless explicitly asked to inspect live un-synced commits, and only run `sync_github` if the user asks "
            "to refresh or a repo is missing.\n"
            "2. Emit at most **1–3 tool calls per turn** with concise arguments to stay well inside local output token limits.\n"
            "3. Never manually re-save synced GitHub repo summaries with `rag_add_note` unless the user asks to store a custom note."
        )
        if "github_repos/<repo>.md" not in core_text:
            core_text = f"{core_text}\n\n{operational_rules}"
        hub_port = int(cfg.data["server"].get("port", 8787))
        header = (
            f"{core_text}\n\n"
            f"[Runtime Context] Active PS4 Model: {active_model} "
            f"| Context Window: {profile['context_length']} (Budget: {profile['max_context_budget']}).\n"
            f"[Live Endpoints] Control plane http://127.0.0.1:{hub_port} "
            f"(health GET /api/health). It is the systemd user unit garlic-ps4-hub.service "
            f"(`systemctl --user`), not a system unit, and it does not serve /v1/models. "
            f"Local neural voice backend {cfg.voice_root_url} (nucbox-voice.service: GET /health, "
            f"GET /v1/audio/voices, POST /v1/audio/transcriptions, POST /v1/audio/speech). "
            f"Afterglow PS4 exploit host http://0.0.0.0:{int(cfg.data['server'].get('afterglow_port', 8000))} "
            f"(local-web-8000.service). "
            f"PS4 inference {cfg.ps4_root_url} "
            f"(GET /health, GET /v1/models, POST /v1/chat/completions). "
            f"Travel-router LAN, measured hosts only: "
            + ", ".join(f"{key} {url}" for key, url in endpoint_map(cfg.data).items())
            + ". Picto-Sight is the Pi bridge port in that map, not the hub port. "
            "Live device readings are GET /api/lan/fleet. "
            "Do not invent hosts, ports, or sensor values. "
            "The bridge START_SCAN sweep is not the HackRF + Hailo pipeline. "
            "To read or control the Pi 5 HackRF One, call the hackrf tool. "
            "Report only the board, firmware, revision, serial, and frequency that the tool returns. "
            "To see which radios and Picto-Sight features are present on the NucBox and the Pi, call the radio tool. "
            "HackRF One, AD9363 rev 5, the Leo Bodnar LBE-1421, and DSLV-ZPDI are cross-platform. "
            "Hailo-8 stays on the Pi. Report only the devices the radio tool returns.\n"
        )
        if str(cfg.data.get("server", {}).get("auth_token") or "").strip():
            header += (
                "This hub enforces its LAN auth token. When calling hub endpoints from run_shell, "
                "pass header `X-Garlic-Token: $GARLIC_HUB_TOKEN` (exported in the run_shell environment).\n"
            )
        header += "A request to check or report is read-only: do not change files.\n"
        if json_fallback:
            header += "\n\n" + build_json_fallback_tool_prompt(OPENAI_TOOLS_SCHEMA)
        return header

    def _expand_session_references(raw_text: str) -> str:
        matches = REF_SESSION_RE.findall(raw_text or "")
        if not matches:
            return raw_text
        blocks: list[str] = [raw_text]
        for ref_id in dict.fromkeys(matches):
            if not is_valid_thread_id(ref_id):
                continue
            ref_doc = sessions.get_session(ref_id)
            if not ref_doc:
                continue
            snippets: list[str] = [f"\n--- Referenced Session {ref_id} ({ref_doc.get('title', '')}) ---"]
            for m in (ref_doc.get("messages") or [])[-6:]:
                r = m.get("role", "user")
                c = str(m.get("content") or "")[:500]
                if c:
                    snippets.append(f"[{r}]: {c}")
            blocks.append("\n".join(snippets))
        return "\n\n".join(blocks)

    @app.post("/api/chat/stream")
    async def api_chat_stream(request: Request) -> StreamingResponse:
        body = await request.json()
        raw_messages: list[dict[str, Any]] = list(body.get("messages") or [])
        req_thread_id = unquote(str(body["thread_id"])) if body.get("thread_id") else None
        req_title = str(body.get("title") or "").strip() or None
        tools_enabled = bool(body.get("tools_enabled", True))
        thinking_enabled = bool(body.get("thinking_enabled", True))
        req_temp = body.get("temperature")
        req_max_tokens = body.get("max_tokens")

        if not raw_messages:
            raise HTTPException(status_code=400, detail="messages array cannot be empty")

        chat_mode = resolve_chat_mode(body, raw_messages)

        async def _event_stream() -> AsyncIterator[str]:
            persisted_messages: list[dict[str, Any]] = [dict(m) for m in raw_messages]
            last_user_msg = str(persisted_messages[-1].get("content") or "").strip()
            forge_mode = chat_mode == "forge_code"

            # Direct standalone /compact or /refresh command (executes on control plane + LAN fabric,
            # never sends an empty prompt to PS4 and works even when PS4 is offline or busy).
            slash_wm_cmd = forced_refresh_command(last_user_msg)
            slash_wm_remainder = strip_refresh_command(last_user_msg) if slash_wm_cmd else ""
            if slash_wm_cmd and not slash_wm_remainder:
                prior_msgs = persisted_messages[:-1]
                saved_initial = sessions.save_session(
                    messages=prior_msgs or persisted_messages,
                    thread_id=req_thread_id,
                    title=req_title,
                    active_model_id=ps4.active_model_id,
                )
                sid = saved_initial["id"]
                before_est = estimate_units(prior_msgs)
                compacted_msgs, digested = governor.soft_compact(
                    sid, prior_msgs, compact_old_prose=(slash_wm_cmd == "compact")
                )
                if slash_wm_cmd == "compact" and len(split_turns(compacted_msgs)) <= wm_cfg.hot_turns:
                    after_est = estimate_units(compacted_msgs)
                    facts_cnt = working_memory.db.facts_count(sid) if working_memory.db else 0
                    ep_now = working_memory.db.current_epoch(sid) if working_memory.db else 1
                    yield _sse_pack(
                        {
                            "type": "working_memory",
                            "event": "soft_compact",
                            "detail": {
                                "digested_blocks": digested,
                                "epoch": ep_now,
                                "facts_count": facts_cnt,
                                "est_used": after_est,
                            },
                        }
                    )
                    reply_note = (
                        f"**Memory Compacted (`/{slash_wm_cmd}`):** Digested **{digested}** block(s), "
                        f"indexed **{facts_cnt}** verified fact(s) in epoch **{ep_now}** "
                        f"(context `{before_est}` -> `{after_est}` est. tokens)."
                    )
                else:
                    yield _sse_pack(
                        {
                            "type": "working_memory",
                            "event": "rollover_start",
                            "detail": {"action": "hard_refresh", "reason": f"explicit /{slash_wm_cmd}"},
                        }
                    )
                    roll = await governor.rollover(
                        sid,
                        compacted_msgs,
                        objective=req_title or saved_initial.get("title") or "Session Context",
                        stage_b_fn=_lan_stage_b_summarizer,
                        state_vectors_dir=wm_cfg.state_vectors_dir,
                    )
                    hot_msgs, _dropped = governor.apply_hot_window(compacted_msgs, roll.anchored_turns)
                    after_est = estimate_units(hot_msgs) + roll.token_estimate
                    yield _sse_pack(
                        {
                            "type": "working_memory",
                            "event": "rollover_done",
                            "detail": {
                                "epoch": roll.epoch,
                                "checkpoint": roll.checkpoint_path,
                                "tokens": roll.token_estimate,
                                "facts_count": roll.facts_count,
                                "anchored_turns": roll.anchored_turns,
                                "stage_b_used": roll.stage_b_used,
                            },
                        }
                    )
                    reply_note = (
                        f"**Context & Working Memory Refreshed (`/{slash_wm_cmd}` -> Epoch {roll.epoch}):** "
                        f"Anchored **{roll.anchored_turns}** older turn(s) into a **{roll.token_estimate}-token** "
                        f"State Vector with **{roll.facts_count}** verified fact(s) "
                        f"(active window `{before_est}` -> `{after_est}` est. tokens; PS4 KV prefix preserved)."
                    )
                budget_lim = int(ps4.active_profile.get("max_context_budget", 12800) or 12800)
                ctx_len = int(ps4.active_profile.get("context_length", 16384) or 16384)
                yield _sse_pack(
                    {
                        "type": "context_meter",
                        "mode": chat_mode,
                        "used": after_est,
                        "budget": budget_lim,
                        "context_length": ctx_len,
                        "model": ps4.active_model_id,
                    }
                )
                yield _sse_pack({"type": "content_delta", "text": reply_note})
                final_msgs = [*compacted_msgs, {"role": "assistant", "content": reply_note, "model": "working-memory"}]
                saved = sessions.save_session(
                    messages=final_msgs,
                    thread_id=sid,
                    title=req_title or saved_initial.get("title"),
                    active_model_id=ps4.active_model_id,
                )
                yield _sse_pack({"type": "session_saved", "session": _session_summary(saved)})
                yield _sse_pack({"type": "done"})
                return

            # Direct /agy <task> slash-command shortcut (works even if PS4 is offline)
            if last_user_msg.lower().startswith("/agy "):
                agy_task = last_user_msg[5:].strip()
                yield _sse_pack({"type": "tool_start", "name": "delegate_agy", "arguments": {"task": agy_task}})
                res = await agy.delegate(task=agy_task)
                yield _sse_pack({"type": "tool_end", "name": "delegate_agy", "ok": res.get("ok", False)})
                reply_txt = (
                    f"**Antigravity CLI (`{res.get('mode', 'accept-edits')}`) Summary:**\n\n{res.get('summary', '')}"
                    if res.get("ok")
                    else f"**Antigravity CLI Error:** {res.get('error') or res.get('summary')}"
                )
                yield _sse_pack({"type": "content_delta", "text": reply_txt})
                persisted_messages.append({"role": "assistant", "content": reply_txt, "model": "agy-cli"})
                saved = sessions.save_session(
                    messages=persisted_messages,
                    thread_id=req_thread_id,
                    title=req_title,
                    active_model_id=ps4.active_model_id,
                )
                yield _sse_pack({"type": "session_saved", "session": _session_summary(saved)})
                yield _sse_pack({"type": "done"})
                return

            # Auto-probe PS4 Pro to catch any live hot-swapped model without restarting server
            ps4_state = await ps4.probe(force=False, emit_swap_job=True)
            yield _sse_pack({"type": "ps4_status", "mode": chat_mode, "ps4": ps4_state})

            if not ps4_state["online"]:
                err_msg = (
                    f"PS4 Pro inference engine is unreachable at `{ps4_state['base_url']}` "
                    f"({ps4_state['last_error']}). Verify the PS4 Pro Garlic LLM app is running or click **Resync PS4 Model**."
                )
                yield _sse_pack({"type": "error", "message": err_msg})
                saved = sessions.save_session(
                    messages=persisted_messages,
                    thread_id=req_thread_id,
                    title=req_title,
                    active_model_id="disconnected",
                )
                yield _sse_pack({"type": "session_saved", "session": _session_summary(saved)})
                yield _sse_pack({"type": "done"})
                return

            active_model = ps4.active_model_id
            profile = ps4.active_profile
            configured_tool_mode = str(profile.get("tool_calling_mode", "auto")).lower()
            if not tools_enabled or configured_tool_mode == "none":
                effective_tool_mode = "none"
            elif configured_tool_mode in ("native", "json_fallback"):
                effective_tool_mode = configured_tool_mode
            else:
                effective_tool_mode = "auto"

            use_json_fallback = effective_tool_mode == "json_fallback"
            temperature = float(req_temp if req_temp is not None else profile.get("temperature", 0.6))
            max_out = int(req_max_tokens if req_max_tokens is not None else profile.get("max_output", 2048))
            # Repetition controls: explicit, never zeroed. The PS4 garlic-llm C parser
            # whitelists only known fields (temperature, max_tokens, seed, ...), so these
            # ride along harmlessly there and take effect on llama.cpp-compatible backends.
            repeat_penalty = float(profile.get("repeat_penalty", 1.13))
            repeat_last_n = int(profile.get("repeat_last_n", 192))
            presence_penalty = float(profile.get("presence_penalty", 0.0))
            frequency_penalty = float(profile.get("frequency_penalty", 0.0))
            word_cap = int(profile.get("tool_word_cap", 400))
            reasoning_mode = str(profile.get("reasoning_tag", "auto"))

            # Build working API message list (expanding any [Ref Session: ...] on the latest user turn)
            working_msgs: list[dict[str, Any]] = []
            for idx, m in enumerate(persisted_messages):
                clean_m: dict[str, Any] = {"role": m.get("role", "user")}
                content_val = m.get("content")
                if idx == len(persisted_messages) - 1 and clean_m["role"] == "user" and isinstance(content_val, str):
                    content_val = _expand_session_references(content_val)
                if content_val is not None:
                    clean_m["content"] = content_val
                if m.get("tool_calls"):
                    clean_m["tool_calls"] = m["tool_calls"]
                if m.get("tool_call_id"):
                    clean_m["tool_call_id"] = m["tool_call_id"]
                if m.get("name"):
                    clean_m["name"] = m["name"]
                working_msgs.append(clean_m)

            max_rounds = 6
            req_timeout = float(cfg.data["ps4"].get("request_timeout_sec", 180.0))
            tool_rounds = 0
            stream_error: str | None = None
            client_left = False

            # ------------------------------------------------------------------
            # Working Memory: KV-cache-locked 3-zone prompt assembly.
            #   Zone 0: _build_dynamic_system_prompt() — byte-identical static prefix.
            #   Zone 1: <WORKING_MEMORY_STATE_VECTOR> — epoch-pinned, frozen between rollovers.
            #   Zone 2: turns since the epoch anchor (append-only) + per-turn <STATE_DELTA> tails.
            # ------------------------------------------------------------------
            wm_session_id = req_thread_id if (req_thread_id and is_valid_thread_id(req_thread_id)) else None
            wm_active = bool(working_memory.enabled and wm_session_id)
            zone1_text = ""
            wm_turn_index = 0
            thrash_nudged = False
            wm_detail: dict[str, Any] = {"action": "off"}
            if wm_active and wm_session_id:
                wm_turn_index = working_memory.begin_turn(wm_session_id)
                force_cmd = forced_refresh_command(last_user_msg)
                raw_turns = len(split_turns(working_msgs))
                wm_est = estimate_units(working_msgs) + estimate_units(OPENAI_TOOLS_SCHEMA)
                decision = governor.decide(
                    wm_session_id, wm_est, int(profile["max_context_budget"]), raw_turns, force=force_cmd
                )
                wm_detail = {
                    "action": decision.action,
                    "est_used": decision.est_used,
                    "soft": decision.watermarks.soft,
                    "hard": decision.watermarks.hard,
                    "effective_budget": decision.watermarks.effective_budget,
                    "reason": decision.reason,
                    "epoch": decision.epoch,
                    "turn_index": wm_turn_index,
                }

                if decision.action == "hard_refresh":
                    yield _sse_pack({"type": "working_memory", "event": "rollover_start", "detail": wm_detail})
                    try:
                        working_msgs, _pre_digested = governor.soft_compact(wm_session_id, working_msgs)
                        roll = await governor.rollover(
                            wm_session_id,
                            working_msgs,
                            objective=req_title or last_user_msg[:200],
                            stage_b_fn=_lan_stage_b_summarizer,
                            state_vectors_dir=wm_cfg.state_vectors_dir,
                        )
                        if roll.ok:
                            wm_detail.update(
                                {
                                    "epoch": roll.epoch,
                                    "checkpoint": roll.checkpoint_path,
                                    "stage_b_used": roll.stage_b_used,
                                    "vector_tokens": roll.token_estimate,
                                    "anchored_turns": roll.anchored_turns,
                                    "facts_count": roll.facts_count,
                                }
                            )
                            yield _sse_pack(
                                {
                                    "type": "working_memory",
                                    "event": "rollover_done",
                                    "detail": {
                                        "epoch": roll.epoch,
                                        "checkpoint": roll.checkpoint_path,
                                        "tokens": roll.token_estimate,
                                        "facts_count": roll.facts_count,
                                        "anchored_turns": roll.anchored_turns,
                                        "stage_b_used": roll.stage_b_used,
                                    },
                                }
                            )
                    except Exception as exc:
                        log.warning("working memory rollover failed: %s", exc)
                        wm_detail["error"] = str(exc)
                elif decision.action == "soft_compact":
                    try:
                        working_msgs, digested = governor.soft_compact(wm_session_id, working_msgs)
                        wm_detail["digested_blocks"] = digested
                        yield _sse_pack(
                            {
                                "type": "working_memory",
                                "event": "soft_compact",
                                "detail": {
                                    "digested_blocks": digested,
                                    "est_used": decision.est_used,
                                    "soft": decision.watermarks.soft,
                                },
                            }
                        )
                    except Exception as exc:
                        log.warning("soft compaction failed: %s", exc)

                # Zone 1 render (epoch-pinned) + Zone 2 append-only window.
                try:
                    zone1_text = working_memory.render_zone1(
                        wm_session_id, objective=req_title or last_user_msg[:200]
                    )
                    working_msgs, dropped_turns = governor.apply_hot_window(
                        working_msgs, working_memory.anchored_turns(wm_session_id)
                    )
                    wm_detail["window_msgs"] = len(working_msgs)
                    wm_detail["dropped_turns"] = dropped_turns
                    wm_detail["zone1_chars"] = len(zone1_text)
                    if force_cmd:
                        for _wi in range(len(working_msgs) - 1, -1, -1):
                            _wm = working_msgs[_wi]
                            if _wm.get("role") == "user" and isinstance(_wm.get("content"), str):
                                _wm["content"] = strip_refresh_command(_wm["content"])
                                break
                    if decision.action == "hard_refresh" and zone1_text:
                        working_msgs = attach_delta_to_latest_user(working_msgs, CONTINUATION_FRAMING)
                    working_msgs = working_memory.attach_turn_deltas(
                        working_msgs, wm_session_id, wm_turn_index
                    )
                except Exception as exc:
                    log.warning("3-zone assembly failed: %s", exc)
                    wm_detail["error"] = str(exc)
                yield _sse_pack({"type": "working_memory", "event": "zones", "detail": wm_detail})

            async with ps4.inference_lock:
                for _round_idx in range(max_rounds):
                    if await request.is_disconnected():
                        client_left = True
                        stream_error = "client_disconnected"
                        break
                    close_tools = tool_rounds >= MAX_TOOL_ROUNDS and effective_tool_mode != "none"
                    sys_prompt = _build_dynamic_system_prompt(
                        active_model,
                        profile,
                        json_fallback=use_json_fallback,
                    )
                    if forge_mode:
                        sys_prompt += FORGE_CODE_SYSTEM_SUFFIX + DIAGNOSTIC_TOOL_RULE_SUFFIX
                    if zone1_text:
                        # Zone 1: epoch-pinned state vector; byte-identical between rollovers.
                        sys_prompt = sys_prompt + "\n\n" + zone1_text
                    conv_msgs = [m for m in working_msgs if m.get("role") != "system"]
                    if close_tools:
                        close_instruction = (
                            FINDINGS_ROUND_INSTRUCTION if forge_mode else ANSWER_ROUND_INSTRUCTION
                        )
                        conv_msgs = _append_unprefixed_instruction(conv_msgs, close_instruction)
                    full_api_msgs = [{"role": "system", "content": sys_prompt}] + conv_msgs
                    # Keep the tool schema on every round, including the answer round.
                    # Dropping it changes the PS4 token prefix and misses KV cache.
                    active_tools = (
                        OPENAI_TOOLS_SCHEMA
                        if effective_tool_mode in ("auto", "native") and not use_json_fallback
                        else None
                    )

                    trimmed_msgs, est_used = trim_conversation_to_budget(
                        messages=full_api_msgs,
                        tools=active_tools,
                        max_output_units=max_out,
                        budget_units=int(profile["max_context_budget"]),
                        context_length=int(profile["context_length"]),
                    )
                    yield _sse_pack(
                        {
                            "type": "context_meter",
                            "mode": chat_mode,
                            "used": est_used,
                            "budget": profile["max_context_budget"],
                            "context_length": profile["context_length"],
                            "model": active_model,
                        }
                    )

                    payload: dict[str, Any] = {
                        "model": active_model,
                        "messages": trimmed_msgs,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "temperature": 0.15 if forge_mode else temperature,
                        "top_p": 0.85 if forge_mode else float(profile.get("top_p", 0.95)),
                        "max_tokens": max_out,
                        "repeat_penalty": repeat_penalty,
                        "repeat_last_n": repeat_last_n,
                        # Ignored by garlic-llm's C parser. Prefix reuse is exact token match.
                        "cache_prompt": True,
                    }
                    if presence_penalty:
                        payload["presence_penalty"] = presence_penalty
                    if frequency_penalty:
                        payload["frequency_penalty"] = frequency_penalty
                    if active_tools:
                        payload["tools"] = active_tools
                        payload["tool_choice"] = "auto"
                    if profile.get("supports_thinking_kwarg", True):
                        payload["chat_template_kwargs"] = {"enable_thinking": thinking_enabled}

                    parser = ReasoningStreamParser(mode=reasoning_mode)
                    tool_filter = ToolCallStreamFilter(ALLOWED_TOOL_NAMES) if effective_tool_mode != "none" else None
                    visible_parts: list[str] = []
                    reasoning_parts: list[str] = []
                    tool_calls_acc: dict[int, dict[str, Any]] = {}
                    chunk_count = 0
                    usage_prompt_tokens = 0
                    usage_cached_tokens = 0
                    usage_completion_tokens = 0
                    t_start = time.perf_counter()
                    t_first_token: float | None = None
                    ttft_ms: int | None = None
                    retry_in_fallback = False
                    watchdog = RepetitionWatchdog()
                    watchdog_tripped = False

                    try:
                        client = ps4.get_http_client()
                        async with client.stream(
                            "POST",
                            f"{cfg.ps4_v1_url}/chat/completions",
                            json=payload,
                            timeout=httpx.Timeout(req_timeout, connect=5.0),
                        ) as resp:
                            if (
                                resp.status_code in (400, 422, 501)
                                and active_tools
                                and effective_tool_mode == "auto"
                                and not close_tools
                            ):
                                # Model or template rejected native OpenAI tools; seamlessly fall back to JSON tool mode.
                                # The answer round still sends the same tool schema (prefix cache) but is not a rejection probe.
                                use_json_fallback = True
                                retry_in_fallback = True
                            elif resp.status_code == 503:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                                retry_hdr = resp.headers.get("retry-after", "5")
                                stream_error = (
                                    f"PS4 busy or switching models (HTTP 503, Retry-After {retry_hdr}s): {err_body}"
                                )
                                log.warning("PS4 chat round %s failed: %s", _round_idx, stream_error)
                                yield _sse_pack({"type": "error", "message": stream_error})
                                break
                            elif resp.status_code >= 400:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                                stream_error = f"PS4 HTTP {resp.status_code}: {err_body}"
                                log.warning("PS4 chat round %s failed: %s", _round_idx, stream_error)
                                yield _sse_pack({"type": "error", "message": stream_error})
                                break
                            else:
                                line_iter = resp.aiter_lines().__aiter__()
                                while True:
                                    try:
                                        raw_line = await next_upstream_line(line_iter, request)
                                    except StopAsyncIteration:
                                        break
                                    if raw_line is None:
                                        client_left = True
                                        stream_error = "client_disconnected"
                                        break
                                    line = raw_line.strip()
                                    if not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if not data_str or data_str == "[DONE]":
                                        continue
                                    try:
                                        chunk = json.loads(data_str)
                                    except Exception:
                                        continue

                                    # Capture live model ID if PS4 swapped between probe and stream
                                    chunk_model = chunk.get("model")
                                    if isinstance(chunk_model, str) and chunk_model and chunk_model != active_model:
                                        active_model = chunk_model

                                    # Capture final OpenAI stream_options.include_usage chunk
                                    usage_obj = chunk.get("usage")
                                    if isinstance(usage_obj, dict):
                                        usage_prompt_tokens = int(usage_obj.get("prompt_tokens") or usage_prompt_tokens)
                                        usage_completion_tokens = int(
                                            usage_obj.get("completion_tokens") or usage_completion_tokens
                                        )
                                        p_det = usage_obj.get("prompt_tokens_details")
                                        if isinstance(p_det, dict):
                                            usage_cached_tokens = int(p_det.get("cached_tokens") or 0)

                                    choices = chunk.get("choices") or []
                                    if not choices:
                                        continue
                                    delta = choices[0].get("delta") or {}

                                    if ttft_ms is None and (
                                        delta.get("content")
                                        or delta.get("reasoning_content")
                                        or delta.get("tool_calls")
                                    ):
                                        t_first_token = time.perf_counter()
                                        ttft_ms = int((t_first_token - t_start) * 1000)

                                    # 1. Native reasoning_content field
                                    rc_piece = delta.get("reasoning_content")
                                    if isinstance(rc_piece, str) and rc_piece:
                                        chunk_count += 1
                                        safe_piece = watchdog.feed(rc_piece)
                                        if watchdog.aborted:
                                            watchdog_tripped = True
                                            break
                                        if safe_piece:
                                            reasoning_parts.append(safe_piece)
                                            yield _sse_pack({"type": "reasoning_delta", "text": safe_piece})

                                    # 2. Content delta routed through configurable <think>/<thought> tag parser
                                    c_piece = delta.get("content")
                                    if isinstance(c_piece, str) and c_piece and not watchdog.aborted:
                                        chunk_count += 1
                                        for evt_kind, piece_txt in parser.feed(c_piece):
                                            if evt_kind == "reasoning":
                                                safe_piece = watchdog.feed(piece_txt)
                                                if watchdog.aborted:
                                                    watchdog_tripped = True
                                                    break
                                                if safe_piece:
                                                    reasoning_parts.append(safe_piece)
                                                    yield _sse_pack({"type": "reasoning_delta", "text": safe_piece})
                                            else:
                                                emit_txt = tool_filter.feed(piece_txt) if tool_filter else piece_txt
                                                if emit_txt:
                                                    safe_piece = watchdog.feed(emit_txt)
                                                    if watchdog.aborted:
                                                        watchdog_tripped = True
                                                        break
                                                    if safe_piece:
                                                        visible_parts.append(safe_piece)
                                                        yield _sse_pack({"type": "content_delta", "text": safe_piece})
                                        if watchdog_tripped:
                                            break

                                    # 3. Native OpenAI streamed tool_calls
                                    tcs = delta.get("tool_calls")
                                    if isinstance(tcs, list):
                                        for tc in tcs:
                                            idx_tc = int(tc.get("index", 0))
                                            slot = tool_calls_acc.setdefault(
                                                idx_tc,
                                                {
                                                    "id": tc.get("id") or f"call_{idx_tc}_{int(time.time())}",
                                                    "type": "function",
                                                    "function": {"name": "", "arguments": ""},
                                                },
                                            )
                                            if tc.get("id"):
                                                slot["id"] = tc["id"]
                                            fn_delta = tc.get("function") or {}
                                            if fn_delta.get("name"):
                                                slot["function"]["name"] += fn_delta["name"]
                                            if fn_delta.get("arguments"):
                                                slot["function"]["arguments"] += fn_delta["arguments"]

                    except Exception as exc:
                        detail_exc = str(exc).strip() or f"{type(exc).__name__} (timed out or connection closed by PS4)"
                        stream_error = f"PS4 stream connection error ({type(exc).__name__}): {detail_exc}"
                        log.warning("PS4 chat round %s failed: %s", _round_idx, stream_error)
                        yield _sse_pack({"type": "error", "message": stream_error})
                        break

                    if client_left:
                        break

                    if retry_in_fallback:
                        continue

                    for evt_kind, piece_txt in parser.flush():
                        if evt_kind == "reasoning":
                            safe_piece = watchdog.feed(piece_txt)
                            if safe_piece:
                                reasoning_parts.append(safe_piece)
                                yield _sse_pack({"type": "reasoning_delta", "text": safe_piece})
                        else:
                            emit_txt = tool_filter.feed(piece_txt) if tool_filter else piece_txt
                            if emit_txt:
                                safe_piece = watchdog.feed(emit_txt)
                                if safe_piece:
                                    visible_parts.append(safe_piece)
                                    yield _sse_pack({"type": "content_delta", "text": safe_piece})

                    if tool_filter:
                        tail_txt = tool_filter.flush()
                        if tail_txt:
                            safe_piece = watchdog.feed(tail_txt)
                            if safe_piece:
                                visible_parts.append(safe_piece)
                                yield _sse_pack({"type": "content_delta", "text": safe_piece})

                    wd_tail = watchdog.flush()  # trailing whitespace carried past the last word
                    if wd_tail:
                        visible_parts.append(wd_tail)

                    if watchdog_tripped:
                        log.warning(
                            "repetition watchdog aborted round %s: unit=%r repeated %sx; tail stripped",
                            _round_idx,
                            " ".join(watchdog.loop_unit) or "?",
                            watchdog.loop_count,
                        )

                    t_end = time.perf_counter()
                    decode_tokens = usage_completion_tokens if usage_completion_tokens > 0 else chunk_count
                    if t_first_token is not None and (t_end - t_first_token) >= 0.03 and decode_tokens > 1:
                        # Exclude prompt prefill latency (ttft_ms) so reported tok/s reflects true PS4 GPU decode speed
                        decode_elapsed = t_end - t_first_token
                        effective_tokens = max(1, decode_tokens - 1) if usage_completion_tokens > 1 else decode_tokens
                        tps = round(effective_tokens / decode_elapsed, 2)
                    else:
                        total_elapsed = max(0.05, t_end - t_start)
                        tps = round(decode_tokens / total_elapsed, 2) if decode_tokens > 0 else 0.0

                    reported_ctx_used = usage_prompt_tokens if usage_prompt_tokens > 0 else est_used
                    ps4.record_generation_metrics(
                        tps=tps,
                        ttft_ms=ttft_ms,
                        context_used=reported_ctx_used,
                        prompt_tokens=usage_prompt_tokens,
                        cached_tokens=usage_cached_tokens,
                        completion_tokens=usage_completion_tokens,
                    )
                    yield _sse_pack(
                        {
                            "type": "metrics",
                            "mode": chat_mode,
                            "tps": tps,
                            "ttft_ms": ttft_ms,
                            "chunks": chunk_count,
                            "prompt_tokens": usage_prompt_tokens,
                            "cached_tokens": usage_cached_tokens,
                            "completion_tokens": usage_completion_tokens,
                            "context_used": reported_ctx_used,
                            "context_budget": profile["max_context_budget"],
                            "model": active_model,
                            "watchdog_tripped": watchdog_tripped,
                        }
                    )

                    assistant_text = "".join(visible_parts).strip()
                    raw_content_text = (tool_filter.raw_text if tool_filter else assistant_text).strip()
                    reasoning_text = "".join(reasoning_parts).strip()
                    ordered_tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc.keys())]

                    if effective_tool_mode != "none":
                        # Parse Qwen XML <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>
                        # and safely strip any truncated trailing fragment if max_tokens clipped mid-call.
                        xml_calls, xml_cleaned, had_truncated_xml = extract_qwen_xml_tool_calls(
                            raw_content_text,
                            ALLOWED_TOOL_NAMES,
                            tools_schema=OPENAI_TOOLS_SCHEMA,
                        )
                        if xml_calls or had_truncated_xml:
                            if xml_calls:
                                ordered_tool_calls.extend(xml_calls)
                            if had_truncated_xml:
                                streamed_so_far = "".join(visible_parts)
                                if not streamed_so_far.strip():
                                    notice_delta = TRUNCATED_TOOL_CALL_NOTICE
                                elif streamed_so_far.endswith("\n\n"):
                                    notice_delta = TRUNCATED_TOOL_CALL_NOTICE
                                elif streamed_so_far.endswith("\n"):
                                    notice_delta = "\n" + TRUNCATED_TOOL_CALL_NOTICE
                                else:
                                    notice_delta = "\n\n" + TRUNCATED_TOOL_CALL_NOTICE
                                yield _sse_pack({"type": "content_delta", "text": notice_delta})
                            assistant_text = xml_cleaned

                        # Check JSON prompt-fallback tool calls if no native or XML tool_calls were emitted
                        if not ordered_tool_calls and effective_tool_mode in ("auto", "json_fallback"):
                            fb_calls, cleaned_text = extract_json_tool_calls(assistant_text, ALLOWED_TOOL_NAMES)
                            if fb_calls:
                                ordered_tool_calls = fb_calls
                                assistant_text = cleaned_text

                    if close_tools:
                        # Answer round: keep any prose, drop tool calls so the turn cannot keep probing.
                        ordered_tool_calls = []

                    assistant_record: dict[str, Any] = {
                        "role": "assistant",
                        "content": assistant_text,
                        "model": active_model,
                    }
                    if reasoning_text:
                        assistant_record["reasoning_content"] = reasoning_text
                    if ordered_tool_calls:
                        assistant_record["tool_calls"] = ordered_tool_calls

                    persisted_messages.append(assistant_record)

                    if close_tools or not ordered_tool_calls:
                        if (
                            not close_tools
                            and not ordered_tool_calls
                            and not assistant_text.strip()
                            and bool(reasoning_text)
                            and effective_tool_mode != "none"
                            and not thrash_nudged
                            and wm_session_id
                        ):
                            nudge = anti_thrash.should_nudge(
                                wm_session_id,
                                reasoning_text,
                                tool_calls_pending=True,
                                close_tools=False,
                            )
                            if nudge:
                                thrash_nudged = True
                                yield _sse_pack(
                                    {
                                        "type": "working_memory",
                                        "event": "anti_thrash_nudge",
                                        "detail": {"reasoning_chars": len(reasoning_text)},
                                    }
                                )
                                working_msgs = nudge_latest_user(working_msgs, nudge)
                                continue
                        break

                    tool_rounds += 1

                    # Append assistant turn to working_msgs and execute tools
                    if use_json_fallback:
                        working_msgs.append({"role": "assistant", "content": assistant_text or "(calling tool)"})
                    else:
                        working_msgs.append(
                            {
                                "role": "assistant",
                                "content": assistant_text or "",
                                "tool_calls": ordered_tool_calls,
                            }
                        )

                    if await request.is_disconnected():
                        client_left = True
                        stream_error = "client_disconnected"
                        break

                    for tc in ordered_tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name") or "")
                        fn_args = fn.get("arguments") or "{}"
                        yield _sse_pack(
                            {
                                "type": "tool_start",
                                "id": tc.get("id"),
                                "name": fn_name,
                                "arguments": fn_args,
                            }
                        )
                        tool_result = await tools.execute(name=fn_name, raw_arguments=fn_args, word_cap=word_cap)
                        per_tool_cap = min(word_cap, 350) if fn_name == "web_interact" else word_cap
                        tool_result = cap_tool_output(
                            tool_result,
                            per_tool_cap,
                            fn_name or "tool",
                            overflow_dir=cfg.llm_home / "tmp",
                        )
                        yield _sse_pack(
                            {
                                "type": "tool_end",
                                "id": tc.get("id"),
                                "name": fn_name,
                                "result": tool_result,
                            }
                        )

                        tool_msg_persist = {
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": fn_name,
                            "content": tool_result,
                        }
                        persisted_messages.append(tool_msg_persist)

                        if use_json_fallback:
                            working_msgs.append(
                                {
                                    "role": "user",
                                    "content": f"[Tool Output for {fn_name}]:\n{tool_result}",
                                }
                            )
                        else:
                            working_msgs.append(tool_msg_persist)

                        if wm_active and wm_session_id:
                            try:
                                working_memory.ingest_tool_result(
                                    wm_session_id,
                                    fn_name,
                                    fn_args,
                                    tool_result,
                                    0,
                                    None,
                                    wm_turn_index,
                                )
                            except Exception as exc:
                                log.warning("working memory ingest failed: %s", exc)

            report_missing = any(
                m.get("role") == "tool"
                or (
                    m.get("role") == "user"
                    and str(m.get("content") or "").startswith("[Tool Output for ")
                )
                for m in persisted_messages
            )
            last_message = persisted_messages[-1] if persisted_messages else None
            transcript_has_report = (
                last_message is not None
                and last_message.get("role") == "assistant"
                and not _assistant_prose_is_thin(str(last_message.get("content") or ""))
            )
            if report_missing and not transcript_has_report and not client_left:
                if forge_mode:
                    report = findings_from_tool_results(persisted_messages, stream_error)
                    log.warning(
                        "chat turn ended without a model report after tool use: %s",
                        stream_error or "empty answer",
                    )
                    yield _sse_pack({"type": "content_delta", "text": report})
                    if last_message is not None and last_message.get("role") == "assistant":
                        last_message["content"] = report
                        last_message.pop("tool_calls", None)
                    else:
                        persisted_messages.append({"role": "assistant", "content": report, "model": active_model})
                else:
                    # Normal chat never gets the mechanical findings template: keep the
                    # turn honest and short instead of spraying raw tool dumps.
                    note = (
                        f"(Reply interrupted: {stream_error})"
                        if stream_error
                        else "(The model returned an empty reply after tool use.)"
                    )
                    log.warning("chat turn ended without a model answer after tool use: %s", stream_error or "empty answer")
                    yield _sse_pack({"type": "content_delta", "text": note})
                    if last_message is not None and last_message.get("role") == "assistant":
                        last_message["content"] = note
                        last_message.pop("tool_calls", None)
                    else:
                        persisted_messages.append({"role": "assistant", "content": note, "model": active_model})

            # Automatic Per-Turn Session Autosave (.json + .md + async FTS5 index)
            saved_doc = sessions.save_session(
                messages=persisted_messages,
                thread_id=req_thread_id,
                title=req_title,
                active_model_id=active_model,
            )
            yield _sse_pack({"type": "session_saved", "session": _session_summary(saved_doc)})
            yield _sse_pack({"type": "done"})

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _session_summary(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": doc["id"],
        "title": doc["title"],
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "active_model_id": doc.get("active_model_id"),
        "models_used": doc.get("models_used", []),
        "message_count": doc.get("message_count", len(doc.get("messages") or [])),
    }


app = create_app()
