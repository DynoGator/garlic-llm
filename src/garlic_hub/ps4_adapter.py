"""
Model-Agnostic PS4 Pro Inference Adapter & Automatic Hot-Swap Engine.
Never hardcodes a model ID or context window size. Dynamically probes /v1/models,
/health, and /props on startup, on background heartbeat/reconnect, before chat turns,
and via manual Resync.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from .config import ConfigManager
from .telemetry import TelemetryManager


class PS4Adapter:
    def __init__(self, cfg: ConfigManager, telemetry: TelemetryManager) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self.inference_lock = asyncio.Lock()

        self.online: bool = False
        self.busy: bool = False
        self.waiting: int = 0
        self.latency_ms: float | None = None
        self.active_model_id: str = "disconnected"
        self.available_models: list[dict[str, Any]] = []
        self.reported_context_length: int | None = None
        self.active_profile: dict[str, Any] = self.cfg.get_or_create_model_profile("disconnected")

        self.last_tps: float = 0.0
        self.last_ttft_ms: int | None = None
        self.last_context_used: int = 0
        self.swap_count: int = 0
        self.last_swap_at: float | None = None
        self.last_checked_at: float = 0.0
        self.last_error: str = ""

        self._poll_task: asyncio.Task[None] | None = None

    def start_background_monitor(self) -> None:
        if self._poll_task is None or self._poll_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._poll_task = loop.create_task(self._heartbeat_loop())
            except RuntimeError:
                pass

    def stop_background_monitor(self) -> None:
        if self._poll_task and not self._poll_task.done():
            self._poll_task.cancel()
        self._poll_task = None

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                interval = max(2.5, float(self.cfg.data["ps4"].get("poll_interval_sec", 8.0)))
                if not self.inference_lock.locked():
                    await self.probe(force=True, emit_swap_job=True)
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return

    async def probe(self, force: bool = False, emit_swap_job: bool = True) -> dict[str, Any]:
        now = time.time()
        if not force and (now - self.last_checked_at) < 2.0:
            return self.status_dict()

        root_url = self.cfg.ps4_root_url
        v1_url = self.cfg.ps4_v1_url
        t0 = time.perf_counter()

        online = False
        busy = False
        waiting = 0
        models_list: list[dict[str, Any]] = []
        discovered_id: str | None = None
        discovered_ctx: int | None = None
        err_str = ""

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(2.5, connect=1.8)) as client:
                # 1. Probe /health (optional on non-Garlic OpenAI servers, supported natively on Garlic LLM)
                try:
                    hr = await client.get(f"{root_url}/health")
                    if hr.status_code == 200:
                        online = True
                        hd = hr.json()
                        busy = bool(hd.get("busy", False))
                        waiting = int(hd.get("waiting", 0))
                except Exception:
                    pass

                # 2. Probe /v1/models (and fallback /models)
                mr = None
                for ep in (f"{v1_url}/models", f"{root_url}/models"):
                    try:
                        resp = await client.get(ep)
                        if resp.status_code == 200:
                            mr = resp
                            break
                    except Exception as e:
                        err_str = str(e)

                if mr is not None:
                    online = True
                    md = mr.json()
                    raw_items = md.get("data") if isinstance(md, dict) else None
                    if isinstance(raw_items, list) and raw_items:
                        models_list = raw_items
                        first = raw_items[0]
                        discovered_id = str(first.get("id") or "").strip() or None
                        for key in ("context_length", "max_model_len", "n_ctx", "context_window"):
                            val = first.get(key)
                            if isinstance(val, int) and val > 0:
                                discovered_ctx = val
                                break

                # 3. Optional /props fallback if context window was not reported in /v1/models
                if online and discovered_ctx is None:
                    try:
                        pr = await client.get(f"{root_url}/props")
                        if pr.status_code == 200:
                            pd = pr.json()
                            gen = pd.get("default_generation_settings") or {}
                            n_ctx = gen.get("n_ctx") or pd.get("n_ctx")
                            if isinstance(n_ctx, int) and n_ctx > 0:
                                discovered_ctx = n_ctx
                    except Exception:
                        pass

        except Exception as exc:
            err_str = str(exc)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.last_checked_at = now

        if online:
            self.online = True
            self.busy = busy
            self.waiting = waiting
            self.latency_ms = elapsed_ms
            self.last_error = ""
            self.available_models = models_list

            new_id = discovered_id or "ps4-local-model"
            prev_id = self.active_model_id
            prev_ctx = self.reported_context_length

            profile = self.cfg.get_or_create_model_profile(new_id, reported_ctx=discovered_ctx)
            self.active_model_id = new_id
            self.reported_context_length = discovered_ctx
            self.active_profile = profile

            # Detect hot-swap or fresh boot of a model on the PS4 Pro
            if (prev_id != new_id) or (discovered_ctx and prev_ctx and prev_ctx != discovered_ctx):
                if prev_id != "disconnected":
                    self.swap_count += 1
                self.last_swap_at = now
                if emit_swap_job:
                    j = self.telemetry.start_job(
                        kind="ps4_model_swap",
                        title=f"PS4 Model Active: {new_id} (ctx={profile['context_length']})",
                        command=f"GET {v1_url}/models",
                        metadata={
                            "previous_model": prev_id,
                            "active_model": new_id,
                            "context_length": profile["context_length"],
                            "max_context_budget": profile["max_context_budget"],
                        },
                    )
                    self.telemetry.finish_job(
                        j.job_id,
                        status="DONE",
                        exit_code=0,
                        summary_line=(
                            f"Synced PS4 model '{new_id}' | ctx={profile['context_length']} "
                            f"| budget={profile['max_context_budget']} | tool_cap={profile['tool_word_cap']} words"
                        ),
                    )
                self.telemetry.broadcast({"type": "ps4_model_changed", "ps4": self.status_dict()})
        else:
            was_online = self.online
            self.online = False
            self.busy = False
            self.waiting = 0
            self.latency_ms = None
            self.last_error = err_str or f"Unreachable at {root_url}"
            if was_online:
                self.telemetry.broadcast({"type": "ps4_offline", "ps4": self.status_dict()})

        return self.status_dict()

    def record_generation_metrics(self, tps: float, ttft_ms: int | None, context_used: int) -> None:
        if tps > 0:
            self.last_tps = round(tps, 2)
        if ttft_ms is not None:
            self.last_ttft_ms = ttft_ms
        if context_used > 0:
            self.last_context_used = context_used
        self.telemetry.broadcast({"type": "ps4_metrics", "ps4": self.status_dict()})

    def status_dict(self) -> dict[str, Any]:
        prof = self.active_profile
        return {
            "online": self.online,
            "busy": self.busy or self.inference_lock.locked(),
            "waiting": self.waiting,
            "host": self.cfg.ps4_host,
            "port": self.cfg.ps4_port,
            "base_url": self.cfg.ps4_v1_url,
            "latency_ms": self.latency_ms,
            "active_model_id": self.active_model_id,
            "available_models": self.available_models,
            "reported_context_length": self.reported_context_length,
            "context_length": prof.get("context_length", 16384),
            "max_context_budget": prof.get("max_context_budget", 14417),
            "tool_word_cap": prof.get("tool_word_cap", 450),
            "tool_calling_mode": prof.get("tool_calling_mode", "auto"),
            "reasoning_tag": prof.get("reasoning_tag", "auto"),
            "profile": prof,
            "last_tps": self.last_tps,
            "last_ttft_ms": self.last_ttft_ms,
            "last_context_used": self.last_context_used,
            "swap_count": self.swap_count,
            "last_swap_at": self.last_swap_at,
            "last_error": self.last_error,
        }
