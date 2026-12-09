"""
Model-Agnostic PS4 Pro Inference Adapter & Automatic Hot-Swap Engine.
Never hardcodes a model ID or context window size. Dynamically probes /v1/models,
/health, and /props on startup, on background heartbeat/reconnect, before chat turns,
and via manual Resync. Supports Garlic 1.22+ Dual-model `loaded` discovery, remote API
9B<->27B hot-switching (`503 model_loading` + `Retry-After`), persistent HTTP keep-alive
pooling, and prefix-cache/decode token telemetry.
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
        self.standby_models: list[str] = []
        self.reported_context_length: int | None = None
        self.active_profile: dict[str, Any] = self.cfg.get_or_create_model_profile("disconnected")

        self.switching_to: str | None = None
        self.switch_eta_at: float | None = None

        self.last_tps: float = 0.0
        self.last_ttft_ms: int | None = None
        self.last_context_used: int = 0
        self.last_prompt_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.swap_count: int = 0
        self.last_swap_at: float | None = None
        self.last_checked_at: float = 0.0
        self.last_error: str = ""

        self._poll_task: asyncio.Task[None] | None = None
        self._switch_task: asyncio.Task[None] | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def get_http_client(self) -> httpx.AsyncClient:
        """Return a loop-bound persistent AsyncClient with keep-alive pooling for PS4 libSceNet."""
        cur_loop = asyncio.get_running_loop()
        if (
            self._http_client is None
            or self._http_client.is_closed
            or self._client_loop is not cur_loop
        ):
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=25.0),
                timeout=httpx.Timeout(180.0, connect=4.0),
            )
            self._client_loop = cur_loop
        return self._http_client

    async def aclose(self) -> None:
        """Stop background work and close HTTP without waiting out a live PS4 generation."""
        tasks = [t for t in (self._poll_task, self._switch_task) if t is not None and not t.done()]
        self.stop_background_monitor()
        if self._switch_task and not self._switch_task.done():
            self._switch_task.cancel()
        self._switch_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=1.0)
        client = self._http_client
        self._http_client = None
        if client and not client.is_closed:
            try:
                await asyncio.wait_for(client.aclose(), timeout=2.0)
            except Exception:
                return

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

    @staticmethod
    def _select_loaded_model(raw_items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
        """
        Select the currently loaded model from /v1/models.
        In Garlic LLM 1.22+ Dual packages, `data` lists both 9B and 27B with `"loaded": true/false`.
        """
        loaded_entry = next((m for m in raw_items if isinstance(m, dict) and m.get("loaded") is True), None)
        if loaded_entry is None:
            loaded_entry = next((m for m in raw_items if isinstance(m, dict) and m.get("loaded") is not False), raw_items[0])
        standby = [
            str(m.get("id")).strip()
            for m in raw_items
            if isinstance(m, dict) and m is not loaded_entry and str(m.get("id") or "").strip()
        ]
        return loaded_entry, standby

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
        standby_ids: list[str] = []
        discovered_id: str | None = None
        discovered_ctx: int | None = None
        err_str = ""

        probe_timeout = httpx.Timeout(2.5, connect=1.8)
        try:
            client = self.get_http_client()
            # 1. Probe /health (optional on non-Garlic OpenAI servers, supported natively on Garlic LLM)
            try:
                hr = await client.get(f"{root_url}/health", timeout=probe_timeout)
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
                    resp = await client.get(ep, timeout=probe_timeout)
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
                    chosen, standby_ids = self._select_loaded_model(raw_items)
                    discovered_id = str(chosen.get("id") or "").strip() or None
                    for key in ("context_length", "max_model_len", "n_ctx", "context_window"):
                        val = chosen.get(key)
                        if isinstance(val, int) and val > 0:
                            discovered_ctx = val
                            break

            # 3. Optional /props fallback if context window was not reported in /v1/models
            if online and discovered_ctx is None:
                try:
                    pr = await client.get(f"{root_url}/props", timeout=probe_timeout)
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
            self.standby_models = standby_ids

            new_id = discovered_id or "ps4-local-model"
            prev_id = self.active_model_id
            prev_ctx = self.reported_context_length

            if self.switching_to and (
                new_id.lower() == self.switching_to.lower()
                or self.switching_to.lower() in new_id.lower()
            ):
                self.switching_to = None
                self.switch_eta_at = None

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
                            "standby_models": standby_ids,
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
            if self.switching_to and self.switch_eta_at and now < self.switch_eta_at + 45:
                rem = max(1, int(self.switch_eta_at - now))
                self.last_error = f"PS4 reloading '{self.switching_to}' (~{rem}s remaining)"
            else:
                self.last_error = err_str or f"Unreachable at {root_url}"
            if was_online:
                self.telemetry.broadcast({"type": "ps4_offline", "ps4": self.status_dict()})

        return self.status_dict()

    async def request_model_switch(self, target_model: str) -> dict[str, Any]:
        """
        Trigger Garlic LLM 1.22+ Dual-package remote model switch (`503 model_loading` + `Retry-After`).
        """
        wanted = (target_model or "").strip()
        if not wanted:
            return {"ok": False, "error": "target_model is required"}

        await self.probe(force=True, emit_swap_job=False)
        if not self.online:
            return {"ok": False, "error": f"PS4 Pro is offline at {self.cfg.ps4_v1_url}"}
        if wanted.lower() == self.active_model_id.lower():
            return {"ok": True, "already_active": True, "active_model_id": self.active_model_id, "ps4": self.status_dict()}

        client = self.get_http_client()
        job = self.telemetry.start_job(
            kind="ps4_model_switch",
            title=f"Switch PS4 Engine -> {wanted}",
            command=f"POST {self.cfg.ps4_v1_url}/chat/completions model={wanted!r}",
            metadata={"from_model": self.active_model_id, "target_model": wanted},
        )
        try:
            resp = await client.post(
                f"{self.cfg.ps4_v1_url}/chat/completions",
                json={
                    "model": wanted,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                timeout=httpx.Timeout(12.0, connect=3.0),
            )
            retry_after = int(resp.headers.get("retry-after") or 90)
            body = resp.json() if resp.content else {}
            err_obj = body.get("error") if isinstance(body, dict) else {}
            err_code = err_obj.get("code") if isinstance(err_obj, dict) else None

            if resp.status_code == 503 and err_code == "model_loading":
                self.switching_to = wanted
                self.switch_eta_at = time.time() + retry_after
                msg = str(err_obj.get("message") or f"PS4 restarting into {wanted} (~{retry_after}s)")
                self.telemetry.append_log(job.job_id, msg)

                async def _watch_reload() -> None:
                    deadline = time.time() + max(retry_after + 45, 135)
                    await asyncio.sleep(4.0)
                    while time.time() < deadline:
                        st = await self.probe(force=True, emit_swap_job=True)
                        if st["online"] and (
                            st["active_model_id"].lower() == wanted.lower()
                            or wanted.lower() in st["active_model_id"].lower()
                        ):
                            self.switching_to = None
                            self.switch_eta_at = None
                            self.telemetry.finish_job(
                                job.job_id,
                                status="DONE",
                                exit_code=0,
                                summary_line=f"PS4 online with '{st['active_model_id']}' (ctx={st['context_length']}).",
                            )
                            return
                        await asyncio.sleep(3.0)
                    self.switching_to = None
                    self.switch_eta_at = None
                    self.telemetry.finish_job(
                        job.job_id,
                        status="FAILED",
                        exit_code=1,
                        summary_line=f"Timed out waiting for PS4 to finish loading '{wanted}'.",
                    )

                if self._switch_task and not self._switch_task.done():
                    self._switch_task.cancel()
                self._switch_task = asyncio.create_task(_watch_reload())
                return {
                    "ok": True,
                    "switching": True,
                    "target_model": wanted,
                    "retry_after_sec": retry_after,
                    "message": msg,
                    "ps4": self.status_dict(),
                }

            # Single-model build (e.g. Garlic 1.21 or standalone 9B/27B PKG) answers with currently loaded model
            self.telemetry.finish_job(
                job.job_id,
                status="DONE",
                exit_code=0,
                summary_line=(
                    f"Single-engine PS4 PKG active ('{self.active_model_id}'). "
                    "Select custom /data/garlic/models/* folders from the PS4 Garlic startup picker (or install Dual 1.22 PKG for API 9B<->27B switching)."
                ),
            )
            return {
                "ok": False,
                "switching": False,
                "active_model_id": self.active_model_id,
                "error": (
                    f"Active PS4 build ('{self.active_model_id}') is a single-engine package (no standby dual model advertised in /v1/models). "
                    "To pick another /data/garlic/models/ variant, relaunch Garlic LLM on the PS4 Pro and choose it from the startup model list."
                ),
                "ps4": self.status_dict(),
            }
        except Exception as exc:
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            return {"ok": False, "error": str(exc), "ps4": self.status_dict()}

    def record_generation_metrics(
        self,
        tps: float,
        ttft_ms: int | None,
        context_used: int,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        if tps > 0:
            self.last_tps = round(tps, 2)
        if ttft_ms is not None:
            self.last_ttft_ms = ttft_ms
        if context_used > 0:
            self.last_context_used = context_used
        if prompt_tokens > 0:
            self.last_prompt_tokens = prompt_tokens
        if cached_tokens >= 0:
            self.last_cached_tokens = cached_tokens
        if completion_tokens > 0:
            self.last_completion_tokens = completion_tokens
        self.telemetry.broadcast({"type": "ps4_metrics", "ps4": self.status_dict()})

    def status_dict(self) -> dict[str, Any]:
        prof = self.active_profile
        return {
            "online": self.online,
            "busy": self.busy or self.inference_lock.locked(),
            "waiting": self.waiting,
            "host": self.cfg.ps4_host,
            "port": self.cfg.ps4_port,
            "ftp_port": self.cfg.ps4_ftp_port,
            "base_url": self.cfg.ps4_v1_url,
            "latency_ms": self.latency_ms,
            "active_model_id": self.active_model_id,
            "available_models": self.available_models,
            "standby_models": self.standby_models,
            "switching_to": self.switching_to,
            "switch_eta_sec": max(0, int(self.switch_eta_at - time.time())) if self.switch_eta_at else None,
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
            "last_prompt_tokens": self.last_prompt_tokens,
            "last_cached_tokens": self.last_cached_tokens,
            "last_completion_tokens": self.last_completion_tokens,
            "swap_count": self.swap_count,
            "last_swap_at": self.last_swap_at,
            "last_error": self.last_error,
        }
