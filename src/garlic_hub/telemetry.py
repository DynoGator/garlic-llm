"""
Live Agent Operations Telemetry Engine.
Streams real-time lifecycle, /proc/<pid> CPU/RAM telemetry, stdout/stderr logs,
and process-group SIGTERM->SIGKILL cancellation for every operation.
Resource-saving toggle cleanly halts SSE streams and /proc polling when OFF.
"""
from __future__ import annotations

import asyncio
import os
import signal
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TelemetryJob:
    job_id: str
    kind: str
    title: str
    command: str = ""
    status: str = "RUNNING"  # RUNNING | DONE | FAILED | KILLED
    pid: int | None = None
    pgid: int | None = None
    cpu_sec: float = 0.0
    rss_mb: float = 0.0
    proc_state: str = ""
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    exit_code: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=400))

    @property
    def elapsed_sec(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.time()
        return round(max(0.0, end - self.started_at), 2)

    def to_dict(self, include_logs: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "title": self.title,
            "command": self.command,
            "status": self.status,
            "pid": self.pid,
            "pgid": self.pgid,
            "cpu_sec": round(self.cpu_sec, 2),
            "rss_mb": round(self.rss_mb, 1),
            "proc_state": self.proc_state,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_sec": self.elapsed_sec,
            "exit_code": self.exit_code,
            "metadata": self.metadata,
        }
        if include_logs:
            d["logs"] = list(self.logs)
        return d


def _read_proc_tree_stats(root_pid: int) -> tuple[float, float, str]:
    """Read aggregate CPU seconds, RSS MB, and state for root_pid + direct children from /proc."""
    clk_tck = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    pids_to_inspect = [root_pid]

    # Discover child PIDs on Linux /proc
    children_glob = Path(f"/proc/{root_pid}/task")
    if children_glob.is_dir():
        for ch_file in children_glob.glob("*/children"):
            try:
                for tok in ch_file.read_text(encoding="utf-8").split():
                    if tok.isdigit():
                        pids_to_inspect.append(int(tok))
            except Exception:
                pass

    total_cpu_sec = 0.0
    total_rss_kb = 0
    root_state = ""

    for pid in dict.fromkeys(pids_to_inspect):
        stat_p = Path(f"/proc/{pid}/stat")
        status_p = Path(f"/proc/{pid}/status")
        if stat_p.is_file():
            try:
                raw = stat_p.read_text(encoding="utf-8", errors="ignore")
                rparen = raw.rfind(")")
                if rparen != -1:
                    after = raw[rparen + 2 :].split()
                    if pid == root_pid and after:
                        root_state = after[0]
                    if len(after) > 12:
                        utime = int(after[11])
                        stime = int(after[12])
                        total_cpu_sec += (utime + stime) / max(1, clk_tck)
            except Exception:
                pass
        if status_p.is_file():
            try:
                for ln in status_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("VmRSS:"):
                        parts = ln.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            total_rss_kb += int(parts[1])
                        break
            except Exception:
                pass

    return total_cpu_sec, total_rss_kb / 1024.0, root_state


class TelemetryManager:
    def __init__(self, enabled: bool = True, poll_ms: int = 750, max_jobs: int = 150, max_logs: int = 400) -> None:
        self.enabled = enabled
        self.poll_sec = max(0.25, poll_ms / 1000.0)
        self.max_jobs = max_jobs
        self.max_logs = max_logs
        self.jobs: dict[str, TelemetryJob] = {}
        self.job_order: deque[str] = deque()
        self._subscribers: set[asyncio.Queue[dict[str, Any] | None]] = set()
        self._processes: dict[str, asyncio.subprocess.Process] = {}
        self._cancel_callbacks: dict[str, Callable[[], None]] = {}
        self._monitor_task: asyncio.Task[None] | None = None

    @property
    def running_count(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status == "RUNNING")

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        self.enabled = bool(enabled)
        if not self.enabled:
            # Disconnect all active SSE streams immediately to preserve resources
            for q in list(self._subscribers):
                try:
                    q.put_nowait({"type": "telemetry_paused", "enabled": False})
                    q.put_nowait(None)
                except Exception:
                    pass
            self._subscribers.clear()
            if self._monitor_task and not self._monitor_task.done():
                self._monitor_task.cancel()
            self._monitor_task = None
        else:
            self._ensure_monitor()
        return self.snapshot(include_logs=False)

    def subscribe(self) -> asyncio.Queue[dict[str, Any] | None]:
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=256)
        if not self.enabled:
            q.put_nowait({"type": "telemetry_paused", "enabled": False})
            q.put_nowait(None)
            return q
        self._subscribers.add(q)
        self._ensure_monitor()
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        self._subscribers.discard(q)

    def broadcast(self, event: dict[str, Any]) -> None:
        if not self.enabled or not self._subscribers:
            return
        stale: list[asyncio.Queue[dict[str, Any] | None]] = []
        for q in self._subscribers:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except Exception:
                        pass
                q.put_nowait(event)
            except Exception:
                stale.append(q)
        for q in stale:
            self._subscribers.discard(q)

    def _ensure_monitor(self) -> None:
        if not self.enabled:
            return
        if self._monitor_task is None or self._monitor_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._monitor_task = loop.create_task(self._proc_monitor_loop())
            except RuntimeError:
                pass

    async def _proc_monitor_loop(self) -> None:
        try:
            while self.enabled:
                active_proc_jobs = [
                    j for j in self.jobs.values() if j.status == "RUNNING" and j.pid is not None
                ]
                for job in active_proc_jobs:
                    if job.pid:
                        cpu_s, rss_m, state = _read_proc_tree_stats(job.pid)
                        job.cpu_sec = cpu_s
                        job.rss_mb = rss_m
                        job.proc_state = state
                        self.broadcast({"type": "job_metrics", "job": job.to_dict(include_logs=False)})
                if not active_proc_jobs and not self._subscribers:
                    break
                await asyncio.sleep(self.poll_sec)
        except asyncio.CancelledError:
            return

    def start_job(
        self,
        kind: str,
        title: str,
        command: str = "",
        pid: int | None = None,
        pgid: int | None = None,
        metadata: dict[str, Any] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ) -> TelemetryJob:
        job_id = f"job_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        job = TelemetryJob(
            job_id=job_id,
            kind=kind,
            title=title,
            command=command,
            pid=pid,
            pgid=pgid,
            metadata=metadata or {},
            logs=deque(maxlen=self.max_logs),
        )
        self.jobs[job_id] = job
        self.job_order.appendleft(job_id)
        if on_cancel:
            self._cancel_callbacks[job_id] = on_cancel

        while len(self.job_order) > self.max_jobs:
            old_id = self.job_order.pop()
            if old_id in self.jobs and self.jobs[old_id].status != "RUNNING":
                self.jobs.pop(old_id, None)
                self._cancel_callbacks.pop(old_id, None)

        self._ensure_monitor()
        self.broadcast({"type": "job_started", "job": job.to_dict(include_logs=True)})
        return job

    def attach_process(self, job_id: str, proc: asyncio.subprocess.Process) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        self._processes[job_id] = proc
        job.pid = proc.pid
        try:
            job.pgid = os.getpgid(proc.pid) if proc.pid else None
        except Exception:
            job.pgid = proc.pid
        self._ensure_monitor()
        self.broadcast({"type": "job_updated", "job": job.to_dict(include_logs=False)})

    def append_log(self, job_id: str, line: str) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        clean = line.rstrip("\r\n")
        if not clean:
            return
        job.logs.append(clean)
        self.broadcast({"type": "job_log", "job_id": job_id, "line": clean, "elapsed_sec": job.elapsed_sec})

    def finish_job(
        self,
        job_id: str,
        status: str = "DONE",
        exit_code: int | None = 0,
        summary_line: str | None = None,
    ) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        if summary_line:
            job.logs.append(summary_line.rstrip("\r\n"))
        if job.status == "KILLED":
            status = "KILLED"
        job.status = status
        job.exit_code = exit_code
        job.ended_at = time.time()
        self._processes.pop(job_id, None)
        self._cancel_callbacks.pop(job_id, None)
        self.broadcast({"type": "job_finished", "job": job.to_dict(include_logs=False)})

    async def kill_job(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            return {"ok": False, "error": f"Unknown job_id: {job_id}"}
        if job.status != "RUNNING":
            return {"ok": True, "status": job.status, "message": "Job already finished."}

        job.status = "KILLED"
        self.append_log(job_id, "[TELEMETRY] Termination requested (SIGTERM -> SIGKILL)...")

        cb = self._cancel_callbacks.pop(job_id, None)
        if cb:
            try:
                cb()
            except Exception:
                pass

        proc = self._processes.get(job_id)
        pgid = job.pgid or (job.pid if job.pid else None)
        if pgid:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                if proc:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

            for _ in range(12):
                if proc and proc.returncode is not None:
                    break
                if job.pid and not Path(f"/proc/{job.pid}").exists():
                    break
                await asyncio.sleep(0.12)

            if (proc and proc.returncode is None) or (job.pid and Path(f"/proc/{job.pid}").exists()):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    if proc:
                        try:
                            proc.kill()
                        except Exception:
                            pass

        job.ended_at = time.time()
        job.exit_code = -9
        self._processes.pop(job_id, None)
        self.broadcast({"type": "job_finished", "job": job.to_dict(include_logs=False)})
        return {"ok": True, "job": job.to_dict(include_logs=True)}

    async def run_tracked_subprocess(
        self,
        kind: str,
        title: str,
        argv: list[str] | None = None,
        shell_cmd: str | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float = 60.0,
        on_stdout_line: Callable[[str], None] | None = None,
    ) -> tuple[int, str, TelemetryJob]:
        """
        Execute an external command or shell string in its own process group,
        streaming live stdout/stderr and /proc metrics to Telemetry.
        """
        cmd_display = shell_cmd if shell_cmd else " ".join(argv or [])
        job = self.start_job(kind=kind, title=title, command=cmd_display)
        collected: list[str] = []

        try:
            if shell_cmd is not None:
                proc = await asyncio.create_subprocess_shell(
                    shell_cmd,
                    cwd=str(cwd) if cwd else None,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
            else:
                assert argv is not None
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(cwd) if cwd else None,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )

            self.attach_process(job.job_id, proc)

            async def _drain() -> None:
                assert proc.stdout is not None
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    text_ln = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    collected.append(text_ln)
                    self.append_log(job.job_id, text_ln)
                    if on_stdout_line:
                        on_stdout_line(text_ln)

            await asyncio.wait_for(_drain(), timeout=timeout_sec)
            rc = await asyncio.wait_for(proc.wait(), timeout=5.0)
            final_status = "KILLED" if job.status == "KILLED" else ("DONE" if rc == 0 else "FAILED")
            self.finish_job(job.job_id, status=final_status, exit_code=rc)
            return rc, "\n".join(collected), job

        except TimeoutError:
            self.append_log(job.job_id, f"[TIMEOUT] Exceeded {timeout_sec}s; terminating process group.")
            await self.kill_job(job.job_id)
            return -1, "\n".join(collected) + f"\n[Timed out after {timeout_sec}s]", job
        except Exception as exc:
            self.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=f"[ERROR] {exc}")
            return -1, f"Execution error: {exc}", job

    def clear_finished(self) -> int:
        removed = 0
        for jid in list(self.job_order):
            j = self.jobs.get(jid)
            if j and j.status != "RUNNING":
                self.jobs.pop(jid, None)
                self.job_order.remove(jid)
                removed += 1
        self.broadcast({"type": "jobs_cleared", "removed": removed})
        return removed

    def snapshot(self, include_logs: bool = True) -> dict[str, Any]:
        ordered = [self.jobs[jid].to_dict(include_logs=include_logs) for jid in self.job_order if jid in self.jobs]
        return {
            "enabled": self.enabled,
            "running_count": self.running_count,
            "subscriber_count": len(self._subscribers),
            "jobs": ordered,
        }
