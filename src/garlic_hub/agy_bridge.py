"""
Antigravity CLI (`agy`) Coding & Operations Escalation Bridge.
Spawns `agy -p "<task>" --output-format stream-json --mode <accept-edits|plan>`,
streams real-time NDJSON agent progress into the Telemetry HUD, and returns a
clean, token-budgeted summary (<500 words) so local PS4 models never overflow.
"""
from __future__ import annotations

import json
import os
import shutil
from typing import Any

from .budget import cap_tool_output
from .config import ConfigManager, expand_path
from .telemetry import TelemetryManager


class AgyBridge:
    def __init__(self, cfg: ConfigManager, telemetry: TelemetryManager) -> None:
        self.cfg = cfg
        self.telemetry = telemetry

    def status(self) -> dict[str, Any]:
        bin_name = str(self.cfg.data["agy"].get("binary", "agy"))
        resolved = shutil.which(bin_name)
        return {
            "available": resolved is not None,
            "binary": resolved or bin_name,
            "default_mode": self.cfg.data["agy"].get("default_mode", "accept-edits"),
            "workspace": str(expand_path(self.cfg.data["agy"].get("workspace", "~/Desktop/memory"))),
            "summary_word_cap": int(self.cfg.data["agy"].get("summary_word_cap", 420)),
        }

    async def delegate(
        self,
        task: str,
        mode: str | None = None,
        workspace: str | None = None,
        word_cap: int | None = None,
        output_format: str = "stream-json",
    ) -> dict[str, Any]:
        bin_name = str(self.cfg.data["agy"].get("binary", "agy"))
        agy_bin = shutil.which(bin_name)
        if not agy_bin:
            return {
                "ok": False,
                "error": f"Antigravity CLI ('{bin_name}') is not installed or not on PATH.",
            }

        chosen_mode = (mode or str(self.cfg.data["agy"].get("default_mode", "accept-edits"))).strip()
        if chosen_mode not in ("accept-edits", "plan", "auto"):
            chosen_mode = "accept-edits"

        ws_path = expand_path(workspace or self.cfg.data["agy"].get("workspace", "~/Desktop/memory"))
        if not ws_path.is_dir():
            ws_path = self.cfg.llm_home

        fmt = output_format if output_format in ("stream-json", "json", "text") else "stream-json"
        timeout_sec = float(self.cfg.data["agy"].get("timeout_sec", 240.0))
        cap = int(word_cap or self.cfg.data["agy"].get("summary_word_cap", 420))
        cap = min(490, max(120, cap))

        argv = [
            agy_bin,
            "-p",
            task.strip(),
            "--output-format",
            fmt,
            "--mode",
            chosen_mode,
            "--disable-slash-commands",
            "--add-dir",
            str(ws_path),
        ]

        assistant_chunks: list[str] = []
        final_result_text: list[str] = []

        def _parse_ndjson_line(line: str) -> None:
            s = line.strip()
            if not s.startswith("{"):
                return
            try:
                evt = json.loads(s)
            except Exception:
                return
            if not isinstance(evt, dict):
                return
            # Extract text from standard stream-json / json response shapes
            for key in ("result", "response", "text", "output", "content"):
                val = evt.get(key)
                if isinstance(val, str) and val.strip():
                    if evt.get("type") in ("result", "final", "done", "turn_complete"):
                        final_result_text.append(val.strip())
                    else:
                        assistant_chunks.append(val)
            msg = evt.get("message")
            if isinstance(msg, dict):
                mc = msg.get("content")
                if isinstance(mc, str) and mc.strip():
                    assistant_chunks.append(mc)
                elif isinstance(mc, list):
                    for part in mc:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            assistant_chunks.append(part["text"])

        child_env = {k: v for k, v in os.environ.items() if not k.startswith("ANTIGRAVITY_")}

        rc, raw_out, job = await self.telemetry.run_tracked_subprocess(
            kind="delegate_agy",
            title=f"AGY ({chosen_mode}): {task.strip()[:48]}",
            argv=argv,
            cwd=ws_path,
            env=child_env,
            timeout_sec=timeout_sec,
            on_stdout_line=_parse_ndjson_line,
        )

        # Synthesize clean response regardless of json vs stream-json vs text output
        extracted = ""
        if final_result_text:
            extracted = "\n".join(final_result_text).strip()
        elif assistant_chunks:
            extracted = "".join(assistant_chunks).strip()
        elif fmt == "json":
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    for k in ("result", "response", "output", "text", "content"):
                        if isinstance(parsed.get(k), str):
                            extracted = parsed[k].strip()
                            break
            except Exception:
                extracted = raw_out.strip()
        else:
            extracted = raw_out.strip()

        if not extracted:
            extracted = raw_out.strip() or "(AGY completed with empty stdout)"

        summary = cap_tool_output(
            extracted,
            word_cap=cap,
            overflow_dir=self.cfg.llm_home / "tmp",
            prefix="agy_delegate",
        )
        return {
            "ok": rc == 0,
            "exit_code": rc,
            "mode": chosen_mode,
            "workspace": str(ws_path),
            "job_id": job.job_id,
            "summary": summary,
        }
