#!/usr/bin/env python3
"""
Garlic LLM — Auto-Context Refresh CLI.

Seamless long-horizon task continuation across refreshed context windows:

  inspect   Print token pressure, epoch, KV cache hit ratio and the live State Vector.
  refresh   Compile the State Vector from the live session DB, checkpoint it to disk
            + SQLite, refresh the active session context via the control plane API,
            and optionally fire a seamless continuation turn.
  handoff   Export a portable State Vector payload that can bootstrap a brand-new
            session or another agent cleanly.

Uses the control plane HTTP API (default http://127.0.0.1:8787; override with
GARLIC_HUB_URL / --hub). Auth token via GARLIC_HUB_TOKEN / --token.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_HUB = os.environ.get("GARLIC_HUB_URL", "http://127.0.0.1:8787").rstrip("/")


def _http_json(method: str, url: str, token: str = "", payload: dict | None = None, timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("X-Garlic-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted local hub)
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body) if body.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        return {"ok": False, "error": f"HTTP {exc.code}: {body}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def cmd_inspect(args: argparse.Namespace) -> int:
    health = _http_json("GET", f"{args.hub}/api/health", args.token, timeout=10.0)
    mem = _http_json("GET", f"{args.hub}/api/sessions/{args.session}/memory", args.token)
    out = {
        "session_id": args.session,
        "queried_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hub_version": health.get("version"),
        "hub_ok": health.get("status") == "ok",
    }
    if mem.get("ok"):
        out.update(
            {
                "epoch": mem.get("epoch"),
                "anchored_turns": mem.get("anchored_turns"),
                "turn_index": mem.get("turn_index"),
                "facts_count": mem.get("facts_count"),
                "episodes": mem.get("episodes"),
                "token_pressure": mem.get("token_pressure"),
            }
        )
        if args.show_vector:
            out["state_vector"] = mem.get("vector_text")
    else:
        out["memory_error"] = mem.get("error")
        ps4 = health.get("ps4") or {}
        out["token_pressure"] = {
            "last_prompt_tokens": ps4.get("last_prompt_tokens"),
            "last_cached_tokens": ps4.get("last_cached_tokens"),
            "kv_efficiency": round((ps4.get("last_cached_tokens") or 0) / max(1, ps4.get("last_prompt_tokens") or 1), 4),
        }
    _print_json(out)
    return 0 if out.get("hub_ok") else 1


def cmd_refresh(args: argparse.Namespace) -> int:
    payload: dict = {"inject_continuation": bool(args.inject_continuation)}
    if args.objective:
        payload["objective"] = args.objective
    if args.messages:
        msgs_path = Path(args.messages)
        payload["messages"] = json.loads(msgs_path.read_text(encoding="utf-8"))
    result = _http_json("POST", f"{args.hub}/api/sessions/{args.session}/refresh-context", args.token, payload)
    _print_json(result)
    if not result.get("ok"):
        return 1
    if args.inject_continuation:
        cont = result.get("continuation") or {}
        cursor = (cont.get("message") or "").replace("Continuation queued: ", "")
        print("\n--- continuation turn via /api/chat/stream (streaming) ---")
        return _stream_continuation(args, cursor or "Continue the pending next step.")
    return 0


def _stream_continuation(args: argparse.Namespace, message: str) -> None:
    """Fire the continuation turn and stream progress lines (never goes silent)."""
    import urllib.request

    req = urllib.request.Request(
        f"{args.hub}/api/chat/stream",
        data=json.dumps(
            {
                "thread_id": args.session,
                "messages": [{"role": "user", "content": message}],
                "title": f"Continuation ({args.session})",
            }
        ).encode("utf-8"),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "text/event-stream")
    if args.token:
        req.add_header("X-Garlic-Token", args.token)
    t0 = time.time()
    deltas = 0
    final_metrics: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310 (trusted local hub)
            buf = b""
            while True:
                chunk = resp.readline()
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    try:
                        evt = json.loads(payload)
                    except Exception:
                        continue
                    et = evt.get("type")
                    if et == "content_delta":
                        deltas += 1
                        if deltas == 1 or deltas % 25 == 0:
                            print(f"  [continuation +{time.time() - t0:5.1f}s] {deltas} content delta(s)...", flush=True)
                    elif et == "metrics":
                        final_metrics = evt
                        print(
                            f"  [continuation done +{time.time() - t0:5.1f}s] prompt={evt.get('prompt_tokens')} "
                            f"cached={evt.get('cached_tokens')} ttft={evt.get('ttft_ms')}ms",
                            flush=True,
                        )
                    elif et == "working_memory":
                        print(f"  [wm:{evt.get('event')}] {json.dumps(evt.get('detail'))[:160]}", flush=True)
                    elif et == "error":
                        print(f"  [error] {str(evt.get('message'))[:200]}", flush=True)
                    if time.time() - t0 - (getattr(_stream_continuation, "_last_beat", 0) or 0) >= 30:
                        _stream_continuation._last_beat = time.time() - t0
                        print(f"  [continuation +{time.time() - t0:5.1f}s] waiting (reasoning/prefill)...", flush=True)
    except Exception as exc:
        print(f"  [continuation stream ended] {exc}")
    print(f"continuation summary: {deltas} delta(s), {time.time() - t0:.1f}s, metrics={bool(final_metrics)}")
    return 0
    return 0


def cmd_handoff(args: argparse.Namespace) -> int:
    mem = _http_json("GET", f"{args.hub}/api/sessions/{args.session}/memory", args.token)
    if not mem.get("ok"):
        _print_json({"ok": False, "error": mem.get("error", "memory unavailable")})
        return 1
    payload = {
        "handoff_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_session_id": args.session,
        "epoch": mem.get("epoch"),
        "anchored_turns": mem.get("anchored_turns"),
        "facts_count": mem.get("facts_count"),
        "state_vector": mem.get("vector_text"),
        "token_pressure": mem.get("token_pressure"),
        "bootstrap_instruction": (
            "Start a new session and paste state_vector as the <WORKING_MEMORY_STATE_VECTOR> system block; "
            "treat [VERIFIED] facts as ground truth and resume from NEXT_STEP_CURSOR."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"handoff written: {out_path} ({out_path.stat().st_size} bytes, epoch {payload['epoch']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Garlic LLM Auto-Context Refresh CLI")
    parser.add_argument("--hub", default=DEFAULT_HUB, help="control plane base URL")
    parser.add_argument("--token", default=os.environ.get("GARLIC_HUB_TOKEN", ""), help="LAN auth token")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="print token pressure, epoch, KV ratio, live State Vector")
    p_inspect.add_argument("--session", required=True)
    p_inspect.add_argument("--show-vector", action="store_true")
    p_inspect.set_defaults(func=cmd_inspect)

    p_refresh = sub.add_parser("refresh", help="rollover: compile + checkpoint + refresh context, optional continuation")
    p_refresh.add_argument("--session", required=True)
    p_refresh.add_argument("--inject-continuation", action="store_true")
    p_refresh.add_argument("--objective", default="")
    p_refresh.add_argument("--messages", default="", help="optional JSON file with the session message list")
    p_refresh.set_defaults(func=cmd_refresh)

    p_handoff = sub.add_parser("handoff", help="export a portable State Vector payload")
    p_handoff.add_argument("--session", required=True)
    p_handoff.add_argument("--out", required=True)
    p_handoff.set_defaults(func=cmd_handoff)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
