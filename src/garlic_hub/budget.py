"""
Dynamic context-window budgeting, atomic turn trimming, tool-output word capping,
configurable reasoning-tag streaming parser, and JSON prompt-fallback tool parser.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any


def estimate_units(obj: Any) -> int:
    """Fast character-based context unit estimator (~3.6 chars per unit + framing overhead)."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        return max(1, len(obj) // 3)
    raw = json.dumps(obj, ensure_ascii=False)
    return max(1, len(raw) // 3)


def trim_conversation_to_budget(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_output_units: int,
    budget_units: int,
) -> tuple[list[dict[str, Any]], int]:
    """
    Trim oldest middle turns (keeping tool_call + tool_result blocks atomic)
    so total input + reserved output fits safely inside the active model's budget.
    """
    tool_overhead = estimate_units(tools) if tools else 0
    target_input = max(512, budget_units - min(max_output_units, budget_units // 3) - tool_overhead)

    sys_msgs: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system" and not rest:
            sys_msgs.append(m)
        else:
            rest.append(m)

    # Group assistant tool_calls + immediately following tool responses into atomic blocks
    blocks: list[list[dict[str, Any]]] = []
    idx = 0
    while idx < len(rest):
        cur = rest[idx]
        if cur.get("role") == "assistant" and cur.get("tool_calls"):
            grp = [cur]
            idx += 1
            while idx < len(rest) and rest[idx].get("role") == "tool":
                grp.append(rest[idx])
                idx += 1
            blocks.append(grp)
        else:
            blocks.append([cur])
            idx += 1

    def calc_total(blks: list[list[dict[str, Any]]]) -> int:
        flat = sys_msgs + [m for b in blks for m in b]
        return estimate_units(flat) + tool_overhead

    while len(blocks) > 1 and calc_total(blocks) > target_input:
        # Preserve the newest turn(s); drop the oldest non-system block
        blocks.pop(0)

    final_msgs = sys_msgs + [m for b in blocks for m in b]
    return final_msgs, estimate_units(final_msgs) + tool_overhead


def cap_tool_output(
    text: str,
    word_cap: int,
    overflow_dir: Path,
    prefix: str = "tool_out",
) -> str:
    """
    Cap tool responses to `word_cap` words so no tool result ever overflows the PS4 model's
    active context window. Saves the complete untruncated output to disk when trimmed.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "(no output)"

    words = cleaned.split()
    if len(words) <= word_cap:
        return cleaned

    overflow_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = overflow_dir / f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}.txt"
    out_file.write_text(cleaned, encoding="utf-8")

    preview = " ".join(words[:word_cap])
    return (
        f"{preview}\n\n"
        f"[Output capped at {word_cap}/{len(words)} words for active model context safety. "
        f"Full output saved to: {out_file}]"
    )


class ReasoningStreamParser:
    """
    Streaming parser that separates reasoning tags (<think>...</think> or <thought>...</thought>)
    from visible assistant text according to model profile ('auto', 'think', 'thought', 'none').
    """

    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode.lower().strip()
        self.in_reasoning = False
        self.active_close_tag = "</think>"
        self.buf = ""

    def _allowed_tags(self) -> list[tuple[str, str]]:
        if self.mode == "none":
            return []
        if self.mode == "think":
            return [("<think>", "</think>")]
        if self.mode == "thought":
            return [("<thought>", "</thought>")]
        return [("<think>", "</think>"), ("<thought>", "</thought>")]

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """Return list of ('reasoning' | 'content', text_piece) tuples."""
        if not chunk:
            return []
        if self.mode == "none":
            return [("content", chunk)]

        self.buf += chunk
        events: list[tuple[str, str]] = []
        tags = self._allowed_tags()

        while self.buf:
            low = self.buf.lower()
            if self.in_reasoning:
                end_idx = low.find(self.active_close_tag)
                if end_idx == -1:
                    keep = len(self.active_close_tag) - 1
                    if len(self.buf) > keep:
                        events.append(("reasoning", self.buf[:-keep]))
                        self.buf = self.buf[-keep:]
                    break
                if end_idx > 0:
                    events.append(("reasoning", self.buf[:end_idx]))
                self.buf = self.buf[end_idx + len(self.active_close_tag) :]
                self.in_reasoning = False
            else:
                best_pos = -1
                best_pair: tuple[str, str] | None = None
                for open_t, close_t in tags:
                    pos = low.find(open_t)
                    if pos != -1 and (best_pos == -1 or pos < best_pos):
                        best_pos = pos
                        best_pair = (open_t, close_t)

                if best_pair is None:
                    # Hold back any trailing partial prefix of an opening tag
                    hold = 0
                    max_open = max((len(o) for o, _ in tags), default=0)
                    for k in range(min(max_open - 1, len(self.buf)), 0, -1):
                        suffix = self.buf[-k:].lower()
                        if any(o.startswith(suffix) for o, _ in tags):
                            hold = k
                            break
                    emit = self.buf[:-hold] if hold else self.buf
                    if emit:
                        events.append(("content", emit))
                    self.buf = self.buf[-hold:] if hold else ""
                    break

                if best_pos > 0:
                    events.append(("content", self.buf[:best_pos]))
                self.buf = self.buf[best_pos + len(best_pair[0]) :]
                self.in_reasoning = True
                self.active_close_tag = best_pair[1]

        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "reasoning" if self.in_reasoning else "content"
        rem = self.buf
        self.buf = ""
        return [(kind, rem)]


def build_json_fallback_tool_prompt(tools: list[dict[str, Any]]) -> str:
    """Build compact structured JSON tool instructions for models without native OpenAI function calling."""
    specs = []
    for t in tools:
        fn = t.get("function", {})
        specs.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            }
        )
    schema_json = json.dumps(specs, ensure_ascii=False)
    return (
        "You have access to the following local tools:\n"
        f"{schema_json}\n\n"
        "When you need to call a tool, output ONLY a JSON block in this exact format:\n"
        '```json\n{"tool_call": {"name": "<tool_name>", "arguments": {<args>}}}\n```\n'
        "After receiving the tool output, continue reasoning or provide your final answer."
    )


def extract_json_tool_calls(text: str, allowed_names: set[str]) -> tuple[list[dict[str, Any]], str]:
    """
    Detect structured JSON tool calls emitted in prompt-fallback mode.
    Returns (openai_formatted_tool_calls, cleaned_visible_text).
    """
    if not text or "tool_call" not in text:
        return [], text

    calls: list[dict[str, Any]] = []
    cleaned = text

    patterns = [
        r"```(?:json)?\s*(\{[\s\S]*?\"tool_call\"[\s\S]*?\})\s*```",
        r"(\{\s*\"tool_call\"\s*:\s*\{[\s\S]*?\}\s*\})",
    ]
    for pat in patterns:
        for m in list(re.finditer(pat, cleaned)):
            candidate = m.group(1)
            try:
                parsed = json.loads(candidate)
            except Exception:
                continue
            tc = parsed.get("tool_call") if isinstance(parsed, dict) else None
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "").strip()
            if name not in allowed_names:
                continue
            args = tc.get("arguments") or {}
            args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
            )
            cleaned = cleaned.replace(m.group(0), "").strip()
        if calls:
            break

    return calls, cleaned
