"""
Auto-Compaction & Anti-Thrash Context Governor + seamless Auto-Context Refresh.

Dual-watermark lifecycle controller for long-horizon tasks on the PS4 27B:

- Soft Compaction (60% of the KV-safe budget, or >6 raw turns): deterministic
  shrink of raw tool outputs older than 2 turns into 2-line Fact Digests with
  spool refs. Facts stay in SQLite; the session keeps moving without a reset.
- Hard Auto-Context Refresh / Rollover (78%, explicit /refresh | /compact, or
  Anti-Thrash trigger): freezes the epoch, writes an atomic JSON + Markdown
  checkpoint to <llm_home>/state_vectors/, compiles the Task State Vector
  (Stage A deterministic, optional Stage B bounded PS4 pass with seamless
  fallback), then remounts Zone 0 (byte-identical static prefix) + Zone 1
  (newly compiled vector) + a Continuation Framing Directive.

The Anti-Thrash guard detects reasoning-only rounds while a tool action is
pending and fires a single-shot recovery nudge instead of dropping the task.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .budget import estimate_units, summarize_tool_output_one_line
from .working_memory import (
    WorkingMemoryService,
    collapse_repeated_lines,
    compile_state_vector,
)

log = logging.getLogger(__name__)

CONTINUATION_FRAMING = (
    "Your previous context window was auto-refreshed. The "
    "<WORKING_MEMORY_STATE_VECTOR> above is the verified, ground-truth state of "
    "this task: treat its [VERIFIED] facts as established — do NOT re-run completed "
    "discovery unless a fact is invalidated. Continue from NEXT_STEP_CURSOR."
)

ANTI_THRASH_NUDGE = (
    "State Vector shows pending next step `{cursor}`; emit the exact tool call now "
    "without re-deliberating."
)

FORCED_REFRESH_RE = re.compile(r"(?i)^\s*/(refresh|compact)\b")


@dataclass
class Watermarks:
    effective_budget: int
    soft: int
    hard: int


@dataclass
class GovernorDecision:
    action: str  # "none" | "soft_compact" | "hard_refresh"
    est_used: int
    watermarks: Watermarks
    reason: str = ""
    epoch: int = 1


@dataclass
class RolloverResult:
    ok: bool
    epoch: int
    vector_text: str
    checkpoint_path: str | None
    anchored_turns: int
    token_estimate: int
    stage_b_used: bool
    facts_count: int
    objective: str | None = None
    next_step_cursor: str | None = None
    decisions_locked: list[str] = field(default_factory=list)
    error: str = ""


def split_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group a message list into turns from the END: a user message plus the
    assistant/tool messages that follow it form one turn. System messages stay
    attached to the leading block."""
    msgs = [m for m in messages if m.get("role") != "system"]
    if not msgs:
        return []
    turns: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for m in msgs:
        if m.get("role") == "user" and cur:
            turns.append(cur)
            cur = []
        cur.append(m)
    if cur:
        turns.append(cur)
    return turns


def _digest_block(
    block: list[dict[str, Any]],
    spool_hint: str = "",
    compact_old_prose: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically shrink raw tool outputs (and optionally oversized older
    assistant prose blocks during explicit compaction) to compact digests."""
    out: list[dict[str, Any]] = []
    for m in block:
        copied = dict(m)
        if m.get("role") in ("tool",) or (
            m.get("role") == "user" and str(m.get("content") or "").startswith("[Tool Output for ")
        ):
            raw = str(m.get("content") or "")
            if "[spool_ref:" not in raw:
                one = summarize_tool_output_one_line(copied)
                m_spool = re.search(r"Full output saved to:\s*([^\]]+)\]", raw)
                ref = (m_spool.group(1).strip() if m_spool else spool_hint) or "session transcript"
                keys = re.findall(r'"([A-Za-z_][A-Za-z0-9_]{1,40})"\s*:', raw)[:8]
                key_note = f" | keys: {', '.join(keys)}" if keys else ""
                copied["content"] = f"{one}\n[spool_ref: {ref}{key_note}]"
        elif compact_old_prose and m.get("role") == "assistant":
            raw = str(m.get("content") or "")
            if len(raw) > 700 and "[compacted_turn_summary]" not in raw:
                lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                head = " ".join(lines[:3])[:320]
                tail = " ".join(lines[-2:])[:200] if len(lines) > 3 else ""
                summary = f"{head} ... {tail}".strip() if tail else head
                copied["content"] = f"{summary}\n[compacted_turn_summary]"
        out.append(copied)
    return out


class ContextGovernor:
    """Dual-watermark governor bound to a WorkingMemoryService."""

    def __init__(self, wm: WorkingMemoryService) -> None:
        self.wm = wm

    # -- watermarks ---------------------------------------------------------
    def watermarks(self, max_context_budget: int) -> Watermarks:
        cfg = self.wm.cfg
        eff = cfg.effective_budget(max_context_budget)
        return Watermarks(
            effective_budget=eff,
            soft=int(eff * cfg.soft_watermark),
            hard=int(eff * cfg.hard_watermark),
        )

    def decide(
        self,
        session_id: str,
        est_used: int,
        max_context_budget: int,
        raw_turn_count: int,
        force: str = "",
    ) -> GovernorDecision:
        wm = self.watermarks(max_context_budget)
        epoch = self.wm.db.current_epoch(session_id) if self.wm.enabled and self.wm.db else 1
        if force in ("refresh", "compact"):
            return GovernorDecision("hard_refresh", est_used, wm, reason=f"explicit /{force}", epoch=epoch)
        if est_used >= wm.hard:
            return GovernorDecision("hard_refresh", est_used, wm, reason="hard watermark", epoch=epoch)
        if est_used >= wm.soft or raw_turn_count > 6:
            return GovernorDecision("soft_compact", est_used, wm, reason="soft watermark", epoch=epoch)
        return GovernorDecision("none", est_used, wm, epoch=epoch)

    # -- Zone 2 window --------------------------------------------------------
    def apply_hot_window(
        self,
        messages: list[dict[str, Any]],
        anchored_turns: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Keep every turn at or after the epoch anchor (append-only growth).

        The PS4 KV prefix cache requires each request to EXTEND the previous one;
        sliding the front of the window would bust it on every turn. `hot_turns` is
        therefore the number of turns RETAINED AT ROLLOVER TIME (the anchor), and
        the window then grows verbatim until the next rollover. Returns
        (window, dropped_turns)."""
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        turns = split_turns(rest)
        anchor = min(max(0, anchored_turns), max(0, len(turns) - 1))
        visible = turns[anchor:]
        dropped = anchor
        flat = [m for t in visible for m in t]
        return sys_msgs + flat, dropped

    # -- soft compaction -------------------------------------------------------
    def soft_compact(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        compact_old_prose: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        """Shrink tool outputs (and optionally long prose) older than 2 turns to compact digests."""
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        turns = split_turns(rest)
        if not turns:
            return messages, 0
        if self.wm.enabled and self.wm.db and len(turns) > 2:
            self.wm.ingest_conversation_turns(session_id, turns[:-2])
        out_turns: list[list[dict[str, Any]]] = []
        digested = 0
        for idx, block in enumerate(turns):
            if idx < len(turns) - 2:
                new_block = _digest_block(block, compact_old_prose=compact_old_prose)
                for before, after in zip(block, new_block, strict=True):
                    if len(str(after.get("content") or "")) < len(str(before.get("content") or "")):
                        digested += 1
                out_turns.append(new_block)
            else:
                out_turns.append(block)
        if self.wm.enabled and self.wm.db and digested:
            flat = [m for t in out_turns for m in t]
            self.wm.record_turn(session_id, _turn_digest(flat))
        return sys_msgs + [m for t in out_turns for m in t], digested

    # -- hard rollover ----------------------------------------------------------
    async def rollover(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        objective: str | None,
        stage_b_fn: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
        state_vectors_dir: Path | None = None,
    ) -> RolloverResult:
        """Freeze the epoch, checkpoint to disk, compile the new State Vector."""
        if not self.wm.enabled or self.wm.db is None:
            return RolloverResult(False, 1, "", None, 0, 0, False, 0, error="working memory unavailable")
        db = self.wm.db
        prev_epoch = db.current_epoch(session_id)
        new_epoch = prev_epoch + 1
        rest = [m for m in messages if m.get("role") != "system"]
        turns = split_turns(rest)
        # Retain up to hot_turns newest turns verbatim, dynamically tightening if
        # oversized essay turns would exceed 40% of the KV-safe effective budget.
        retain = max(1, self.wm.cfg.hot_turns)
        hot_token_cap = max(1600, int(self.wm.cfg.effective_budget(16384) * 0.38))
        while retain > 1 and turns:
            candidate_msgs = [m for t in turns[max(0, len(turns) - retain) :] for m in t]
            if estimate_units(candidate_msgs) <= hot_token_cap:
                break
            retain -= 1
        anchored_turns = max(0, len(turns) - retain)

        # Ingest conversational & tool turns so pure chat sessions also populate L1/L2 facts.
        ingest_slice = turns[:anchored_turns] if anchored_turns > 0 else turns
        if ingest_slice:
            self.wm.ingest_conversation_turns(session_id, ingest_slice)

        # Stage A: deterministic compile (<50 ms).
        t0 = time.perf_counter()
        stage_a = compile_state_vector(
            db,
            session_id,
            new_epoch,
            objective=objective,
            max_facts=self.wm.cfg.max_facts_in_vector,
            token_budget=self.wm.cfg.l1_token_budget,
        )
        stage_a_ms = (time.perf_counter() - t0) * 1000.0

        vector_text = stage_a
        stage_b_used = False
        next_step_cursor: str | None = None
        decisions_locked: list[str] = []
        objective_final = objective
        if stage_b_fn is not None:
            try:
                import asyncio

                stage_b = await asyncio.wait_for(stage_b_fn(stage_a), timeout=12.0)
            except Exception as exc:
                log.info("Stage B semantic pass unavailable, Stage A fallback: %s", exc)
                stage_b = None
            if isinstance(stage_b, dict) and stage_b.get("ok"):
                stage_b_used = True
                raw_cursor = stage_b.get("next_step_cursor")
                if raw_cursor and str(raw_cursor).strip().lower() not in ("none", "null", "n/a"):
                    next_step_cursor = str(raw_cursor).strip()
                decisions_locked = [str(d).strip() for d in (stage_b.get("decisions_locked") or []) if str(d).strip()]
                objective_final = str(stage_b.get("objective") or "").strip() or objective
                if stage_b.get("vector_text"):
                    vector_text = str(stage_b["vector_text"])
                else:
                    vector_text = compile_state_vector(
                        db,
                        session_id,
                        new_epoch,
                        objective=objective_final,
                        next_step_cursor=next_step_cursor,
                        decisions_locked=decisions_locked,
                        max_facts=self.wm.cfg.max_facts_in_vector,
                        token_budget=self.wm.cfg.l1_token_budget,
                    )

        token_estimate = estimate_units(vector_text)

        # Atomic checkpoint: JSON + Markdown sidecar in state_vectors/.
        checkpoint_path: str | None = None
        if state_vectors_dir is not None:
            state_vectors_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_id": session_id,
                "epoch": new_epoch,
                "prev_epoch": prev_epoch,
                "created_at": time.time(),
                "token_estimate": token_estimate,
                "facts_count": db.facts_count(session_id),
                "anchored_turns": anchored_turns,
                "objective": objective_final,
                "next_step_cursor": next_step_cursor,
                "decisions_locked": decisions_locked,
                "state_vector": vector_text,
                "stage_b_used": stage_b_used,
                "stage_a_compile_ms": round(stage_a_ms, 2),
            }
            json_path = state_vectors_dir / f"{session_id}_epoch_{new_epoch}.json"
            tmp = json_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(json_path)
            md_path = state_vectors_dir / f"{session_id}_epoch_{new_epoch}.md"
            md_tmp = md_path.with_suffix(".md.tmp")
            md_tmp.write_text(
                f"# State Vector — {session_id} epoch {new_epoch}\n\n"
                f"- created: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"- tokens: {token_estimate}\n"
                f"- facts: {payload['facts_count']}\n"
                f"- anchored_turns: {anchored_turns}\n"
                f"- stage_b_used: {stage_b_used}\n\n"
                f"```xml\n{vector_text}\n```\n",
                encoding="utf-8",
            )
            md_tmp.replace(md_path)
            checkpoint_path = str(json_path)

        db.save_epoch(
            session_id,
            new_epoch,
            vector_text,
            checkpoint_path,
            token_estimate,
            db.facts_count(session_id),
            anchored_turns,
        )
        if self.wm.enabled and self.wm.db:
            self.wm.record_turn(
                session_id,
                f"[EPOCH ROLLOVER {prev_epoch}->{new_epoch}] anchored_turns={anchored_turns} "
                f"tokens={token_estimate} stage_b={stage_b_used}",
            )
        return RolloverResult(
            ok=True,
            epoch=new_epoch,
            vector_text=vector_text,
            checkpoint_path=checkpoint_path,
            anchored_turns=anchored_turns,
            token_estimate=token_estimate,
            stage_b_used=stage_b_used,
            facts_count=db.facts_count(session_id),
            objective=objective_final,
            next_step_cursor=next_step_cursor,
            decisions_locked=decisions_locked,
        )


def _turn_digest(messages: list[dict[str, Any]], max_chars: int = 500) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "?")
        content = str(m.get("content") or "")
        if m.get("tool_calls"):
            names = [str((tc.get("function") or {}).get("name") or "?") for tc in m["tool_calls"]]
            content = f"tool_calls: {', '.join(names)}"
        parts.append(f"{role}: {' '.join(content.split())[:160]}")
    return " | ".join(parts)[:max_chars]


class AntiThrashGuard:
    """Detects deliberation stalls and produces a single-shot recovery nudge."""

    def __init__(self, reasoning_budget: int = 900) -> None:
        self.reasoning_budget = reasoning_budget
        self._fired: set[str] = set()

    def reset(self, session_id: str) -> None:
        self._fired.discard(session_id)

    def should_nudge(
        self,
        session_id: str,
        reasoning_text: str,
        tool_calls_pending: bool,
        close_tools: bool,
    ) -> str | None:
        if close_tools or not tool_calls_pending or session_id in self._fired:
            return None
        reasoning_chars = len(reasoning_text or "")
        if reasoning_chars < self.reasoning_budget:
            return None
        self._fired.add(session_id)
        cursor = "see NEXT_STEP_CURSOR in the State Vector"
        if self.wm_cursor_provider is not None:
            try:
                provided = self.wm_cursor_provider(session_id)
                if provided:
                    cursor = provided
            except Exception:
                pass
        return ANTI_THRASH_NUDGE.format(cursor=cursor)

    wm_cursor_provider: Callable[[str], str | None] | None = None


def forced_refresh_command(user_text: str) -> str:
    """Return 'refresh' | 'compact' | '' for explicit slash commands."""
    m = FORCED_REFRESH_RE.match(user_text or "")
    return m.group(1).lower() if m else ""


_REFRESH_TOKEN_ANYWHERE_RE = re.compile(r"(?i)\s*/(refresh|compact)\b")


def strip_refresh_command(user_text: str) -> str:
    """Remove the /refresh | /compact token from the user text sent to the model."""
    return _REFRESH_TOKEN_ANYWHERE_RE.sub("", user_text or "").strip()


def attach_delta_to_latest_user(messages: list[dict[str, Any]], delta: str) -> list[dict[str, Any]]:
    """Attach the volatile <STATE_DELTA> footer to the newest user message (Zone 2 tail)."""
    if not delta:
        return messages
    copied = [dict(m) for m in messages]
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user" and isinstance(copied[idx].get("content"), str):
            existing = copied[idx]["content"]
            existing = re.sub(r"\n*<STATE_DELTA>[\s\S]*?</STATE_DELTA>\s*$", "", existing).rstrip()
            copied[idx]["content"] = f"{existing}\n\n{delta}" if existing else delta
            return copied
    copied.append({"role": "user", "content": delta})
    return copied


def nudge_latest_user(messages: list[dict[str, Any]], nudge: str) -> list[dict[str, Any]]:
    copied = [dict(m) for m in messages]
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user" and isinstance(copied[idx].get("content"), str):
            copied[idx]["content"] = copied[idx]["content"] + "\n\n[SYSTEM NUDGE] " + nudge
            return copied
    copied.append({"role": "user", "content": "[SYSTEM NUDGE] " + nudge})
    return copied


__all__ = [
    "AntiThrashGuard",
    "CONTINUATION_FRAMING",
    "ContextGovernor",
    "GovernorDecision",
    "RolloverResult",
    "Watermarks",
    "attach_delta_to_latest_user",
    "collapse_repeated_lines",
    "forced_refresh_command",
    "nudge_latest_user",
    "split_turns",
]
