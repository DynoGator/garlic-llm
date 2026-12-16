"""
Dynamic context-window budgeting, atomic turn trimming, tool-output word capping,
configurable reasoning-tag streaming parser, and JSON prompt-fallback tool parser.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_TOOL_MAX_WORDS = 400
CHARS_PER_WORD_CAP = 6.5  # ~400 words -> ~2,600 chars


def estimate_units(obj: Any) -> int:
    """Fast character-based context unit estimator (~3 chars per token + framing overhead)."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        return max(1, len(obj) // 3)
    raw = json.dumps(obj, ensure_ascii=False)
    return max(1, len(raw) // 3)


def _is_tool_message(msg: dict[str, Any]) -> bool:
    role = msg.get("role")
    if role == "tool":
        return True
    if role == "user" and str(msg.get("content") or "").startswith("[Tool Output for "):
        return True
    return False


def summarize_tool_output_one_line(msg: dict[str, Any]) -> str:
    """Compact an older tool output message into a single-line summary for pre-flight context safety."""
    raw = str(msg.get("content") or "")
    role = msg.get("role")
    is_fallback_user = role == "user" and raw.startswith("[Tool Output for ")

    if is_fallback_user:
        head, _, body = raw.partition("\n")
        tool_name = head.removeprefix("[Tool Output for ").split("]", 1)[0].strip() or "tool"
    else:
        tool_name = str(msg.get("name") or "tool").strip() or "tool"
        body = raw

    if "\n" not in raw and "[Compacted " in raw:
        return raw

    m_saved = re.search(r"saved to:\s*([^\]]+)\]", raw, re.IGNORECASE)
    saved_note = f" | full: {m_saved.group(1).strip()}" if m_saved else ""

    stripped_body = re.sub(
        r"\[(?:Output capped|Full (?:raw )?output saved to:|Tool result shortened)[^\]]*\]",
        "",
        body,
        flags=re.IGNORECASE,
    )
    flat_preview = " ".join(stripped_body.split())[:96]
    if len(" ".join(stripped_body.split())) > 96:
        flat_preview = flat_preview.rstrip() + "..."
    if not flat_preview:
        flat_preview = "(empty)"

    summary = f"[Compacted {tool_name} ({len(raw)} chars): {flat_preview}{saved_note}]"
    if is_fallback_user:
        return f"[Tool Output for {tool_name}]: {summary}"
    return summary


def trim_conversation_to_budget(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_output_units: int,
    budget_units: int,
    context_length: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Pre-flight context-window safety trimmer:
      1. If estimated prompt tokens exceed 80% of the active model's context window (or target input budget),
         compact older tool outputs in-memory to 1-line summaries FIRST (leaving session .json untouched).
      2. If still over budget, drop oldest middle turn blocks atomically (tool_calls + tool results together).
      3. If the newest tool block alone still exceeds budget, shorten it non-destructively.
    """
    copied_all = [dict(m) for m in messages]
    tool_overhead = estimate_units(tools) if tools else 0
    budget_input = max(512, budget_units - min(max_output_units, budget_units // 3) - tool_overhead)

    if context_length and context_length > 0:
        eighty_pct_prompt_limit = max(256, int(context_length * 0.80) - tool_overhead)
        target_input = min(budget_input, eighty_pct_prompt_limit)
    else:
        target_input = budget_input

    # Pass 1: Compact older tool outputs in-memory to 1-line summaries when over 80% / target_input
    if estimate_units(copied_all) + tool_overhead > target_input:
        trailing_tool_start = len(copied_all)
        while trailing_tool_start > 0 and _is_tool_message(copied_all[trailing_tool_start - 1]):
            trailing_tool_start -= 1

        older_tool_indices = [
            i for i in range(0, trailing_tool_start) if _is_tool_message(copied_all[i])
        ]
        for idx_t in older_tool_indices:
            copied_all[idx_t]["content"] = summarize_tool_output_one_line(copied_all[idx_t])

    sys_msgs: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for m in copied_all:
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
    used = estimate_units(final_msgs) + tool_overhead
    if used > target_input:
        # The newest tool block is atomic, so dropping it would erase the results the
        # model needs in order to answer. Copy and shorten those tool texts instead.
        final_msgs = _shrink_newest_tool_block(final_msgs, target_input, tool_overhead)
        used = estimate_units(final_msgs) + tool_overhead
    return final_msgs, used


_TOOL_RESULT_KEEP_CHARS = 480


def _shrink_newest_tool_block(
    messages: list[dict[str, Any]],
    target_input: int,
    tool_overhead: int,
) -> list[dict[str, Any]]:
    """Copy the message list and clip the newest run of tool results until the estimate fits.

    Callers share these dicts with the persisted transcript. This function never mutates them.
    """
    copied = [dict(m) for m in messages]
    last = len(copied) - 1
    if last < 0 or not _is_tool_message(copied[last]):
        return copied
    first = last
    while first - 1 >= 0 and _is_tool_message(copied[first - 1]):
        first -= 1

    def total() -> int:
        return estimate_units(copied) + tool_overhead

    for _ in range(24):
        if total() <= target_input:
            break
        idx = max(range(first, last + 1), key=lambda i: len(str(copied[i].get("content") or "")))
        content = str(copied[idx].get("content") or "")
        if len(content) <= _TOOL_RESULT_KEEP_CHARS:
            break
        new_len = max(_TOOL_RESULT_KEEP_CHARS, len(content) // 2)
        copied[idx]["content"] = (
            content[:new_len].rstrip()
            + "\n\n[Tool result shortened to fit the model context budget. "
            "The full result is in the session transcript.]"
        )
    return copied


_EXISTING_SAVED_FOOTER_RE = re.compile(
    r"\n\n\[(?:Output capped at [^\]]*?Full output saved to:|Full output saved to:)\s*([^\]]+)\]\s*$",
    re.IGNORECASE,
)


def cap_tool_output(
    text: str,
    max_words: int | None = None,
    label: str | Path | None = None,
    prefix: str | None = None,
    *,
    word_cap: int | None = None,
    overflow_dir: Path | None = None,
    max_chars: int | None = None,
) -> str:
    """
    Central tool-response budget guard (`cap_tool_output(text, max_words, label)`):
      - Enforces BOTH `max_words` (default 400) and `max_chars` (~6.5 chars/word -> ~2,600 chars default)
        so space-free minified JSON/code can never blow out PS4 context.
      - Always saves the full raw output to `<llm_home>/tmp/<label>_<timestamp>.txt` and includes that path.
    """
    effective_words = max(
        25,
        int(max_words if max_words is not None else (word_cap if word_cap is not None else DEFAULT_TOOL_MAX_WORDS)),
    )
    effective_chars = max(
        200,
        int(max_chars if max_chars is not None else round(effective_words * CHARS_PER_WORD_CAP)),
    )

    if isinstance(label, Path):
        resolved_dir = label
        resolved_label = str(prefix or "tool_out")
    else:
        resolved_label = str(label or prefix or "tool_out")
        if overflow_dir is not None:
            resolved_dir = overflow_dir
        else:
            llm_home = Path(
                os.environ.get("GARLIC_LLM_HOME")
                or os.environ.get("LLM_HOME")
                or (Path.home() / "Desktop" / "memory")
            ).expanduser().resolve()
            resolved_dir = llm_home / "tmp"

    raw_input = (text or "").strip()

    # Idempotency guard: if already processed by cap_tool_output and fits current limits, avoid double-wrapping
    existing_match = _EXISTING_SAVED_FOOTER_RE.search(raw_input)
    if existing_match:
        body_without_footer = raw_input[: existing_match.start()].strip()
        if len(body_without_footer.split()) <= effective_words and len(body_without_footer) <= effective_chars:
            return raw_input
        raw_input = body_without_footer

    safe_label = re.sub(r"[^A-Za-z0-9_.\-]+", "_", resolved_label).strip("_") or "tool"
    resolved_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    stamp = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{int((now % 1) * 1_000_000):06d}_{uuid.uuid4().hex[:4]}"
    out_file = resolved_dir / f"{safe_label}_{stamp}.txt"
    out_file.write_text(raw_input if raw_input else "(no output)", encoding="utf-8")

    if not raw_input:
        return f"(no output)\n\n[Full output saved to: {out_file}]"

    # Smart output hygiene: collapse repetitive log-spam lines (e.g. 25 identical
    # HTTP 200 log lines) BEFORE the word/char caps, while preserving
    # high-entropy lines (code defs, tracebacks, JSON schemas, URLs). The raw
    # spool file above keeps the uncollapsed output for on-demand line slices.
    from .working_memory import collapse_repeated_lines

    collapsed_input, _collapse_stats = collapse_repeated_lines(raw_input, spool_ref=str(out_file))
    if collapsed_input.strip():
        raw_input = collapsed_input

    words = raw_input.split()
    exceeds_words = len(words) > effective_words
    exceeds_chars = len(raw_input) > effective_chars

    if not exceeds_words and not exceeds_chars:
        return f"{raw_input}\n\n[Full output saved to: {out_file}]"

    # Name the ceiling that actually bound. A char-only cut must not print an
    # inverted word fraction such as "520/250 words".
    if exceeds_words:
        preview = " ".join(words[:effective_words])
        if len(preview) > effective_chars:
            preview = preview[:effective_chars].rstrip()
        notice = (
            f"[Output capped at {effective_words}/{len(words)} words "
            f"for active model context safety. Full output saved to: {out_file}]"
        )
    else:
        preview = raw_input[:effective_chars].rstrip()
        notice = (
            f"[Output capped at {effective_chars}/{len(raw_input)} chars "
            f"for active model context safety. Full output saved to: {out_file}]"
        )
    return f"{preview}\n\n{notice}"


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


TRUNCATED_TOOL_CALL_NOTICE = "[Output truncated at max_tokens — partial tool call dropped]"

_OPEN_TOOL_CALL_RE = re.compile(r"<tool_call\s*>", re.IGNORECASE)
_CLOSE_TOOL_CALL_RE = re.compile(r"</tool_call\s*>", re.IGNORECASE)
_PARTIAL_OPEN_TOOL_CALL_RE = re.compile(r"<tool_(?:c(?:a(?:l(?:l)?)?)?)?\b[^>]*$|<tool_call\b[^>]*$", re.IGNORECASE)
_FUNCTION_BLOCK_RE = re.compile(
    r"<function\s*=\s*([\"']?)([A-Za-z0-9_.\-]+)\1\s*>([\s\S]*?)</function\s*>",
    re.IGNORECASE,
)
_OPEN_FUNCTION_RE = re.compile(r"<function\s*=\s*([\"']?)([A-Za-z0-9_.\-]+)\1\s*>", re.IGNORECASE)
_CLOSE_FUNCTION_RE = re.compile(r"</function\s*>", re.IGNORECASE)
_PARTIAL_OPEN_FUNCTION_RE = re.compile(r"<function\s*=\s*([\"']?)([A-Za-z0-9_.\-]*)$", re.IGNORECASE)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter\s*=\s*([\"']?)([A-Za-z0-9_.\-]+)\1\s*>([\s\S]*?)</parameter\s*>",
    re.IGNORECASE,
)
# A max_tokens cut can land before `_` or `=`, so the held fragment is only `<tool`, `<to>`, or `<func`.
_BROKEN_TOOL_TAG_RE = re.compile(
    r"<(?:t|to|too|tool|f|fu|fun|func|funct|functi|functio|function)>",
    re.IGNORECASE,
)


def _trailing_incomplete_tool_prefix(text: str) -> int | None:
    """Index of a trailing cut-off `<tool_call` / `<function=` opener, including a mid-name cut.

    Completed `<tool_call>` and `<function=name>` tags are not prefixes: the block scanners own those.
    """
    if not text:
        return None
    last_lt = text.rfind("<")
    if last_lt < 0:
        return None
    tail = text[last_lt:]
    if len(tail) >= 80 or "\n" in tail or "\r" in tail:
        return None
    low = tail.lower()
    if _OPEN_TOOL_CALL_RE.fullmatch(tail):
        return None
    if _OPEN_FUNCTION_RE.match(tail):
        return None
    incomplete = (
        "<tool_call>".startswith(low)
        or (low.startswith("<tool_call") and ">" not in tail)
        or ("<function=".startswith(low) and not low.startswith("<function="))
        or (low.startswith("<function=") and ">" not in tail)
        or _BROKEN_TOOL_TAG_RE.fullmatch(tail) is not None
    )
    if not incomplete:
        return None
    return last_lt


def _build_param_type_map(tools_schema: list[dict[str, Any]] | None) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    for tool in tools_schema or []:
        fn = tool.get("function") or {}
        fn_name = str(fn.get("name") or "").strip()
        if not fn_name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        if isinstance(props, dict):
            mapping[fn_name] = {
                str(k): str(v.get("type", "string")).lower()
                for k, v in props.items()
                if isinstance(v, dict)
            }
    return mapping


def _coerce_xml_param_value(raw_val: str, expected_type: str | None) -> Any:
    val = re.sub(r"^\r?\n", "", raw_val, count=1)
    val = re.sub(r"\r?\n$", "", val, count=1)
    trimmed = val.strip()

    if expected_type == "integer":
        try:
            return int(trimmed)
        except ValueError:
            return val
    if expected_type == "number":
        try:
            return float(trimmed)
        except ValueError:
            return val
    if expected_type == "boolean":
        low = trimmed.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return val
    if expected_type in ("object", "array") or (expected_type is None and trimmed[:1] in ("{", "[")):
        try:
            parsed = json.loads(trimmed)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
    return val


def _make_openai_tool_call(name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    args_str = json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else str(arguments)
    return {
        "id": f"call_{uuid.uuid4().hex[:10]}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def _parse_xml_function_blocks(
    body: str,
    allowed_names: set[str],
    param_types: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for fn_m in _FUNCTION_BLOCK_RE.finditer(body):
        fn_name = fn_m.group(2).strip()
        if fn_name not in allowed_names:
            continue
        fn_body = fn_m.group(3)
        schema_for_fn = param_types.get(fn_name, {})
        args: dict[str, Any] = {}
        for p_m in _PARAM_BLOCK_RE.finditer(fn_body):
            p_name = p_m.group(2).strip()
            p_raw = p_m.group(3)
            args[p_name] = _coerce_xml_param_value(p_raw, schema_for_fn.get(p_name))
        calls.append(_make_openai_tool_call(fn_name, args))
    return calls


def _parse_json_inside_tool_call(body: str, allowed_names: set[str]) -> list[dict[str, Any]]:
    candidate = body.strip()
    if not candidate.startswith("{"):
        return []
    try:
        parsed = json.loads(candidate)
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    if isinstance(parsed.get("tool_call"), dict):
        parsed = parsed["tool_call"]
    fn_name = str(parsed.get("name") or "").strip()
    if fn_name not in allowed_names:
        return []
    args = parsed.get("arguments") or {}
    return [_make_openai_tool_call(fn_name, args)]


def extract_qwen_xml_tool_calls(
    text: str,
    allowed_names: set[str],
    tools_schema: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str, bool]:
    """
    Parse Qwen XML `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`
    (and JSON-inside-<tool_call> or bare `<function=NAME>...</function>`) blocks.
    Returns (openai_tool_calls, cleaned_visible_text, had_truncated_tool_call).
    Any unclosed trailing `<tool_call>...` fragment is dropped and replaced with a clean notice.
    """
    if not text:
        return [], text, False
    low_text = text.lower()
    if (
        "<tool_call" not in low_text
        and "<function=" not in low_text
        and "<function" not in low_text
        and _trailing_incomplete_tool_prefix(text) is None
    ):
        return [], text, False

    param_types = _build_param_type_map(tools_schema)
    calls: list[dict[str, Any]] = []
    visible_segments: list[str] = []
    had_truncated = False

    # 1. Process explicit <tool_call>...</tool_call> spans and unclosed trailing <tool_call>
    pos = 0
    while pos < len(text):
        m_open = _OPEN_TOOL_CALL_RE.search(text, pos)
        if not m_open:
            tail = text[pos:]
            m_part = _PARTIAL_OPEN_TOOL_CALL_RE.search(tail)
            held_at = _trailing_incomplete_tool_prefix(tail)
            cut = m_part.start() if m_part else None
            if held_at is not None and (cut is None or held_at < cut):
                cut = held_at
            if cut is not None:
                visible_segments.append(tail[:cut])
                had_truncated = True
            else:
                visible_segments.append(tail)
            break

        visible_segments.append(text[pos : m_open.start()])
        m_close = _CLOSE_TOOL_CALL_RE.search(text, m_open.end())
        if not m_close:
            had_truncated = True
            break

        body = text[m_open.end() : m_close.start()]
        block_calls = _parse_xml_function_blocks(body, allowed_names, param_types)
        if not block_calls:
            block_calls = _parse_json_inside_tool_call(body, allowed_names)
        calls.extend(block_calls)
        pos = m_close.end()

    remaining = "".join(visible_segments)

    # 2. Also handle bare <function=ALLOWED_NAME>...</function> (or truncated bare <function=)
    if "<function" in remaining.lower():
        bare_segments: list[str] = []
        bpos = 0
        while bpos < len(remaining):
            m_fn_open = _OPEN_FUNCTION_RE.search(remaining, bpos)
            if not m_fn_open:
                tail = remaining[bpos:]
                m_part_fn = _PARTIAL_OPEN_FUNCTION_RE.search(tail)
                held_at = _trailing_incomplete_tool_prefix(tail)
                cut = None
                if m_part_fn:
                    partial_nm = m_part_fn.group(2).strip()
                    if not partial_nm or any(n.startswith(partial_nm) for n in allowed_names):
                        cut = m_part_fn.start()
                if held_at is not None and (cut is None or held_at < cut):
                    cut = held_at
                if cut is not None:
                    bare_segments.append(tail[:cut])
                    had_truncated = True
                    break
                bare_segments.append(tail)
                break

            fn_name = m_fn_open.group(2).strip()
            if fn_name not in allowed_names:
                bare_segments.append(remaining[bpos : m_fn_open.end()])
                bpos = m_fn_open.end()
                continue

            bare_segments.append(remaining[bpos : m_fn_open.start()])
            m_fn_close = _CLOSE_FUNCTION_RE.search(remaining, m_fn_open.end())
            if not m_fn_close:
                had_truncated = True
                break

            fn_slice = remaining[m_fn_open.start() : m_fn_close.end()]
            calls.extend(_parse_xml_function_blocks(fn_slice, allowed_names, param_types))
            bpos = m_fn_close.end()
        remaining = "".join(bare_segments)

    cleaned = re.sub(r"\n{3,}", "\n\n", remaining).strip()
    if had_truncated:
        cleaned = f"{cleaned}\n\n{TRUNCATED_TOOL_CALL_NOTICE}" if cleaned else TRUNCATED_TOOL_CALL_NOTICE

    return calls, cleaned, had_truncated


class ToolCallStreamFilter:
    """
    Stateful streaming filter that holds back Qwen XML `<tool_call>...</tool_call>`
    (and bare `<function=ALLOWED>...</function>`) blocks during SSE streaming so
    raw XML — including partial fragments cut off at max_tokens — never leaks to the UI.
    """

    def __init__(self, allowed_names: set[str]) -> None:
        self.allowed_names = set(allowed_names)
        self.raw_text: str = ""
        self._buf: str = ""
        self._in_block: str | None = None

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.raw_text += chunk
        self._buf += chunk
        emitted: list[str] = []

        while self._buf:
            if self._in_block == "tool_call":
                m_close = _CLOSE_TOOL_CALL_RE.search(self._buf)
                if not m_close:
                    break
                self._buf = self._buf[m_close.end() :]
                self._in_block = None
                continue

            if self._in_block == "function":
                m_close = _CLOSE_FUNCTION_RE.search(self._buf)
                if not m_close:
                    break
                self._buf = self._buf[m_close.end() :]
                self._in_block = None
                continue

            m_tc = _OPEN_TOOL_CALL_RE.search(self._buf)
            m_fn: re.Match[str] | None = None
            for cand in _OPEN_FUNCTION_RE.finditer(self._buf):
                if cand.group(2).strip() in self.allowed_names:
                    m_fn = cand
                    break

            chosen: tuple[str, re.Match[str]] | None = None
            if m_tc and m_fn:
                chosen = ("tool_call", m_tc) if m_tc.start() <= m_fn.start() else ("function", m_fn)
            elif m_tc:
                chosen = ("tool_call", m_tc)
            elif m_fn:
                chosen = ("function", m_fn)

            if chosen is not None:
                kind, match = chosen
                if match.start() > 0:
                    emitted.append(self._buf[: match.start()])
                self._buf = self._buf[match.end() :]
                self._in_block = kind
                continue

            # Hold back a trailing partial `<tool_call` or `<function=` prefix across chunks,
            # including a max_tokens cut before `_` or `=` (`<tool`, `<to>`, `<func`).
            held_at = _trailing_incomplete_tool_prefix(self._buf)
            if held_at is not None:
                if held_at > 0:
                    emitted.append(self._buf[:held_at])
                self._buf = self._buf[held_at:]
                break

            emitted.append(self._buf)
            self._buf = ""
            break

        return "".join(emitted)

    def flush(self) -> str:
        if self._in_block is not None:
            self._buf = ""
            return ""
        held_at = _trailing_incomplete_tool_prefix(self._buf)
        if held_at is not None:
            rem = self._buf[:held_at]
            self._buf = ""
            return rem
        low = self._buf.lower()
        if (
            _PARTIAL_OPEN_TOOL_CALL_RE.match(self._buf)
            or _PARTIAL_OPEN_FUNCTION_RE.match(self._buf)
            or (len(low) >= 6 and "<function=".startswith(low))
        ):
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


class RepetitionWatchdog:
    """
    Streaming degeneration guard: detects one short n-gram repeating consecutively
    (e.g. "FXBRL, FXBRL, FXBRL, ..." from a poisoned context) and aborts the round.

    Feed every emitted text piece through ``feed()``; it returns the text that is
    still safe to emit/persist. Once ``aborted`` is set, stop reading the upstream
    stream: everything from the start of the detected loop is stripped from the
    returned text, so the assembled transcript stays clean even though a few loop
    words may have reached the live SSE client before detection.
    """

    _WORD_RE = re.compile(r"\S+")

    def __init__(self, max_period: int = 8, max_repeats: int = 12) -> None:
        self.max_period = max(1, int(max_period))
        self.max_repeats = max(2, int(max_repeats))
        self.aborted = False
        self.loop_unit: tuple[str, ...] = ()
        self.loop_count = 0
        # (whitespace immediately before the word, word) for every word seen, across
        # all stream kinds in arrival order (loop detection is order-sensitive).
        self._entries: list[tuple[str, str]] = []
        self._returned = 0  # how many entries have been handed back to the caller
        self._sep_carry = ""  # trailing whitespace carried into the next piece

    @property
    def _words(self) -> list[str]:
        return [w for _, w in self._entries]

    def _detect(self) -> tuple[int, int] | None:
        """Return (start_index, period) of a repeated tail, or None."""
        words = self._words
        n = len(words)
        if n < (self.max_repeats + 2):
            return None
        for period in range(1, self.max_period + 1):
            unit = words[-period:]
            if not any(unit):  # all-empty unit can't be a meaningful loop
                continue
            repeats = 0
            while (n // period) - 1 > repeats:
                start = n - period * (repeats + 2)
                if words[start : start + period] == unit:
                    repeats += 1
                else:
                    break
            if repeats > self.max_repeats:
                return n - period * (repeats + 1), period
        return None

    def feed(self, piece: str, kind: str = "content") -> str:
        """Accept a streamed piece; return the text safe to emit (loop stripped).

        Upstream deltas are token-complete (the PS4 detokenizes whole tokens per delta),
        so words are appended directly. ``kind`` is accepted for API clarity; detection
        runs over all kinds in arrival order, which is what loop detection needs.
        """
        if self.aborted or not piece:
            return ""
        text = self._sep_carry + piece
        self._sep_carry = ""
        pos = 0
        for match in self._WORD_RE.finditer(text):
            self._entries.append((text[pos : match.start()], match.group(0)))
            pos = match.end()
        self._sep_carry = text[pos:]
        hit = self._detect()
        if hit is not None:
            cut, period = hit
            self.aborted = True
            self.loop_unit = tuple(self._words[cut : cut + period])
            self.loop_count = (len(self._words) - cut) // max(1, period)
        else:
            cut = None
        hi = cut if cut is not None else len(self._entries)
        if hi <= self._returned:
            return ""
        chunk = self._entries[self._returned : hi]
        self._returned = hi
        return "".join(sep + word for sep, word in chunk)

    def flush(self) -> str:
        """End of stream: return the trailing whitespace carried past the last word."""
        if self.aborted:
            return ""
        tail = self._sep_carry
        self._sep_carry = ""
        return tail
