# Working Memory, Auto-Compaction & Auto-Context Refresh (v1.4.0)

The 3-Tier Persistent Working Memory engine eliminates the two chronic failure
modes of long agentic sessions on the PS4 27B: **~50s TTFT every turn**
(`cached_tokens: 0` — the KV prefix cache never surviving) and **amnesia after
context trims** (verified discoveries discarded with dropped turns).

---

## 1. KV-Cache-Locked 3-Zone Prompt Layout

The PS4 engine (`chat/api_run.inc`) reuses a cross-request KV state copy only
when the new prompt **extends** the previous one token-for-token. Every request
the hub sends is therefore assembled as:

```
Zone 0  Immutable static system prefix (role, directives, tool schemas, host
        topology). Byte-identical across every turn — zero timestamps, zero
        per-turn RAG, zero mutable counters.
Zone 1  <WORKING_MEMORY_STATE_VECTOR epoch="N"> … </WORKING_MEMORY_STATE_VECTOR>
        Injected right after Zone 0. MUTATED ONLY AT EPOCH ROLLOVER: between
        rollovers Zone 0+Zone 1 are 100% byte-identical, so the PS4 reuses the
        entire KV prefix across turns.
Zone 2  Append-only turns since the epoch anchor + a tiny deterministic
        <STATE_DELTA> tail on each user message holding the [VERIFIED] facts
        extracted during that turn (80-250 tokens) plus up to 2 L2 FTS5 recall
        snippets. The newest turn is the only new prefill work.
```

Append-only is the whole trick: **sliding** the front of the window would bust
the prefix every turn, so `hot_turns` is the number of turns *retained at
rollover time* and the window then grows verbatim until the next rollover.

### The 27B GDN park floor (why the budget is 12800, not 28835)

On the 27B, the engine keeps exactly one cross-request state copy, parked at
the top of the 32K context cache. It survives only while **nothing writes at or
past its floor (≈ position 16384)** — and generation writes too
(`chat/api_run.inc`: "the reply reached position …, where the copy for the next
request was: nothing kept"). Prompts above ~16K, or prompts whose generation
crosses it, get `cached_tokens: 0` on every turn.

The governor therefore computes the **KV-safe effective budget**:

```
effective_budget = min(max_context_budget, kv_park_floor - output_reserve)
                 = min(28835, 16384 - 3584) = 12800   # defaults
soft watermark   = 60%  of effective_budget          # 7680
hard watermark   = 78%  of effective_budget          # 9984 → epoch rollover
```

Both watermarks are configurable (`[working_memory]` in `config/default.toml`).

---

## 2. 3-Tier Memory Hierarchy

| Tier | Store | Contents | Lifetime |
|------|-------|----------|----------|
| **L1** Hot Working Memory | Frozen epoch record in `working_memory.db` (WAL) + rendered Zone 1 | State Vector: OBJECTIVE, salience-ranked `[VERIFIED]` facts, FILES_AND_ARTIFACTS (path, sha256, spool refs), RULED_OUT, DECISIONS_LOCKED, NEXT_STEP_CURSOR | Pinned between rollovers; hard budget `l1_token_budget = 1200` |
| **L2** Warm Episodic | `wm_episodes` + FTS5 `wm_fts` in `working_memory.db` | Compacted turn bundles, tool digests, epoch snapshots; `<15 ms` surgical snippet lookup per turn against entities/filenames in the latest user prompt (up to 2 snippets) | Session-scoped |
| **L3** Cold Long-Term | `~/Desktop/memory/rag.db` via `mem.py`-compatible ingest | Durable host-level discoveries exported to `technical_docs/auto_learned/wm_promoted_*.md` (endpoints, HTTP states, schemas, code defs, voice IDs, git refs, services) with salience ≥ `promotion_salience_threshold` | Permanent |

`working_memory.db` lives beside — but fully decoupled from — `rag.db`, so
L3 integrity stays pristine (`PRAGMA integrity_check` verified in tests).

### Deterministic fact extractor (zero PS4 token cost)

Every tool result is parsed on the NucBox CPU by
`extract_tool_facts(tool_name, args, stdout, exit_code, spool_path)` into
`wm_facts` rows `(session_id, epoch, turn_index, fact_type, key, value,
source_ref, confidence='verified', salience_score, created_at)`:

- **Endpoints & HTTP states** — URLs, ports, status codes (incl. combined-log
  `"HTTP/1.1" 200` lines), 4xx/5xx auto-tagged as ruled-out errors.
- **Code & schema discoveries** — `class`/`def` definitions, Pydantic fields
  with defaults and `Field(...)` constraints
  (`pydantic:SpeechRequest → fields: input: str = Field(..., min_length=1), voice: str = Field(default="default") …`), file paths
  with line ranges and content hashes, git commits — including `grep -n`
  numbered output.
- **Voice / service registries** — exact voice IDs from
  `/v1/audio/voices` payloads, systemd unit states.
- **Errors & ruled-out dead ends** — non-zero exit codes, failure lines.
- **Spool pointers** — every capped output in `~/Desktop/memory/tmp/*.txt`
  gets a 1-2 line summary + JSON key list so the model can re-open exact line
  slices instead of re-running noisy commands.

### Smart output hygiene

`cap_tool_output()` now collapses runs of ≥4 near-identical log lines
(`[… N similar lines collapsed; full log at <spool> …]`) **before** the
word/char caps, preserving high-entropy lines (tracebacks, JSON schemas, code
definitions, URLs). The full raw output still lands in the spool file.

---

## 3. Lifecycle Controller (`src/garlic_hub/context_refresh.py`)

### Soft compaction (60%, or >6 raw turns)
Tool outputs older than 2 turns shrink deterministically into 2-line Fact
Digests + `[spool_ref: …]` (idempotent — the same raw content always digests to
the same text, so the KV prefix only changes once per batch).

### Hard auto-context refresh / rollover (78%, or `/refresh`, or `/compact`)
1. Freezes the current epoch in `wm_epochs` and writes an **atomic** JSON +
   Markdown checkpoint to `~/Desktop/memory/state_vectors/<session>_epoch_<N>.json|.md`.
2. Compiles the new State Vector with the **hybrid compiler**:
   - **Stage A** (deterministic, <50 ms, 100% reliable): all `[VERIFIED]`
     facts, files, ruled-out items and recent tool results from SQLite.
   - **Stage B** (optional bounded semantic pass): the PS4 at `temperature=0.1`,
     `max_tokens=450`, 25 s timeout synthesizes OBJECTIVE / DECISIONS_LOCKED /
     NEXT_STEP_CURSOR. Busy or slow → seamless Stage A fallback; never stalls.
3. Remounts Zone 0 (byte-identical) + Zone 1 (new vector) + a Continuation
   Framing Directive, then grows append-only again.

### Anti-thrash guard
A round that emits reasoning but no tool call and no prose while a tool action
is pending (reasoning > `anti_thrash_reasoning_budget` chars) triggers exactly
one recovery nudge — "State Vector shows pending next step `<cursor>`; emit the
exact tool call now without re-deliberating." — instead of dropping the task.

---

## 4. CLI — `scripts/context_refresh.py`

```bash
# Token pressure, epoch, KV hit ratio, live State Vector
python3 scripts/context_refresh.py inspect --session <id> [--show-vector]

# Hard rollover: compile + checkpoint + refresh; optional seamless continuation turn
python3 scripts/context_refresh.py refresh --session <id> [--inject-continuation] \
    [--objective "..."] [--messages history.json]

# Portable handoff payload to bootstrap a new session / another agent
python3 scripts/context_refresh.py handoff --session <id> --out handoff.json
```

`--hub` (env `GARLIC_HUB_URL`) and `--token` (env `GARLIC_HUB_TOKEN`) target a
non-default hub.

## 5. Control Plane API

| Endpoint | Purpose |
|---|---|
| `GET /api/sessions/{id}/memory` | L1 State Vector, fact count, epoch, token budget utilization, KV efficiency |
| `POST /api/sessions/{id}/compact` | Soft compaction |
| `POST /api/sessions/{id}/refresh-context` | Full State-Vector rollover (`inject_continuation` supported) |
| `POST /api/sessions/{id}/memory/promote` | Promote durable verified facts to L3 `rag.db` |
| `GET /api/health` | `working_memory: {active, db_ok, epochs, facts_count, last_cache_hit_ratio}` |

Chat SSE additionally emits `working_memory` events (`rollover_start`,
`rollover_done`, `soft_compact`, `anti_thrash_nudge`, `zones`) and the UI shows
a **WM pill** (epoch · facts · KV hit ratio) with Refresh / L3 buttons.

---

## 6. Measured live results (PS4 Pro Bonsai-2.5-27B-Unlock)

From the PS4's own log (`/data/ps4ai_log_27b.txt`, "kept from the last
request"):

| Turn | Prompt tokens | Kept (cached) | Prefill time |
|------|---------------|---------------|--------------|
| 1 | 1335 | 0 (cold) | 22.29 s |
| 2 | 1399 | **1333 (95%)** | **1.14 s** |
| 3 | 1566 | **1397 (89%)** | **2.92 s** |

Cross-rollover recall: after a hard refresh, the model listed all 14 voice IDs
and the SpeechRequest schema **purely from the State Vector** without
re-running discovery, and the anti-thrash + Stage-B-fallback paths are covered
by `tests/control_plane/test_working_memory.py` (23 tests).

> Note: PS4 PKGs built before this repo's C reporting change emit usage without
> `prompt_tokens_details.cached_tokens`; the hub then reports `cached_tokens: 0`
> while the cache itself hits — use the TTFT drop or the PS4 log line as the
> authoritative signal until the PS4 app is updated.
