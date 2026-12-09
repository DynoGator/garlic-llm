"""
Unified OpenAI-Compatible Tool Registry & Dispatcher for the NucBox Control Plane.
Every tool routes through TelemetryManager and dynamic per-model context word caps.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from .agy_bridge import AgyBridge
from .browser_escalation import BrowserEscalationService
from .budget import cap_tool_output
from .config import ConfigManager, expand_path
from .memory_rag import MemoryRAGService
from .telemetry import TelemetryManager

OPENAI_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "Search local SQLite FTS5 persistent memory (rag.db) across technical_docs (ranked highest), "
                "research_breakthroughs, current_events, and optional sessions. All DynoGator GitHub repos are "
                "already synced locally at ~/Desktop/memory/technical_docs/github_repos/<repo>.md (with index at "
                "~/Desktop/memory/technical_docs/github_profile_index.md). For ANY question about a DynoGator project, "
                "ALWAYS call rag_search or read_file on ~/Desktop/memory/technical_docs/github_repos/<repo>.md FIRST—"
                "do NOT run find /, ls ~/, or raw GitHub API tree fetches unless explicitly asked to inspect live un-synced commits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords, repo name, or topic to search in local memory."},
                    "limit": {"type": "integer", "description": "Max chunks to return (default 4)."},
                    "category": {
                        "type": "string",
                        "enum": ["technical_docs", "research_breakthroughs", "current_events", "sessions"],
                        "description": "Optional category filter.",
                    },
                    "include_sessions": {
                        "type": "boolean",
                        "description": "Include past chat sessions in results (default false unless query is a session ID).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_add_note",
            "description": "Save a persistent knowledge note to local Markdown memory and index it into rag.db.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Concise knowledge note to persist."},
                    "category": {
                        "type": "string",
                        "enum": ["technical_docs", "research_breakthroughs", "current_events"],
                    },
                    "tags": {"type": "string", "description": "Comma-separated tags."},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command on the Debian NucBox Control Plane (never on the PS4 Pro). Output is capped for context safety.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 45)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a local file on the NucBox host.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file (supports ~)."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "max_lines": {"type": "integer", "description": "Max lines to read (default 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or append text content to a local file on the NucBox host.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "File content to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwrite (default false)."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Key-free live web search via DuckDuckGo HTML.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "limit": {"type": "integer", "description": "Number of results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fast HTTP GET text extraction for static web pages or JSON APIs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_interact",
            "description": "Playwright Chromium browser interaction for dynamic JS webpages: extract structured DOM text, click elements, fill inputs, or capture a screenshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target webpage URL."},
                    "action": {
                        "type": "string",
                        "enum": ["extract", "click", "fill", "screenshot"],
                        "description": "Browser action to perform (default 'extract').",
                    },
                    "selector": {"type": "string", "description": "Optional CSS selector for click or fill."},
                    "value": {"type": "string", "description": "Text to enter when action='fill'."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_research",
            "description": "Fetch live research papers from arXiv or discussions from HackerNews and index them into rag.db.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": ["arxiv", "hn"]},
                    "query": {"type": "string", "description": "Search topic or keywords."},
                    "limit": {"type": "integer", "description": "Max items (default 5)."},
                },
                "required": ["source", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sync_github",
            "description": "Sync a GitHub user's repositories into ~/Desktop/memory/technical_docs/github_repos/<repo_name>.md and rag.db. Only run if missing or user asks to refresh.",
            "parameters": {
                "type": "object",
                "properties": {
                    "username": {"type": "string", "description": "GitHub username (default 'DynoGator')."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_llm",
            "description": "Escalate a complex reasoning, research, or synthesis prompt to a frontier web LLM subscription account (kimi, gemini, or grok) without paid API keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "provider": {"type": "string", "enum": ["kimi", "gemini", "grok"]},
                    "prompt": {"type": "string", "description": "Self-contained prompt to send."},
                },
                "required": ["provider", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_agy",
            "description": "Escalate multi-file software engineering, debugging, or system tasks to Google Antigravity CLI (agy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Detailed task instructions for agy."},
                    "mode": {"type": "string", "enum": ["accept-edits", "plan"]},
                },
                "required": ["task"],
            },
        },
    },
]

ALLOWED_TOOL_NAMES: set[str] = {t["function"]["name"] for t in OPENAI_TOOLS_SCHEMA}


def _unwrap_ddg_url(raw_href: str) -> str:
    """Decode DuckDuckGo HTML redirect wrappers (//duckduckgo.com/l/?uddg=...) into direct URLs."""
    if not raw_href:
        return ""
    candidate = f"https:{raw_href}" if raw_href.startswith("//") else raw_href
    try:
        parsed = urlparse(candidate)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    except Exception:
        pass
    return candidate


def compact_github_api_json(url: str, content_type: str, raw_text: str) -> str | None:
    """
    Compact noisy GitHub REST API JSON payloads before capping:
      - api.github.com/.../git/trees/... -> clean file-path list (drops sha, mode, url, size noise)
      - api.github.com/repos/<owner>/<repo> -> 8 key metadata fields (drops 60+ *_url fields)
    """
    try:
        parsed = urlparse(url or "")
    except Exception:
        return None
    if parsed.netloc.lower() != "api.github.com":
        return None

    ctype_low = (content_type or "").lower()
    stripped = (raw_text or "").lstrip()
    if "json" not in ctype_low and not stripped.startswith("{"):
        return None

    try:
        data = json.loads(raw_text)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    path = parsed.path or ""
    if "/git/trees/" in path and isinstance(data.get("tree"), list):
        tree_items = [it for it in data["tree"] if isinstance(it, dict) and it.get("path")]
        blob_paths = [str(it["path"]) for it in tree_items if it.get("type") != "tree"]
        paths = blob_paths or [str(it["path"]) for it in tree_items]
        truncated = bool(data.get("truncated", False))
        return f"URL: {url}\nGitHub Tree ({len(paths)} paths, truncated={truncated}):\n" + "\n".join(paths)

    if re.fullmatch(r"/repos/[^/]+/[^/]+/?", path) and "full_name" in data:
        lic = data.get("license")
        if isinstance(lic, dict):
            lic_val = lic.get("spdx_id") or lic.get("name") or lic.get("key")
        else:
            lic_val = lic
        compact_meta = {
            "full_name": data.get("full_name"),
            "description": data.get("description"),
            "language": data.get("language"),
            "pushed_at": data.get("pushed_at"),
            "default_branch": data.get("default_branch"),
            "topics": data.get("topics") or [],
            "license": lic_val,
            "open_issues_count": data.get("open_issues_count"),
        }
        return f"URL: {url}\n" + json.dumps(compact_meta, ensure_ascii=False, indent=2)

    return None


class ToolDispatcher:
    def __init__(
        self,
        cfg: ConfigManager,
        telemetry: TelemetryManager,
        memory: MemoryRAGService,
        browser: BrowserEscalationService,
        agy: AgyBridge,
    ) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self.memory = memory
        self.browser = browser
        self.agy = agy

    @property
    def overflow_dir(self) -> Path:
        return self.cfg.llm_home / "tmp"

    async def execute(self, name: str, raw_arguments: str | dict[str, Any], word_cap: int = 400) -> str:
        """
        Execute a tool and route EVERY tool response through ONE central
        `cap_tool_output(text, max_words, label)` guard before returning to model history.
        """
        effective_max_words = max(50, int(word_cap or 400))
        tool_label = str(name or "tool").strip() or "tool"

        if isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            try:
                args = json.loads(raw_arguments or "{}")
                if not isinstance(args, dict):
                    args = {}
            except Exception as exc:
                return cap_tool_output(
                    f"[Tool argument JSON parse error for '{tool_label}': {exc}]",
                    effective_max_words,
                    tool_label,
                    overflow_dir=self.overflow_dir,
                )

        per_tool_cap = min(effective_max_words, 350) if tool_label == "web_interact" else effective_max_words
        try:
            raw_output = await self._execute_uncapped(tool_label, args, per_tool_cap)
        except Exception as exc:
            raw_output = f"[Tool '{tool_label}' execution error: {exc}]"

        return cap_tool_output(
            raw_output,
            per_tool_cap,
            tool_label,
            overflow_dir=self.overflow_dir,
        )

    async def _execute_uncapped(self, name: str, args: dict[str, Any], word_cap: int) -> str:
        if name == "rag_search":
            return await asyncio.to_thread(
                self.memory.search_formatted,
                str(args.get("query", "")),
                word_cap,
                int(args.get("limit", 4)),
                str(args.get("category", "")),
                bool(args.get("include_sessions", False)),
                False,
            )

        if name == "rag_add_note":
            res = await asyncio.to_thread(
                self.memory.add_note,
                str(args.get("text", "")),
                str(args.get("category", "technical_docs")),
                str(args.get("tags", "")),
            )
            return f"Saved note to {res['file']} and indexed into rag.db ({res['ingest']})."

        if name == "run_shell":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return "(empty command)"
            timeout_s = float(min(180, max(3, int(args.get("timeout_sec", 45)))))
            env = os.environ.copy()
            env["GARLIC_LLM_HOME"] = str(self.cfg.llm_home)
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="shell",
                title=f"Shell: {cmd[:56]}",
                shell_cmd=cmd,
                cwd=self.cfg.llm_home,
                env=env,
                timeout_sec=timeout_s,
            )
            return f"$ {cmd}\n[exit_code={rc}]\n{out}"

        if name == "read_file":
            target = expand_path(str(args.get("path", "")).strip())
            if not target.is_file():
                return f"File not found: {target}"
            start_ln = max(1, int(args.get("start_line", 1)))
            max_lns = max(1, min(300, int(args.get("max_lines", 120))))
            all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            sliced = all_lines[start_ln - 1 : start_ln - 1 + max_lns]
            numbered = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(sliced, start_ln))
            header = f"File: {target} (lines {start_ln}-{start_ln + len(sliced) - 1} of {len(all_lines)})\n"
            return header + numbered

        if name == "write_file":
            target = expand_path(str(args.get("path", "")).strip())
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            raw_append = args.get("append", False)
            append = (
                raw_append.strip().lower() in ("true", "1", "yes")
                if isinstance(raw_append, str)
                else bool(raw_append)
            )
            mode = "a" if append else "w"
            with target.open(mode, encoding="utf-8") as f:
                f.write(content)
            return f"{'Appended' if append else 'Wrote'} {len(content)} chars to {target}."

        if name == "web_search":
            return await self._web_search(
                query=str(args.get("query", "")),
                limit=int(args.get("limit", 5)),
            )

        if name == "fetch_url":
            return await self._fetch_url(url=str(args.get("url", "")))

        if name == "web_interact":
            res = await self.browser.web_interact(
                url=str(args.get("url", "")),
                action=str(args.get("action", "extract")),
                selector=str(args.get("selector", "")),
                value=str(args.get("value", "")),
                word_cap=word_cap,
            )
            if res.get("ok"):
                return str(res.get("raw_text") or res.get("summary") or "")
            return f"web_interact error: {res.get('error')}"

        if name == "fetch_research":
            res = await self.memory.run_fetch_research(
                source=str(args.get("source", "arxiv")),
                query=str(args.get("query", "")),
                limit=int(args.get("limit", 5)),
            )
            return str(res.get("output") or res)

        if name == "sync_github":
            res = await self.memory.run_sync_github(username=str(args.get("username", "DynoGator")))
            if res.get("ok") is False:
                err = res.get("error") or res.get("output") or str(res)
                return f"sync_github failed: {err}"
            default_home = expand_path("~/Desktop/memory")
            base_display = "~/Desktop/memory" if self.cfg.llm_home == default_home else str(self.cfg.llm_home)
            guidance = (
                f"Index file path: {base_display}/technical_docs/github_profile_index.md\n"
                f"Repo file pattern: {base_display}/technical_docs/github_repos/<repo_name>.md "
                "(flat files — there are NO <repo>/README.md subfolders)\n"
                "Already indexed in rag.db. Use rag_search or read_file on these .md files—"
                "do NOT scrape GitHub with web_interact or re-save with rag_add_note."
            )
            sync_out = str(res.get("output") or res).strip()
            return f"{guidance}\n\n{sync_out}"

        if name == "delegate_llm":
            res = await self.browser.delegate_llm(
                provider=str(args.get("provider", "kimi")),
                prompt=str(args.get("prompt", "")),
                word_cap=word_cap,
            )
            if res.get("ok"):
                return f"[{res.get('label', res['provider'])} Response]\n{res['summary']}"
            return f"[delegate_llm ({args.get('provider')}) unavailable]: {res.get('error')}"

        if name == "delegate_agy":
            res = await self.agy.delegate(
                task=str(args.get("task", "")),
                mode=str(args.get("mode", "accept-edits")),
                word_cap=min(word_cap, 450),
            )
            if res.get("ok"):
                return f"[Antigravity CLI ({res['mode']}) Summary]\n{res['summary']}"
            return f"[delegate_agy failed (exit={res.get('exit_code')})]: {res.get('error') or res.get('summary')}"

        return f"Unknown tool: {name}"

    async def _web_search(self, query: str, limit: int = 5) -> str:
        q = query.strip()
        if not q:
            return "(empty search query)"
        lim = max(1, min(10, limit))
        job = self.telemetry.start_job(
            kind="web_search",
            title=f"DuckDuckGo Search: {q[:48]}",
            command=f"POST https://html.duckduckgo.com/html/ q={q!r}",
        )
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
            "Referer": "https://html.duckduckgo.com/",
        }
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True, headers=headers) as client:
                resp = await client.post("https://html.duckduckgo.com/html/", data={"q": q})
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                items: list[str] = []
                for idx, res in enumerate(soup.select(".result"), 1):
                    a_tag = res.select_one(".result__a")
                    snip_tag = res.select_one(".result__snippet")
                    if not a_tag:
                        continue
                    title = a_tag.get_text(" ", strip=True)
                    raw_href = str(a_tag.get("href", "")).strip()
                    href = _unwrap_ddg_url(raw_href)
                    snippet = snip_tag.get_text(" ", strip=True) if snip_tag else ""
                    items.append(f"[{idx}] {title}\n    URL: {href}\n    {snippet}")
                    if len(items) >= lim:
                        break
                self.telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"Returned {len(items)} web search result(s).",
                )
                if not items:
                    return f"No DuckDuckGo HTML results found for '{q}'."
                return "\n\n".join(items)
        except Exception as exc:
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            return f"web_search failed: {exc}"

    async def _fetch_url(self, url: str) -> str:
        job = self.telemetry.start_job(
            kind="fetch_url",
            title=f"HTTP Fetch: {url[:52]}",
            command=f"GET {url}",
        )
        headers = {"User-Agent": "GarlicLLM-ControlPlane/1.0"}
        try:
            async with httpx.AsyncClient(timeout=18.0, follow_redirects=True, headers=headers) as client:
                resp = await client.get(url)
                ctype = resp.headers.get("content-type", "").lower()
                compacted_gh = compact_github_api_json(str(resp.url), ctype, resp.text)
                if compacted_gh is not None:
                    payload = compacted_gh
                elif "html" in ctype:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for t in soup(["script", "style", "noscript", "svg"]):
                        t.decompose()
                    title = soup.title.string.strip() if (soup.title and soup.title.string) else ""
                    txt = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
                    payload = f"URL: {resp.url}\nTitle: {title}\n\n{txt}"
                else:
                    payload = f"URL: {resp.url} ({ctype})\n\n{resp.text}"
                self.telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"HTTP {resp.status_code} ({len(payload.split())} words raw).",
                )
                return payload
        except Exception as exc:
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            return f"fetch_url failed: {exc}"
