"""
Unified OpenAI-Compatible Tool Registry & Dispatcher for the NucBox Control Plane.
Every tool routes through TelemetryManager and dynamic per-model context word caps.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from . import __version__
from .agy_bridge import AgyBridge
from .browser_escalation import BrowserEscalationService
from .budget import cap_tool_output
from .config import ConfigManager, expand_path
from .lan_fleet import model_hackrf
from .memory_rag import MemoryRAGService
from .radio_platform import model_radio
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
            "description": "Zero-key cascading live web search across Tier 1 HTTP search engines/APIs with Tier 2 Playwright browser fallback.",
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
            "description": "Escalate a complex reasoning, research, or synthesis prompt to Kimi or Gemini (saved browser session) or to Grok (local Grok CLI session at ~/.grok, no separate API key).",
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
            "name": "hackrf",
            "description": (
                "Read and control the HackRF One attached to the Raspberry Pi 5. "
                "status runs hackrf_info on the Pi and returns the live board, firmware, revision, and serial. "
                "tune sets the live receiver frequency in MHz. "
                "scan runs the real HackRF + Hailo pipeline (quick, deep, or custom), not the Picto-Sight bridge demo sweep. "
                "command runs one hackrf_* program on the Pi: hackrf_info, hackrf_sweep, hackrf_transfer, hackrf_debug, hackrf_clock, or hackrf_operacake."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "tune", "scan", "doctor", "command"],
                    },
                    "mhz": {"type": "number", "description": "Frequency in MHz for action=tune."},
                    "mode": {
                        "type": "string",
                        "enum": ["quick", "deep", "custom"],
                        "description": "Scan mode for action=scan.",
                    },
                    "command": {
                        "type": "string",
                        "description": "One hackrf_* command for action=command. No pipes, semicolons, or other shell operators.",
                    },
                    "sudo": {"type": "boolean", "description": "Run action=command as root on the Pi. Default false."},
                    "timeout_sec": {"type": "integer", "description": "Timeout for action=command. Default 25, max 90."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "radio",
            "description": (
                "Probe Picto-Sight radios on the NucBox and the Raspberry Pi 5. "
                "HackRF One, the AD9363 rev 5 / LibreSDR / Pluto profile, the Leo Bodnar LBE-1421 GPSDO, "
                "and DSLV-ZPDI are cross-platform. Hailo-8 stays on the Pi. "
                "status only reads what is attached. It does not tune, scan, or transmit. "
                "Report only the devices and features the tool returns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status"]},
                    "host": {
                        "type": "string",
                        "enum": ["local", "pi5", "nucbox", "both"],
                        "description": "Which host to probe. Default both.",
                    },
                },
                "required": ["action"],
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

# ---------------------------------------------------------------------------
# Model-tool safety guards.
# The local model reads live web content through web_search/fetch_url, so a
# prompt-injected page could otherwise trick it into destructive host actions.
# These guards block irreversible filesystem/disk/power operations and the
# hub's own processes; they do NOT restrict the human operator's own terminal.
# ---------------------------------------------------------------------------
_SHELL_DENY_RES: list[tuple[str, re.Pattern[str]]] = [
    (
        "recursive delete of a top-level or home directory",
        re.compile(r"\brm\b[^|;]*?-[a-z]*[rf][a-z]*[^|;]*?(?:/\s*$|/\s|\*/|/\.\s*$|~\s*$|\$home)", re.IGNORECASE),
    ),
    ("recursive delete of an entire home directory", re.compile(r"\brm\s+-[a-z]*r[a-z]*f[^|;]*?\$?home", re.IGNORECASE)),
    ("fork bomb", re.compile(r":\(\)\s*\{[^}]*\|\s*:?\s*&\s*\}\s*;?\s*:")),
    (
        "filesystem format/wipe on a block device",
        re.compile(r"\b(?:mkfs(?:\.[a-z0-9]+)?|wipefs|blkdiscard)\b[^|;]*\s/dev/", re.IGNORECASE),
    ),
    (
        "raw block-device write",
        re.compile(r"\bdd\b[^|;]*\bof=/dev/(?!null\b|zero\b|stdout\b|stderr\b|random\b|urandom\b|full\b)", re.IGNORECASE),
    ),
    (
        "host power/session control",
        re.compile(r"^\s*(?:sudo\s+)?(?:shutdown|reboot|poweroff|halt)(?:\s|$)", re.IGNORECASE),
    ),
    (
        "killing the Garlic hub/voice processes; use the Telemetry HUD or /api/system/service endpoints instead",
        re.compile(r"\b(?:pkill|killall|kill)\b[^|;]*?(?:garlic_hub|garlic-hub|voice_server|uvicorn)", re.IGNORECASE),
    ),
    (
        "stopping the hub/voice systemd units; use the Telemetry HUD or /api/system/service endpoints instead",
        re.compile(r"\bsystemctl\b[^|;]*\b(?:stop|kill)\b[^|;]*(?:garlic-ps4-hub|nucbox-voice)", re.IGNORECASE),
    ),
]

_SENSITIVE_PATH_RE = re.compile(
    r"/\.(?:ssh|gnupg|aws|config/garlic-hub)(?:/|$)"
    r"|gitauthtoken"
    r"|/auth[^/]*\.json$"
    r"|/id_rsa(?:\.pub)?$"
    r"|\.pem$"
    r"|/\.env(?:\.|$)"
    r"|/\.netrc$",
    re.IGNORECASE,
)

_SHELL_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;|]")
_SQLITE_WRITE_RE = re.compile(r"\b(?:drop|delete|update|insert|alter|vacuum|replace|create)\b", re.IGNORECASE)


def _is_protected_path_token(raw: str, repo_cwd: bool = False) -> bool:
    """True when a shell token targets /etc, /var/cache/debconf, garlic-llm/models, or a memory DB."""
    tok = raw.strip("\"'` \t")
    if "=" in tok and tok.split("=", 1)[0].lower() in ("of", "target", "dest", "destination"):
        tok = tok.split("=", 1)[1].strip("\"'`")
    if not tok or tok.startswith("-"):
        return False

    home = str(Path.home())
    norm = tok.replace("\\", "/")
    if norm == "~" or norm.startswith("~/"):
        norm = home + norm[1:]
    elif norm.startswith("$HOME/"):
        norm = home + norm[5:]
    elif norm.startswith("${HOME}/"):
        norm = home + norm[7:]
    norm = re.sub(r"/{2,}", "/", norm)

    if norm in ("/etc", "/var/cache/debconf"):
        return True
    if norm.startswith(("/etc/", "/var/cache/debconf/")):
        return True
    if re.search(r"(?:^|/)garlic-llm/models(?:/|$)", norm):
        return True
    if repo_cwd and (norm == "models" or norm.startswith("models/")):
        return True
    return bool(
        re.search(
            r"(?:^|/)Desktop/memory/(?:rag|working_memory)\.db(?:-(?:wal|shm|journal))?$",
            norm,
        )
    )


def _segment_mutates_protected_path(segment: str, repo_cwd: bool = False) -> bool:
    seg = segment.strip()
    if not seg:
        return False

    for redir in re.finditer(r"(?:>>?|&>)\s*([^\s;|&]+)", seg):
        if _is_protected_path_token(redir.group(1), repo_cwd=repo_cwd):
            return True

    dd_match = re.search(r"\bdd\b[^;]*?\bof=([^\s;|&]+)", seg, re.IGNORECASE)
    if dd_match and _is_protected_path_token(dd_match.group(1), repo_cwd=repo_cwd):
        return True

    tokens = re.findall(r"[^\s]+", seg)
    idx = 0
    while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
        idx += 1
    if idx < len(tokens) and tokens[idx] == "sudo":
        idx += 1
    if idx >= len(tokens):
        return False

    verb = Path(tokens[idx]).name.lower()
    rest = tokens[idx + 1 :]
    if verb in ("rm", "rmdir", "unlink", "shred", "truncate", "chmod", "chown", "chgrp", "chattr", "tee", "mkfs", "wipefs", "blkdiscard"):
        return any(_is_protected_path_token(t, repo_cwd=repo_cwd) for t in rest)
    if verb in ("sed", "perl") and any(t == "-i" or t.startswith("-i") for t in rest):
        return any(_is_protected_path_token(t, repo_cwd=repo_cwd) for t in rest if not t.startswith("-"))
    if verb in ("cp", "mv", "install"):
        positional = [t for t in rest if not t.startswith("-")]
        if verb == "mv" and any(_is_protected_path_token(t, repo_cwd=repo_cwd) for t in positional):
            return True
        return bool(positional) and _is_protected_path_token(positional[-1], repo_cwd=repo_cwd)
    if verb == "sqlite3" and rest and _is_protected_path_token(rest[0], repo_cwd=repo_cwd):
        return bool(_SQLITE_WRITE_RE.search(seg))
    return False


def shell_command_blocked_reason(command: str) -> str | None:
    """Return the matched hazard description, or None when the command is allowed."""
    cmd = command or ""
    for reason, pattern in _SHELL_DENY_RES:
        if pattern.search(cmd):
            return reason

    repo_cwd = False
    for segment in _SHELL_SEGMENT_SPLIT_RE.split(cmd):
        stripped = segment.strip()
        if re.match(r"^cd\b", stripped):
            repo_cwd = "garlic-llm" in stripped
        if _segment_mutates_protected_path(stripped, repo_cwd=repo_cwd):
            return (
                "destructive write/delete on a protected path "
                "(/etc, /var/cache/debconf, garlic-llm/models, or Desktop/memory rag.db / working_memory.db)"
            )
    return None


def path_is_sensitive(target: Path) -> bool:
    """True for credential/key material paths the model's file tools must not touch."""
    return bool(_SENSITIVE_PATH_RE.search(str(target)))


def path_is_protected_write(target: Path, llm_home: Path | None = None) -> bool:
    """True for system/model-weight paths and the live memory DBs that write_file must not overwrite."""
    raw = str(target).replace("\\", "/")
    if raw == "/etc" or raw.startswith("/etc/"):
        return True
    if raw == "/var/cache/debconf" or raw.startswith("/var/cache/debconf/"):
        return True
    if re.search(r"(?:^|/)garlic-llm/models(?:/|$)", raw):
        return True
    if re.search(r"(?:^|/)Desktop/memory/(?:rag|working_memory)\.db(?:-(?:wal|shm|journal))?$", raw):
        return True
    if llm_home is not None:
        for name in ("rag.db", "working_memory.db"):
            db_base = str(llm_home / name)
            if raw in (db_base, f"{db_base}-wal", f"{db_base}-shm", f"{db_base}-journal"):
                return True
    return False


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


def _unwrap_bing_url(raw_href: str) -> str:
    """Decode Bing redirect wrappers (https://www.bing.com/ck/a?...&u=a1<base64url>) into direct URLs."""
    if not raw_href:
        return ""
    try:
        parsed = urlparse(raw_href)
        if "bing.com" in (parsed.netloc or "").lower() and parsed.path.startswith("/ck/a"):
            u_val = (parse_qs(parsed.query).get("u") or [""])[0]
            if u_val.startswith("a1"):
                payload = u_val[2:]
                padded = payload + ("=" * ((4 - len(payload) % 4) % 4))
                decoded = base64.urlsafe_b64decode(padded).decode("utf-8", errors="ignore").strip()
                if decoded.startswith(("http://", "https://")):
                    return decoded
    except Exception:
        pass
    return raw_href


_SEARCH_STOPWORDS = frozenset(
    "a an the of for and or to in on with from by at as is are was were be this that it its "
    "into over under about how what when where why which who your you we they their our not "
    "using use used via per".split()
)
_SEARCH_GENERIC = frozenset(
    "classification search programming tutorial model models system data image images audio "
    "video network learning detection analysis project projects guide introduction overview "
    "method methods based using used paper papers review application applications".split()
)
_PORTAL_HOSTS = frozenset(
    {
        "youtube.com",
        "music.youtube.com",
        "facebook.com",
        "m.facebook.com",
        "l.facebook.com",
        "amazon.com",
        "yahoo.com",
        "login.yahoo.com",
        "mail.yahoo.com",
        "msn.com",
        "att.net",
        "currently.att.yahoo.com",
        "gmail.com",
        "accounts.google.com",
    }
)
# E-commerce / shopping-guide hosts: dropped unless the query shows shopping intent.
_SHOPPING_HOSTS = frozenset(
    {
        "amazon.com",
        "walmart.com",
        "wayfair.com",
        "bestbuy.com",
        "target.com",
        "costco.com",
        "homedepot.com",
        "lowes.com",
        "ikea.com",
        "overstock.com",
        "macys.com",
        "kohls.com",
        "aliexpress.com",
        "ebay.com",
        "etsy.com",
        "goodhousekeeping.com",
        "consumerreports.org",
    }
)
_SHOPPING_INTENT_TOKENS = frozenset(
    "buy price prices deal deals sale cheap cheaper shop shopping coupon discount vs compare "
    "review reviews best".split()
)


def _query_tokens(query: str) -> list[str]:
    """Significant query tokens, keeping product codes such as hailo-8 intact."""
    raw = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", (query or "").lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) >= 3 and tok not in _SEARCH_STOPWORDS and tok not in out:
            out.append(tok)
    return out


def _is_coded_token(tok: str) -> bool:
    """Product/model-code token (hailo-8, pi5, q4) — but never a bare year/number.

    Pure-digit tokens such as 2024/2025 match any URL that happens to contain a year,
    which is how Bank of Canada CSV links used to qualify as 'relevant'.
    """
    return ("-" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()


def _token_matches(blob: str, token: str) -> bool:
    """Match a token, treating hailo-8 as the same string as 'Hailo - 8' or hailo8."""
    if token in blob:
        return True
    compact_tok = re.sub(r"[^a-z0-9]+", "", token)
    if len(compact_tok) < 4:
        return False
    return compact_tok in re.sub(r"[^a-z0-9]+", "", blob)


def _anchor_query(query: str) -> str:
    """Shorter retry query when a backend ignores the full string and returns a portal feed."""
    tokens = _query_tokens(query)
    coded = [tok for tok in tokens if _is_coded_token(tok)]
    if coded:
        return max(coded, key=len)
    specific = [tok for tok in tokens if tok not in _SEARCH_GENERIC]
    if not specific:
        return ""
    anchor = max(specific, key=len)
    if anchor.casefold() == query.strip().casefold():
        return ""
    return anchor


def _is_portal_url(url: str) -> bool:
    """True for homepage and login URLs that search engines substitute when they ignore the query."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    host = (parsed.netloc or "").lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if host not in _PORTAL_HOSTS and not host.endswith(".yahoo.com") and not host.endswith(".facebook.com"):
        return False
    stripped = (parsed.path or "/").lower().strip("/")
    if stripped in {"", "login", "login.php", "signin", "sign-in"}:
        return True
    return "login" in stripped or stripped.startswith("email")


def _hit_host(url: str) -> str:
    try:
        host = (urlparse(url).netloc or "").lower().split(":")[0]
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def _is_shopping_hit(query: str, hit: dict[str, str]) -> bool:
    """True for e-commerce/shopping-guide hits when the query has no shopping intent."""
    if _hit_host(hit.get("url", "")) not in _SHOPPING_HOSTS:
        return False
    q_tokens = set(_query_tokens(query))
    return not (q_tokens & _SHOPPING_INTENT_TOKENS)


def _filter_search_hits(query: str, hits: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop portal homepages, off-intent shopping pages, and hits that share no significant token with the query.

    Pure-year/number tokens never qualify a hit on their own: '2024' matching a Bank of
    Canada CSV URL is not relevance.
    """
    tokens = _query_tokens(query)
    kept: list[dict[str, str]] = []
    for hit in hits:
        url = hit.get("url", "")
        if _is_portal_url(url):
            continue
        if _is_shopping_hit(query, hit):
            continue
        if not tokens:
            kept.append(hit)
            continue
        blob = " ".join((hit.get("title", ""), url, hit.get("snippet", ""))).lower()
        coded = [tok for tok in tokens if _is_coded_token(tok)]
        alpha = [tok for tok in tokens if not tok.isdigit()]
        needed = coded or alpha or tokens
        if any(_token_matches(blob, tok) for tok in needed):
            kept.append(hit)
    return kept


def _strict_relevance_hits(query: str, hits: list[dict[str, str]]) -> list[dict[str, str]]:
    """Extra relevance gate for the Bing backends (RSS and HTML).

    Bing ignores long technical queries and returns portal, shopping, and dictionary
    disambiguation noise. For queries with 3+ significant tokens, require at least 2
    distinct token matches (or one coded-token match such as hailo-8).
    """
    tokens = _query_tokens(query)
    alpha = [tok for tok in tokens if not tok.isdigit()]
    if len(alpha) < 3:
        return hits
    coded = [tok for tok in alpha if _is_coded_token(tok)]
    out: list[dict[str, str]] = []
    for hit in hits:
        if _is_shopping_hit(query, hit):
            continue
        blob = " ".join((hit.get("title", ""), hit.get("url", ""), hit.get("snippet", ""))).lower()
        matches = sum(1 for tok in alpha if _token_matches(blob, tok))
        if matches >= 2 or (coded and any(_token_matches(blob, c) for c in coded)):
            out.append(hit)
    return out


_QUOTED_CSV_RE = re.compile(r'"[^"]*"(?:\s*,\s*"[^"]*"){3,}')
_NUM_LIST_RE = re.compile(r'\b\d+(?:\.\d+)?(?:[,\t]\s*"?-?\d+(?:\.\d+)?"?){5,}')
_REPEAT_TOKEN_RE = re.compile(r"(\b\S+\b)(?:[,\s]+\1\b){7,}")


def sanitize_search_snippet(text: str, max_chars: int = 480) -> str:
    """Clean search snippets before they reach the model context.

    Strips raw CSV dumps (e.g. Bank of Canada valet rows), long comma-separated number
    lists, and pathological repeated-token runs, so malformed search output cannot
    poison the context or trigger sampler repetition loops.
    """
    if not text:
        return ""
    txt = _QUOTED_CSV_RE.sub(" ", str(text))
    txt = _NUM_LIST_RE.sub(" ", txt)
    txt = _REPEAT_TOKEN_RE.sub(r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > max_chars:
        txt = txt[:max_chars].rsplit(" ", 1)[0].rstrip(",;") + "…"
    return txt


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
            blocked_reason = shell_command_blocked_reason(cmd)
            if blocked_reason:
                return (
                    f"[run_shell blocked by safety guard: {blocked_reason}. "
                    "If you really need this, ask the human operator to run it in their own terminal.]"
                )
            timeout_s = float(min(180, max(3, int(args.get("timeout_sec", 45)))))
            env = os.environ.copy()
            env["GARLIC_LLM_HOME"] = str(self.cfg.llm_home)
            hub_token = str(self.cfg.data.get("server", {}).get("auth_token") or "").strip()
            if hub_token:
                env["GARLIC_HUB_TOKEN"] = hub_token
            rc, out, _ = await self.telemetry.run_tracked_subprocess(
                kind="shell",
                title=f"Shell: {cmd[:56]}",
                shell_cmd=cmd,
                cwd=self.cfg.llm_home,
                env=env,
                timeout_sec=timeout_s,
            )
            cmd_echo = "\n".join(cmd.splitlines()[:2])[:200]
            if len(cmd_echo) < len(cmd):
                cmd_echo += " ..."
            return f"$ {cmd_echo}\n[exit_code={rc}]\n{out}"

        if name == "read_file":
            target = expand_path(str(args.get("path", "")).strip())
            if path_is_sensitive(target):
                return f"[read_file blocked by safety guard: {target} looks like credentials/key material.]"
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
            if path_is_sensitive(target):
                return f"[write_file blocked by safety guard: {target} looks like credentials/key material.]"
            if path_is_protected_write(target, llm_home=self.cfg.llm_home):
                return (
                    f"[write_file blocked by safety guard: {target} is a protected system path, "
                    "model weights directory, or live SQLite RAG database.]"
                )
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

        if name == "hackrf":
            return await asyncio.to_thread(model_hackrf, self.cfg, args)

        if name == "radio":
            return await asyncio.to_thread(model_radio, self.cfg, args)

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
        """
        Zero-API-key cascading multi-backend search router:
          - Tier 1 (Fast HTTP, ~6s per request):
              1. tier1:bing_rss (XML feed with unwrapped direct links)
              2. tier1:bing_html (organic li.b_algo HTML parser with u=a1 URL unwrapping)
              3. tier1:ddg_http (DuckDuckGo Lite/HTML when HTTP 200; skips HTTP 202 empty interstitials)
              4. tier1:wikipedia_api (Wikimedia official JSON search API with compliant User-Agent)
              5. tier1:public_json_apis (DDG Instant Answer JSON + StackOverflow public REST API)
          - A backend hit counts only when the title, URL, or snippet shares a query token.
            Homepage and login URLs (YouTube, Yahoo, Facebook, Amazon, MSN, AT&T) are dropped.
            When the full query produces no relevant hit, that backend is retried once with
            the product-code or rarest token (for example Hailo-8).
          - Tier 2 (Playwright Browser Fallback):
              Automatic escalation to headless Chromium (`browser.web_search_fallback`) if all Tier 1 backends fail.
        """
        q = query.strip()
        if not q:
            return "(empty search query)"
        lim = max(1, min(10, int(limit)))
        job = self.telemetry.start_job(
            kind="web_search",
            title=f"Cascading Web Search: {q[:44]}",
            command=f"web_search(cascade) q={q!r} limit={lim}",
        )

        browser_ua = (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        api_ua = f"GarlicLLM-ControlPlane/{__version__} (https://github.com/DynoGator/garlic-llm)"
        browser_headers = {
            "User-Agent": browser_ua,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        def _format_hits(backend_name: str, hits: list[dict[str, str]]) -> str:
            lines = [f"[Web Search Backend: {backend_name}]"]
            for idx, item in enumerate(hits[:lim], 1):
                t_str = item.get("title", "").strip() or "(untitled)"
                u_str = item.get("url", "").strip()
                s_str = sanitize_search_snippet(item.get("snippet", ""))
                entry = f"[{idx}] {t_str}\n    URL: {u_str}"
                if s_str:
                    entry += f"\n    {s_str}"
                lines.append(entry)
            return "\n\n".join(lines)

        query_box = {"q": q}

        async def _try_bing_rss(client: httpx.AsyncClient) -> list[dict[str, str]]:
            resp = await client.get(
                "https://www.bing.com/search",
                params={"q": query_box["q"], "format": "rss", "setlang": "en-US"},
                headers=browser_headers,
            )
            if resp.status_code != 200 or "<item>" not in resp.text:
                return []
            root = ET.fromstring(resp.text)
            out: list[dict[str, str]] = []
            seen: set[str] = set()
            for item in root.findall("./channel/item"):
                title = (item.findtext("title") or "").strip()
                link = _unwrap_bing_url((item.findtext("link") or "").strip())
                desc_raw = (item.findtext("description") or "").strip()
                if not title or not link.startswith(("http://", "https://")) or link in seen:
                    continue
                seen.add(link)
                desc = BeautifulSoup(desc_raw, "html.parser").get_text(" ", strip=True) if "<" in desc_raw else desc_raw
                out.append({"title": title, "url": link, "snippet": desc})
                if len(out) >= lim:
                    break
            return out

        async def _try_bing_html(client: httpx.AsyncClient) -> list[dict[str, str]]:
            resp = await client.get(
                "https://www.bing.com/search",
                params={"q": query_box["q"], "setlang": "en-US", "mkt": "en-US"},
                headers=browser_headers,
            )
            if resp.status_code != 200:
                return []
            soup = BeautifulSoup(resp.text, "html.parser")
            out: list[dict[str, str]] = []
            seen: set[str] = set()
            for li in soup.select("li.b_algo"):
                a_tag = li.select_one("h2 a")
                if not a_tag:
                    continue
                title = a_tag.get_text(" ", strip=True)
                href = _unwrap_bing_url(str(a_tag.get("href", "")).strip())
                if not title or not href.startswith(("http://", "https://")) or href in seen:
                    continue
                seen.add(href)
                p_tag = li.select_one(".b_caption p, p")
                snippet = p_tag.get_text(" ", strip=True) if p_tag else ""
                out.append({"title": title, "url": href, "snippet": snippet})
                if len(out) >= lim:
                    break
            if out:
                return out
            # No organic results: only then interpret captcha markers as a challenge
            # block. Bing loads reCAPTCHA/hcaptcha scripts on ordinary result pages,
            # so the markers alone are not evidence of a block (that gate used to
            # silently disable this backend on every request).
            low = resp.text.lower()
            if "cf-turnstile" in low or "g-recaptcha" in low or "hcaptcha" in low:
                return []
            return []

        async def _try_ddg_http(client: httpx.AsyncClient) -> list[dict[str, str]]:
            for endpoint, sel_item, sel_link, sel_snip in (
                ("https://lite.duckduckgo.com/lite/", None, "a.result-link", "td.result-snippet"),
                ("https://html.duckduckgo.com/html/", ".result", ".result__a", ".result__snippet"),
            ):
                resp = await client.post(
                    endpoint,
                    data={"q": query_box["q"]},
                    headers={**browser_headers, "Referer": endpoint},
                )
                # Reject HTTP 202 anomaly/challenge blank pages immediately
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                out: list[dict[str, str]] = []
                if sel_item is None:
                    links = soup.select(sel_link)
                    snips = soup.select(sel_snip)
                    for idx_l, a_tag in enumerate(links):
                        title = a_tag.get_text(" ", strip=True)
                        href = _unwrap_ddg_url(str(a_tag.get("href", "")).strip())
                        if not title or not href:
                            continue
                        snip = snips[idx_l].get_text(" ", strip=True) if idx_l < len(snips) else ""
                        out.append({"title": title, "url": href, "snippet": snip})
                        if len(out) >= lim:
                            break
                else:
                    for res in soup.select(sel_item):
                        a_tag = res.select_one(sel_link)
                        if not a_tag:
                            continue
                        title = a_tag.get_text(" ", strip=True)
                        href = _unwrap_ddg_url(str(a_tag.get("href", "")).strip())
                        snip_tag = res.select_one(sel_snip)
                        snip = snip_tag.get_text(" ", strip=True) if snip_tag else ""
                        if title and href:
                            out.append({"title": title, "url": href, "snippet": snip})
                        if len(out) >= lim:
                            break
                if out:
                    return out
            return []

        async def _try_wikipedia_api(client: httpx.AsyncClient) -> list[dict[str, str]]:
            resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query_box["q"],
                    "srlimit": str(lim),
                    "format": "json",
                },
                headers={"User-Agent": api_ua, "Accept": "application/json"},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            raw_hits = ((data.get("query") or {}).get("search")) or []
            out: list[dict[str, str]] = []
            for h in raw_hits:
                title = str(h.get("title") or "").strip()
                if not title:
                    continue
                slug = quote(title.replace(" ", "_"), safe="()_-:.,")
                url = f"https://en.wikipedia.org/wiki/{slug}"
                snip_html = str(h.get("snippet") or "")
                snip = BeautifulSoup(snip_html, "html.parser").get_text(" ", strip=True)
                out.append({"title": title, "url": url, "snippet": snip})
                if len(out) >= lim:
                    break
            return out

        async def _try_public_json_apis(client: httpx.AsyncClient) -> list[dict[str, str]]:
            out: list[dict[str, str]] = []
            seen: set[str] = set()
            try:
                r_ddg = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query_box["q"], "format": "json", "no_html": "1", "skip_disambig": "1"},
                    headers={"User-Agent": api_ua, "Accept": "application/json"},
                )
                if r_ddg.status_code == 200:
                    d = r_ddg.json()
                    abs_url = str(d.get("AbstractURL") or "").strip()
                    abs_txt = str(d.get("AbstractText") or d.get("Abstract") or "").strip()
                    heading = str(d.get("Heading") or q).strip()
                    if abs_url and abs_txt:
                        seen.add(abs_url)
                        out.append({"title": heading, "url": abs_url, "snippet": abs_txt})
                    for topic in d.get("RelatedTopics") or []:
                        if len(out) >= lim:
                            break
                        if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                            f_url = str(topic["FirstURL"]).strip()
                            if f_url not in seen:
                                seen.add(f_url)
                                t_txt = str(topic["Text"]).strip()
                                out.append({"title": t_txt[:72], "url": f_url, "snippet": t_txt})
            except Exception:
                pass

            if len(out) < lim:
                try:
                    r_se = await client.get(
                        "https://api.stackexchange.com/2.3/search/advanced",
                        params={
                            "order": "desc",
                            "sort": "relevance",
                            "q": query_box["q"],
                            "site": "stackoverflow",
                            "pagesize": str(lim),
                        },
                        headers={"User-Agent": api_ua, "Accept": "application/json"},
                    )
                    if r_se.status_code == 200:
                        for it in (r_se.json().get("items") or []):
                            link = str(it.get("link") or "").strip()
                            title = BeautifulSoup(str(it.get("title") or ""), "html.parser").get_text(" ", strip=True)
                            tags = ", ".join(it.get("tags") or [])
                            if link and title and link not in seen:
                                seen.add(link)
                                out.append(
                                    {
                                        "title": f"{title} [StackOverflow]",
                                        "url": link,
                                        "snippet": f"Score: {it.get('score', 0)} | Answers: {it.get('answer_count', 0)} | Tags: {tags}",
                                    }
                                )
                            if len(out) >= lim:
                                break
                except Exception:
                    pass
            return out[:lim]

        tier1_backends = [
            ("tier1:bing_rss", _try_bing_rss),
            ("tier1:bing_html", _try_bing_html),
            ("tier1:ddg_http", _try_ddg_http),
            ("tier1:wikipedia_api", _try_wikipedia_api),
            ("tier1:public_json_apis", _try_public_json_apis),
        ]

        errors: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
                for backend_name, fn in tier1_backends:
                    query_box["q"] = q
                    self.telemetry.append_log(job.job_id, f"[TRY] {backend_name} for {q!r}")
                    try:
                        hits = _filter_search_hits(q, await fn(client))
                        if backend_name in ("tier1:bing_rss", "tier1:bing_html"):
                            hits = _strict_relevance_hits(q, hits)
                    except Exception as exc:
                        errors.append(f"{backend_name}: {exc}")
                        self.telemetry.append_log(job.job_id, f"[ERR] {backend_name}: {exc}")
                        continue
                    anchor = _anchor_query(q)
                    if not hits and anchor and anchor.casefold() != q.strip().casefold():
                        query_box["q"] = anchor
                        self.telemetry.append_log(job.job_id, f"[RETRY] {backend_name} anchor {anchor!r}")
                        try:
                            hits = _filter_search_hits(q, await fn(client))
                            if backend_name in ("tier1:bing_rss", "tier1:bing_html"):
                                hits = _strict_relevance_hits(q, hits)
                        except Exception as exc:
                            errors.append(f"{backend_name} anchor: {exc}")
                            self.telemetry.append_log(job.job_id, f"[ERR] {backend_name} anchor: {exc}")
                            hits = []
                    if hits:
                        self.telemetry.append_log(job.job_id, f"[HIT] {backend_name} returned {len(hits)} result(s).")
                        self.telemetry.finish_job(
                            job.job_id,
                            status="DONE",
                            exit_code=0,
                            summary_line=f"Returned {len(hits)} web search result(s) via {backend_name}.",
                        )
                        return _format_hits(backend_name, hits)
                    self.telemetry.append_log(job.job_id, f"[MISS] {backend_name} returned 0 results.")

            # Tier 2: Automatic Playwright Chromium fallback
            self.telemetry.append_log(job.job_id, f"[ESCALATE] All Tier 1 HTTP backends empty; trying Tier 2 Playwright for {q!r}")
            pw_res = await self.browser.web_search_fallback(query=q, limit=lim)
            pw_hits = _filter_search_hits(q, list(pw_res.get("results") or []))
            if pw_res.get("ok") and pw_hits:
                pw_backend = str(pw_res.get("backend") or "tier2:playwright")
                self.telemetry.append_log(job.job_id, f"[HIT] {pw_backend} returned {len(pw_hits)} result(s).")
                self.telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"Returned {len(pw_hits)} web search result(s) via {pw_backend}.",
                )
                return _format_hits(pw_backend, pw_hits)

            err_note = f" ({'; '.join(errors[:3])})" if errors else ""
            self.telemetry.finish_job(
                job.job_id,
                status="FAILED",
                exit_code=1,
                summary_line=f"0 results across Tier 1 HTTP and Tier 2 Playwright{err_note}.",
            )
            return f"No web search results found for '{q}' across Tier 1 HTTP or Tier 2 browser backends{err_note}."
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
