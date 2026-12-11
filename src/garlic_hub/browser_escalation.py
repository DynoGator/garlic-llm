"""
Browser Automation & Zero-API-Key Subscription LLM Escalation Engine.
Uses Playwright with a persistent Chromium profile stored outside git at
~/.config/garlic-hub/browser_profile/ (or optional CDP attach).
Supports:
  - web_interact(url, action, selector, value): clean DOM extraction, click, fill, screenshot
  - delegate_llm(provider, prompt): Kimi, Gemini, and Grok web accounts via config/providers.json
  - open_login_window(provider): 1-click headed Chromium window for manual user sign-in
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlparse

from bs4 import BeautifulSoup

from platform_adapters import detect_platform

from .budget import cap_tool_output
from .config import ConfigManager
from .telemetry import TelemetryManager


def resolve_grok_cli_bin(spec: dict[str, Any] | None = None) -> Path | None:
    """Official Grok Build binary. Skips the unrelated npm `grok-cli` shim on PATH."""
    spec = spec or {}
    candidates: list[Path] = []
    raw = str(spec.get("cli_path") or "").strip()
    if raw:
        candidates.append(Path(os.path.expanduser(raw)))
    candidates.append(Path.home() / ".grok" / "bin" / "grok")
    for cand in candidates:
        if not cand.is_file() or not os.access(cand, os.X_OK):
            continue
        try:
            if cand.is_symlink() and "node_modules/grok-cli" in os.readlink(cand):
                continue
        except OSError:
            pass
        return cand
    return None


def grok_cli_auth_file(spec: dict[str, Any] | None = None) -> Path:
    spec = spec or {}
    raw = str(spec.get("auth_file") or "~/.grok/auth.json")
    return Path(os.path.expanduser(raw))


def grok_cli_session_ready(auth_path: Path) -> bool:
    """True when the Grok CLI auth file has a session key. The key itself is never returned."""
    if not auth_path.is_file():
        return False
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    for rec in data.values():
        if isinstance(rec, dict) and str(rec.get("key") or "").strip():
            return True
    return False


def _redact_secret_text(text: str) -> str:
    text = re.sub(r"eyJ[A-Za-z0-9_\-]{10,}", "[redacted-jwt]", text)
    text = re.sub(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}", r"\1[redacted]", text)
    text = re.sub(r"(?i)(api[_-]?key|token|refresh_token)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    return text


CHALLENGE_MARKERS = (
    "verify you are human",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "just a moment...",
    "enable javascript and cookies to continue",
)


def _find_chromium_executable() -> str | None:
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    pw_cache = Path.home() / ".cache" / "ms-playwright"
    if pw_cache.is_dir():
        for candidate in sorted(pw_cache.rglob("chrome"), reverse=True):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _clean_html_to_structured(html: str, max_chars: int = 32000) -> tuple[str, list[str], str]:
    soup = BeautifulSoup(html or "", "html.parser")
    title = (soup.title.string.strip() if (soup.title and soup.title.string) else "").strip()

    for tag in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
        tag.decompose()

    headings: list[str] = []
    for h in soup.find_all(["h1", "h2", "h3"]):
        txt = re.sub(r"\s+", " ", h.get_text(" ", strip=True))
        if txt and txt not in headings:
            headings.append(txt)
        if len(headings) >= 15:
            break

    main_node = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = main_node.get_text("\n", strip=True)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
    compact_lines = [ln for ln in lines if ln]
    body_text = "\n".join(compact_lines)[:max_chars]
    return title, headings, body_text


def _has_challenge_gate(title: str, html_lower: str) -> bool:
    t_low = (title or "").lower()
    if "just a moment" in t_low or "attention required" in t_low or "captcha" in t_low:
        return True
    return any(marker in html_lower for marker in CHALLENGE_MARKERS)


def _decode_bing_redirect(raw_url: str) -> str:
    if not raw_url:
        return ""
    try:
        parsed = urlparse(raw_url)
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
    return raw_url


class BrowserEscalationService:
    def __init__(self, cfg: ConfigManager, telemetry: TelemetryManager) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self._profile_lock = asyncio.Lock()
        self._login_proc: subprocess.Popen[bytes] | None = None
        self._login_provider: str | None = None

    @property
    def screenshots_dir(self) -> Path:
        d = self.cfg.llm_home / "tmp" / "screenshots"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _login_window_running(self) -> bool:
        return self._login_proc is not None and self._login_proc.poll() is None

    def providers_status(self) -> dict[str, Any]:
        caps = detect_platform()
        providers = self.cfg.load_providers()
        profile_dir = self.cfg.browser_profile_dir
        cookies_exist = any(profile_dir.rglob("Cookies"))
        chrome_bin = _find_chromium_executable()

        items: dict[str, Any] = {}
        for key, spec in providers.items():
            items[key] = {
                "id": key,
                "label": spec.get("label", key.title()),
                "url": spec.get("url", ""),
                "profile_initialized": cookies_exist,
                "login_window_active": self._login_window_running() and self._login_provider == key,
            }

        return {
            "playwright_available": caps.has_playwright_pkg and caps.has_chromium_binary,
            "chromium_executable": chrome_bin,
            "has_display": caps.has_display,
            "profile_dir": str(profile_dir),
            "cookies_present": cookies_exist,
            "login_window_open": self._login_window_running(),
            "login_window_provider": self._login_provider if self._login_window_running() else None,
            "cdp_url": self.cfg.data["browser"].get("cdp_url", ""),
            "providers": items,
        }

    def open_login_window(self, provider: str = "kimi") -> dict[str, Any]:
        """
        Launch a headed Chromium browser window pointing at the persistent profile
        outside git (~/.config/garlic-hub/browser_profile/) so the user can sign into
        Kimi, Gemini, or Grok interactively.
        """
        caps = detect_platform()
        if not caps.has_display:
            return {
                "ok": False,
                "error": "No local X11/Wayland display detected on this device for a headed login window.",
            }

        chrome_bin = _find_chromium_executable()
        if not chrome_bin:
            return {
                "ok": False,
                "error": "Chromium binary not found. Run scripts/install.sh to install Playwright Chromium.",
            }

        providers = self.cfg.load_providers()
        p_key = provider.lower().strip()
        target_url = providers.get(p_key, {}).get("url") or "https://www.kimi.com/"

        if self._login_window_running():
            return {
                "ok": True,
                "already_open": True,
                "provider": self._login_provider,
                "pid": self._login_proc.pid if self._login_proc else None,
                "message": (
                    f"Login browser window is already open (PID {self._login_proc.pid if self._login_proc else '?'}). "
                    "Complete sign-in and close the window when finished."
                ),
            }

        env = os.environ.copy()
        uid = os.getuid() if hasattr(os, "getuid") else 1000
        if not env.get("DISPLAY") and Path("/tmp/.X11-unix/X1").exists():
            env["DISPLAY"] = ":1"
        if not env.get("WAYLAND_DISPLAY") and Path(f"/run/user/{uid}/wayland-0").exists():
            env["WAYLAND_DISPLAY"] = "wayland-0"

        argv = [
            chrome_bin,
            f"--user-data-dir={self.cfg.browser_profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            target_url,
        ]
        job = self.telemetry.start_job(
            kind="browser_login",
            title=f"Manage / Login Account: {p_key.upper()}",
            command=f"{Path(chrome_bin).name} --user-data-dir=... {target_url}",
        )
        try:
            proc = subprocess.Popen(
                argv,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._login_proc = proc
            self._login_provider = p_key
            self.telemetry.finish_job(
                job.job_id,
                status="DONE",
                exit_code=0,
                summary_line=f"Opened headed login browser (PID {proc.pid}) for {target_url}. Close window after signing in.",
            )
            return {
                "ok": True,
                "provider": p_key,
                "url": target_url,
                "pid": proc.pid,
                "profile_dir": str(self.cfg.browser_profile_dir),
                "message": f"Opened visible Chromium window for {p_key.upper()}. Log in and close the window when done.",
            }
        except Exception as exc:
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
            return {"ok": False, "error": f"Failed to launch login browser: {exc}"}

    async def web_interact(
        self,
        url: str,
        action: str = "extract",
        selector: str = "",
        value: str = "",
        word_cap: int = 350,
    ) -> dict[str, Any]:
        caps = detect_platform()
        if not (caps.has_playwright_pkg and caps.has_chromium_binary):
            return {
                "ok": False,
                "error": (
                    "Playwright Chromium is not available on this platform. "
                    "Use lightweight fetch_url or run scripts/install.sh on Debian/ARM64."
                ),
            }
        chrome_bin = _find_chromium_executable()

        if self._login_window_running():
            return {
                "ok": False,
                "error": (
                    "The headed 'Manage / Login Accounts' Chromium window is currently open and holding "
                    "the browser profile lock. Please close that login window first."
                ),
            }

        act = (action or "extract").lower().strip()
        if act not in ("extract", "click", "fill", "screenshot"):
            act = "extract"

        job = self.telemetry.start_job(
            kind="web_interact",
            title=f"Web {act.upper()}: {url[:52]}",
            command=f"playwright {act} {url} {selector}".strip(),
            metadata={"url": url, "action": act, "selector": selector},
        )

        nav_timeout = int(self.cfg.data["browser"].get("navigation_timeout_ms", 30000))
        cdp_url = str(self.cfg.data["browser"].get("cdp_url", "")).strip()
        headless = bool(self.cfg.data["browser"].get("headless_for_tools", True))

        async with self._profile_lock:
            try:
                from playwright.async_api import async_playwright

                async with async_playwright() as p:
                    browser_to_close = None
                    if cdp_url:
                        self.telemetry.append_log(job.job_id, f"[CDP] Connecting to {cdp_url}...")
                        browser = await p.chromium.connect_over_cdp(cdp_url, timeout=10000)
                        ctx = browser.contexts[0] if browser.contexts else await browser.new_context()
                    else:
                        self.telemetry.append_log(job.job_id, f"[BROWSER] Launching persistent context (headless={headless})...")
                        ctx = await p.chromium.launch_persistent_context(
                            user_data_dir=str(self.cfg.browser_profile_dir),
                            executable_path=chrome_bin,
                            headless=headless,
                            viewport={"width": 1366, "height": 820},
                            args=["--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"],
                        )
                        browser_to_close = ctx

                    page = await ctx.new_page()
                    try:
                        self.telemetry.append_log(job.job_id, f"[NAVIGATE] {url}")
                        await page.goto(url, wait_until="domcontentloaded", timeout=nav_timeout)
                        await page.wait_for_timeout(450)

                        html_initial = await page.content()
                        title_initial = await page.title()
                        if _has_challenge_gate(title_initial, html_initial.lower()):
                            msg = (
                                "Target page presented an anti-bot or human-verification gate. "
                                "Automated interaction halted by policy; open the page manually in a visible browser if needed."
                            )
                            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=2, summary_line=msg)
                            return {"ok": False, "url": page.url, "error": msg, "job_id": job.job_id}

                        if act == "click" and selector.strip():
                            self.telemetry.append_log(job.job_id, f"[CLICK] {selector}")
                            await page.locator(selector).first.click(timeout=10000)
                            await page.wait_for_timeout(500)
                        elif act == "fill" and selector.strip():
                            self.telemetry.append_log(job.job_id, f"[FILL] {selector} = {value[:40]!r}")
                            await page.locator(selector).first.fill(value, timeout=10000)
                            await page.wait_for_timeout(350)

                        screenshot_url = None
                        screenshot_path = None
                        if act == "screenshot":
                            fname = f"shot_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
                            fpath = self.screenshots_dir / fname
                            await page.screenshot(path=str(fpath), full_page=False)
                            screenshot_path = str(fpath)
                            screenshot_url = f"/api/web/screenshots/{fname}"
                            self.telemetry.append_log(job.job_id, f"[SCREENSHOT] Saved {fname}")

                        final_url = page.url
                        final_html = await page.content()
                    finally:
                        await page.close()
                        if browser_to_close is not None:
                            await browser_to_close.close()

                title, headings, clean_body = _clean_html_to_structured(final_html)
                parts = [f"URL: {final_url}", f"Title: {title or '(untitled)'}"]
                if headings:
                    parts.append("Headings: " + " | ".join(headings[:10]))
                if screenshot_path:
                    parts.append(f"Screenshot: {screenshot_path} ({screenshot_url})")
                parts.append("\nExtracted Text:\n" + (clean_body or "(no readable text extracted)"))

                raw_payload = "\n".join(parts)
                effective_word_cap = max(50, min(int(word_cap), 350))
                summary = cap_tool_output(
                    raw_payload,
                    effective_word_cap,
                    "web_interact",
                    overflow_dir=self.cfg.llm_home / "tmp",
                )
                self.telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"Extracted '{title[:56]}' ({len(clean_body.split())} words raw).",
                )
                return {
                    "ok": True,
                    "url": final_url,
                    "title": title,
                    "headings": headings,
                    "screenshot_url": screenshot_url,
                    "screenshot_path": screenshot_path,
                    "raw_text": raw_payload,
                    "summary": summary,
                    "job_id": job.job_id,
                }
            except Exception as exc:
                self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=f"[ERROR] {exc}")
                return {"ok": False, "url": url, "error": str(exc), "job_id": job.job_id}

    async def web_search_fallback(self, query: str, limit: int = 5) -> dict[str, Any]:
        """
        Tier 2 Playwright Chromium search fallback when Tier 1 HTTP endpoints return 0 results or HTTP 202/429.
        Uses an ephemeral headless browser context (never contends with persistent login profile locks) and
        strictly halts on any CAPTCHA / anti-bot gate without attempting to bypass it.
        """
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "empty query", "results": []}

        caps = detect_platform()
        if not (caps.has_playwright_pkg and caps.has_chromium_binary):
            return {"ok": False, "error": "Playwright Chromium unavailable", "results": []}
        chrome_bin = _find_chromium_executable()

        lim = max(1, min(10, int(limit)))
        headless = bool(self.cfg.data["browser"].get("headless_for_tools", True))
        ua = (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        targets = [
            (
                "tier2:playwright_bing",
                f"https://www.bing.com/search?q={quote_plus(q)}&setlang=en-US",
                "bing",
            ),
            (
                "tier2:playwright_brave",
                f"https://search.brave.com/search?q={quote_plus(q)}&source=web",
                "brave",
            ),
        ]

        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(
                    executable_path=chrome_bin,
                    headless=headless,
                    args=["--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"],
                )
                try:
                    context = await browser.new_context(
                        user_agent=ua,
                        viewport={"width": 1366, "height": 820},
                        locale="en-US",
                    )
                    for backend_id, target_url, kind in targets:
                        page = await context.new_page()
                        try:
                            await page.goto(target_url, wait_until="domcontentloaded", timeout=12000)
                            await page.wait_for_timeout(900)
                            title_now = await page.title()
                            html_now = await page.content()
                            if _has_challenge_gate(title_now, html_now.lower()):
                                continue

                            soup = BeautifulSoup(html_now, "html.parser")
                            extracted: list[dict[str, str]] = []
                            seen_urls: set[str] = set()

                            if kind == "bing":
                                for li in soup.select("li.b_algo"):
                                    a_tag = li.select_one("h2 a")
                                    if not a_tag:
                                        continue
                                    t_txt = a_tag.get_text(" ", strip=True)
                                    u_txt = _decode_bing_redirect(str(a_tag.get("href") or "").strip())
                                    if not t_txt or not u_txt.startswith(("http://", "https://")):
                                        continue
                                    if u_txt in seen_urls:
                                        continue
                                    seen_urls.add(u_txt)
                                    p_tag = li.select_one(".b_caption p, p")
                                    s_txt = p_tag.get_text(" ", strip=True) if p_tag else ""
                                    extracted.append({"title": t_txt, "url": u_txt, "snippet": s_txt})
                                    if len(extracted) >= lim:
                                        break
                            else:
                                for div in soup.select("div.snippet[data-type='web'], div.snippet"):
                                    a_tag = div.select_one("a[href^='http']")
                                    if not a_tag:
                                        continue
                                    u_txt = str(a_tag.get("href") or "").strip()
                                    if not u_txt or "brave.com" in u_txt or u_txt in seen_urls:
                                        continue
                                    t_node = div.select_one(".title, .snippet-title") or a_tag
                                    t_txt = t_node.get_text(" ", strip=True)
                                    if not t_txt:
                                        continue
                                    seen_urls.add(u_txt)
                                    d_node = div.select_one(".snippet-description, .generic-snippet")
                                    s_txt = d_node.get_text(" ", strip=True) if d_node else ""
                                    extracted.append({"title": t_txt, "url": u_txt, "snippet": s_txt})
                                    if len(extracted) >= lim:
                                        break

                            if extracted:
                                return {"ok": True, "backend": backend_id, "results": extracted}
                        except Exception:
                            continue
                        finally:
                            await page.close()
                finally:
                    await browser.close()
        except Exception as exc:
            return {"ok": False, "error": str(exc), "results": []}

        return {"ok": False, "error": "No non-challenged Playwright search results found", "results": []}

    async def _delegate_grok_cli(
        self,
        p_key: str,
        spec: dict[str, Any],
        prompt: str,
        word_cap: int,
        job: Any,
        cli_bin: Path,
    ) -> dict[str, Any]:
        """
        Call the official Grok CLI (`~/.grok/bin/grok`) in single-turn mode.
        The CLI refreshes its own session in ~/.grok/auth.json, so this survives hub restarts
        without scraping grok.com.
        """
        label = spec.get("label", "xAI Grok")
        auth_path = grok_cli_auth_file(spec)
        if not grok_cli_session_ready(auth_path):
            msg = (
                f"{label} CLI is installed at {cli_bin} but has no saved session. "
                f"Run once: {cli_bin} login "
                "That writes ~/.grok/auth.json and refreshes it automatically. "
                "No XAI_API_KEY is configured on this machine."
            )
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=3, summary_line=msg)
            return {"ok": False, "provider": p_key, "needs_login": True, "error": msg, "job_id": job.job_id}

        work = Path(tempfile.mkdtemp(prefix="garlic-grok-"))
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt.strip(), encoding="utf-8")
        argv = [
            str(cli_bin),
            "--prompt-file",
            str(prompt_path),
            "--verbatim",
            "--no-memory",
            "--disable-web-search",
            "--no-subagents",
            "--max-turns",
            "2",
            "--output-format",
            "plain",
            "--permission-mode",
            "dontAsk",
            "--no-alt-screen",
            "--cwd",
            str(work),
        ]
        model = str(spec.get("model") or "").strip()
        if model:
            argv[1:1] = ["--model", model]
        env = os.environ.copy()
        env.pop("GROK_AGENT", None)
        env.pop("GROK_SESSION_ID", None)
        self.telemetry.append_log(job.job_id, f"[CLI] {cli_bin.name} single-turn via saved session")
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(work),
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=90.0)
            except TimeoutError:
                if proc.pid:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        proc.kill()
                msg = f"{label} CLI timed out after 90s."
                self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=124, summary_line=msg)
                return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}
        except Exception as exc:
            msg = _redact_secret_text(str(exc))
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=msg)
            return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}
        finally:
            shutil.rmtree(work, ignore_errors=True)

        text = (stdout_b or b"").decode("utf-8", errors="replace").strip()
        err = _redact_secret_text((stderr_b or b"").decode("utf-8", errors="replace")).strip()
        if proc.returncode != 0 or not text:
            detail = err or f"exit {proc.returncode} with no response text"
            msg = f"No response text captured from {label} CLI. {detail}"
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=proc.returncode or 4, summary_line=msg[:300])
            return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}

        summary = cap_tool_output(
            text,
            word_cap=word_cap,
            overflow_dir=self.cfg.llm_home / "tmp",
            prefix=f"llm_{p_key}",
        )
        self.telemetry.finish_job(
            job.job_id,
            status="DONE",
            exit_code=0,
            summary_line=f"Captured {len(text.split())} words from {label} CLI.",
        )
        return {
            "ok": True,
            "provider": p_key,
            "label": label,
            "summary": summary,
            "job_id": job.job_id,
            "transport": "grok-cli",
        }

    async def delegate_llm(
        self,
        provider: str,
        prompt: str,
        word_cap: int = 450,
    ) -> dict[str, Any]:
        """
        Escalate a hard reasoning/synthesis prompt to Kimi, Gemini, or Grok.
        Grok uses the official CLI session when ~/.grok/bin/grok is installed.
        Kimi and Gemini keep the Playwright subscription path from config/providers.json.
        """
        p_key = (provider or "").lower().strip()
        providers = self.cfg.load_providers()
        if p_key not in providers:
            return {
                "ok": False,
                "error": f"Unknown provider '{provider}'. Supported providers: {', '.join(providers.keys())}.",
            }

        spec = providers[p_key]
        label = spec.get("label", p_key.upper())
        url = spec.get("url", "")
        transport = str(spec.get("transport") or "").strip().lower()
        job = self.telemetry.start_job(
            kind="delegate_llm",
            title=f"Escalate -> {label}: {prompt.strip()[:44]}",
            command=f"delegate_llm({p_key}) -> {transport or url}",
            metadata={"provider": p_key, "url": url, "transport": transport},
        )
        if p_key == "grok" and transport in {"", "grok-cli", "cli"}:
            cli_bin = resolve_grok_cli_bin(spec)
            if cli_bin is not None:
                return await self._delegate_grok_cli(p_key, spec, prompt, word_cap, job, cli_bin)
            if transport in {"grok-cli", "cli"}:
                msg = (
                    "Grok is configured for the official CLI (transport=grok-cli) but "
                    "~/.grok/bin/grok is not executable. Install Grok CLI or set cli_path "
                    "in config/providers.json. The npm shim /usr/local/bin/grok is not used."
                )
                self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=127, summary_line=msg)
                return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}

        caps = detect_platform()
        if not (caps.has_playwright_pkg and caps.has_chromium_binary):
            msg = "Playwright Chromium is unavailable on this host; cannot run browser LLM delegation."
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=127, summary_line=msg)
            return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}
        chrome_bin = _find_chromium_executable()

        if self._login_window_running():
            msg = (
                "The 'Manage / Login Accounts' Chromium window is still open. "
                "Close it after signing in so headless delegation can use your saved session."
            )
            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=1, summary_line=msg)
            return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}

        nav_timeout = int(self.cfg.data["browser"].get("navigation_timeout_ms", 30000))
        cdp_url = str(self.cfg.data["browser"].get("cdp_url", "")).strip()
        headless = bool(self.cfg.data["browser"].get("headless_for_tools", True))

        async with self._profile_lock:
            try:
                from playwright.async_api import async_playwright

                async with async_playwright() as p:
                    browser_to_close = None
                    if cdp_url:
                        ctx_browser = await p.chromium.connect_over_cdp(cdp_url, timeout=10000)
                        ctx = ctx_browser.contexts[0] if ctx_browser.contexts else await ctx_browser.new_context()
                    else:
                        ctx = await p.chromium.launch_persistent_context(
                            user_data_dir=str(self.cfg.browser_profile_dir),
                            executable_path=chrome_bin,
                            headless=headless,
                            viewport={"width": 1366, "height": 860},
                            args=["--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage"],
                        )
                        browser_to_close = ctx

                    page = await ctx.new_page()
                    try:
                        self.telemetry.append_log(job.job_id, f"[OPEN] {url}")
                        await page.goto(url, wait_until="domcontentloaded", timeout=nav_timeout)
                        await page.wait_for_timeout(1800)

                        html_now = await page.content()
                        title_now = await page.title()
                        if _has_challenge_gate(title_now, html_now.lower()):
                            msg = (
                                f"{label} presented a verification gate. "
                                f"Click 'Manage / Login Accounts' ({p_key}) in Escalation & Web to sign in directly."
                            )
                            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=2, summary_line=msg)
                            return {"ok": False, "provider": p_key, "needs_login": True, "error": msg, "job_id": job.job_id}

                        # Find active chat input box
                        input_loc = None
                        for sel in spec.get("input_selectors", []):
                            loc = page.locator(sel).first
                            try:
                                if await loc.count() > 0 and await loc.is_visible():
                                    input_loc = loc
                                    break
                            except Exception:
                                continue

                        if input_loc is None:
                            msg = (
                                f"Not signed into {label} (no active chat composer detected at {page.url}). "
                                f"Open Escalation & Web -> 'Manage / Login Accounts' for {p_key.upper()} to log in once."
                            )
                            self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=3, summary_line=msg)
                            return {
                                "ok": False,
                                "provider": p_key,
                                "needs_login": True,
                                "error": msg,
                                "job_id": job.job_id,
                            }

                        # Count existing response nodes prior to sending
                        resp_selectors = spec.get("response_selectors", [])
                        baseline_count = 0
                        for r_sel in resp_selectors:
                            try:
                                c = await page.locator(r_sel).count()
                                if c > baseline_count:
                                    baseline_count = c
                            except Exception:
                                pass

                        self.telemetry.append_log(job.job_id, "[PROMPT] Entering prompt into web composer...")
                        await input_loc.click(timeout=5000)
                        try:
                            await input_loc.fill(prompt.strip(), timeout=5000)
                        except Exception:
                            await page.keyboard.insert_text(prompt.strip())

                        await page.wait_for_timeout(300)

                        submitted = False
                        for s_sel in spec.get("submit_selectors", []):
                            btn = page.locator(s_sel).first
                            try:
                                if await btn.count() > 0 and await btn.is_visible() and await btn.is_enabled():
                                    await btn.click(timeout=4000)
                                    submitted = True
                                    break
                            except Exception:
                                continue
                        if not submitted:
                            await page.keyboard.press("Enter")

                        self.telemetry.append_log(job.job_id, f"[WAIT] Streaming response from {label}...")
                        last_text = ""
                        stable_ticks = 0
                        deadline = time.monotonic() + 75.0

                        while time.monotonic() < deadline:
                            await page.wait_for_timeout(1500)
                            candidate = ""
                            for r_sel in resp_selectors:
                                loc_all = page.locator(r_sel)
                                try:
                                    cnt = await loc_all.count()
                                    if cnt > baseline_count:
                                        candidate = (await loc_all.nth(cnt - 1).inner_text()).strip()
                                        if candidate:
                                            break
                                except Exception:
                                    continue

                            if candidate:
                                if candidate == last_text and len(candidate) > 12:
                                    stable_ticks += 1
                                    if stable_ticks >= 3:
                                        break
                                else:
                                    stable_ticks = 0
                                    last_text = candidate
                                    self.telemetry.append_log(
                                        job.job_id, f"[STREAM] Received {len(candidate.split())} words..."
                                    )
                    finally:
                        await page.close()
                        if browser_to_close is not None:
                            await browser_to_close.close()

                if not last_text:
                    msg = (
                        f"No response text captured from {label}. Session may require re-authentication or selector update in config/providers.json."
                    )
                    self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=4, summary_line=msg)
                    return {"ok": False, "provider": p_key, "error": msg, "job_id": job.job_id}

                summary = cap_tool_output(
                    last_text,
                    word_cap=word_cap,
                    overflow_dir=self.cfg.llm_home / "tmp",
                    prefix=f"llm_{p_key}",
                )
                self.telemetry.finish_job(
                    job.job_id,
                    status="DONE",
                    exit_code=0,
                    summary_line=f"Captured {len(last_text.split())} words from {label}.",
                )
                return {
                    "ok": True,
                    "provider": p_key,
                    "label": label,
                    "summary": summary,
                    "job_id": job.job_id,
                }
            except Exception as exc:
                self.telemetry.finish_job(job.job_id, status="FAILED", exit_code=-1, summary_line=str(exc))
                return {"ok": False, "provider": p_key, "error": str(exc), "job_id": job.job_id}
