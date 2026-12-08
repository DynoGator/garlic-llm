#!/usr/bin/env python3
"""Sync all public GitHub repos for a user into local SQLite FTS5 RAG."""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(
    os.environ.get("GARLIC_LLM_HOME")
    or os.environ.get("LLM_HOME")
    or (Path.home() / "Desktop" / "memory")
).expanduser().resolve()
OUT_DIR = BASE_DIR / "technical_docs" / "github_repos"
INDEX_FILE = BASE_DIR / "technical_docs" / "github_profile_index.md"
MAX_README_WORDS = 2200
MAX_TREE_FILES = 60

IGNORE_PREFIXES = (
    ".git/", "node_modules/", "__pycache__/", "dist/", "build/",
    ".venv/", "venv/", ".next/", "target/", "vendor/",
)
IGNORE_EXTS = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".bin", ".lock", ".woff", ".woff2",
)


def api_headers() -> dict:
    h = {
        "User-Agent": "NucBox-LocalRAG/1.0",
        "Accept": "application/vnd.github+json",
    }
    gh_pat = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_pat:
        h["Authorization"] = " ".join(("Bearer", gh_pat))
    return h


def http_get(url: str, use_api_headers: bool = True) -> tuple[bytes | None, dict]:
    headers = api_headers() if use_api_headers else {"User-Agent": "NucBox-LocalRAG/1.0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read(), dict(resp.headers)
    except urllib.error.HTTPError:
        return None, {}
    except Exception:
        return None, {}


def fetch_repos(username: str) -> list[dict]:
    repos = []
    page = 1
    while True:
        url = f"https://api.github.com/users/{username}/repos?per_page=100&sort=updated&type=owner&page={page}"
        raw, _ = http_get(url, use_api_headers=True)
        if not raw:
            break
        batch = json.loads(raw.decode("utf-8"))
        if not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return repos


def fetch_raw_readme(username: str, repo: str, branch: str) -> str:
    for name in ("README.md", "readme.md", "Readme.md", "README.txt", "README"):
        url = f"https://raw.githubusercontent.com/{username}/{repo}/{branch}/{name}"
        raw, _ = http_get(url, use_api_headers=False)
        if raw:
            return raw.decode("utf-8", errors="ignore")
    return ""


def fetch_tree(username: str, repo: str, branch: str) -> tuple[list[str], int]:
    url = f"https://api.github.com/repos/{username}/{repo}/git/trees/{branch}?recursive=1"
    raw, headers = http_get(url, use_api_headers=True)
    rem = int(headers.get("X-RateLimit-Remaining", "0") or 0)
    if not raw:
        return [], rem
    data = json.loads(raw.decode("utf-8"))
    paths = []
    for item in data.get("tree", []):
        if item.get("type") != "blob":
            continue
        p = item.get("path", "")
        low = p.lower()
        if any(low.startswith(pref) for pref in IGNORE_PREFIXES):
            continue
        if any(low.endswith(ext) for ext in IGNORE_EXTS):
            continue
        paths.append(p)
    return paths[:MAX_TREE_FILES], rem


def clean_markdown(text: str) -> str:
    # Remove linked badges, inline images, HTML comments, and HTML tags
    text = re.sub(r"\[!\[[^\]]*\]\([^\)]*\)\]\([^\)]*\)", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    words = text.split()
    if len(words) > MAX_README_WORDS:
        return " ".join(words[:MAX_README_WORDS]) + "\n...[truncated]"
    return text.strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Sync public GitHub repos to local RAG")
    p.add_argument("username", nargs="?", default="DynoGator")
    p.add_argument("--no-forks", action="store_true", help="Skip forked repos")
    args = p.parse_args()

    repos = fetch_repos(args.username)
    if not repos:
        print(f"No public repos found (or GitHub API rate-limited) for {args.username}.")
        sys.exit(1)

    if args.no_forks:
        repos = [r for r in repos if not r.get("fork")]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    index_lines = [
        f"# GitHub Portfolio: {args.username}",
        f"tags: github, {args.username.lower()}, repos, portfolio, projects",
        f"synced: {ts}",
        f"url: https://github.com/{args.username}",
        "",
    ]

    keep_files = set()
    rate_ok = True

    for r in repos:
        name = r["name"]
        desc = (r.get("description") or "No description").strip()
        lang = r.get("language") or "Unknown"
        branch = r.get("default_branch") or "main"
        url = r.get("html_url") or f"https://github.com/{args.username}/{name}"
        topics = r.get("topics") or []
        updated = (r.get("pushed_at") or r.get("updated_at") or "")[:10]
        is_fork = r.get("fork", False)
        fork_tag = " [fork]" if is_fork else ""

        index_lines.append(f"- **{name}**{fork_tag} ({lang}, updated {updated}): {desc} [{url}]")

        readme = clean_markdown(fetch_raw_readme(args.username, name, branch))
        tree_paths = []
        if rate_ok:
            tree_paths, rem = fetch_tree(args.username, name, branch)
            if rem <= 5:
                rate_ok = False

        tag_list = ["github", args.username.lower(), name.lower(), lang.lower()] + [t.lower() for t in topics]
        if is_fork:
            tag_list.append("fork")
        tags_str = ", ".join(dict.fromkeys(t for t in tag_list if t and t != "unknown"))

        doc = [
            f"# GitHub Repo: {args.username}/{name}{fork_tag}",
            f"tags: {tags_str}",
            f"url: {url}",
            f"language: {lang} | default_branch: {branch} | updated: {updated}",
            f"description: {desc}",
            "",
        ]
        if tree_paths:
            doc.append("## Key Files")
            doc.append(", ".join(tree_paths))
            doc.append("")
        if readme:
            doc.append("## README")
            doc.append(readme)
            doc.append("")

        out_file = OUT_DIR / f"{name}.md"
        out_file.write_text("\n".join(doc), encoding="utf-8")
        keep_files.add(out_file.name)
        print(f"  + {name}{fork_tag} ({lang}, {len(tree_paths)} files, README: {'yes' if readme else 'no'})")

    # Remove stale repo docs if a repo was deleted or made private
    for old in OUT_DIR.glob("*.md"):
        if old.name not in keep_files:
            old.unlink()

    INDEX_FILE.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"\nSynced {len(repos)} repo(s) -> {OUT_DIR}")

    subprocess.run([sys.executable, str(BASE_DIR / "mem.py"), "ingest"], check=True)
    subprocess.run([sys.executable, str(BASE_DIR / "mem.py"), "stats"], check=True)


if __name__ == "__main__":
    main()
