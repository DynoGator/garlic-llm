#!/usr/bin/env python3
"""Zero-dependency research fetcher (arXiv + HN Algolia) for local RAG."""
import argparse
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(
    os.environ.get("GARLIC_LLM_HOME")
    or os.environ.get("LLM_HOME")
    or (Path.home() / "Desktop" / "memory")
).expanduser().resolve()
UA = {"User-Agent": "NucBox-LocalRAG/1.0"}


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


def fetch_arxiv(query: str, limit: int, sort_by: str = "submittedDate") -> list[dict]:
    parts = [f'all:"{q}"' if q else f"all:{b}" for q, b in re.findall(r'"([^"]+)"|(\S+)', query)]
    params = urllib.parse.urlencode({
        "search_query": " AND ".join(parts),
        "start": 0,
        "max_results": limit,
        "sortBy": sort_by,
        "sortOrder": "descending",
    })
    url = f"https://export.arxiv.org/api/query?{params}"
    root = ET.fromstring(http_get(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    items = []
    for entry in root.findall("a:entry", ns):
        title = " ".join((entry.findtext("a:title", "", ns)).split())
        summary = " ".join((entry.findtext("a:summary", "", ns)).split())
        short_summary = " ".join(summary.split()[:45]) + ("..." if len(summary.split()) > 45 else "")
        link = (entry.findtext("a:id", "", ns)).strip()
        pub = (entry.findtext("a:published", "", ns))[:10]
        items.append({"title": title, "date": pub, "url": link, "summary": short_summary})
    return items


def fetch_hn(query: str, limit: int) -> list[dict]:
    q = urllib.parse.quote_plus(query)
    url = f"https://hn.algolia.com/api/v1/search?query={q}&tags=story&hitsPerPage={limit}"
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for hit in data.get("hits", []):
        title = hit.get("title") or "Untitled"
        link = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
        pub = (hit.get("created_at") or "")[:10]
        pts = hit.get("points", 0)
        items.append({"title": title, "date": pub, "url": link, "summary": f"{pts} points on HN"})
    return items


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "briefing"


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch research into ~/Desktop/memory")
    p.add_argument("source", choices=["arxiv", "hn"])
    p.add_argument("query")
    p.add_argument("--category", default="research_breakthroughs",
                   choices=["current_events", "research_breakthroughs", "technical_docs"])
    p.add_argument("--tags", default="")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--out", default="")
    p.add_argument("--sort", default="submittedDate", choices=["submittedDate", "relevance"])
    args = p.parse_args()

    items = fetch_arxiv(args.query, args.limit, args.sort) if args.source == "arxiv" else fetch_hn(args.query, args.limit)
    if not items:
        print("No items returned.")
        return

    fname = args.out if args.out else f"{args.source}_{slugify(args.query)}.md"
    if not fname.endswith(".md"):
        fname += ".md"
    out_path = BASE_DIR / args.category / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    tags = args.tags or f"{args.source}, {args.query}"
    lines = [
        f"# {args.query} ({args.source.upper()})",
        f"tags: {tags}",
        f"fetched: {ts}",
        "",
    ]
    for it in items:
        lines.append(f"- **{it['title']}** ({it['date']}) — {it['summary']} [{it['url']}]")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {len(items)} items -> {out_path.relative_to(BASE_DIR)}")
    for it in items:
        print(f"  * {it['title']} ({it['date']})")


if __name__ == "__main__":
    main()
