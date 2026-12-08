"""CLI entrypoint for `garlic-hub`."""
from __future__ import annotations

import argparse

import uvicorn

from .config import ConfigManager


def main() -> None:
    cfg = ConfigManager()
    parser = argparse.ArgumentParser(description="Garlic LLM Host Control Plane & App Interface")
    parser.add_argument("--host", default=str(cfg.data["server"].get("host", "0.0.0.0")))
    parser.add_argument("--port", type=int, default=int(cfg.data["server"].get("port", 8787)))
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    uvicorn.run(
        "garlic_hub.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=str(cfg.data["server"].get("log_level", "info")),
    )


if __name__ == "__main__":
    main()
