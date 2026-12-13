# Imported Private-Fork Content

This directory plus the top-level `android/` client were imported (sanitized)
from the private archive repo `DynoGator/garlic-llm-fork-by-dynogatorlabs`
(final commit `e7b0dce`, "Export from Grok"). That private repo is kept intact
as the untouched historical archive; `DynoGator/garlic-llm` is the single
public source of truth going forward.

## What lives here

- `android/` — Android client app (WebView + `HubBridge.java`) for the
  Garlic-LLM control plane, with `build-apk.sh` (regenerates its own debug
  keystore on first build; the committed keystore was intentionally dropped).
- `contrib/grok-app-builder/` — the Grok App Builder sandbox workspace export:
  Vite/TanStack PWA scaffold, `.grok/` agent skill docs, garlic hub panel
  prototypes (`src/components/garlic/`), and platform QA tooling (`scripts/`).

## Sanitization applied on import

- Excluded: `debug.keystore`, `*.apk` / `*.idsig` build artifacts,
  `.vercel/` build output, `attachments/` (user uploads), `artifacts/`
  (scraper extracts), `screenshots/`.
- Secret/PII scan (tokens, private keys, env files, DBs, WAVs) across the
  fork's full tree and both commits: zero findings before import.
