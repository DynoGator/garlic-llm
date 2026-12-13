"""Legacy speech payload normalization shared by the hub voice proxy.

The standalone voice server in ``scripts/voice/voice_server.py`` keeps an
equivalent ``coerce_speech_payload`` because that file is copied into
``~/nucbox-voice`` and cannot import this package. Keep the two in sync.
"""
from __future__ import annotations

from typing import Any


def coerce_speech_payload(data: Any) -> Any:
    """Map legacy ``text`` onto OpenAI-spec ``input`` when ``input`` is empty."""
    if isinstance(data, dict):
        text_val = data.get("text")
        if text_val is not None and not str(data.get("input") or "").strip():
            data = dict(data)
            data["input"] = text_val
    return data
