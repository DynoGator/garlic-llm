"""Speech payload compatibility without importing the voice runtime.

``scripts/voice/voice_server.py`` imports torch at module load. The legacy
``text`` -> ``input`` mapper is a plain function above those imports, so this
test executes only that function.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VOICE_SERVER = REPO_ROOT / "scripts" / "voice" / "voice_server.py"


def _load_coerce():
    tree = ast.parse(VOICE_SERVER.read_text(encoding="utf-8"))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "coerce_speech_payload"
    )
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {}
    exec(compile(module, str(VOICE_SERVER), "exec"), namespace)  # noqa: S102
    return namespace["coerce_speech_payload"]


def test_hub_helper_matches_voice_server_mapper() -> None:
    from garlic_hub.speech_compat import coerce_speech_payload as hub_coerce

    voice_coerce = _load_coerce()
    samples = [
        {"text": "hello", "voice": "piper:en_lessac", "format": "mp3"},
        {"input": "keep-me", "text": "ignore-me"},
        {"input": "  ", "text": "from-text"},
        {"voice": "default"},
        "not-a-dict",
    ]
    for sample in samples:
        assert hub_coerce(sample) == voice_coerce(sample)


def test_legacy_text_maps_to_input_and_input_stays_primary() -> None:
    source = VOICE_SERVER.read_text(encoding="utf-8")
    assert "model_validator" in source
    assert "coerce_speech_payload" in source
    # Pi 5 thread budget must survive alongside the compat shim.
    assert "aarch64" in source
    coerce = _load_coerce()

    legacy = coerce({"text": "hello", "voice": "piper:en_lessac", "format": "mp3"})
    assert legacy["input"] == "hello"
    assert legacy["text"] == "hello"
    assert legacy["format"] == "mp3"

    primary = coerce({"input": "keep-me", "text": "ignore-me", "voice": "atlas_deep"})
    assert primary["input"] == "keep-me"

    blank = coerce({"input": "  ", "text": "from-text"})
    assert blank["input"] == "from-text"

    assert coerce("not-a-dict") == "not-a-dict"
    assert coerce({"voice": "default"}) == {"voice": "default"}
