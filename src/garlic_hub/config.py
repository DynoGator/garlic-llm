"""
Configuration manager, desktop-launcher PS4 endpoint auto-detector,
model profile store (models.toml), and persistent UI preferences (ui_prefs.json).
"""
from __future__ import annotations

import copy
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

import tomli_w

from platform_adapters import detect_platform, normalize_arch, recommended_voice_threads

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.toml"
DEFAULT_MODELS_PATH = REPO_ROOT / "config" / "models.toml"
DEFAULT_PROVIDERS_PATH = REPO_ROOT / "config" / "providers.json"


def expand_path(raw: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(raw)))).resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def detect_ps4_endpoint_from_desktop(desktop_path: Path) -> tuple[str, int] | None:
    """
    Auto-detect the PS4 Pro inference IP and port by inspecting
    ~/Desktop/Garlic_PS4_Start.desktop and its target startup script.
    """
    if not desktop_path.is_file():
        return None

    texts_to_scan: list[str] = []
    try:
        d_txt = desktop_path.read_text(encoding="utf-8", errors="ignore")
        texts_to_scan.append(d_txt)
        m_exec = re.search(r"(?m)^Exec=(.+)$", d_txt)
        if m_exec:
            cmd_tokens = m_exec.group(1).strip().split()
            for tok in cmd_tokens:
                clean_tok = tok.strip("\"'")
                if clean_tok.startswith("/") or clean_tok.startswith("~"):
                    script_p = expand_path(clean_tok)
                    if script_p.is_file() and script_p.stat().st_size < 200_000:
                        texts_to_scan.append(script_p.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None

    combined = "\n".join(texts_to_scan)
    # Match explicit PS4_BASE_URL or :8080 inference endpoint patterns
    patterns = [
        r"PS4_BASE_URL\s*=\s*['\"]?https?://([0-9]{1,3}(?:\.[0-9]{1,3}){3}):([0-9]{2,5})",
        r"https?://([0-9]{1,3}(?:\.[0-9]{1,3}){3}):(8080)\b",
        r"\b([0-9]{1,3}(?:\.[0-9]{1,3}){3}):(8080)\b",
    ]
    for pat in patterns:
        m = re.search(pat, combined)
        if m:
            host = m.group(1)
            port = int(m.group(2))
            if host not in ("127.0.0.1", "0.0.0.0"):
                return host, port
    return None


DEFAULT_UI_PREFS: dict[str, Any] = {
    "preset": "carbon-crt-green",
    "bg_canvas": "#000000",
    "crt_text": "#33FF33",
    "crt_muted": "#00CC44",
    "selection_red": "#FF1E2D",
    "accent_border": "#19AA44",
    "panel_alpha": 0.72,
    "panel_blur": 8,
    "font_scale": 1.0,
    "carbon_texture": True,
    "crt_scanlines": True,
    "phosphor_glow": True,
    "selection_bg_tint": False,
    "compact_density": False,
    "low_resource_mode": False,
    "telemetry_enabled": True,
    "tts_voice": "edge:en-US-AndrewMultilingualNeural",
    "net_tts_enabled": True,
    "net_tts_voice": "edge:en-US-AndrewMultilingualNeural",
    "tts_buffer_pct": 75,
    "ptt_auto_send": False,
    "chat_mode": "chat",
}


class ConfigManager:
    def __init__(self, config_dir: Path | None = None) -> None:
        base_cfg = self._load_toml(DEFAULT_CONFIG_PATH)
        env_cfg_dir = os.environ.get("GARLIC_HUB_CONFIG_DIR")
        if config_dir is not None:
            self.config_dir = expand_path(config_dir)
        elif env_cfg_dir:
            self.config_dir = expand_path(env_cfg_dir)
        else:
            self.config_dir = expand_path(base_cfg["paths"]["config_dir"])

        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.user_config_path = self.config_dir / "config.toml"
        self.user_models_path = self.config_dir / "models.toml"
        self.user_providers_path = self.config_dir / "providers.json"
        self.ui_prefs_path = self.config_dir / "ui_prefs.json"

        self.data: dict[str, Any] = {}
        self.models_cfg: dict[str, Any] = {}
        self.reload()

    @staticmethod
    def _load_toml(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        with path.open("rb") as f:
            return tomllib.load(f)

    def reload(self) -> None:
        base_cfg = self._load_toml(DEFAULT_CONFIG_PATH)
        user_cfg = self._load_toml(self.user_config_path)
        merged = _deep_merge(base_cfg, user_cfg)

        # Auto-detect PS4 host/port from ~/Desktop/Garlic_PS4_Start.desktop unless user explicitly disabled
        user_has_explicit_ps4 = "ps4" in user_cfg and ("host" in user_cfg["ps4"] or "port" in user_cfg["ps4"])
        if merged["ps4"].get("auto_detect_from_desktop", True) and not user_has_explicit_ps4:
            d_path = expand_path(merged["paths"].get("desktop_start_launcher", "~/Desktop/Garlic_PS4_Start.desktop"))
            detected = detect_ps4_endpoint_from_desktop(d_path)
            if detected:
                merged["ps4"]["host"], merged["ps4"]["port"] = detected

        # Environment overrides (useful for tests & containers)
        if os.environ.get("GARLIC_PS4_HOST"):
            merged["ps4"]["host"] = os.environ["GARLIC_PS4_HOST"]
        if os.environ.get("GARLIC_PS4_PORT"):
            merged["ps4"]["port"] = int(os.environ["GARLIC_PS4_PORT"])
        if os.environ.get("GARLIC_PS4_FTP_PORT"):
            merged["ps4"]["ftp_port"] = int(os.environ["GARLIC_PS4_FTP_PORT"])
        if os.environ.get("GARLIC_LLM_HOME"):
            merged["paths"]["llm_home"] = os.environ["GARLIC_LLM_HOME"]
        if os.environ.get("GARLIC_STAGING_DIR"):
            merged["paths"]["staging_dir"] = os.environ["GARLIC_STAGING_DIR"]
        if os.environ.get("GARLIC_HUB_PORT"):
            merged["server"]["port"] = int(os.environ["GARLIC_HUB_PORT"])
        merged.setdefault("voice", {})
        if os.environ.get("GARLIC_VOICE_HOST"):
            merged["voice"]["host"] = os.environ["GARLIC_VOICE_HOST"]
        if os.environ.get("GARLIC_VOICE_PORT"):
            merged["voice"]["port"] = int(os.environ["GARLIC_VOICE_PORT"])
            merged["server"]["voice_port"] = int(os.environ["GARLIC_VOICE_PORT"])
        merged.setdefault("platform", {})
        if os.environ.get("GARLIC_HOST_ARCH"):
            merged["platform"]["arch"] = os.environ["GARLIC_HOST_ARCH"]
        if os.environ.get("GARLIC_VOICE_BACKEND_MODE"):
            merged["platform"]["voice_backend_mode"] = os.environ["GARLIC_VOICE_BACKEND_MODE"]
        if os.environ.get("GARLIC_VOICE_CPU_THREADS"):
            merged["platform"]["voice_cpu_threads"] = int(os.environ["GARLIC_VOICE_CPU_THREADS"])

        self.data = merged

        base_models = self._load_toml(DEFAULT_MODELS_PATH)
        user_models = self._load_toml(self.user_models_path)
        self.models_cfg = _deep_merge(base_models, user_models)
        self.models_cfg.setdefault("defaults", {})
        self.models_cfg.setdefault("profiles", {})

        if not self.user_config_path.is_file():
            self.save_config()
        if not self.user_models_path.is_file():
            self.save_models()

    @property
    def ps4_host(self) -> str:
        return str(self.data["ps4"]["host"])

    @property
    def ps4_port(self) -> int:
        return int(self.data["ps4"]["port"])

    @property
    def ps4_ftp_port(self) -> int:
        return int(self.data["ps4"].get("ftp_port", 2121))

    @property
    def staging_dir(self) -> Path:
        raw = self.data["paths"].get("staging_dir", "~/garlic-llm-tools/ps4-models-staging")
        return expand_path(raw)

    @property
    def ps4_root_url(self) -> str:
        return f"http://{self.ps4_host}:{self.ps4_port}"

    @property
    def ps4_v1_url(self) -> str:
        return f"{self.ps4_root_url}/v1"

    @property
    def host_arch(self) -> str:
        configured = str(self.data.get("platform", {}).get("arch", "auto")).strip().lower()
        if configured and configured != "auto":
            return normalize_arch(configured)
        return normalize_arch()

    @property
    def is_arm64(self) -> bool:
        return self.host_arch == "aarch64"

    @property
    def voice_backend_mode(self) -> str:
        mode = str(self.data.get("platform", {}).get("voice_backend_mode", "local")).strip().lower()
        return mode if mode in ("local", "remote", "off") else "local"

    @property
    def voice_cpu_threads(self) -> int:
        raw = int(self.data.get("platform", {}).get("voice_cpu_threads", 0) or 0)
        if raw > 0:
            return raw
        caps = detect_platform()
        return recommended_voice_threads(self.is_arm64, caps.is_raspberry_pi, caps.cpu_cores)

    @property
    def voice_host(self) -> str:
        return str(self.data.get("voice", {}).get("host", "127.0.0.1"))

    @property
    def voice_port(self) -> int:
        return int(self.data.get("voice", {}).get("port", self.data["server"].get("voice_port", 8788)))

    @property
    def voice_root_url(self) -> str:
        override = os.environ.get("GARLIC_VOICE_URL", "").strip()
        if override:
            return override.rstrip("/")
        return f"http://{self.voice_host}:{self.voice_port}"

    @property
    def llm_home(self) -> Path:
        p = expand_path(self.data["paths"]["llm_home"])
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def sessions_dir(self) -> Path:
        p = self.llm_home / "sessions"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def browser_profile_dir(self) -> Path:
        p = expand_path(self.data["paths"]["browser_profile"])
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_config(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        with self.user_config_path.open("wb") as f:
            tomli_w.dump(self.data, f)

    def save_models(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        with self.user_models_path.open("wb") as f:
            tomli_w.dump(self.models_cfg, f)

    def update_ps4_endpoint(self, host: str, port: int) -> None:
        self.data["ps4"]["host"] = host.strip()
        self.data["ps4"]["port"] = int(port)
        self.data["ps4"]["auto_detect_from_desktop"] = False
        self.save_config()

    def get_or_create_model_profile(self, model_id: str, reported_ctx: int | None = None) -> dict[str, Any]:
        """
        Return the dynamic compatibility profile for any discovered PS4 model ID.
        Auto-creates and persists sensible defaults for previously unseen models.
        """
        defaults = self.models_cfg.get("defaults", {})
        profiles = self.models_cfg.setdefault("profiles", {})

        fallback_ctx = int(defaults.get("fallback_context_length", 16384))
        effective_ctx = int(reported_ctx) if (reported_ctx and reported_ctx > 0) else fallback_ctx

        if model_id and model_id != "disconnected":
            existing = profiles.get(model_id)
            changed = False
            if existing is None:
                existing = {
                    "context_length": effective_ctx,
                    "context_safety_ratio": float(defaults.get("context_safety_ratio", 0.88)),
                    "tool_calling_mode": str(defaults.get("tool_calling_mode", "auto")),
                    "reasoning_tag": str(defaults.get("reasoning_tag", "auto")),
                    "temperature": float(defaults.get("default_temperature", 0.6)),
                    "top_p": float(defaults.get("default_top_p", 0.95)),
                    "max_output": int(defaults.get("default_max_output", 2048)),
                    "supports_thinking_kwarg": bool(defaults.get("supports_thinking_kwarg", True)),
                }
                profiles[model_id] = existing
                changed = True
            elif reported_ctx and reported_ctx > 0 and not existing.get("lock_context_override", False):
                if int(existing.get("context_length", 0)) != int(reported_ctx):
                    existing["context_length"] = int(reported_ctx)
                    changed = True

            if changed:
                self.save_models()
            prof = copy.deepcopy(existing)
        else:
            prof = {
                "context_length": effective_ctx,
                "context_safety_ratio": float(defaults.get("context_safety_ratio", 0.88)),
                "tool_calling_mode": str(defaults.get("tool_calling_mode", "auto")),
                "reasoning_tag": str(defaults.get("reasoning_tag", "auto")),
                "temperature": float(defaults.get("default_temperature", 0.6)),
                "top_p": float(defaults.get("default_top_p", 0.95)),
                "max_output": int(defaults.get("default_max_output", 2048)),
                "supports_thinking_kwarg": bool(defaults.get("supports_thinking_kwarg", True)),
            }

        ctx_len = max(1024, int(prof.get("context_length", effective_ctx)))
        ratio = min(0.96, max(0.5, float(prof.get("context_safety_ratio", 0.88))))
        budget_units = int(ctx_len * ratio)

        # Repetition controls: explicit defaults, never zeroed. Sent on every chat payload;
        # the PS4 garlic-llm C parser whitelists its own fields and ignores the rest, while
        # llama.cpp-compatible backends apply them directly.
        if prof.get("repeat_penalty") is None:
            prof["repeat_penalty"] = float(defaults.get("repeat_penalty", 1.13))
        if prof.get("repeat_last_n") is None:
            prof["repeat_last_n"] = int(defaults.get("repeat_last_n", 192))
        if prof.get("presence_penalty") is None:
            prof["presence_penalty"] = float(defaults.get("presence_penalty", 0.0))
        if prof.get("frequency_penalty") is None:
            prof["frequency_penalty"] = float(defaults.get("frequency_penalty", 0.0))

        min_words = int(defaults.get("min_tool_word_cap", 200))
        max_words = int(defaults.get("max_tool_word_cap", 520))
        word_ratio = float(defaults.get("tool_word_ratio", 0.02442))
        computed_words = int(ctx_len * word_ratio)
        tool_word_cap = int(prof.get("tool_word_cap", max(min_words, min(max_words, computed_words))))

        prof["context_length"] = ctx_len
        prof["max_context_budget"] = budget_units
        prof["tool_word_cap"] = tool_word_cap
        return prof

    def update_model_profile(self, model_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        self.get_or_create_model_profile(model_id)
        profiles = self.models_cfg.setdefault("profiles", {})
        target = profiles.setdefault(model_id, {})
        allowed = {
            "context_length",
            "lock_context_override",
            "context_safety_ratio",
            "tool_calling_mode",
            "reasoning_tag",
            "temperature",
            "top_p",
            "max_output",
            "tool_word_cap",
            "supports_thinking_kwarg",
            "repeat_penalty",
            "repeat_last_n",
            "presence_penalty",
            "frequency_penalty",
        }
        for k, v in patch.items():
            if k in allowed:
                target[k] = v
        if "context_length" in patch:
            target["lock_context_override"] = True
        self.save_models()
        return self.get_or_create_model_profile(model_id)

    def load_ui_prefs(self) -> dict[str, Any]:
        prefs = copy.deepcopy(DEFAULT_UI_PREFS)
        if self.ui_prefs_path.is_file():
            try:
                saved = json.loads(self.ui_prefs_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    prefs.update(saved)
                    # Saved profiles from before Web+LAN TTS still name the robotic
                    # Piper default and have no net-TTS keys. Promote those to the
                    # conversational neural voice without touching an explicit choice.
                    if "net_tts_enabled" not in saved and str(saved.get("tts_voice") or "").startswith("piper:"):
                        prefs["tts_voice"] = DEFAULT_UI_PREFS["tts_voice"]
                        prefs["net_tts_enabled"] = True
                        prefs["net_tts_voice"] = DEFAULT_UI_PREFS["net_tts_voice"]
            except Exception:
                pass
        return prefs

    def save_ui_prefs(self, patch: dict[str, Any]) -> dict[str, Any]:
        prefs = self.load_ui_prefs()
        prefs.update(patch)
        if prefs.get("chat_mode") not in ("chat", "forge_code"):
            prefs["chat_mode"] = "chat"
        self.ui_prefs_path.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
        return prefs

    def reset_ui_prefs(self) -> dict[str, Any]:
        prefs = copy.deepcopy(DEFAULT_UI_PREFS)
        self.ui_prefs_path.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
        return prefs

    def load_providers(self) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if DEFAULT_PROVIDERS_PATH.is_file():
            base = json.loads(DEFAULT_PROVIDERS_PATH.read_text(encoding="utf-8"))
        if self.user_providers_path.is_file():
            try:
                over = json.loads(self.user_providers_path.read_text(encoding="utf-8"))
                base = _deep_merge(base, over)
            except Exception:
                pass
        return base.get("providers", {})
