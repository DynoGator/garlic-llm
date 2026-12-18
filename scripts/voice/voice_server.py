#!/usr/bin/env python3
"""
NucBox Local Neural Voice Backend (STT + Tri-Engine CPU TTS)
Bound to 127.0.0.1:8788 by default so Afterglow (:8000) and PS4 Pro (:8080) remain untouched.

Three concurrency lanes under separate locks so no engine ever queues behind an unrelated one:
  - STT lane: NVIDIA Parakeet TDT 0.6B v3 INT8 (`onnx-asr` -> `nemo-parakeet-tdt-0.6b-v3`,
    multilingual EN/ES/25-lang), warm at startup.
  - Realtime TTS lane: Piper ONNX VITS (~9x faster-than-realtime on the N100, EN/ES) and
    Kokoro-82M v1.0 INT8 ONNX (expressive EN & ES voices) warm at startup.
  - Clone lane: Resemble Chatterbox Multilingual (`ChatterboxMultilingualTTS` on CPU,
    zero-shot WAV cloning across `~/nucbox-voice/voices/*.wav`) loads in the BACKGROUND
    2 minutes after the fast lane is ready (or on first use) so boot takes seconds, not a
    minute, and ~2 GB of resident memory stays free until needed. Clone requests are capped
    at 320 chars and run on their own lock so a slow clone never blocks realtime speech.
    Cached speaker `Conditionals` keyed by `(path, mtime)`; hook-leak prevention per call.
"""
from __future__ import annotations

import asyncio
import copy
import io
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any


def coerce_speech_payload(data: Any) -> Any:
    """Map a legacy ``text`` field onto OpenAI-spec ``input`` when ``input`` is empty.

    ``input`` stays primary. Extra keys such as ``format`` are left in place so
    Pydantic ignores them. This helper sits above the heavy ML imports so tests
    can load it without starting the voice runtime.
    """
    if isinstance(data, dict):
        text_val = data.get("text")
        if text_val is not None and not str(data.get("input") or "").strip():
            data = dict(data)
            data["input"] = text_val
    return data


# Configure CPU thread pools before importing numpy / torch / onnxruntime
_CORES = os.cpu_count() or 4
_IS_ARM64 = platform.machine().lower() in ("aarch64", "arm64")
_DEFAULT_THREADS = max(1, min(3, _CORES - 1)) if _IS_ARM64 and _CORES > 1 else max(2, min(4, _CORES))
CPU_THREADS = max(1, int(os.environ.get("NUCBOX_VOICE_CPU_THREADS") or 0) or _DEFAULT_THREADS)
os.environ.setdefault("OMP_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(CPU_THREADS))

import numpy as np  # noqa: E402
import onnx_asr  # noqa: E402
import onnxruntime as ort  # noqa: E402
import perth  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

# Python 3.13 compatibility & CPU speedup: `resemble-perth` sets PerthImplicitWatermarker=None on py3.13
if getattr(perth, "PerthImplicitWatermarker", None) is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker

from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from kokoro_onnx import Kokoro  # noqa: E402
from piper_tts import PiperVoice  # noqa: E402
from pydantic import BaseModel, Field, model_validator  # noqa: E402

torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] nucbox-voice: %(message)s",
)
log = logging.getLogger("nucbox_voice")

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = Path(os.environ.get("NUCBOX_VOICES_DIR", str(BASE_DIR / "voices"))).resolve()
MODELS_DIR = Path(os.environ.get("NUCBOX_MODELS_DIR", str(BASE_DIR / "models"))).resolve()
HOST = os.environ.get("NUCBOX_VOICE_HOST", "127.0.0.1")
PORT = int(os.environ.get("NUCBOX_VOICE_PORT", "8788"))

PIPER_VOICES_CATALOG: list[dict[str, Any]] = [
    {
        "id": "piper:auto_bilingual",
        "name": "Auto Bilingual (EN Lessac / ES Sharvard — Instant <1s CPU)",
        "en_model": "en_US-lessac-medium.onnx",
        "es_model": "es_ES-sharvard-medium.onnx",
    },
    {
        "id": "piper:en_lessac",
        "name": "Lessac — Instant Real-Time English (ONNX VITS CPU)",
        "en_model": "en_US-lessac-medium.onnx",
        "es_model": "es_ES-sharvard-medium.onnx",
    },
    {
        "id": "piper:es_sharvard",
        "name": "Sharvard — Instant Real-Time Español (ONNX VITS CPU)",
        "en_model": "es_ES-sharvard-medium.onnx",
        "es_model": "es_ES-sharvard-medium.onnx",
    },
]

KOKORO_VOICES_CATALOG: list[dict[str, Any]] = [
    {
        "id": "kokoro:af_heart",
        "kokoro_voice": "af_heart",
        "name": "Heart — Expressive Female (EN/ES • Kokoro 82M INT8)",
        "native_lang": "en-us",
    },
    {
        "id": "kokoro:af_bella",
        "kokoro_voice": "af_bella",
        "name": "Bella — Warm Female (EN/ES • Kokoro 82M INT8)",
        "native_lang": "en-us",
    },
    {
        "id": "kokoro:am_michael",
        "kokoro_voice": "am_michael",
        "name": "Michael — Studio Male (EN/ES • Kokoro 82M INT8)",
        "native_lang": "en-us",
    },
    {
        "id": "kokoro:am_fenrir",
        "kokoro_voice": "am_fenrir",
        "name": "Fenrir — Resonant Male (EN/ES • Kokoro 82M INT8)",
        "native_lang": "en-us",
    },
    {
        "id": "kokoro:bf_emma",
        "kokoro_voice": "bf_emma",
        "name": "Emma — British Crisp Female (EN/ES • Kokoro 82M INT8)",
        "native_lang": "en-gb",
    },
    {
        "id": "kokoro:ef_dora",
        "kokoro_voice": "ef_dora",
        "name": "Dora — Español Expressive Female (ES/EN • Kokoro 82M INT8)",
        "native_lang": "es",
    },
    {
        "id": "kokoro:em_alex",
        "kokoro_voice": "em_alex",
        "name": "Alex — Español Expressive Male (ES/EN • Kokoro 82M INT8)",
        "native_lang": "es",
    },
]

_SPANISH_CHARS_RE = re.compile(r"[¿¡ñÑáéíóúüÁÉÍÓÚÜ]")
_SPANISH_WORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "que", "qué",
    "en", "por", "para", "con", "sin", "como", "cómo", "pero", "más", "mas", "está",
    "esta", "están", "son", "es", "fue", "hola", "gracias", "español", "respuesta",
    "sistema", "servidor", "también", "cuando", "donde", "dónde", "porque", "este",
    "esto", "todo", "todos", "puede", "puedo", "sobre", "entre", "desde",
}
_ENGLISH_WORDS = {
    "the", "and", "that", "this", "with", "from", "have", "your", "will", "would",
    "there", "their", "what", "when", "where", "which", "about", "into", "through",
    "system", "server", "model", "please", "hello", "thanks", "because", "should",
}


def detect_language(text: str, requested: str | None = None) -> str:
    """Resolve explicit language tag or auto-detect Spanish vs English."""
    req = (requested or "").strip().lower()
    if req and req != "auto":
        if req.startswith("es"):
            return "es"
        if req.startswith("en"):
            return "en"
        return req.split("-", 1)[0]

    sample = (text or "").strip()
    if not sample:
        return "en"

    tokens = [t.lower() for t in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", sample)]
    es_hits = sum(1 for t in tokens if t in _SPANISH_WORDS)
    en_hits = sum(1 for t in tokens if t in _ENGLISH_WORDS)
    accent_hits = len(_SPANISH_CHARS_RE.findall(sample))

    if (es_hits * 2 + accent_hits * 2) > (en_hits * 2 + 1):
        return "es"
    return "en"


def sanitize_tts_text(raw: str) -> str:
    """Clean markdown artifacts so neural TTS reads naturally without spelling symbols."""
    txt = (raw or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"```[a-zA-Z0-9_-]*\n?", " ", txt)
    txt = txt.replace("```", " ")
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+|file://[^\)]+)\)", r"\1", txt)
    txt = re.sub(r"https?://\S+", " link ", txt)
    txt = re.sub(r"[*_~#>]{1,4}", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def polish_audio_chunk(samples: np.ndarray, sr: int) -> np.ndarray:
    """Apply DC-offset removal, gentle edge de-click fade, and safe peak headroom."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(int(sr * 0.05), dtype=np.float32)

    arr = arr - float(np.mean(arr))
    fade_len = min(int(sr * 0.012), arr.size // 6)
    if fade_len > 4:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]

    peak = float(np.max(np.abs(arr)))
    if peak > 0.96:
        arr = arr * (0.94 / peak)
    elif 0.01 < peak < 0.35:
        arr = arr * min(2.4, 0.72 / peak)
    return arr


def _clear_chatterbox_hook_leak(cb_model: ChatterboxMultilingualTTS) -> None:
    """
    Chatterbox `t3.inference()` registers 3 forward hooks on `t3.tfmr.layers[9, 12, 13].self_attn`
    every call without removing old hooks. Clearing `_forward_hooks` before each call prevents
    progressive CPU slowdown across multi-paragraph queues.
    """
    try:
        for layer in cb_model.t3.tfmr.layers:
            sa = getattr(layer, "self_attn", None)
            hooks = getattr(sa, "_forward_hooks", None)
            if isinstance(hooks, dict) and hooks:
                hooks.clear()
    except Exception:
        pass


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1, max_length=6000)
    voice: str = Field(default="default")
    language: str | None = Field(default="auto")
    speed: float = Field(default=1.0, ge=0.65, le=1.45)
    exaggeration: float = Field(default=0.5, ge=0.1, le=1.0)
    cfg_weight: float = Field(default=0.5, ge=0.1, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _map_legacy_text_field(cls, data: Any) -> Any:
        return coerce_speech_payload(data)


class NeuralVoiceRuntime:
    def __init__(self) -> None:
        # Separate lanes: STT must never queue behind TTS, and the heavy zero-shot
        # cloner must never queue behind (or block) the realtime Piper/Kokoro engines.
        self.stt_lock = threading.Lock()
        self.tts_lock = threading.Lock()
        self.cb_lock = threading.Lock()
        self._cb_load_lock = threading.Lock()
        self.started_at = time.time()
        self.asr_model: Any = None
        self.piper_models: dict[str, PiperVoice] = {}
        self.kokoro_model: Kokoro | None = None
        self.chatterbox_model: ChatterboxMultilingualTTS | None = None
        self.chatterbox_loading = False
        self.chatterbox_error: str | None = None
        self.chatterbox_builtin_conds: Conditionals | None = None
        self._conds_cache: dict[str, tuple[float, Conditionals]] = {}
        self.ready = False
        self.load_error: str | None = None

    def _make_ort_opts(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = CPU_THREADS
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def load_all(self) -> None:
        """Eagerly warm the fast lane (Parakeet STT + Piper + Kokoro); Chatterbox loads in the background.

        Keeping the heavy zero-shot cloner off the startup path drops service readiness
        from ~1 minute to a few seconds and removes ~2 GB of resident memory pressure
        until a cloned voice is actually requested.
        """
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        with self.stt_lock:
            log.info("Loading Parakeet STT (nemo-parakeet-tdt-0.6b-v3, int8) on %d CPU threads...", CPU_THREADS)
            self.asr_model = onnx_asr.load_model(
                "nemo-parakeet-tdt-0.6b-v3",
                quantization="int8",
                sess_options=self._make_ort_opts(),
                providers=["CPUExecutionProvider"],
            )

        with self.tts_lock:
            for onnx_name in ("en_US-lessac-medium.onnx", "es_ES-sharvard-medium.onnx"):
                p_path = MODELS_DIR / onnx_name
                if p_path.is_file():
                    log.info("Loading instant real-time Piper ONNX voice %s...", onnx_name)
                    self.piper_models[onnx_name] = PiperVoice.load(str(p_path), use_cuda=False)

            kokoro_onnx_path = MODELS_DIR / "kokoro-v1.0.int8.onnx"
            kokoro_voices_path = MODELS_DIR / "voices-v1.0.bin"
            if kokoro_onnx_path.is_file() and kokoro_voices_path.is_file():
                log.info("Loading Kokoro-82M INT8 ONNX CPU TTS engine (%d threads)...", CPU_THREADS)
                k_sess = ort.InferenceSession(
                    str(kokoro_onnx_path),
                    sess_options=self._make_ort_opts(),
                    providers=["CPUExecutionProvider"],
                )
                self.kokoro_model = Kokoro.from_session(k_sess, str(kokoro_voices_path))

        self.ready = True
        log.info("Fast STT/TTS lane warm and ready in %.2fs", time.perf_counter() - t0)

        # Warm the zero-shot cloner in the background so cloned voices are ready
        # shortly after boot without delaying the realtime engines. A 2-minute delay
        # keeps the ~2 GB cloner load from contending with boot churn and the first
        # exchanges; requesting a cloned voice loads it on demand anyway.
        def _delayed_cb_warm() -> None:
            time.sleep(120.0)
            self.load_chatterbox(warm_refs=True)

        threading.Thread(target=_delayed_cb_warm, daemon=True).start()

    def load_chatterbox(self, warm_refs: bool = False) -> None:
        """Load ChatterboxMultilingualTTS once (idempotent); optional reference-WAV warmup."""
        with self._cb_load_lock:
            if self.chatterbox_model is not None or self.chatterbox_loading:
                return
            self.chatterbox_loading = True
        try:
            t0 = time.perf_counter()
            log.info("Loading ChatterboxMultilingualTTS on CPU (background)...")
            model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
            # Use fast zero-overhead DummyWatermarker on CPU
            model.watermarker = perth.DummyWatermarker()
            builtin_conds = copy.deepcopy(model.conds) if model.conds is not None else None
            prepared: dict[str, tuple[float, Conditionals]] = {}
            if warm_refs:
                VOICES_DIR.mkdir(parents=True, exist_ok=True)
                for wav_path in sorted(VOICES_DIR.glob("*.wav")):
                    try:
                        key = str(wav_path.resolve())
                        mtime = wav_path.stat().st_mtime
                        with torch.inference_mode():
                            model.prepare_conditionals(str(wav_path), exaggeration=0.5)
                        assert model.conds is not None
                        prepared[key] = (mtime, copy.deepcopy(model.conds))
                        log.info("Prepared & cached Chatterbox voice conditionals for %s", wav_path.name)
                    except Exception as exc:
                        log.warning("Skipping voice warmup for %s: %s", wav_path.name, exc)
            with self.cb_lock:
                self.chatterbox_model = model
                self.chatterbox_builtin_conds = builtin_conds
                self._conds_cache.update(prepared)
            log.info("ChatterboxMultilingualTTS ready in %.2fs", time.perf_counter() - t0)
        except Exception as exc:
            log.exception("Chatterbox load failed: %s", exc)
            with self.cb_lock:
                self.chatterbox_error = str(exc)
        finally:
            with self._cb_load_lock:
                self.chatterbox_loading = False

    def _ensure_chatterbox(self) -> None:
        """Block until the zero-shot cloner is usable (called under tts_lock)."""
        if self.chatterbox_model is None:
            self.load_chatterbox(warm_refs=False)
        if self.chatterbox_model is None:
            raise RuntimeError(f"ChatterboxMultilingualTTS is unavailable ({self.chatterbox_error or 'load failed'})")

    def _get_or_prepare_chatterbox_conds_locked(self, wav_path: Path, exaggeration: float = 0.5) -> Conditionals:
        assert self.chatterbox_model is not None
        key = str(wav_path.resolve())
        mtime = wav_path.stat().st_mtime
        cached = self._conds_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]

        t0 = time.perf_counter()
        with torch.inference_mode():
            self.chatterbox_model.prepare_conditionals(str(wav_path), exaggeration=exaggeration)
        assert self.chatterbox_model.conds is not None
        conds_copy = copy.deepcopy(self.chatterbox_model.conds)
        self._conds_cache[key] = (mtime, conds_copy)
        log.info(
            "Prepared & cached Chatterbox voice conditionals for %s in %.2fs",
            wav_path.name,
            time.perf_counter() - t0,
        )
        return conds_copy

    def list_voices(self) -> dict[str, Any]:
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        voices: list[dict[str, Any]] = []

        if self.piper_models:
            for p_spec in PIPER_VOICES_CATALOG:
                if p_spec["en_model"] in self.piper_models or p_spec["es_model"] in self.piper_models:
                    voices.append(
                        {
                            "id": p_spec["id"],
                            "name": p_spec["name"],
                            "engine": "piper",
                            "realtime": True,
                            "natural": False,
                            "languages": ["en", "es"],
                            # Realtime engines synthesize faster than playback: start after ~1 chunk.
                            "recommended_buffer_pct": 25,
                        }
                    )

        if self.kokoro_model is not None:
            available_k = set(self.kokoro_model.get_voices())
            for spec in KOKORO_VOICES_CATALOG:
                if spec["kokoro_voice"] in available_k:
                    voices.append(
                        {
                            "id": spec["id"],
                            "name": spec["name"].replace("Expressive", "Expressive Slow-CPU"),
                            "engine": "kokoro",
                            # Measured ~0.5x realtime on the 4-core N100 (INT8 autoregressive
                            # decode): treated like the cloner (large pre-buffer), not realtime.
                            "realtime": False,
                            "natural": True,
                            "languages": ["en", "es"],
                            "recommended_buffer_pct": 75,
                        }
                    )

        voices.append(
            {
                "id": "default",
                "name": "Chatterbox Default — Zero-Shot Neural Clone (23 Langs • CPU 75% Buf)",
                "engine": "chatterbox",
                "realtime": False,
                "natural": True,
                "reference_wav": None,
                "languages": ["en", "es"],
                "recommended_buffer_pct": 75,
            }
        )

        for wav_file in sorted(VOICES_DIR.glob("*.wav")):
            stem = wav_file.stem
            pretty = stem.replace("_", " ").replace("-", " ").title()
            voices.append(
                {
                    "id": stem,
                    "name": f"{pretty} — Chatterbox Cloned WAV ({wav_file.name})",
                    "engine": "chatterbox",
                    "realtime": False,
                    "natural": True,
                    "reference_wav": wav_file.name,
                    "languages": ["en", "es"],
                    "recommended_buffer_pct": 75,
                }
            )

        # Default voice: NUCBOX_VOICE_DEFAULT override -> natural studio voices first
        # (Kokoro), Chatterbox clones next, synthetic Piper only as last resort.
        preferred = os.environ.get("NUCBOX_VOICE_DEFAULT", "").strip()
        if preferred and any(v["id"] == preferred for v in voices):
            default_voice = preferred
        else:
            natural_ids = [v["id"] for v in voices if v.get("natural")]
            # af_heart is the most natural Kokoro voice; Bella, then Michael.
            default_voice = ""
            for preferred_id in ("kokoro:af_heart", "kokoro:af_bella", "kokoro:am_michael"):
                if preferred_id in natural_ids:
                    default_voice = preferred_id
                    break
            if not default_voice:
                if natural_ids:
                    default_voice = natural_ids[0]
                elif voices:
                    default_voice = voices[0]["id"]
                else:
                    default_voice = "default"

        return {
            "default_voice": default_voice,
            "buffer_threshold_pct": 25,
            "voices_dir": str(VOICES_DIR),
            "voices": voices,
        }

    def transcribe_file(self, raw_audio_path: Path, requested_language: str | None = None) -> dict[str, Any]:
        if not self.ready or self.asr_model is None:
            raise RuntimeError("Parakeet ASR model is not loaded yet.")
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg binary not found on PATH.")

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            wav_16k_path = Path(tmp_wav.name)

        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_audio_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_16k_path),
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            if proc.returncode != 0 or not wav_16k_path.is_file() or wav_16k_path.stat().st_size <= 44:
                err_msg = (proc.stderr or proc.stdout or "Invalid or empty audio stream").strip()
                raise ValueError(f"ffmpeg audio conversion failed: {err_msg[:240]}")

            info = sf.info(str(wav_16k_path))
            duration_sec = round(float(info.frames) / max(1, info.samplerate), 2)
            if duration_sec < 0.12:
                return {
                    "text": "",
                    "language": requested_language or "en",
                    "duration_sec": duration_sec,
                    "latency_ms": 0,
                }

            with self.stt_lock:
                raw_res = self.asr_model.recognize(str(wav_16k_path))

            transcript = str(raw_res).strip() if raw_res is not None else ""
            detected_lang = detect_language(transcript, requested_language)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            log.info(
                "STT transcribed %.2fs audio in %dms [%s]: %r",
                duration_sec,
                elapsed_ms,
                detected_lang,
                transcript[:80],
            )
            return {
                "text": transcript,
                "language": detected_lang,
                "duration_sec": duration_sec,
                "latency_ms": elapsed_ms,
            }
        finally:
            wav_16k_path.unlink(missing_ok=True)

    def _resolve_voice_target(self, raw_voice: str, lang: str) -> tuple[str, str, Path | None]:
        """
        Return (engine, resolved_id, wav_path_or_none).
        Supports:
          - 'piper:<id>' -> instant <1s ONNX VITS CPU engine (auto-selects ES Sharvard on Spanish text)
          - 'kokoro:<voice_name>' -> expressive 82M ONNX INT8 CPU engine
          - 'default' | 'chatterbox:default' -> ChatterboxMultilingualTTS built-in voice
          - '<stem>' | '<stem>.wav' | 'chatterbox:<stem>' -> ChatterboxMultilingualTTS cloned from voices/<stem>.wav
        """
        v = (raw_voice or "default").strip()
        if v.startswith("piper:") and self.piper_models:
            p_id = v.split(":", 1)[1].strip() or "auto_bilingual"
            if p_id == "es_sharvard" or (lang == "es" and "es_ES-sharvard-medium.onnx" in self.piper_models):
                chosen_onnx = "es_ES-sharvard-medium.onnx"
            else:
                chosen_onnx = "en_US-lessac-medium.onnx"
            if chosen_onnx not in self.piper_models:
                chosen_onnx = next(iter(self.piper_models.keys()))
            return "piper", chosen_onnx, None

        if v.startswith("kokoro:") and self.kokoro_model is not None:
            k_name = v.split(":", 1)[1].strip() or "af_heart"
            available = set(self.kokoro_model.get_voices())
            if k_name not in available:
                k_name = "af_heart"
            return "kokoro", k_name, None

        clean = v.removeprefix("chatterbox:").strip()
        if clean.lower().endswith(".wav"):
            clean = clean[:-4]

        if clean and clean.lower() != "default":
            candidate = (VOICES_DIR / f"{clean}.wav").resolve()
            if str(candidate).startswith(str(VOICES_DIR)) and candidate.is_file():
                return "chatterbox", clean, candidate
            for wf in sorted(VOICES_DIR.glob("*.wav")):
                if wf.stem.lower() == clean.lower():
                    return "chatterbox", wf.stem, wf

        if self.chatterbox_builtin_conds is not None:
            return "chatterbox", "default", None
        seeded = sorted(VOICES_DIR.glob("*.wav"))
        if seeded:
            return "chatterbox", seeded[0].stem, seeded[0]
        return "chatterbox", "default", None

    def synthesize_wav(self, req: SpeechRequest) -> tuple[bytes, dict[str, str]]:
        if not self.ready:
            raise RuntimeError("Neural TTS models are still warming up.")

        cleaned_text = sanitize_tts_text(req.input)
        if not cleaned_text:
            cleaned_text = req.input.strip()

        lang = detect_language(cleaned_text, req.language)
        engine, resolved_id, ref_wav = self._resolve_voice_target(req.voice, lang)
        if engine == "chatterbox":
            # CPU zero-shot cloning is ~minutes-per-sentence on a 4-core N100: bound the
            # work per request so a clone can never hog the lane, and isolate it on its
            # own lock so realtime engines keep speaking while a clone synthesizes.
            if len(cleaned_text) > 320:
                raise ValueError(
                    "Cloned CPU voices accept at most 320 chars per request (~2 sentences). "
                    "Use a realtime Piper/Kokoro voice for long passages."
                )
            # Load outside any lane lock: the loader publishes state under its own short
            # lock, so a cold clone request never deadlocks the realtime TTS lane.
            self._ensure_chatterbox()
        t0 = time.perf_counter()

        if engine == "chatterbox":
            with self.cb_lock:
                assert self.chatterbox_model is not None
                supported = self.chatterbox_model.get_supported_languages()
                cb_lang = lang if lang in supported else ("es" if lang.startswith("es") else "en")

                if ref_wav is not None:
                    conds = self._get_or_prepare_chatterbox_conds_locked(ref_wav, exaggeration=req.exaggeration)
                    self.chatterbox_model.conds = conds
                elif self.chatterbox_builtin_conds is not None:
                    self.chatterbox_model.conds = self.chatterbox_builtin_conds

                _clear_chatterbox_hook_leak(self.chatterbox_model)
                wav_tensor = self.chatterbox_model.generate(
                    cleaned_text,
                    language_id=cb_lang,
                    audio_prompt_path=None,
                    exaggeration=float(req.exaggeration),
                    cfg_weight=float(req.cfg_weight),
                )
                _clear_chatterbox_hook_leak(self.chatterbox_model)
                sr = int(self.chatterbox_model.sr)
                raw_np = wav_tensor.squeeze().detach().cpu().numpy()
                audio_np = polish_audio_chunk(raw_np, sr)
                engine_tag = f"chatterbox:{resolved_id}"
        else:
            with self.tts_lock:
                if engine == "piper":
                    p_voice = self.piper_models[resolved_id]
                    raw_buf = io.BytesIO()
                    with wave.open(raw_buf, "wb") as wf:
                        p_voice.synthesize_wav(cleaned_text, wf)
                    raw_buf.seek(0)
                    samples, sr = sf.read(raw_buf, dtype="float32")
                    audio_np = polish_audio_chunk(samples, sr)
                    engine_tag = f"piper:{resolved_id.removesuffix('.onnx')}"
                else:
                    if lang == "es":
                        k_lang = "es"
                    elif resolved_id.startswith("b"):
                        k_lang = "en-gb"
                    else:
                        k_lang = "en-us"
                    samples, sr = self.kokoro_model.create(
                        cleaned_text,
                        voice=resolved_id,
                        speed=float(req.speed),
                        lang=k_lang,
                        trim=True,
                    )
                    audio_np = polish_audio_chunk(samples, sr)
                    engine_tag = f"kokoro:{resolved_id}"

        buf = io.BytesIO()
        sf.write(buf, audio_np, sr, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        dur_s = len(audio_np) / max(1, sr)
        log.info(
            "TTS [%s | lang=%s] %d chars -> %.2fs WAV (%d KB) in %dms",
            engine_tag,
            lang,
            len(cleaned_text),
            dur_s,
            len(wav_bytes) // 1024,
            elapsed_ms,
        )
        headers = {
            "X-Voice-Engine": engine_tag,
            "X-Voice-Id": resolved_id,
            "X-Voice-Language": lang,
            "X-Synthesis-Ms": str(elapsed_ms),
        }
        return wav_bytes, headers


runtime = NeuralVoiceRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        await asyncio.to_thread(runtime.load_all)
    except Exception as exc:
        runtime.load_error = str(exc)
        log.exception("Failed to initialize neural voice models: %s", exc)
    yield


app = FastAPI(
    title="NucBox Local Neural Voice Backend",
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Voice-Engine", "X-Voice-Id", "X-Voice-Language", "X-Synthesis-Ms"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    voice_files = sorted(p.name for p in VOICES_DIR.glob("*.wav")) if VOICES_DIR.is_dir() else []
    return {
        "status": "ok" if runtime.ready else ("error" if runtime.load_error else "warming"),
        "ready": runtime.ready,
        "error": runtime.load_error,
        "host": HOST,
        "port": PORT,
        "uptime_sec": round(time.time() - runtime.started_at, 1),
        "cpu_threads": CPU_THREADS,
        "stt_model": "nemo-parakeet-tdt-0.6b-v3 (int8)",
        "tts_engines": {
            "piper_realtime_cpu": bool(runtime.piper_models),
            "kokoro_realtime_cpu": runtime.kokoro_model is not None,
            "chatterbox_multilingual_cpu": runtime.chatterbox_model is not None,
        },
        "chatterbox_state": (
            "ready" if runtime.chatterbox_model is not None else ("loading" if runtime.chatterbox_loading else (f"error: {runtime.chatterbox_error}" if runtime.chatterbox_error else "idle"))
        ),
        "reference_wavs": voice_files,
        "buffer_threshold_pct": 25,
    }


@app.get("/v1/audio/voices")
async def list_voices() -> dict[str, Any]:
    return runtime.list_voices()


@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: Annotated[UploadFile, File(...)],
    language: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.load_error or "Voice STT model is warming up")

    suffix = Path(file.filename or "recording.webm").suffix or ".webm"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        tmp_in.write(raw_bytes)
        in_path = Path(tmp_in.name)

    try:
        return await asyncio.to_thread(runtime.transcribe_file, in_path, language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Transcription error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Transcription error: {exc}") from exc
    finally:
        in_path.unlink(missing_ok=True)


@app.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest) -> Response:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.load_error or "Voice TTS models are warming up")
    try:
        wav_bytes, headers = await asyncio.to_thread(runtime.synthesize_wav, req)
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Speech synthesis error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Speech synthesis error: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
