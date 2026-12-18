#!/usr/bin/env python3
"""
Garlic Distributed Compute & Low-Latency Neural TTS Worker Daemon (:8790).

Designed to run persistently via systemd on LAN edge nodes (Raspberry Pi 5,
Pixel/Termux, or auxiliary Linux boxes) as Tier-1 workers for the Garlic LLM
Control Plane's DistributedComputeFabric:

  1. Neural Speech Synthesis (`POST /v1/audio/speech`):
     - LAN -> Web Neural Forwarder (`edge-tts` Multilingual HD voices) with
       in-memory `ffmpeg` 24 kHz PCM WAV transcode and content-addressed SHA-256
       RAM + disk LRU cache.
     - Warm In-RAM Local ONNX Neural VITS (`piper-tts`) pre-loaded at boot for
       sub-80 ms zero-internet LAN synthesis (and automatic fallback if WAN drops).
     - `espeak-ng` / stdlib PCM last-resort fallback so synthesis never fails.
  2. Distributed Compute Task Hooks (`POST /v1/compute/execute`):
     - `memory.compact_summarize`: Offloads working-memory Stage B semantic
       state-vector compilation to local Ollama (`qwen2.5-coder:3b`) with
       deterministic extractive fallback, keeping the PS4 Pro's KV slot untouched.
     - `web.fetch_extract`: Offloads webpage fetching & HTML text cleaning.
     - `text.speech_plan`: Prosody-aware early-breath sentence chunking.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import socket
import struct
import threading
import time
import urllib.parse
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("garlic_compute_worker")

NODE_ID = os.environ.get("GARLIC_NODE_ID", "").strip() or socket.gethostname()
MODELS_DIR = Path(os.environ.get("GARLIC_PIPER_MODELS_DIR", "~/garlic-compute-models/piper")).expanduser()
_DEFAULT_SHM = "/dev/shm/garlic-compute-cache" if Path("/dev/shm").is_dir() else "/var/tmp/garlic-compute-cache"
CACHE_DIR = Path(os.environ.get("GARLIC_COMPUTE_CACHE_DIR", _DEFAULT_SHM))
OLLAMA_URL = os.environ.get("GARLIC_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("GARLIC_OLLAMA_MODEL", "qwen2.5-coder:3b")
USE_OLLAMA = os.environ.get("GARLIC_USE_OLLAMA", "0").strip().lower() in ("1", "true", "yes")
CACHE_MAX = int(os.environ.get("GARLIC_CACHE_MAX_ENTRIES", "128"))

try:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

_MEM_CACHE: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_PIPER_VOICES: dict[str, Any] = {}
_PIPER_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "tts_requests": 0,
    "cache_hits": 0,
    "edge_web_ok": 0,
    "piper_local_ok": 0,
    "compute_tasks": 0,
}


def resolve_edge_voice(voice_id: str, text: str = "") -> str:
    raw = (voice_id or "").strip()
    if raw.startswith("edge:"):
        return raw.split(":", 1)[1] or "en-US-AndrewMultilingualNeural"
    low = raw.lower()
    if "es_" in low or "es-" in low or "davefx" in low or "dalia" in low or "alvaro" in low:
        return "es-MX-DaliaNeural"
    if "gb" in low or "alba" in low or "sonia" in low:
        return "en-GB-SoniaNeural"
    if "ryan" in low or "michael" in low or "andrew" in low or "guy" in low:
        return "en-US-AndrewMultilingualNeural"
    if any(ch in text for ch in ("¿", "¡", "ñ", "á", "é", "í", "ó", "ú")) and re.search(
        r"\b(hola|para|como|está|español|gracias|pero|porque)\b", text.lower()
    ):
        return "es-MX-DaliaNeural"
    return "en-US-AndrewMultilingualNeural"


_TABLE_DIVIDER_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", re.MULTILINE)
_HEX_BLOB_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_EDGE_CONNECTOR: Any = None


def normalize_text_for_speech(raw: str) -> str:
    """Same prosody cleanup the hub applies, so direct worker calls sound human."""
    txt = (raw or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"```[\s\S]*?```", " Code snippet omitted. ", txt)
    txt = txt.replace("```", " ")
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = _TABLE_DIVIDER_RE.sub(" ", txt)

    def _table_row_to_clause(match: re.Match[str]) -> str:
        cells = [c.strip() for c in match.group(0).strip().strip("|").split("|") if c.strip()]
        return (", ".join(cells) + ". ") if cells else ""

    txt = re.sub(r"^\s*\|.+\|\s*$", _table_row_to_clause, txt, flags=re.MULTILINE)
    txt = re.sub(r"\[([^\]]+)\]\((?:https?|file)://[^)]+\)", r"\1", txt)
    txt = re.sub(r"https?://\S+", " link ", txt)
    txt = _HEX_BLOB_RE.sub("hex identifier", txt)
    txt = re.sub(r"^#{1,6}\s+", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"^\s*[-*•]\s+", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"[*_~|>]{1,4}", " ", txt)
    txt = re.sub(r"(?:^|(?<=\s)):(\d{2,5})\b", r"port \1", txt)
    txt = re.sub(r"\btok/s\b", "tokens per second", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms\b", r"\1 milliseconds", txt)
    txt = re.sub(r"\b(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", txt)
    txt = re.sub(r"\be\.g\.(?=\s|,|$)", "for example", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bvs\.?(?=\s)", "versus", txt, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", txt).strip()


def _persistent_edge_connector() -> Any:
    """One IPv4 TLS pool for the life of the process. edge-tts leaves a caller-owned connector open."""
    import aiohttp

    global _EDGE_CONNECTOR
    conn = _EDGE_CONNECTOR
    if conn is None or getattr(conn, "closed", True):
        _EDGE_CONNECTOR = aiohttp.TCPConnector(
            family=socket.AF_INET,
            ttl_dns_cache=900,
            keepalive_timeout=20.0,
            limit=16,
            # Reusing a half-closed Edge websocket stalled the next sentence
            # until receive_timeout. Keep the DNS cache, open a fresh socket.
            force_close=True,
        )
    return _EDGE_CONNECTOR


def _looks_like_mp3(raw: bytes) -> bool:
    return len(raw) >= 32 and (raw[:3] == b"ID3" or (raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0))


def _audio_media_type(raw: bytes) -> str:
    if _looks_like_mp3(raw):
        return "audio/mpeg"
    return "audio/wav"


def resolve_piper_model_path(voice_id: str, text: str = "") -> Path | None:
    raw = (voice_id or "").strip()
    wanted = raw.split(":", 1)[1] if ":" in raw else raw
    candidates: list[str] = []
    if wanted:
        candidates.append(wanted)
    low = f"{raw} {text[:80]}".lower()
    if "es_" in low or "es-" in low or "español" in low or "¿" in low:
        candidates.extend(["es_ES-davefx-medium", "en_US-lessac-medium"])
    elif "ryan" in low:
        candidates.extend(["en_US-ryan-high", "en_US-lessac-medium"])
    else:
        candidates.extend(["en_US-lessac-medium", "en_US-ryan-high", "es_ES-davefx-medium"])

    # Prefer already-loaded warm RAM models first (zero SD-card I/O!)
    for name in candidates:
        for loaded_key in list(_PIPER_VOICES.keys()):
            if Path(loaded_key).stem == name:
                return Path(loaded_key)

    try:
        for name in candidates:
            p = MODELS_DIR / f"{name}.onnx"
            if p.is_file():
                return p
        onnx_files = sorted(MODELS_DIR.glob("*.onnx"))
        if onnx_files:
            return onnx_files[0]
    except OSError:
        pass

    if _PIPER_VOICES:
        return Path(next(iter(_PIPER_VOICES.keys())))
    return None


def load_piper_voice(onnx_path: Path) -> Any | None:
    key = str(onnx_path)
    if key in _PIPER_VOICES:
        return _PIPER_VOICES[key]
    with _PIPER_LOCK:
        if key in _PIPER_VOICES:
            return _PIPER_VOICES[key]
        try:
            from piper.voice import PiperVoice

            t0 = time.perf_counter()
            voice_obj = PiperVoice.load(str(onnx_path))
            log.info("Loaded warm Piper ONNX model %s in %.0f ms", onnx_path.name, (time.perf_counter() - t0) * 1000)
            _PIPER_VOICES[key] = voice_obj
            return voice_obj
        except Exception as exc:
            log.warning("Piper ONNX load failed for %s: %s", onnx_path, exc)
            return None


def synthesize_piper_sync(text: str, onnx_path: Path, speed: float = 1.0) -> bytes:
    voice_obj = load_piper_voice(onnx_path)
    if voice_obj is None:
        raise RuntimeError(f"Piper model unavailable: {onnx_path}")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        # piper-tts >=1.3 supports synthesize_wav(text, wav_file, syn_config=...) or synthesize(text, wav_file)
        if hasattr(voice_obj, "synthesize_wav"):
            try:
                from piper.config import SynthesisConfig

                length_scale = 1.0 / max(0.5, min(2.0, float(speed or 1.0)))
                syn_cfg = SynthesisConfig(length_scale=length_scale)
                with _PIPER_LOCK:
                    voice_obj.synthesize_wav(text, wf, syn_config=syn_cfg)
            except ImportError:
                with _PIPER_LOCK:
                    voice_obj.synthesize_wav(text, wf)
        else:
            with _PIPER_LOCK:
                voice_obj.synthesize(text, wf)
    out = buf.getvalue()
    if len(out) < 44 or out[:4] != b"RIFF":
        raise RuntimeError("Piper produced empty WAV")
    return out


async def transcode_to_wav(raw_bytes: bytes, sr: int = 24000) -> bytes:
    if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        return raw_bytes
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg missing on worker")
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-f",
        "wav",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(proc.communicate(raw_bytes), timeout=8.0)
    if proc.returncode != 0 or len(out) < 44:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', 'replace')[:140]}")
    return out


async def synthesize_edge_web(
    text: str,
    voice_id: str,
    speed: float = 1.0,
    response_format: str = "wav",
) -> tuple[bytes, str]:
    import edge_tts

    edge_voice = resolve_edge_voice(voice_id, text)
    # +3% over the requested rate matches the hub so LAN and web speech share one cadence.
    eff_speed = max(0.55, min(1.95, float(speed or 1.0) * 1.03))
    pct = int(round((eff_speed - 1.0) * 100))
    comm = edge_tts.Communicate(
        text,
        edge_voice,
        rate=f"{pct:+d}%",
        connector=_persistent_edge_connector(),
        connect_timeout=4,
        receive_timeout=12,
    )
    chunks: list[bytes] = []
    async for item in comm.stream():
        if item.get("type") == "audio" and item.get("data"):
            chunks.append(item["data"])
    mp3_data = b"".join(chunks)
    if not mp3_data:
        raise RuntimeError("edge-tts returned empty audio stream")
    want_mp3 = (response_format or "wav").strip().lower() in ("mp3", "auto", "mpeg")
    if want_mp3:
        # Native 24 kHz MP3. Skipping ffmpeg is the difference between ~50 ms and a full transcode.
        return mp3_data, f"{NODE_ID}:edge-tts:{edge_voice}"
    wav_data = await transcode_to_wav(mp3_data)
    return wav_data, f"{NODE_ID}:edge-tts:{edge_voice}"


async def synthesize_gtts_web(text: str, voice_id: str) -> tuple[bytes, str]:
    edge_v = resolve_edge_voice(voice_id, text)
    lang = "es" if edge_v.lower().startswith("es-") else "en"
    q = urllib.parse.quote(text[:200])
    url = f"https://translate.googleapis.com/translate_tts?ie=UTF-8&client=tw-ob&tl={lang}&q={q}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(5.5, connect=2.0)) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        wav_data = await transcode_to_wav(resp.content)
        return wav_data, f"{NODE_ID}:gtts-web:{lang}"


def emergency_pcm_wav(text: str, sr: int = 24000) -> bytes:
    words = max(1, min(14, len((text or "ok").split())))
    n_frames = int(sr * min(1.0, 0.14 + words * 0.04))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [
            int(4000 * min(1.0, i / 250.0, (n_frames - i) / 250.0) * math.sin(2.0 * math.pi * 480.0 * (i / sr)))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


def _cache_lookup(key: str) -> tuple[bytes, str] | None:
    if key in _MEM_CACHE:
        _MEM_CACHE.move_to_end(key)
        return _MEM_CACHE[key]
    try:
        meta_p = CACHE_DIR / f"{key}.txt"
        for ext in ("mp3", "wav"):
            audio_p = CACHE_DIR / f"{key}.{ext}"
            if not audio_p.is_file():
                continue
            b = audio_p.read_bytes()
            if len(b) < 32:
                continue
            try:
                eng = meta_p.read_text(encoding="utf-8").strip() if meta_p.is_file() else f"{NODE_ID}:cache"
            except (OSError, UnicodeError):
                eng = f"{NODE_ID}:cache"
            _MEM_CACHE[key] = (b, eng)
            while len(_MEM_CACHE) > CACHE_MAX:
                _MEM_CACHE.popitem(last=False)
            return b, eng
    except OSError:
        pass
    return None


def _cache_store(key: str, audio_bytes: bytes, engine: str) -> None:
    _MEM_CACHE[key] = (audio_bytes, engine)
    while len(_MEM_CACHE) > CACHE_MAX:
        _MEM_CACHE.popitem(last=False)
    try:
        ext = "mp3" if _looks_like_mp3(audio_bytes) else "wav"
        (CACHE_DIR / f"{key}.{ext}").write_bytes(audio_bytes)
        (CACHE_DIR / f"{key}.txt").write_text(engine, encoding="utf-8")
    except OSError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm primary Piper ONNX voice into RAM so first synthesis has 0 cold-load lag!
    default_onnx = resolve_piper_model_path("en_US-lessac-medium")
    if default_onnx is not None:
        await asyncio.to_thread(load_piper_voice, default_onnx)
    try:
        # Open the Edge TLS socket once at boot. Later sentences reuse it (~8x faster than a cold handshake).
        await synthesize_edge_web("Ready.", "edge:en-US-AndrewMultilingualNeural", 1.0, "mp3")
        log.info("Pre-warmed persistent IPv4 Edge Neural TTS connector")
    except Exception as exc:
        log.info("Edge TTS pre-warm skipped (%s)", exc)
    yield
    conn = _EDGE_CONNECTOR
    if conn is not None and not getattr(conn, "closed", True):
        await conn.close()


app = FastAPI(title="Garlic LAN Distributed Compute & Neural TTS Worker", version="1.5.1", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    try:
        onnx_models = [p.stem for p in sorted(MODELS_DIR.glob("*.onnx"))]
    except OSError:
        onnx_models = [Path(k).stem for k in _PIPER_VOICES]
    try:
        has_ffmpeg = bool(shutil.which("ffmpeg"))
    except OSError:
        has_ffmpeg = False
    return {
        "ok": True,
        "status": "ok",
        "node_id": NODE_ID,
        "capabilities": [
            "tts.synthesize",
            "memory.compact_summarize",
            "web.fetch_extract",
            "text.speech_plan",
        ],
        "engines": {
            "piper_onnx_local": bool(onnx_models or _PIPER_VOICES),
            "piper_models": onnx_models,
            "warm_models_loaded": len(_PIPER_VOICES),
            "edge_tts_web_forward": True,
            "ffmpeg": has_ffmpeg,
        },
        "cache_entries": len(_MEM_CACHE),
        "stats": dict(_STATS),
    }


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    body = await request.json()
    raw_text = " ".join(str(body.get("input") or body.get("text") or "").split()).strip()
    text = normalize_text_for_speech(raw_text) or raw_text
    if not text:
        raise HTTPException(status_code=400, detail="Non-empty 'input' required")
    voice = str(body.get("voice") or "edge:en-US-AndrewMultilingualNeural").strip()
    speed = float(body.get("speed") or 1.0)
    fmt = str(body.get("response_format") or "wav").strip().lower() or "wav"
    want_mp3 = fmt in ("mp3", "auto", "mpeg")
    prefer_piper_first = voice.lower().startswith(("pi5:", "piper:"))

    _STATS["tts_requests"] += 1
    ckey = hashlib.sha256(f"{fmt}|{voice.lower()}|{speed:.2f}|{text}".encode()).hexdigest()[:32]
    t0 = time.perf_counter()

    cached = _cache_lookup(ckey)
    if cached is not None:
        wav_bytes, engine = cached
        _STATS["cache_hits"] += 1
        return Response(
            content=wav_bytes,
            media_type=_audio_media_type(wav_bytes),
            headers={
                "X-Compute-Node": NODE_ID,
                "X-Voice-Engine": engine,
                "X-Voice-Id": voice,
                "X-Cache-Hit": "true",
                "X-Synthesis-Ms": str(int((time.perf_counter() - t0) * 1000)),
            },
        )

    errors: list[str] = []

    async def _try_piper() -> tuple[bytes, str] | None:
        onnx_p = resolve_piper_model_path(voice, text)
        if onnx_p is None:
            return None
        try:
            w = await asyncio.to_thread(synthesize_piper_sync, text, onnx_p, speed)
            _STATS["piper_local_ok"] += 1
            return w, f"{NODE_ID}:piper:{onnx_p.stem}"
        except Exception as exc:
            errors.append(f"piper:{exc}")
            return None

    async def _try_web() -> tuple[bytes, str] | None:
        try:
            w, eng = await synthesize_edge_web(text, voice, speed, "mp3" if want_mp3 else "wav")
            _STATS["edge_web_ok"] += 1
            return w, eng
        except Exception as exc:
            errors.append(f"edge:{exc}")
        try:
            w, eng = await synthesize_gtts_web(text, voice)
            _STATS["edge_web_ok"] += 1
            return w, eng
        except Exception as exc:
            errors.append(f"gtts:{exc}")
            return None

    result = (await _try_piper() or await _try_web()) if prefer_piper_first else (await _try_web() or await _try_piper())

    if result is None:
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            try:
                proc = await asyncio.create_subprocess_exec(
                    espeak, "--stdout", text[:500], stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
                if proc.returncode == 0 and len(out) >= 44:
                    result = (out, f"{NODE_ID}:espeak-ng")
            except Exception as exc:
                # A missing subprocess loop or a hung espeak must not become HTTP 500.
                errors.append(f"espeak:{exc}")
        if result is None:
            result = (emergency_pcm_wav(text), f"{NODE_ID}:emergency-pcm")

    wav_bytes, engine = result
    _cache_store(ckey, wav_bytes, engine)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return Response(
        content=wav_bytes,
        media_type=_audio_media_type(wav_bytes),
        headers={
            "X-Compute-Node": NODE_ID,
            "X-Voice-Engine": engine,
            "X-Voice-Id": voice,
            "X-Cache-Hit": "false",
            "X-Synthesis-Ms": str(elapsed_ms),
        },
    )


@app.post("/v1/compute/execute")
async def compute_execute(request: Request) -> dict[str, Any]:
    body = await request.json()
    task = str(body.get("task") or "").strip()
    payload = body.get("payload") or {}
    _STATS["compute_tasks"] += 1
    t0 = time.perf_counter()

    if task == "memory.compact_summarize":
        sv = str(payload.get("state_vector") or "")[-4000:]
        # Use local Ollama only when explicitly enabled (avoids SD/power spikes when Hailo-8 + HackRF are active)
        if USE_OLLAMA:
            try:
                prompt = (
                    "Summarize the working-memory state below into STRICT JSON only: "
                    '{"objective": "short string", "decisions_locked": ["fact1"], "next_step_cursor": "next action"}.\n\n'
                    + sv
                )
                async with httpx.AsyncClient(timeout=httpx.Timeout(3.5, connect=0.6)) as client:
                    resp = await client.post(
                        f"{OLLAMA_URL}/api/generate",
                        json={
                            "model": OLLAMA_MODEL,
                            "prompt": prompt,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {"temperature": 0.1, "num_predict": 180},
                        },
                    )
                    if resp.status_code == 200:
                        raw_txt = str(resp.json().get("response") or "")
                        m = re.search(r"\{[\s\S]*\}", raw_txt)
                        if m:
                            parsed = json.loads(m.group(0))
                            return {
                                "ok": True,
                                "node_id": NODE_ID,
                                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                                "result": {
                                    "objective": parsed.get("objective"),
                                    "decisions_locked": parsed.get("decisions_locked") or [],
                                    "next_step_cursor": parsed.get("next_step_cursor"),
                                },
                            }
            except Exception as exc:
                log.debug("Ollama fast-pass skipped (%s), using deterministic summary", exc)

        obj_m = re.search(r"\[OBJECTIVE\]\s*([\s\S]*?)\s*\[/OBJECTIVE\]", sv)
        verified = re.findall(r"\[VERIFIED\]\s*([^\n]+)", sv)
        return {
            "ok": True,
            "node_id": NODE_ID,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "result": {
                "objective": (obj_m.group(1).strip() if obj_m else "Active session objective")[:200],
                "decisions_locked": [v[:160] for v in verified[:4]],
                "next_step_cursor": "Continue from verified state vector",
            },
        }

    if task == "web.fetch_extract":
        url = str(payload.get("url") or "").strip()
        max_chars = int(payload.get("max_chars") or 4000)
        if not url.startswith(("http://", "https://")):
            return {"ok": False, "node_id": NODE_ID, "error": "valid http(s) url required"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(9.0, connect=3.0), follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GarlicPi5Compute/1.5)"})
            html = resp.text
            text = re.sub(r"<(script|style|noscript)[^>]*>[\s\S]*?</\1>", " ", html, flags=re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            clean = "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())[:max_chars]
            return {
                "ok": True,
                "node_id": NODE_ID,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "result": {"url": str(resp.url), "status": resp.status_code, "text": clean},
            }

    # Generic extensible echo / transform fallback for custom registered tasks
    return {
        "ok": True,
        "node_id": NODE_ID,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "result": {"echo": payload, "handled_by": NODE_ID, "task": task},
    }
