"""
Distributed Compute Offload Fabric & Multi-Device / Web-Assisted Neural TTS Router.

Routes compute-intensive control-plane tasks (low-latency neural speech synthesis,
working-memory semantic summarization, web page extraction, batch fan-out, and
custom registered task hooks) across:
  1. LAN Edge Compute Nodes FIRST (Raspberry Pi 5 `pi5` + Pixel `pixel9` workers)
     using least-inflight + EMA-latency load distribution and fast circuit breakers.
  2. Online / Web Compute Services SECOND (Microsoft Edge Neural TTS `edge-tts`
     with automatic secondary free web TTS HTTP fallback).
  3. Local Control-Plane / Host Fallback THIRD (`nucbox-voice` :8788 + local
     emergency PCM WAV synthesizer) so speech synthesis NEVER fails even if any
     1, 2, or all 3 upstream speech synthesis sources fail.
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
import time
import urllib.parse
import wave
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Curated studio-grade Free Web Neural Voices (Microsoft Edge Neural) + RasPi 5 LAN ONNX Voices
DISTRIBUTED_VOICE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "edge:en-US-AvaMultilingualNeural",
        "name": "Ava Multilingual HD — Fast Web + LAN Neural (EN/ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en", "es", "fr", "de"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-US-AndrewMultilingualNeural",
        "name": "Andrew Multilingual HD — Fast Web + LAN Neural (EN/ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en", "es", "fr", "de"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-US-EmmaMultilingualNeural",
        "name": "Emma Multilingual HD — Warm Web + LAN Neural (EN/ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en", "es"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-US-BrianMultilingualNeural",
        "name": "Brian Multilingual HD — Crisp Web + LAN Neural (EN/ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en", "es"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-US-AriaNeural",
        "name": "Aria Expressive — Fast Web + LAN Neural (EN)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-US-GuyNeural",
        "name": "Guy Studio — Fast Web + LAN Neural (EN)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-GB-SoniaNeural",
        "name": "Sonia British HD — Fast Web + LAN Neural (EN-GB)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:en-GB-RyanNeural",
        "name": "Ryan British HD — Fast Web + LAN Neural (EN-GB)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:es-MX-DaliaNeural",
        "name": "Dalia Español MX HD — Fast Web + LAN Neural (ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["es"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "edge:es-ES-AlvaroNeural",
        "name": "Alvaro Español ES HD — Fast Web + LAN Neural (ES)",
        "engine": "edge-tts",
        "tier": "lan_web",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["es"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "pi5:en_US-lessac-medium",
        "name": "RasPi 5 Lessac — Offline LAN ONNX Neural (EN)",
        "engine": "pi5-piper",
        "tier": "lan_edge",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "pi5:en_US-ryan-high",
        "name": "RasPi 5 Ryan High — Offline LAN ONNX Neural (EN)",
        "engine": "pi5-piper",
        "tier": "lan_edge",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["en"],
        "recommended_buffer_pct": 0,
    },
    {
        "id": "pi5:es_ES-davefx-medium",
        "name": "RasPi 5 DaveFX — Offline LAN ONNX Neural (ES)",
        "engine": "pi5-piper",
        "tier": "lan_edge",
        "natural": True,
        "realtime": True,
        "distributed": True,
        "languages": ["es"],
        "recommended_buffer_pct": 0,
    },
]

DEFAULT_DISTRIBUTED_VOICE = "edge:en-US-AvaMultilingualNeural"


@dataclass
class ComputeNodeSpec:
    node_id: str
    name: str
    base_url: str
    priority: int = 10
    tier: str = "lan"  # "lan" | "web" | "local"
    enabled: bool = True
    capabilities: set[str] = field(
        default_factory=lambda: {"tts.synthesize", "memory.compact_summarize", "web.fetch_extract"}
    )


@dataclass
class NodeRuntimeState:
    spec: ComputeNodeSpec
    online: bool = True
    inflight: int = 0
    ema_latency_ms: float = 80.0
    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0
    last_error: str = ""
    last_checked_at: float = 0.0
    remote_meta: dict[str, Any] = field(default_factory=dict)

    def is_available(self, now: float | None = None) -> bool:
        if not self.spec.enabled or not self.spec.base_url:
            return False
        ts = time.monotonic() if now is None else now
        return ts >= self.circuit_open_until


@dataclass
class RegisteredComputeTask:
    name: str
    prefer_lan: bool = True
    lan_endpoint: str = "/v1/compute/execute"
    web_handler: Callable[[dict[str, Any]], Awaitable[Any]] | None = None
    local_fallback: Callable[[dict[str, Any]], Any] | None = None
    default_timeout: float = 10.0


def is_distributed_voice(voice_id: str) -> bool:
    v = (voice_id or "").strip().lower()
    return v.startswith(("edge:", "pi5:", "pixel:", "net:", "web:"))


def resolve_edge_voice_name(voice_id: str, text: str = "") -> str:
    """Map any requested voice ID onto a valid Microsoft Edge Neural voice name."""
    raw = (voice_id or "").strip()
    if raw.startswith("edge:"):
        return raw.split(":", 1)[1] or "en-US-AvaMultilingualNeural"
    if raw.startswith("net:") or raw.startswith("web:"):
        sub = raw.split(":", 1)[1]
        if "Neural" in sub:
            return sub
    low = raw.lower()
    if "es_" in low or "es-" in low or "davefx" in low or "dalia" in low or "alvaro" in low:
        return "es-MX-DaliaNeural"
    if "gb" in low or "alba" in low or "sonia" in low:
        return "en-GB-SoniaNeural"
    if "ryan" in low or "michael" in low or "andrew" in low or "guy" in low or "atlas" in low:
        return "en-US-AndrewMultilingualNeural"
    # Auto Spanish detection heuristic if default voice passed
    if any(ch in text for ch in ("¿", "¡", "ñ", "á", "é", "í", "ó", "ú")) and re.search(
        r"\b(hola|para|como|está|español|gracias|pero|porque)\b", text.lower()
    ):
        return "es-MX-DaliaNeural"
    return "en-US-AvaMultilingualNeural"


def synthesize_emergency_pcm_wav(text: str, sr: int = 24000) -> bytes:
    """Last-resort pure-stdlib PCM WAV generator so audio playback NEVER crashes
    even if LAN nodes, internet, ffmpeg, espeak-ng, and local neural services are all down."""
    words = max(1, min(16, len((text or "ok").split())))
    duration = min(1.2, 0.14 + words * 0.04)
    n_frames = max(480, int(sr * duration))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples: list[int] = []
        for i in range(n_frames):
            t = i / sr
            env = min(1.0, i / 300.0, (n_frames - i) / 300.0)
            freq = 440.0 if (int(t * 8) % 2 == 0) else 523.25
            samples.append(int(4200 * env * math.sin(2.0 * math.pi * freq * t)))
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


async def transcode_audio_to_wav(raw_audio: bytes, sample_rate: int = 24000) -> bytes:
    """Convert MP3/OGG/WebM audio bytes into clean 16-bit mono PCM WAV in-memory (~4-10 ms)."""
    if not raw_audio:
        raise ValueError("empty audio payload")
    if len(raw_audio) >= 44 and raw_audio[:4] == b"RIFF" and raw_audio[8:12] == b"WAVE":
        return raw_audio
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not installed for MP3->WAV transcode")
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
        str(sample_rate),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(proc.communicate(raw_audio), timeout=8.0)
    if proc.returncode != 0 or len(out) < 44 or out[:4] != b"RIFF":
        raise RuntimeError(f"ffmpeg transcode failed (rc={proc.returncode}): {err.decode('utf-8', 'replace')[:180]}")
    return out


async def default_web_tts_synthesizer(text: str, voice: str, speed: float = 1.0) -> tuple[bytes, dict[str, str]]:
    """Dual-provider free web neural speech synthesizer:
    1. Primary: Microsoft Edge Neural TTS (`edge-tts`) — studio-grade multilingual voices.
    2. Backup: Google Translate free HTTP TTS endpoint — independent cloud redundancy.
    Always returns universal 16-bit mono PCM WAV bytes + metadata dict.
    """
    clean_text = " ".join((text or "").split()).strip()
    if not clean_text:
        raise ValueError("empty text for web TTS")
    edge_voice = resolve_edge_voice_name(voice, clean_text)
    pct = int(round((max(0.5, min(2.0, float(speed or 1.0))) - 1.0) * 100))
    rate_str = f"{pct:+d}%"

    # Provider 3A: Microsoft Edge Neural TTS
    edge_err: Exception | None = None
    try:
        import aiohttp
        import edge_tts

        connector = aiohttp.TCPConnector(family=socket.AF_INET, ttl_dns_cache=300)
        comm = edge_tts.Communicate(
            clean_text,
            edge_voice,
            rate=rate_str,
            connector=connector,
            connect_timeout=4,
            receive_timeout=12,
        )
        mp3_chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                mp3_chunks.append(chunk["data"])
        mp3_bytes = b"".join(mp3_chunks)
        if not mp3_bytes:
            raise RuntimeError("edge-tts stream returned 0 audio bytes")
        wav_bytes = await transcode_audio_to_wav(mp3_bytes)
        return wav_bytes, {"engine": f"edge-tts:{edge_voice}", "voice": f"edge:{edge_voice}"}
    except Exception as exc:
        edge_err = exc
        log.warning("Primary web edge-tts failed (%s), trying secondary free web TTS backup", exc)

    # Provider 3B: Secondary Free Web TTS HTTP Fallback (Google Translate TTS)
    lang = "es" if edge_voice.lower().startswith("es-") else "en"
    q = urllib.parse.quote(clean_text[:200])
    g_url = f"https://translate.googleapis.com/translate_tts?ie=UTF-8&client=tw-ob&tl={lang}&q={q}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=2.5)) as client:
        resp = await client.get(g_url, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or len(resp.content) < 64:
            raise RuntimeError(f"Both edge-tts ({edge_err}) and backup web TTS (HTTP {resp.status_code}) failed")
        wav_bytes = await transcode_audio_to_wav(resp.content)
        return wav_bytes, {"engine": f"gtts-web:{lang}", "voice": voice}


def _deterministic_compact_summarize(payload: dict[str, Any]) -> dict[str, Any]:
    """Fast local CPU fallback for `memory.compact_summarize`."""
    raw = str(payload.get("state_vector") or "")
    obj_m = re.search(r"\[OBJECTIVE\]\s*([\s\S]*?)\s*\[/OBJECTIVE\]", raw)
    objective = (obj_m.group(1).strip() if obj_m else "Continue active session objective")[:200]
    verified = re.findall(r"\[VERIFIED\]\s*([^\n]+)", raw)
    decisions = [v[:160] for v in verified[:4]]
    return {
        "objective": objective,
        "decisions_locked": decisions,
        "next_step_cursor": "Proceed from verified working memory state",
    }


async def _local_web_fetch_extract(payload: dict[str, Any]) -> dict[str, Any]:
    """Local fallback for `web.fetch_extract` distributed task."""
    url = str(payload.get("url") or "").strip()
    max_chars = int(payload.get("max_chars") or 4000)
    if not url.startswith(("http://", "https://")):
        raise ValueError("valid http(s) url required")
    from bs4 import BeautifulSoup

    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.5), follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GarlicCompute/1.5)"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = (soup.title.string.strip() if soup.title and soup.title.string else "")[:200]
        text = "\n".join(ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip())[:max_chars]
        return {"url": str(resp.url), "status": resp.status_code, "title": title, "text": text}


def plan_early_speech_chunks(raw_text: str, *, first_breath_max_chars: int = 95) -> list[str]:
    """Split text into prosody-clean speech chunks with an ultra-short first clause
    ('Fast First Breath') so speech synthesis begins <150 ms after the first clause streams."""
    txt = re.sub(r"```[\s\S]*?```", " Code block omitted. ", raw_text or "")
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"^#{1,6}\s+", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"[*_~]{1,3}", "", txt)
    txt = " ".join(txt.split()).strip()
    if not txt:
        return []

    raw_parts = re.split(r"(?<=[.!?…:;])\s+", txt)
    chunks: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if not chunks and len(part) > first_breath_max_chars:
            clause_split = re.split(r"(?<=[,\u2014-])\s+", part, maxsplit=1)
            if len(clause_split) == 2 and len(clause_split[0]) >= 28:
                chunks.append(clause_split[0].strip())
                part = clause_split[1].strip()
        if chunks and len(chunks[-1]) >= 55 and (len(chunks[-1]) + 1 + len(part)) <= 185 and len(chunks) > 1:
            chunks[-1] = f"{chunks[-1]} {part}"
        else:
            chunks.append(part)
    return chunks


class DistributedComputeFabric:
    """Multi-device LAN + Web compute router with circuit breakers, caching, and task hooks."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        lan_nodes: list[ComputeNodeSpec] | None = None,
        local_voice_url: str = "",
        web_tts_synthesizer: Callable[[str, str, float], Awaitable[tuple[bytes, dict[str, str]]]] | None = None,
        circuit_cooldown_sec: float = 18.0,
        cache_max_entries: int = 256,
    ) -> None:
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.local_voice_url = (local_voice_url or "").rstrip("/")
        self.web_tts_synthesizer = web_tts_synthesizer or default_web_tts_synthesizer
        self.circuit_cooldown_sec = max(0.1, float(circuit_cooldown_sec))
        self.cache_max_entries = max(16, int(cache_max_entries))

        self._nodes: dict[str, NodeRuntimeState] = {}
        for spec in lan_nodes or []:
            self._nodes[spec.node_id] = NodeRuntimeState(spec=spec)

        self._mem_cache: OrderedDict[str, tuple[bytes, dict[str, str]]] = OrderedDict()
        self._tasks: dict[str, RegisteredComputeTask] = {}
        self._hooks: dict[str, list[Callable[[dict[str, Any]], Any]]] = {
            "before_dispatch": [],
            "after_complete": [],
            "on_failover": [],
        }
        self._http_client: httpx.AsyncClient | None = None
        self.metrics: dict[str, int] = {
            "tts_requests": 0,
            "tts_cache_hits": 0,
            "lan_dispatches": 0,
            "web_dispatches": 0,
            "local_fallbacks": 0,
            "failovers": 0,
        }

        self._register_builtin_tasks()

    @classmethod
    def from_config(cls, cfg: Any) -> DistributedComputeFabric:
        data = cfg.data if hasattr(cfg, "data") else {}
        comp = data.get("compute") if isinstance(data.get("compute"), dict) else {}
        lan = data.get("lan") if isinstance(data.get("lan"), dict) else {}
        pi_cfg = lan.get("pi5") if isinstance(lan.get("pi5"), dict) else {}
        px_cfg = lan.get("pixel") if isinstance(lan.get("pixel"), dict) else {}

        pi_host = str(pi_cfg.get("host") or "192.168.8.186").strip()
        pi_port = int(comp.get("pi5_port") or 8790)
        pi_url = os.environ.get("GARLIC_COMPUTE_PI5_URL", "").strip() or f"http://{pi_host}:{pi_port}"

        px_host = str(px_cfg.get("host") or "192.168.8.179").strip()
        px_port = int(comp.get("pixel_port") or 8790)
        px_url = os.environ.get("GARLIC_COMPUTE_PIXEL_URL", "").strip() or f"http://{px_host}:{px_port}"

        enabled = bool(comp.get("enabled", True))
        if os.environ.get("GARLIC_DISTRIBUTED_COMPUTE", "").strip().lower() in ("0", "false", "off"):
            enabled = False

        nodes = [
            ComputeNodeSpec(
                node_id="pi5",
                name="Raspberry Pi 5 Compute & Voice Node",
                base_url=pi_url.rstrip("/"),
                priority=10,
                tier="lan",
                enabled=enabled,
            ),
            ComputeNodeSpec(
                node_id="pixel9",
                name="Pixel LAN Compute & Voice Node",
                base_url=px_url.rstrip("/"),
                priority=20,
                tier="lan",
                enabled=enabled,
            ),
        ]
        llm_home = cfg.llm_home if hasattr(cfg, "llm_home") else Path("/tmp/garlic_compute")
        voice_url = cfg.voice_root_url if hasattr(cfg, "voice_root_url") else "http://127.0.0.1:8788"
        return cls(
            cache_dir=llm_home / "tmp" / "tts_cache",
            lan_nodes=nodes,
            local_voice_url=voice_url,
            circuit_cooldown_sec=float(comp.get("circuit_cooldown_sec", 18.0)),
            cache_max_entries=int(comp.get("cache_max_entries", 256)),
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(10.0, connect=0.85),
                limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
            )
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()

    def _register_builtin_tasks(self) -> None:
        self.register_task(
            "tts.synthesize",
            prefer_lan=True,
            lan_endpoint="/v1/audio/speech",
            default_timeout=9.0,
        )
        self.register_task(
            "memory.compact_summarize",
            prefer_lan=True,
            lan_endpoint="/v1/compute/execute",
            local_fallback=_deterministic_compact_summarize,
            default_timeout=4.5,
        )
        self.register_task(
            "web.fetch_extract",
            prefer_lan=True,
            lan_endpoint="/v1/compute/execute",
            web_handler=_local_web_fetch_extract,
            local_fallback=None,
            default_timeout=12.0,
        )
        self.register_task(
            "text.speech_plan",
            prefer_lan=False,
            local_fallback=lambda p: {"chunks": plan_early_speech_chunks(str(p.get("text") or ""))},
            default_timeout=2.0,
        )

    def register_task(
        self,
        name: str,
        *,
        prefer_lan: bool = True,
        lan_endpoint: str = "/v1/compute/execute",
        web_handler: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
        local_fallback: Callable[[dict[str, Any]], Any] | None = None,
        default_timeout: float = 10.0,
    ) -> None:
        self._tasks[name] = RegisteredComputeTask(
            name=name,
            prefer_lan=prefer_lan,
            lan_endpoint=lan_endpoint,
            web_handler=web_handler,
            local_fallback=local_fallback,
            default_timeout=default_timeout,
        )
        for st in self._nodes.values():
            st.spec.capabilities.add(name)

    def register_hook(self, event: str, callback: Callable[[dict[str, Any]], Any]) -> None:
        if event not in self._hooks:
            raise ValueError(f"Unknown compute hook event: {event!r}")
        self._hooks[event].append(callback)

    def _emit_hook(self, event: str, payload: dict[str, Any]) -> None:
        for fn in self._hooks.get(event, ()):
            try:
                fn(payload)
            except Exception as exc:
                log.debug("Compute hook %s raised %s", event, exc)

    def _ordered_lan_candidates(self, task_name: str) -> list[NodeRuntimeState]:
        now = time.monotonic()
        avail = [
            st
            for st in self._nodes.values()
            if st.is_available(now) and (task_name in st.spec.capabilities or "*" in st.spec.capabilities)
        ]
        # Least-inflight first so concurrent chunks fan out across Pi 5 + Pixel simultaneously!
        avail.sort(key=lambda s: (s.inflight, s.spec.priority + s.ema_latency_ms * 0.04))
        return avail

    def _record_node_success(self, st: NodeRuntimeState, elapsed_ms: float) -> None:
        st.online = True
        st.successes += 1
        st.consecutive_failures = 0
        st.circuit_open_until = 0.0
        st.last_error = ""
        st.ema_latency_ms = round(0.7 * st.ema_latency_ms + 0.3 * elapsed_ms, 2)

    def _record_node_failure(self, st: NodeRuntimeState, err: str) -> None:
        st.failures += 1
        st.consecutive_failures += 1
        st.online = False
        st.last_error = err[:240]
        backoff = min(60.0, self.circuit_cooldown_sec * (1.5 ** min(3, st.consecutive_failures - 1)))
        st.circuit_open_until = time.monotonic() + backoff

    def _cache_key(self, text: str, voice: str, speed: float) -> str:
        norm = f"{voice.strip().lower()}|{speed:.2f}|{' '.join(text.split())}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]

    def _cache_get(self, key: str) -> tuple[bytes, dict[str, str]] | None:
        hit = self._mem_cache.get(key)
        if hit is not None:
            self._mem_cache.move_to_end(key)
            return hit
        if self.cache_dir is not None:
            wav_p = self.cache_dir / f"{key}.wav"
            meta_p = self.cache_dir / f"{key}.json"
            if wav_p.is_file():
                try:
                    data = wav_p.read_bytes()
                    if len(data) >= 44 and data[:4] == b"RIFF":
                        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
                        self._mem_cache[key] = (data, meta)
                        while len(self._mem_cache) > self.cache_max_entries:
                            self._mem_cache.popitem(last=False)
                        return data, meta
                except Exception:
                    pass
        return None

    def _cache_put(self, key: str, audio_bytes: bytes, meta: dict[str, str]) -> None:
        if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF":
            return
        self._mem_cache[key] = (audio_bytes, dict(meta))
        while len(self._mem_cache) > self.cache_max_entries:
            self._mem_cache.popitem(last=False)
        if self.cache_dir is not None:
            try:
                (self.cache_dir / f"{key}.wav").write_bytes(audio_bytes)
                (self.cache_dir / f"{key}.json").write_text(json.dumps(meta), encoding="utf-8")
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Multi-Source Fault-Tolerant Speech Synthesis
    # ------------------------------------------------------------------
    async def synthesize_speech(
        self,
        text: str,
        *,
        voice: str = DEFAULT_DISTRIBUTED_VOICE,
        speed: float = 1.0,
        language: str = "auto",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Synthesize speech distributing compute across:
        Source 1: RasPi 5 LAN Compute/Voice Node (`pi5`)
        Source 2: Pixel LAN Compute/Voice Node (`pixel9`)
        Source 3: Direct Online Web Neural TTS (`edge-tts` + secondary free web TTS)
        Source 4: Local NucBox Voice `:8788` -> pure-stdlib emergency PCM fallback.
        Never fails even if any 1, 2, or all 3 primary sources fail.
        """
        clean = (text or "").strip()
        if not clean:
            raise ValueError("Non-empty speech text is required")

        self.metrics["tts_requests"] += 1
        eff_voice = (voice or DEFAULT_DISTRIBUTED_VOICE).strip()
        ckey = self._cache_key(clean, eff_voice, speed)

        if use_cache:
            cached = self._cache_get(ckey)
            if cached is not None:
                audio_bytes, meta = cached
                self.metrics["tts_cache_hits"] += 1
                return {
                    "ok": True,
                    "audio_bytes": audio_bytes,
                    "media_type": "audio/wav",
                    "node_id": meta.get("node_id", "cache"),
                    "engine": meta.get("engine", eff_voice),
                    "voice": eff_voice,
                    "cache_hit": True,
                    "failed_nodes": [],
                    "failover_chain": [],
                    "synthesis_ms": 1,
                }

        t0 = time.perf_counter()
        failover_chain: list[str] = []
        self._emit_hook("before_dispatch", {"task": "tts.synthesize", "voice": eff_voice, "chars": len(clean)})

        # Tier 1: LAN Edge Compute Nodes (RasPi 5 & Pixel nodes, least-inflight load balanced!)
        client = self._get_client()
        for st in self._ordered_lan_candidates("tts.synthesize"):
            st.inflight += 1
            t_node = time.perf_counter()
            try:
                resp = await client.post(
                    f"{st.spec.base_url}/v1/audio/speech",
                    json={
                        "input": clean,
                        "voice": eff_voice,
                        "speed": speed,
                        "language": language,
                        "response_format": "wav",
                        "forward_web": True,
                    },
                    timeout=httpx.Timeout(8.5, connect=0.75),
                )
                elapsed_ms = (time.perf_counter() - t_node) * 1000.0
                if resp.status_code == 200 and len(resp.content) >= 44:
                    wav_bytes = await transcode_audio_to_wav(resp.content)
                    self._record_node_success(st, elapsed_ms)
                    self.metrics["lan_dispatches"] += 1
                    engine = resp.headers.get("x-voice-engine") or f"{st.spec.node_id}:{eff_voice}"
                    meta = {"node_id": st.spec.node_id, "engine": engine, "voice": eff_voice}
                    if use_cache:
                        self._cache_put(ckey, wav_bytes, meta)
                    total_ms = int((time.perf_counter() - t0) * 1000)
                    self._emit_hook(
                        "after_complete",
                        {"task": "tts.synthesize", "node_id": st.spec.node_id, "ms": total_ms},
                    )
                    return {
                        "ok": True,
                        "audio_bytes": wav_bytes,
                        "media_type": "audio/wav",
                        "node_id": st.spec.node_id,
                        "engine": engine,
                        "voice": eff_voice,
                        "cache_hit": False,
                        "failed_nodes": [x.split(":", 1)[0] for x in failover_chain],
                        "failover_chain": failover_chain,
                        "synthesis_ms": total_ms,
                    }
                err_msg = f"HTTP {resp.status_code}: {resp.text[:120]}"
                self._record_node_failure(st, err_msg)
                failover_chain.append(f"{st.spec.node_id}:http_{resp.status_code}")
                self.metrics["failovers"] += 1
                self._emit_hook("on_failover", {"task": "tts.synthesize", "failed_node": st.spec.node_id, "error": err_msg})
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                self._record_node_failure(st, err_msg)
                failover_chain.append(f"{st.spec.node_id}:{type(exc).__name__}")
                self.metrics["failovers"] += 1
                self._emit_hook("on_failover", {"task": "tts.synthesize", "failed_node": st.spec.node_id, "error": err_msg})
            finally:
                st.inflight = max(0, st.inflight - 1)

        # Tier 2: Direct Web Neural TTS (`edge-tts` + secondary free web TTS backup)
        try:
            wav_bytes, web_meta = await self.web_tts_synthesizer(clean, eff_voice, speed)
            if len(wav_bytes) >= 44:
                self.metrics["web_dispatches"] += 1
                engine = web_meta.get("engine", "edge-tts-web")
                meta = {"node_id": "web_edge_tts", "engine": engine, "voice": eff_voice}
                if use_cache:
                    self._cache_put(ckey, wav_bytes, meta)
                total_ms = int((time.perf_counter() - t0) * 1000)
                self._emit_hook("after_complete", {"task": "tts.synthesize", "node_id": "web_edge_tts", "ms": total_ms})
                return {
                    "ok": True,
                    "audio_bytes": wav_bytes,
                    "media_type": "audio/wav",
                    "node_id": "web_edge_tts",
                    "engine": engine,
                    "voice": eff_voice,
                    "cache_hit": False,
                    "failover_chain": failover_chain,
                    "synthesis_ms": total_ms,
                }
        except Exception as exc:
            failover_chain.append(f"web_edge_tts:{type(exc).__name__}")
            self.metrics["failovers"] += 1
            self._emit_hook("on_failover", {"task": "tts.synthesize", "failed_node": "web_edge_tts", "error": str(exc)})

        # Tier 3A: Local NucBox Voice Backend (:8788) if configured
        if self.local_voice_url:
            local_voice_id = "piper:en_lessac" if is_distributed_voice(eff_voice) else eff_voice
            try:
                resp = await client.post(
                    f"{self.local_voice_url}/v1/audio/speech",
                    json={"input": clean, "voice": local_voice_id, "language": language},
                    timeout=httpx.Timeout(15.0, connect=1.0),
                )
                if resp.status_code == 200 and len(resp.content) >= 44:
                    wav_bytes = await transcode_audio_to_wav(resp.content)
                    self.metrics["local_fallbacks"] += 1
                    total_ms = int((time.perf_counter() - t0) * 1000)
                    engine = resp.headers.get("x-voice-engine") or f"local:{local_voice_id}"
                    self._emit_hook("after_complete", {"task": "tts.synthesize", "node_id": "local_voice", "ms": total_ms})
                    return {
                        "ok": True,
                        "audio_bytes": wav_bytes,
                        "media_type": "audio/wav",
                        "node_id": "local_voice",
                        "engine": engine,
                        "voice": local_voice_id,
                        "cache_hit": False,
                        "failed_nodes": [x.split(":", 1)[0] for x in failover_chain],
                        "failover_chain": failover_chain,
                        "synthesis_ms": total_ms,
                    }
                failover_chain.append(f"local_voice:http_{resp.status_code}")
            except Exception as exc:
                failover_chain.append(f"local_voice:{type(exc).__name__}")

        # Tier 3B: Guaranteed Non-Failing Local Emergency Synthesizer (espeak-ng if installed, else stdlib PCM)
        self.metrics["local_fallbacks"] += 1
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            try:
                proc = await asyncio.create_subprocess_exec(
                    espeak_bin,
                    "--stdout",
                    clean[:500],
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
                if proc.returncode == 0 and len(out) >= 44 and out[:4] == b"RIFF":
                    total_ms = int((time.perf_counter() - t0) * 1000)
                    return {
                        "ok": True,
                        "audio_bytes": out,
                        "media_type": "audio/wav",
                        "node_id": "local_emergency_synth",
                        "engine": "espeak-ng",
                        "voice": "espeak",
                        "cache_hit": False,
                        "failed_nodes": [x.split(":", 1)[0] for x in failover_chain],
                        "failover_chain": failover_chain,
                        "synthesis_ms": total_ms,
                    }
            except Exception:
                pass

        wav_bytes = synthesize_emergency_pcm_wav(clean)
        total_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": True,
            "audio_bytes": wav_bytes,
            "media_type": "audio/wav",
            "node_id": "local_emergency_synth",
            "engine": "stdlib-pcm-fallback",
            "voice": eff_voice,
            "cache_hit": False,
            "failover_chain": failover_chain,
            "synthesis_ms": total_ms,
        }

    # ------------------------------------------------------------------
    # Generic Distributed Compute Task Dispatcher & Fan-Out Hooks
    # ------------------------------------------------------------------
    async def dispatch(
        self,
        task_name: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Offload a registered compute task across LAN nodes -> Web handler -> Local fallback."""
        if task_name == "tts.synthesize":
            return await self.synthesize_speech(
                str(payload.get("input") or payload.get("text") or ""),
                voice=str(payload.get("voice") or DEFAULT_DISTRIBUTED_VOICE),
                speed=float(payload.get("speed") or 1.0),
                language=str(payload.get("language") or "auto"),
            )
        if task_name == "batch.map":
            sub_task = str(payload.get("sub_task") or "")
            items = list(payload.get("items") or [])
            results = await asyncio.gather(*[self.dispatch(sub_task, item, timeout=timeout) for item in items])
            return {"ok": all(r.get("ok") for r in results), "node_id": "distributed_batch", "result": results}

        reg = self._tasks.get(task_name)
        eff_timeout = float(timeout or (reg.default_timeout if reg else 10.0))
        failover_chain: list[str] = []
        t0 = time.perf_counter()
        self._emit_hook("before_dispatch", {"task": task_name})

        # 1. LAN Nodes First
        if reg is None or reg.prefer_lan:
            client = self._get_client()
            endpoint = reg.lan_endpoint if reg else "/v1/compute/execute"
            for st in self._ordered_lan_candidates(task_name):
                st.inflight += 1
                t_node = time.perf_counter()
                try:
                    resp = await client.post(
                        f"{st.spec.base_url}{endpoint}",
                        json={"task": task_name, "payload": payload},
                        timeout=httpx.Timeout(eff_timeout, connect=0.75),
                    )
                    elapsed_ms = (time.perf_counter() - t_node) * 1000.0
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict) and data.get("ok"):
                            self._record_node_success(st, elapsed_ms)
                            self.metrics["lan_dispatches"] += 1
                            total_ms = int((time.perf_counter() - t0) * 1000)
                            self._emit_hook("after_complete", {"task": task_name, "node_id": st.spec.node_id, "ms": total_ms})
                            return {
                                "ok": True,
                                "task": task_name,
                                "node_id": st.spec.node_id,
                                "result": data.get("result"),
                                "failover_chain": failover_chain,
                                "elapsed_ms": total_ms,
                            }
                    err_msg = f"HTTP {resp.status_code}: {resp.text[:140]}"
                    self._record_node_failure(st, err_msg)
                    failover_chain.append(f"{st.spec.node_id}:failed")
                    self.metrics["failovers"] += 1
                    self._emit_hook("on_failover", {"task": task_name, "failed_node": st.spec.node_id, "error": err_msg})
                except Exception as exc:
                    self._record_node_failure(st, str(exc))
                    failover_chain.append(f"{st.spec.node_id}:{type(exc).__name__}")
                    self.metrics["failovers"] += 1
                    self._emit_hook("on_failover", {"task": task_name, "failed_node": st.spec.node_id, "error": str(exc)})
                finally:
                    st.inflight = max(0, st.inflight - 1)

        # 2. Web Compute Service Handler
        if reg and reg.web_handler is not None:
            try:
                res = await asyncio.wait_for(reg.web_handler(payload), timeout=eff_timeout)
                self.metrics["web_dispatches"] += 1
                total_ms = int((time.perf_counter() - t0) * 1000)
                self._emit_hook("after_complete", {"task": task_name, "node_id": "web_service", "ms": total_ms})
                return {
                    "ok": True,
                    "task": task_name,
                    "node_id": "web_service",
                    "result": res,
                    "failover_chain": failover_chain,
                    "elapsed_ms": total_ms,
                }
            except Exception as exc:
                failover_chain.append(f"web_service:{type(exc).__name__}")
                self.metrics["failovers"] += 1

        # 3. Local Fallback Handler
        if reg and reg.local_fallback is not None:
            res = reg.local_fallback(payload)
            if asyncio.iscoroutine(res):
                res = await res
            self.metrics["local_fallbacks"] += 1
            total_ms = int((time.perf_counter() - t0) * 1000)
            self._emit_hook("after_complete", {"task": task_name, "node_id": "local_cpu", "ms": total_ms})
            return {
                "ok": True,
                "task": task_name,
                "node_id": "local_cpu",
                "result": res,
                "failover_chain": failover_chain,
                "elapsed_ms": total_ms,
            }

        return {
            "ok": False,
            "task": task_name,
            "error": f"No healthy compute node or fallback available for task {task_name!r}",
            "failover_chain": failover_chain,
        }

    # ------------------------------------------------------------------
    # Active Probing & Status Snapshot
    # ------------------------------------------------------------------
    async def probe_nodes(self) -> dict[str, Any]:
        client = self._get_client()

        async def _check(st: NodeRuntimeState) -> None:
            if not st.spec.enabled:
                st.online = False
                return
            t0 = time.perf_counter()
            try:
                resp = await client.get(f"{st.spec.base_url}/health", timeout=httpx.Timeout(1.5, connect=0.65))
                ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    st.remote_meta = data if isinstance(data, dict) else {}
                    caps = st.remote_meta.get("capabilities")
                    if isinstance(caps, list):
                        st.spec.capabilities.update(str(c) for c in caps)
                    self._record_node_success(st, ms)
                else:
                    self._record_node_failure(st, f"HTTP {resp.status_code}")
            except Exception as exc:
                self._record_node_failure(st, f"{type(exc).__name__}: {exc}")
            st.last_checked_at = time.time()

        await asyncio.gather(*[_check(st) for st in self._nodes.values()])
        return self.status_snapshot()

    def status_snapshot(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        nodes_out: list[dict[str, Any]] = []
        for st in sorted(self._nodes.values(), key=lambda s: s.spec.priority):
            nodes_out.append(
                {
                    "node_id": st.spec.node_id,
                    "name": st.spec.name,
                    "base_url": st.spec.base_url,
                    "tier": st.spec.tier,
                    "priority": st.spec.priority,
                    "enabled": st.spec.enabled,
                    "online": st.online and st.is_available(now_mono),
                    "circuit_open": not st.is_available(now_mono),
                    "inflight": st.inflight,
                    "ema_latency_ms": st.ema_latency_ms,
                    "successes": st.successes,
                    "failures": st.failures,
                    "last_error": st.last_error,
                    "capabilities": sorted(st.spec.capabilities),
                    "remote_meta": st.remote_meta,
                }
            )
        nodes_out.append(
            {
                "node_id": "web_edge_tts",
                "name": "Online Neural Speech & Web Compute (edge-tts + HTTP backup)",
                "base_url": "wss://speech.platform.bing.com",
                "tier": "web",
                "priority": 30,
                "enabled": True,
                "online": True,
                "circuit_open": False,
                "inflight": 0,
                "capabilities": ["tts.synthesize", "web.fetch_extract"],
            }
        )
        return {
            "ok": True,
            "default_voice": DEFAULT_DISTRIBUTED_VOICE,
            "nodes": nodes_out,
            "registered_tasks": sorted([*self._tasks.keys(), "batch.map"]),
            "cache_entries": len(self._mem_cache),
            "metrics": dict(self.metrics),
        }
