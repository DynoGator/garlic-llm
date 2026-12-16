import type { SseEvent } from "@/lib/garlic/types";

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("aborted", "AbortError"));
    };
    if (signal.aborted) onAbort();
    else signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function fieldAnswer(query: string): string {
  const text = query.toLowerCase();
  if (text.startsWith("/forge") || text.startsWith("forge mode")) {
    return [
      "FORGE-CODE locks the hub at temperature 0.15 and top_p 0.85, tools on, prose near zero.",
      "The bench will not pretend it wrote a file on the NucBox. Link the hub, light the FORGE chip, and send it again.",
      "",
      "Bench · PS4 not in the path.",
    ].join("\n");
  }

  const hits: string[] = [];
  if (/ps4|8080|model|27b|9b|bonsai|qwen|switch/.test(text)) {
    hits.push(
      "PS4 Pro is the Vulkan node at 192.168.8.50:8080 (health, /v1/models, /v1/chat/completions). This phone does not call it. The hub discovers the loaded GGUF, and POST /api/ps4/switch moves 9B ↔ 27B. While switching_to is set, wait and poll status.",
    );
  }
  if (/hub|nuc|8787|pi\b|router|link|port/.test(text)) {
    hits.push(
      "The NucBox on Debian 13 is the only hub: http://192.168.8.10:8787. The Pi 5 runs Picto-Sight at http://192.168.8.186:8765 (not a second hub). Pixel 9 Pro DSLV telemetry is http://192.168.8.179:8777/telemetry. The travel router is http://192.168.8.1. GET /api/health is open. Everything else takes X-Garlic-Token when the hub is armed.",
    );
  }
  if (/voice|ptt|tts|stt|piper|kokoro|chatter|mic|speak/.test(text)) {
    hits.push(
      "Voice lives on the hub loopback :8788 and is proxied. STT is Parakeet TDT 0.6B INT8, English and Spanish: multipart file named file. TTS returns WAV. Piper and Kokoro buffer near 25%. Chatterbox clones buffer 75%. Hold the mic to push-to-talk once the hub is live.",
    );
  }
  if (/rag|memory|session|fts|note/.test(text)) {
    hits.push(
      "Sessions autosave as YYYY-MON-DD-HH:MM_THREE_WORD_DESC plus a markdown twin. RAG is SQLite FTS5. Search is GET /api/memory/search. Notes you add while the hub is dark stay on this phone.",
    );
  }
  if (/token|auth|401|header/.test(text)) {
    hits.push(
      "Armed hubs want X-Garlic-Token on /api and /v1/audio. EventSource may use ?token=. A 401 means the token is missing or wrong. Health stays open so the phone can still see the hub is up.",
    );
  }
  if (/hailo|graphene|pixel|android|phone/.test(text)) {
    hits.push(
      "This handset is the GrapheneOS control surface. Hailo-8 is reported by the hub platform block when the accelerator is actually in the path; otherwise it reads cpu-only. Do not send API traffic at the Afterglow host :8000 or GoldHEN FTP.",
    );
  }
  if (/grok|escalat/.test(text)) {
    hits.push(
      "Grok escalation is the off-box leg. Arm it on the Link tab. Each send spends your xAI quota and is badged as escalation, not as the PS4 27B. When the hub is live, leave the route on PS4 hub.",
    );
  }

  if (hits.length === 0) {
    return [
      "Bench copy only — the PS4 did not see this turn.",
      "",
      `"${query.trim().slice(0, 180)}"`,
      "",
      "Link NucBox or Pi 5, or arm Grok escalation for a real reply. Ask the bench about the hub, PS4, voice, RAG, token, or Hailo and it will answer from the field notes.",
      "",
      "Bench · PS4 not in the path.",
    ].join("\n");
  }
  return [...hits, "", "Bench · PS4 not in the path."].join("\n");
}

export async function* benchEvents(text: string, signal: AbortSignal): AsyncGenerator<SseEvent> {
  yield {
    type: "ps4_status",
    mode: "chat",
    ps4: { online: false, active_model_id: "bench" },
  };
  yield {
    type: "context_meter",
    mode: "chat",
    used: 420,
    budget: 28835,
    context_length: 32768,
    model: "bench",
  };
  const chunks = text.split(/(\s+)/);
  for (const chunk of chunks) {
    if (signal.aborted) return;
    yield { type: "content_delta", text: chunk };
    if (chunk.trim()) await sleep(10, signal);
  }
  yield {
    type: "metrics",
    mode: "chat",
    tps: 0,
    ttft_ms: 16,
    prompt_tokens: 0,
    cached_tokens: 0,
    completion_tokens: text.split(/\s+/).length,
    context_used: 420,
    context_budget: 28835,
    model: "bench",
  };
  yield { type: "done" };
}
