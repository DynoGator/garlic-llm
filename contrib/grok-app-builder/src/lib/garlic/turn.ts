import { appPath } from "@/lib/app-fetch";
import { benchEvents, fieldAnswer } from "@/lib/garlic/bench";
import { GarlicError, getSession, speak, streamChat } from "@/lib/garlic/client";
import { applySse, splitSentences, uid } from "@/lib/garlic/format";
import { readSse } from "@/lib/garlic/sse";
import { activeSession, useGarlic } from "@/lib/garlic/store";
import type { ChatMessage, Metrics, SessionDoc, SseEvent } from "@/lib/garlic/types";

let current: AbortController | null = null;

export function stopTurn(): void {
  current?.abort();
}

export async function runTurn(raw: string): Promise<void> {
  const text = raw.trim();
  if (!text) return;
  const store = useGarlic.getState();
  if (store.busy) return;

  const wantsForge = /^(\/forge\b|forge mode\b)/i.test(text);
  const mode = wantsForge ? "forge_code" : store.mode;
  const useGrok = store.route === "grok";
  if (useGrok && !store.armed) {
    store.setTab("link");
    store.setLink(store.link, "Arm Grok escalation on this phone before sending a turn off-box.");
    return;
  }
  if (!useGrok && store.link !== "live" && store.link !== "bench") {
    store.setTab("link");
    store.setLink(store.link, store.lastError || "Probe the hub, or arm Grok escalation.");
    return;
  }

  const sessionId = store.ensureSession();
  const session = useGarlic.getState().sessions[sessionId];
  if (!session) return;

  const user: ChatMessage = { id: uid(), role: "user", content: text };
  const assistantId = uid();
  const assistant: ChatMessage = {
    id: assistantId,
    role: "assistant",
    content: "",
    pending: true,
    model: useGrok ? "grok-4.5" : store.link === "live" ? store.bootstrap?.ps4.active_model_id : "bench",
  };
  store.appendMessage(sessionId, user);
  store.appendMessage(sessionId, assistant);
  store.setDraft("");
  store.setBusy(true);
  if (wantsForge) store.setMode("forge_code");

  const controller = new AbortController();
  current = controller;
  let sawDone = false;
  let finalId = sessionId;

  const history = () => {
    const doc = useGarlic.getState().sessions[finalId] ?? useGarlic.getState().sessions[sessionId];
    return (doc?.messages ?? [])
      .filter((message) => message.id !== assistantId && (message.role === "user" || message.role === "assistant") && message.content.trim())
      .slice(-12)
      .map((message) => ({ role: message.role as "user" | "assistant", content: message.content.slice(0, 6000) }));
  };

  try {
    const events = useGrok
      ? grokEvents(history(), mode, controller.signal)
      : store.link === "live"
        ? streamChat({
            baseUrl: store.baseUrl,
            token: store.token,
            messages: history(),
            threadId: session.id,
            title: session.title === "NEW PHONE THREAD" || session.title === "FIELD MANUAL" ? text.slice(0, 48) : session.title,
            mode,
            toolsEnabled: store.toolsEnabled,
            thinkingEnabled: store.thinkingEnabled,
            signal: controller.signal,
          })
        : benchEvents(fieldAnswer(text), controller.signal);

    for await (const event of events) {
      if (event.type === "done") {
        sawDone = true;
        continue;
      }
      if (event.type === "error") {
        useGarlic.getState().updateMessage(finalId, assistantId, (message) => ({
          ...message,
          content: message.content || event.message || "Turn failed.",
          pending: false,
        }));
        continue;
      }
      if (event.type === "metrics") {
        const metrics: Metrics = {
          tps: event.tps,
          ttft_ms: event.ttft_ms,
          prompt_tokens: event.prompt_tokens,
          cached_tokens: event.cached_tokens,
          completion_tokens: event.completion_tokens,
          context_used: event.context_used,
          context_budget: event.context_budget,
          model: event.model,
          mode: event.mode,
        };
        useGarlic.getState().setMetrics(metrics);
      }
      if (event.type === "context_meter") {
        useGarlic.getState().setMetrics({
          ...useGarlic.getState().metrics,
          context_used: event.used,
          context_budget: event.budget,
          model: event.model,
          mode: event.mode,
        });
      }
      if (event.type === "session_saved" && event.session?.id) {
        useGarlic.getState().adoptSession(finalId, event.session);
        finalId = event.session.id;
      }
      useGarlic.getState().updateMessage(finalId, assistantId, (message) => applySse(message, event));
    }

    if (!useGrok && useGarlic.getState().link === "live") {
      await refreshCanonical(finalId);
    }
    if (useGarlic.getState().speak) {
      const spoken = useGarlic.getState().sessions[finalId]?.messages.find((message) => message.id === assistantId);
      if (spoken?.content) void speakOut(spoken.content);
    }
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      // user stopped the turn
    } else if (error instanceof GarlicError && error.status === 401) {
      useGarlic.getState().setLink("auth", error.message);
      useGarlic.getState().setTab("link");
    } else if (!sawDone) {
      const message = error instanceof Error ? error.message : "Turn failed.";
      useGarlic.getState().updateMessage(finalId, assistantId, (currentMessage) => ({
        ...currentMessage,
        content: currentMessage.content || message,
      }));
      if (useGarlic.getState().link === "live" && !(error instanceof GarlicError)) {
        useGarlic.getState().setLink("bench", message);
      }
    }
  } finally {
    const latestId = useGarlic.getState().sessions[finalId] ? finalId : sessionId;
    useGarlic.getState().updateMessage(latestId, assistantId, (message) => ({ ...message, pending: false }));
    useGarlic.getState().setBusy(false);
    if (current === controller) current = null;
  }
}

async function* grokEvents(
  messages: { role: "user" | "assistant"; content: string }[],
  mode: "chat" | "forge_code",
  signal: AbortSignal,
): AsyncGenerator<SseEvent> {
  const response = await fetch(appPath("/api/escalate"), {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ messages, mode }),
    signal,
  });
  if (!response.ok || !response.body) {
    let detail = `Escalation failed (${response.status})`;
    try {
      const body = (await response.json()) as { error?: string };
      if (body.error) detail = body.error;
    } catch {
      // keep detail
    }
    yield { type: "error", message: detail };
    yield { type: "done" };
    return;
  }
  yield* readSse(response);
}

async function refreshCanonical(id: string): Promise<void> {
  const { baseUrl, token } = useGarlic.getState();
  try {
    const doc = await getSession(baseUrl, token, id);
    const local = useGarlic.getState().sessions[id];
    const messages = mapHubMessages(doc, local);
    const next: SessionDoc = {
      ...local,
      ...doc,
      id,
      messages,
      source: "hub",
      message_count: messages.length,
      models_used: doc.models_used ?? local?.models_used ?? [],
      active_model_id: doc.active_model_id || local?.active_model_id || "",
    };
    useGarlic.getState().replaceSession(next);
  } catch {
    // keep the streamed transcript
  }
}

function mapHubMessages(doc: SessionDoc, local: SessionDoc | undefined): ChatMessage[] {
  const raw = (doc.messages ?? []) as unknown[];
  if (!raw.length) return local?.messages ?? [];
  return raw.map((item, index) => {
    const row = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
    const role = row.role === "tool" || row.role === "assistant" || row.role === "user" ? row.role : "assistant";
    const content = typeof row.content === "string" ? row.content : "";
    return {
      id: `${doc.id}-${index}`,
      role,
      content,
      reasoning: typeof row.reasoning_content === "string" ? row.reasoning_content : undefined,
      model: typeof row.model === "string" ? row.model : undefined,
      pending: false,
    };
  });
}

async function speakOut(text: string): Promise<void> {
  const { link, baseUrl, token, bootstrap } = useGarlic.getState();
  const chunks = splitSentences(text);
  if (link === "live" && bootstrap?.voice.online && chunks.length) {
    try {
      const voice = bootstrap.voice.default_voice || "piper:auto_bilingual";
      for (const chunk of chunks) {
        const { blob } = await speak(baseUrl, token, chunk, voice);
        await playBlob(blob);
      }
      return;
    } catch {
      // fall through to the handset
    }
  }
  if (typeof window === "undefined" || !window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(chunks.join(" ") || text.slice(0, 400));
  utterance.rate = 1;
  window.speechSynthesis.speak(utterance);
}

function playBlob(blob: Blob): Promise<void> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    const done = () => {
      URL.revokeObjectURL(url);
      resolve();
    };
    audio.onended = done;
    audio.onerror = done;
    void audio.play().catch(done);
  });
}

export function currentSession(): SessionDoc | undefined {
  return activeSession();
}
