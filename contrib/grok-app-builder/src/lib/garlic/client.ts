import { readSse } from "@/lib/garlic/sse";
import type {
  Bootstrap,
  ChatMode,
  MemoryHit,
  ModelsResponse,
  Ps4State,
  SessionDoc,
  SseEvent,
} from "@/lib/garlic/types";

export class GarlicError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "GarlicError";
    this.status = status;
  }
}

function headers(token: string, json = false): Headers {
  const next = new Headers();
  next.set("Accept", "application/json");
  if (json) next.set("Content-Type", "application/json");
  if (token) next.set("X-Garlic-Token", token);
  return next;
}

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown; message?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (typeof body.message === "string") return body.message;
  } catch {
    // body was not json
  }
  return `Hub returned ${response.status}`;
}

async function request(url: string, token: string, init: RequestInit = {}, timeoutMs = 10000): Promise<Response> {
  const response = await fetch(url, {
    ...init,
    signal: init.signal ?? AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) throw new GarlicError(response.status, await readError(response));
  return response;
}

export async function getHealth(baseUrl: string): Promise<{
  status: string;
  version?: string;
  ps4?: Ps4State;
  telemetry_enabled?: boolean;
  running_jobs?: number;
}> {
  const response = await request(`${baseUrl}/api/health`, "", { method: "GET" }, 4000);
  return (await response.json()) as {
    status: string;
    version?: string;
    ps4?: Ps4State;
    telemetry_enabled?: boolean;
    running_jobs?: number;
  };
}

export async function getBootstrap(baseUrl: string, token: string): Promise<Bootstrap> {
  const response = await request(
    `${baseUrl}/api/mobile/bootstrap`,
    token,
    { method: "GET", headers: headers(token) },
    6000,
  );
  return (await response.json()) as Bootstrap;
}

export async function getModels(baseUrl: string, token: string): Promise<ModelsResponse> {
  const response = await request(
    `${baseUrl}/api/models`,
    token,
    { method: "GET", headers: headers(token) },
    8000,
  );
  return (await response.json()) as ModelsResponse;
}

export async function getPs4Status(baseUrl: string, token: string): Promise<Ps4State> {
  const response = await request(
    `${baseUrl}/api/ps4/status`,
    token,
    { method: "GET", headers: headers(token) },
    8000,
  );
  const body = (await response.json()) as Ps4State & { ps4?: Ps4State };
  return body.ps4 && typeof body.ps4 === "object" ? body.ps4 : body;
}

export async function resyncPs4(baseUrl: string, token: string): Promise<unknown> {
  const response = await request(
    `${baseUrl}/api/ps4/resync`,
    token,
    { method: "POST", headers: headers(token) },
    20000,
  );
  return response.json();
}

export async function switchModel(baseUrl: string, token: string, model: string): Promise<{
  switching?: boolean;
  retry_after_sec?: number;
}> {
  const response = await request(
    `${baseUrl}/api/ps4/switch`,
    token,
    { method: "POST", headers: headers(token, true), body: JSON.stringify({ model }) },
    20000,
  );
  return (await response.json()) as { switching?: boolean; retry_after_sec?: number };
}

export type HubSessionSummary = {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  active_model_id?: string;
  models_used?: string[];
  message_count?: number;
};

export async function listSessions(baseUrl: string, token: string, q = ""): Promise<HubSessionSummary[]> {
  const url = new URL(`${baseUrl}/api/sessions`);
  if (q) url.searchParams.set("q", q);
  const response = await request(url.toString(), token, { method: "GET", headers: headers(token) });
  const body = (await response.json()) as { sessions?: HubSessionSummary[] };
  return body.sessions ?? [];
}

export async function getSession(baseUrl: string, token: string, id: string): Promise<SessionDoc> {
  const response = await request(
    `${baseUrl}/api/sessions/${encodeURIComponent(id)}`,
    token,
    { method: "GET", headers: headers(token) },
  );
  return (await response.json()) as SessionDoc;
}

export async function renameSession(baseUrl: string, token: string, id: string, title: string): Promise<void> {
  await request(
    `${baseUrl}/api/sessions/${encodeURIComponent(id)}/rename`,
    token,
    { method: "PUT", headers: headers(token, true), body: JSON.stringify({ title }) },
  );
}

export async function deleteSession(baseUrl: string, token: string, id: string): Promise<void> {
  await request(`${baseUrl}/api/sessions/${encodeURIComponent(id)}`, token, {
    method: "DELETE",
    headers: headers(token),
  });
}

export async function exportSessionMarkdown(baseUrl: string, token: string, id: string): Promise<string> {
  const response = await request(
    `${baseUrl}/api/sessions/${encodeURIComponent(id)}/export.md`,
    token,
    { method: "GET", headers: headers(token) },
  );
  return response.text();
}

export async function searchMemory(
  baseUrl: string,
  token: string,
  q: string,
  limit = 8,
): Promise<MemoryHit[]> {
  const url = new URL(`${baseUrl}/api/memory/search`);
  url.searchParams.set("q", q);
  url.searchParams.set("limit", String(limit));
  const response = await request(url.toString(), token, { method: "GET", headers: headers(token) });
  const body = (await response.json()) as { results?: unknown[] };
  return (body.results ?? []).map((row, index) => coerceHit(row, index));
}

export async function addMemory(
  baseUrl: string,
  token: string,
  text: string,
  category: string,
  tags: string,
): Promise<void> {
  await request(
    `${baseUrl}/api/memory/add`,
    token,
    {
      method: "POST",
      headers: headers(token, true),
      body: JSON.stringify({ text, category, tags }),
    },
  );
}

function coerceHit(raw: unknown, index: number): MemoryHit {
  const row = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const snippet = String(row.snippet ?? row.text ?? row.content ?? row.body ?? "");
  return {
    id: String(row.id ?? row.source ?? index),
    title: String(row.title ?? row.source ?? row.category ?? "memory"),
    snippet,
    category: String(row.category ?? "rag"),
    score: typeof row.score === "number" ? row.score : undefined,
    source: "hub",
  };
}

export async function* streamChat(options: {
  baseUrl: string;
  token: string;
  messages: { role: "user" | "assistant"; content: string }[];
  threadId?: string;
  title?: string;
  mode: ChatMode;
  toolsEnabled: boolean;
  thinkingEnabled: boolean;
  signal: AbortSignal;
}): AsyncGenerator<SseEvent> {
  const response = await fetch(`${options.baseUrl}/api/chat/stream`, {
    method: "POST",
    headers: headers(options.token, true),
    body: JSON.stringify({
      thread_id: options.threadId,
      title: options.title,
      messages: options.messages,
      mode: options.mode,
      tools_enabled: options.toolsEnabled,
      thinking_enabled: options.thinkingEnabled,
    }),
    signal: options.signal,
  });
  if (!response.ok) throw new GarlicError(response.status, await readError(response));
  yield* readSse(response);
}

export async function transcribe(baseUrl: string, token: string, blob: Blob, filename: string): Promise<string> {
  const body = new FormData();
  body.append("file", blob, filename);
  const response = await fetch(`${baseUrl}/v1/audio/transcriptions`, {
    method: "POST",
    headers: token ? { "X-Garlic-Token": token } : undefined,
    body,
    signal: AbortSignal.timeout(20000),
  });
  if (!response.ok) throw new GarlicError(response.status, await readError(response));
  const json = (await response.json()) as { text?: string };
  return json.text ?? "";
}

export async function speak(
  baseUrl: string,
  token: string,
  input: string,
  voice: string,
): Promise<{ blob: Blob; engine: string }> {
  const response = await fetch(`${baseUrl}/v1/audio/speech`, {
    method: "POST",
    headers: headers(token, true),
    body: JSON.stringify({ input, voice }),
    signal: AbortSignal.timeout(20000),
  });
  if (!response.ok) throw new GarlicError(response.status, await readError(response));
  const blob = await response.blob();
  return { blob, engine: response.headers.get("X-Voice-Engine") ?? "" };
}
