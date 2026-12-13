import type { ChatMessage, Job, SessionDoc } from "@/lib/garlic/types";

const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

export function makeThreadId(title: string, d = new Date()): string {
  const words = title
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 3);
  while (words.length < 3) words.push("NOTE");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${d.getFullYear()}-${MONTHS[d.getMonth()]}-${dd}-${hh}:${mm}_${words.join("_")}`;
}

export function titleFromText(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return "UNTITLED TURN";
  return clean.slice(0, 48);
}

export function normalizeBase(input: string): string {
  const trimmed = input.trim();
  if (!trimmed) throw new Error("Hub address is empty.");
  const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
  let url: URL;
  try {
    url = new URL(withProto);
  } catch {
    throw new Error("That hub address is not a URL.");
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error("Hub address must be http or https.");
  }
  if (!url.hostname) throw new Error("Hub address is missing a host.");
  return url.origin;
}

export function explainFetchError(error: unknown): string {
  if (error instanceof DOMException && error.name === "TimeoutError") {
    return "Hub did not answer in time. Check that you are on the travel router.";
  }
  if (error instanceof Error && /aborted|timeout/i.test(error.message)) {
    return "Hub did not answer in time. Check that you are on the travel router.";
  }
  const message = error instanceof Error ? error.message : "";
  if (/failed to fetch|networkerror|load failed/i.test(message)) {
    return "Browser could not reach the hub. Cleartext LAN is often blocked from a secure page — use an https address (Tailscale or Caddy) or join the travel router in a context that allows http.";
  }
  if (error instanceof Error && error.message) return error.message;
  return "Hub unreachable.";
}

export function formatWhen(unix: number): string {
  if (!unix) return "—";
  const d = new Date(unix > 1e12 ? unix : unix * 1000);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
    hourCycle: "h23",
  });
}

export function formatTps(tps?: number): string {
  if (tps == null || Number.isNaN(tps)) return "—";
  return tps.toFixed(1);
}

export function sessionToMarkdown(session: SessionDoc): string {
  const lines = [`# ${session.title}`, "", `id: ${session.id}`, `model: ${session.active_model_id}`, ""];
  for (const message of session.messages) {
    lines.push(`## ${message.role}`, "");
    if (message.reasoning) {
      lines.push("<think>", message.reasoning, "</think>", "");
    }
    if (message.tools?.length) {
      for (const tool of message.tools) {
        lines.push(`tool ${tool.name}`, tool.arguments, tool.result ?? "", "");
      }
    }
    lines.push(message.content || "", "");
  }
  return lines.join("\n");
}

export function downloadText(filename: string, text: string, mime = "text/markdown"): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

export function uid(): string {
  return crypto.randomUUID();
}

export function asString(value: unknown): string {
  if (typeof value === "string") return value;
  if (value == null) return "";
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function applySse(message: ChatMessage, event: { type: string; text?: string; id?: string; name?: string; arguments?: unknown; result?: unknown; model?: string }): ChatMessage {
  if (event.type === "content_delta") {
    return { ...message, content: message.content + (event.text ?? "") };
  }
  if (event.type === "reasoning_delta") {
    return { ...message, reasoning: (message.reasoning ?? "") + (event.text ?? "") };
  }
  if (event.type === "tool_start") {
    const card = {
      id: event.id || uid(),
      name: event.name || "tool",
      arguments: asString(event.arguments),
      done: false,
    };
    return { ...message, tools: [...(message.tools ?? []), card] };
  }
  if (event.type === "tool_end") {
    const tools = (message.tools ?? []).map((tool) => {
      const idMatch = event.id && tool.id === event.id;
      const nameMatch = !event.id && !tool.done && tool.name === (event.name || tool.name);
      if (!idMatch && !nameMatch) return tool;
      return { ...tool, done: true, result: asString(event.result) };
    });
    return { ...message, tools };
  }
  if (event.type === "metrics" && event.model) {
    return { ...message, model: event.model };
  }
  return message;
}

export function coerceJob(raw: unknown, index: number): Job | null {
  if (!raw || typeof raw !== "object") return null;
  const row = raw as Record<string, unknown>;
  const id = String(row.id ?? row.job_id ?? index);
  const name = String(row.name ?? row.tool ?? row.kind ?? "job");
  const status = String(row.status ?? row.state ?? "running");
  const detail = row.detail ?? row.message;
  return { id, name, status, detail: detail == null ? undefined : String(detail) };
}

export function splitSentences(text: string): string[] {
  const parts = text
    .replace(/```[\s\S]*?```/g, " ")
    .split(/(?<=[.!?])\s+/)
    .map((part) => part.trim())
    .filter(Boolean);
  const chunks: string[] = [];
  let buf = "";
  for (const part of parts) {
    if ((buf + " " + part).trim().length > 380) {
      if (buf) chunks.push(buf);
      buf = part;
    } else {
      buf = (buf ? `${buf} ` : "") + part;
    }
    if (chunks.length >= 2) break;
  }
  if (buf && chunks.length < 3) chunks.push(buf);
  return chunks.slice(0, 3);
}
