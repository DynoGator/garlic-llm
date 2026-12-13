import { createFileRoute } from "@tanstack/react-router";

type WireMessage = { role: "user" | "assistant"; content: string };

function sse(payload: unknown): string {
  return `data: ${JSON.stringify(payload)}\n\n`;
}

function sanitize(input: unknown): { messages: WireMessage[]; mode: "chat" | "forge_code" } | null {
  if (!input || typeof input !== "object") return null;
  const body = input as { messages?: unknown; mode?: unknown };
  if (!Array.isArray(body.messages) || body.messages.length === 0 || body.messages.length > 16) return null;
  const messages: WireMessage[] = [];
  for (const item of body.messages) {
    if (!item || typeof item !== "object") return null;
    const row = item as { role?: unknown; content?: unknown };
    if (row.role !== "user" && row.role !== "assistant") return null;
    if (typeof row.content !== "string" || !row.content.trim() || row.content.length > 6000) return null;
    messages.push({ role: row.role, content: row.content });
  }
  const mode = body.mode === "forge_code" ? "forge_code" : "chat";
  return { messages, mode };
}

export const Route = createFileRoute("/api/escalate")({
  server: {
    handlers: {
      GET: async () => Response.json({ available: Boolean(process.env.XAI_API_KEY) }),
      POST: async ({ request }) => {
        const apiKey = process.env.XAI_API_KEY;
        let parsed: ReturnType<typeof sanitize> = null;
        try {
          parsed = sanitize(await request.json());
        } catch {
          parsed = null;
        }
        if (!parsed) {
          return Response.json({ error: "Send a short conversation to escalate." }, { status: 400 });
        }
        const payload = parsed;
        const encoder = new TextEncoder();
        const stream = new ReadableStream({
          async start(controller) {
            const send = (payload: unknown) => controller.enqueue(encoder.encode(sse(payload)));
            try {
              if (!apiKey) {
                send({ type: "error", message: "Grok escalation is not available in this environment." });
                send({ type: "done" });
                return;
              }
              const forge = payload.mode === "forge_code";
              send({
                type: "ps4_status",
                mode: payload.mode,
                ps4: { online: false, active_model_id: "grok-4.5" },
              });
              const response = await fetch("https://api.x.ai/v1/chat/completions", {
                method: "POST",
                headers: {
                  "Content-Type": "application/json",
                  Authorization: `Bearer ${apiKey}`,
                },
                body: JSON.stringify({
                  model: "grok-4.5",
                  stream: true,
                  max_tokens: 500,
                  temperature: forge ? 0.15 : 0.6,
                  messages: [
                    {
                      role: "system",
                      content: forge
                        ? "You are the Grok escalation leg of Garlic LLM Fork (DynoGatorLabs). The phone is not on the PS4 hub. FORGE-CODE: reply with code and almost no prose. Do not claim you executed tools on the user's NucBox or PS4."
                        : "You are the Grok escalation leg of Garlic LLM Fork (DynoGatorLabs). The phone could not use the PS4 Pro hub, so this turn is Grok, not the local 27B. Be direct and technical. Do not claim you are the PS4 or that you touched the user's LAN.",
                    },
                    ...payload.messages,
                  ],
                }),
              });
              if (!response.ok || !response.body) {
                send({ type: "error", message: `Grok escalation returned ${response.status}.` });
                send({ type: "done" });
                return;
              }
              const reader = response.body.getReader();
              const decoder = new TextDecoder();
              let buffer = "";
              let chunks = 0;
              while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop() ?? "";
                for (const line of lines) {
                  const trimmed = line.trim();
                  if (!trimmed.startsWith("data:")) continue;
                  const payload = trimmed.slice(5).trim();
                  if (!payload || payload === "[DONE]") continue;
                  try {
                    const json = JSON.parse(payload) as {
                      choices?: { delta?: { content?: string } }[];
                    };
                    const text = json.choices?.[0]?.delta?.content;
                    if (text) {
                      chunks += 1;
                      send({ type: "content_delta", text });
                    }
                  } catch {
                    // ignore partial frames
                  }
                }
              }
              send({
                type: "metrics",
                mode: payload.mode,
                model: "grok-4.5",
                chunks,
                tps: 0,
                context_budget: 500,
              });
              send({ type: "done" });
            } catch (error) {
              const message = error instanceof Error ? error.message : "Escalation failed.";
              send({ type: "error", message });
              send({ type: "done" });
            } finally {
              controller.close();
            }
          },
        });
        return new Response(stream, {
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
          },
        });
      },
    },
  },
});
