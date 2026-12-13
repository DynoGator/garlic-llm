import { useEffect, useRef, useState } from "react";
import { Mic, Send, Square, Volume2, VolumeX } from "lucide-react";
import { cn } from "@/lib/cn";
import { GarlicError, transcribe } from "@/lib/garlic/client";
import { useGarlic } from "@/lib/garlic/store";
import { runTurn, stopTurn } from "@/lib/garlic/turn";
import type { ChatMessage } from "@/lib/garlic/types";
import { MessageBody } from "@/components/garlic/message-body";
import { ThreadList } from "@/components/garlic/threads";

type SpeechCtor = new () => {
  lang: string;
  start: () => void;
  stop: () => void;
  onresult: ((event: { results: { 0: { 0: { transcript: string } } } }) => void) | null;
  onerror: (() => void) | null;
};

function speechCtor(): SpeechCtor | null {
  if (typeof window === "undefined") return null;
  const host = window as Window & { SpeechRecognition?: SpeechCtor; webkitSpeechRecognition?: SpeechCtor };
  return host.SpeechRecognition ?? host.webkitSpeechRecognition ?? null;
}

export function ChatPanel() {
  const session = useGarlic((state) => state.sessions[state.activeId]);
  const draft = useGarlic((state) => state.draft);
  const setDraft = useGarlic((state) => state.setDraft);
  const busy = useGarlic((state) => state.busy);
  const mode = useGarlic((state) => state.mode);
  const setMode = useGarlic((state) => state.setMode);
  const toolsEnabled = useGarlic((state) => state.toolsEnabled);
  const setToolsEnabled = useGarlic((state) => state.setToolsEnabled);
  const thinkingEnabled = useGarlic((state) => state.thinkingEnabled);
  const setThinkingEnabled = useGarlic((state) => state.setThinkingEnabled);
  const speak = useGarlic((state) => state.speak);
  const setSpeak = useGarlic((state) => state.setSpeak);
  const route = useGarlic((state) => state.route);
  const setRoute = useGarlic((state) => state.setRoute);
  const link = useGarlic((state) => state.link);
  const armed = useGarlic((state) => state.armed);
  const metrics = useGarlic((state) => state.metrics);
  const baseUrl = useGarlic((state) => state.baseUrl);
  const token = useGarlic((state) => state.token);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const [threadsOpen, setThreadsOpen] = useState(false);
  const [micError, setMicError] = useState("");
  const [holding, setHolding] = useState(false);
  const recorder = useRef<{ rec: MediaRecorder; stream: MediaStream; chunks: Blob[] } | null>(null);
  const speech = useRef<InstanceType<SpeechCtor> | null>(null);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    scroller.scrollTop = scroller.scrollHeight;
  }, [session?.messages, session?.messages.at(-1)?.content, busy]);

  async function beginMic() {
    setMicError("");
    if (link === "live") {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : undefined;
        const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
        const chunks: Blob[] = [];
        rec.ondataavailable = (event) => {
          if (event.data.size) chunks.push(event.data);
        };
        rec.start();
        recorder.current = { rec, stream, chunks };
        setHolding(true);
      } catch {
        setMicError("Mic permission blocked.");
      }
      return;
    }
    const Ctor = speechCtor();
    if (!Ctor) {
      setMicError("Push-to-talk needs the hub voice daemon, or a browser speech engine.");
      return;
    }
    const rec = new Ctor();
    rec.lang = "en-US";
    rec.onresult = (event) => {
      const transcript = event.results[0]?.[0]?.transcript ?? "";
      if (transcript) setDraft(transcript);
    };
    rec.onerror = () => setMicError("Speech engine failed.");
    speech.current = rec;
    rec.start();
    setHolding(true);
  }

  async function endMic() {
    setHolding(false);
    const live = recorder.current;
    if (live) {
      recorder.current = null;
      const blob = await new Promise<Blob>((resolve) => {
        live.rec.onstop = () => resolve(new Blob(live.chunks, { type: live.rec.mimeType || "audio/webm" }));
        if (live.rec.state !== "inactive") live.rec.stop();
        else resolve(new Blob(live.chunks, { type: "audio/webm" }));
      });
      live.stream.getTracks().forEach((track) => track.stop());
      try {
        const text = await transcribe(baseUrl, token, blob, "ptt_capture.webm");
        if (text.trim()) await runTurn(text.trim());
        else setMicError("Voice daemon returned an empty transcript.");
      } catch (error) {
        setMicError(error instanceof GarlicError ? error.message : "Transcription failed.");
      }
      return;
    }
    speech.current?.stop();
    speech.current = null;
  }

  const used = metrics?.context_used;
  const budget = metrics?.context_budget;
  const meter = used && budget ? Math.min(100, Math.round((used / budget) * 100)) : 0;

  return (
    <div className="flex w-full flex-col">
      <div className="flex items-center gap-2 border-b border-line px-3 py-2">
        <button
          type="button"
          onClick={() => setThreadsOpen(true)}
          className="min-h-11 rounded-md border border-line px-3 font-mono text-xs tracking-wide text-fg xl:hidden"
        >
          Threads
        </button>
        <p className="min-w-0 flex-1 truncate font-mono text-xs text-muted">
          {session?.title ?? "No thread"} · {session?.source === "hub" ? "HUB" : "PHONE"}
        </p>
        {budget ? (
          <p className="shrink-0 font-mono text-xs tabular-nums text-primary">
            {used}/{budget}
          </p>
        ) : null}
      </div>
      {budget ? (
        <div className="h-1 bg-surface" aria-hidden="true">
          <div className="h-full bg-primary" style={{ width: `${meter}%` }} />
        </div>
      ) : null}
      <div ref={scrollerRef} className="space-y-3 px-3 py-4">
        <figure className="cover-frame overflow-hidden rounded-md border border-line">
          <img
            src="/media/cover.jpg"
            alt="Garlic LLM Fork — carbon steel, garlic, PS4 Pro, NucBox, Hailo-8, GrapheneOS"
            className="h-28 w-full object-cover"
          />
        </figure>
        {(session?.messages ?? []).map((message) => (
          <Bubble key={message.id} message={message} />
        ))}
        {!session?.messages.length ? (
          <p className="text-sm text-muted">Empty thread. Send a turn, or open the field manual.</p>
        ) : null}
        <div />
      </div>
      <div className="sticky bottom-20 z-10 border-t border-line bg-bg px-3 py-3 xl:static">
        <div className="mb-2 flex gap-2 overflow-x-auto">
          <Chip on={mode === "forge_code"} tone="accent" onClick={() => setMode(mode === "forge_code" ? "chat" : "forge_code")}>
            FORGE
          </Chip>
          <Chip on={toolsEnabled} onClick={() => setToolsEnabled(!toolsEnabled)}>
            Tools
          </Chip>
          <Chip on={thinkingEnabled} onClick={() => setThinkingEnabled(!thinkingEnabled)}>
            Think
          </Chip>
          <Chip
            on={route === "grok"}
            tone="accent"
            onClick={() => setRoute(route === "grok" ? "hub" : "grok")}
          >
            {route === "grok" ? "Grok" : "PS4 hub"}
          </Chip>
          <button
            type="button"
            aria-pressed={speak}
            onClick={() => setSpeak(!speak)}
            className={cn(
              "inline-flex size-11 shrink-0 items-center justify-center rounded-full border",
              speak ? "border-primary bg-primary text-bg" : "border-line text-muted",
            )}
          >
            {speak ? <Volume2 className="size-4" /> : <VolumeX className="size-4" />}
            <span className="sr-only">{speak ? "Read replies aloud" : "Replies stay silent"}</span>
          </button>
        </div>
        {route === "grok" && !armed ? (
          <p className="mb-2 font-mono text-xs text-accent">Arm Grok escalation on the Link tab. It spends your xAI quota.</p>
        ) : null}
        {route === "hub" && link !== "live" ? (
          <p className="mb-2 font-mono text-xs text-muted">
            {link === "bench" ? "Hub is dark. This turn stays on the bench unless you switch to Grok." : "Probing the hub."}
          </p>
        ) : null}
        {micError ? <p className="mb-2 font-mono text-xs text-accent">{micError}</p> : null}
        <div className="flex items-end gap-2">
          <button
            type="button"
            aria-pressed={holding}
            onPointerDown={(event) => {
              event.currentTarget.setPointerCapture(event.pointerId);
              void beginMic();
            }}
            onPointerUp={() => void endMic()}
            onPointerCancel={() => void endMic()}
            className={cn(
              "inline-flex size-11 shrink-0 items-center justify-center rounded-md border",
              holding ? "border-accent bg-accent text-bg" : "border-line bg-surface text-fg",
            )}
          >
            <Mic className="size-4" />
            <span className="sr-only">Push to talk</span>
          </button>
          <label className="sr-only" htmlFor="garlic-draft">
            Message
          </label>
          <textarea
            id="garlic-draft"
            value={draft}
            rows={1}
            enterKeyHint="send"
            placeholder={mode === "forge_code" ? "FORGE task, or /forge …" : "Talk to the stack"}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                if (!busy) void runTurn(draft);
              }
            }}
            className="max-h-36 min-h-11 flex-1 resize-none rounded-md border border-line bg-surface px-3 py-2 text-base text-fg outline-none focus:border-primary"
          />
          <button
            type="button"
            onClick={() => (busy ? stopTurn() : void runTurn(draft))}
            disabled={!busy && !draft.trim()}
            className="inline-flex size-11 shrink-0 items-center justify-center rounded-md bg-primary text-bg disabled:opacity-40"
            id="garlic-send"
          >
            {busy ? <Square className="size-4" /> : <Send className="size-4" />}
            <span className="sr-only">{busy ? "Stop" : "Send"}</span>
          </button>
        </div>
      </div>
      {threadsOpen ? (
        <div className="fixed inset-0 z-40 flex flex-col bg-bg">
          <div className="flex items-center justify-between border-b border-line px-3 py-2">
            <h2 className="font-sans text-lg font-semibold">Threads</h2>
            <button type="button" onClick={() => setThreadsOpen(false)} className="min-h-11 px-3 font-mono text-xs text-primary">
              Close
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-3">
            <ThreadList onPick={() => setThreadsOpen(false)} />
          </div>
        </div>
      ) : null}
    </div>
  );
}

function Bubble({ message }: { message: ChatMessage }) {
  const mine = message.role === "user";
  return (
    <article className={cn("max-w-[42rem]", mine ? "ml-auto w-[92%]" : "w-full")}>
      <header className="mb-1 flex items-center gap-2 font-mono text-xs tracking-wide text-muted">
        <span className={mine ? "text-accent" : "text-primary"}>{mine ? "YOU" : message.role === "tool" ? "TOOL" : "STACK"}</span>
        {message.model ? <span className="truncate">{message.model}</span> : null}
        {message.pending ? <span className="text-primary">streaming</span> : null}
      </header>
      <div
        className={cn(
          "rounded-md border px-3 py-2 text-sm",
          mine ? "border-accent/70 bg-surface text-fg" : "border-line bg-surface-2 text-fg",
        )}
      >
        {message.reasoning ? (
          <details className="mb-2">
            <summary className="cursor-pointer font-mono text-xs text-muted">Reasoning</summary>
            <p className="mt-2 whitespace-pre-wrap font-mono text-xs leading-relaxed text-muted">{message.reasoning}</p>
          </details>
        ) : null}
        {message.tools?.map((tool) => (
          <div key={tool.id} className="mb-2 rounded-md border border-line bg-bg p-2 font-mono text-xs">
            <p className="text-primary">
              {tool.name}
              {tool.done ? " · done" : " · running"}
            </p>
            {tool.arguments ? <pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-muted">{tool.arguments}</pre> : null}
            {tool.result ? <pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-fg">{tool.result}</pre> : null}
          </div>
        ))}
        {message.content ? <MessageBody text={message.content} /> : message.pending ? <span className="text-muted">…</span> : null}
      </div>
    </article>
  );
}

function Chip({
  on,
  onClick,
  children,
  tone = "primary",
}: {
  on: boolean;
  onClick: () => void;
  children: string;
  tone?: "primary" | "accent";
}) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      className={cn(
        "min-h-11 shrink-0 rounded-full border px-3 font-mono text-xs tracking-wide",
        on && tone === "accent" && "border-accent bg-accent text-bg",
        on && tone === "primary" && "border-primary bg-primary text-bg",
        !on && "border-line bg-surface text-muted",
      )}
    >
      {children}
    </button>
  );
}
