import { useEffect } from "react";
import { Cpu, Library, MessageSquare, Radio } from "lucide-react";
import { cn } from "@/lib/cn";
import { GarlicError, getPs4Status } from "@/lib/garlic/client";
import { formatTps } from "@/lib/garlic/format";
import { useGarlic } from "@/lib/garlic/store";
import type { LinkPhase, Tab } from "@/lib/garlic/types";
import { ChatPanel } from "@/components/garlic/chat-panel";
import { LinkPanel } from "@/components/garlic/link-panel";
import { MemoryPanel } from "@/components/garlic/memory-panel";
import { NodesPanel } from "@/components/garlic/nodes-panel";
import { ThreadList } from "@/components/garlic/threads";

const TABS: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "memory", label: "Memory", icon: Library },
  { id: "nodes", label: "Nodes", icon: Cpu },
  { id: "link", label: "Link", icon: Radio },
];

const PHASE: Record<LinkPhase, string> = {
  unknown: "LINKING",
  probing: "PROBING",
  live: "LIVE",
  bench: "BENCH",
  auth: "TOKEN",
};

export function Shell() {
  const tab = useGarlic((state) => state.tab);
  const setTab = useGarlic((state) => state.setTab);
  const link = useGarlic((state) => state.link);
  const theme = useGarlic((state) => state.theme);
  const baseUrl = useGarlic((state) => state.baseUrl);
  const token = useGarlic((state) => state.token);
  const boot = useGarlic((state) => state.bootstrap);
  const metrics = useGarlic((state) => state.metrics);
  const setLink = useGarlic((state) => state.setLink);
  const patchPs4 = useGarlic((state) => state.patchPs4);

  useEffect(() => {
    void (async () => {
      await useGarlic.persist.rehydrate();
      const state = useGarlic.getState();
      state.setHydrated(true);
      if (state.link === "unknown") state.setLink("bench", "");
    })();
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    if (link !== "live") return;
    const timer = window.setInterval(() => {
      void getPs4Status(baseUrl, token)
        .then((ps4) => patchPs4(ps4))
        .catch((error: unknown) => {
          if (error instanceof GarlicError && error.status === 401) {
            setLink("auth", error.message);
          }
        });
    }, 12000);
    return () => window.clearInterval(timer);
  }, [link, baseUrl, token, patchPs4, setLink]);

  const model = boot?.ps4.active_model_id || (link === "live" ? "model unknown" : "bench");
  const tps = formatTps(metrics?.tps ?? boot?.ps4.last_tps);

  return (
    <div className="carbon-app flex w-full flex-col xl:grid xl:min-h-dvh xl:grid-cols-[17rem_minmax(0,1fr)]">
      <aside className="hidden min-h-0 flex-col gap-4 border-r border-line p-4 xl:flex">
        <Brand link={link} />
        <p className="font-mono text-xs text-muted">
          {model}
          <span className="text-primary"> · {tps} tok/s</span>
        </p>
        <ThreadList />
      </aside>
      <section className="relative flex w-full min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-line bg-bg px-3 py-2">
          <div className="seal xl:hidden" aria-hidden="true">
            <img src="/media/cover.jpg" alt="" />
          </div>
          <div className="min-w-0 flex-1">
            <h1 className="truncate font-sans text-lg font-semibold leading-none tracking-wide">Garlic LLM Fork</h1>
            <p className="mt-1 truncate font-mono text-xs text-muted">DynoGatorLabs · {model}</p>
          </div>
          <p
            className={cn(
              "rounded-full border px-2 py-1 font-mono text-xs tracking-wide",
              link === "live" && "border-primary text-primary",
              link === "auth" && "border-accent text-accent",
              link !== "live" && link !== "auth" && "border-line text-muted",
            )}
          >
            {PHASE[link]}
          </p>
        </header>
        <div className="relative min-h-0 flex-1">
          {tab === "chat" ? <ChatPanel /> : null}
          {tab === "memory" ? <MemoryPanel /> : null}
          {tab === "nodes" ? <NodesPanel /> : null}
          {tab === "link" ? <LinkPanel /> : null}
        </div>
        <nav
          className="dock sticky bottom-0 z-20 grid grid-cols-4 border-t border-line bg-bg xl:hidden"
          aria-label="Sections"
        >
          {TABS.map((item) => {
            const Icon = item.icon;
            const on = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={on ? "page" : undefined}
                onClick={() => setTab(item.id)}
                className={cn(
                  "flex min-h-14 flex-col items-center justify-center gap-1 font-mono text-xs",
                  on ? "text-primary" : "text-muted",
                )}
              >
                <Icon className="size-5" aria-hidden="true" />
                {item.label}
              </button>
            );
          })}
        </nav>
        <nav className="hidden gap-2 border-t border-line bg-bg px-4 py-2 xl:flex" aria-label="Sections">
          {TABS.filter((item) => item.id !== "chat").map((item) => (
            <button
              key={item.id}
              type="button"
              aria-current={tab === item.id ? "page" : undefined}
              onClick={() => setTab(item.id)}
              className={cn(
                "min-h-11 rounded-md border px-3 font-mono text-xs tracking-wide",
                tab === item.id ? "border-primary text-primary" : "border-line text-muted",
              )}
            >
              {item.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setTab("chat")}
            className={cn(
              "min-h-11 rounded-md border px-3 font-mono text-xs tracking-wide",
              tab === "chat" ? "border-primary text-primary" : "border-line text-muted",
            )}
          >
            Chat
          </button>
        </nav>
      </section>
    </div>
  );
}

function Brand({ link }: { link: LinkPhase }) {
  return (
    <div className="flex items-center gap-3">
      <div className="seal" aria-hidden="true">
        <img src="/media/cover.jpg" alt="" />
      </div>
      <div>
        <p className="font-sans text-lg font-semibold leading-none">Garlic LLM Fork</p>
        <p className="mt-1 font-mono text-xs text-primary">{PHASE[link]}</p>
      </div>
    </div>
  );
}
