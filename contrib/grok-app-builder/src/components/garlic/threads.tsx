import { Plus } from "lucide-react";
import { cn } from "@/lib/cn";
import { formatWhen } from "@/lib/garlic/format";
import { useGarlic } from "@/lib/garlic/store";

export function ThreadList({ onPick }: { onPick?: () => void }) {
  const order = useGarlic((state) => state.order);
  const sessions = useGarlic((state) => state.sessions);
  const activeId = useGarlic((state) => state.activeId);
  const setActive = useGarlic((state) => state.setActive);
  const newSession = useGarlic((state) => state.newSession);

  return (
    <div className="flex min-h-0 flex-col gap-2">
      <button
        type="button"
        onClick={() => {
          newSession();
          onPick?.();
        }}
        className="inline-flex min-h-11 items-center justify-center gap-2 rounded-md border border-line bg-surface px-3 font-mono text-xs tracking-wide text-fg"
      >
        <Plus className="size-4" aria-hidden="true" />
        New thread
      </button>
      <ul className="flex flex-col gap-1 overflow-y-auto">
        {order.map((id) => {
          const session = sessions[id];
          if (!session) return null;
          const on = id === activeId;
          return (
            <li key={id}>
              <button
                type="button"
                onClick={() => {
                  setActive(id);
                  onPick?.();
                }}
                className={cn(
                  "flex w-full min-h-11 flex-col items-start rounded-md border px-3 py-2 text-left",
                  on ? "border-primary bg-surface-2 text-fg" : "border-transparent text-muted hover:border-line hover:bg-surface",
                )}
              >
                <span className="line-clamp-1 font-sans text-sm font-semibold text-fg">{session.title}</span>
                <span className="font-mono text-xs" suppressHydrationWarning>
                  {session.source === "hub" ? "HUB" : "PHONE"} · {formatWhen(session.updated_at)} · {session.message_count}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
