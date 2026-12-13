import { useEffect, useState } from "react";
import { appPath } from "@/lib/app-fetch";
import { HUB_PRESETS, THEMES } from "@/lib/garlic/types";
import { normalizeBase } from "@/lib/garlic/format";
import { probeHub } from "@/lib/garlic/probe";
import { useGarlic } from "@/lib/garlic/store";
import { cn } from "@/lib/cn";

export function LinkPanel() {
  const baseUrl = useGarlic((state) => state.baseUrl);
  const token = useGarlic((state) => state.token);
  const setBaseUrl = useGarlic((state) => state.setBaseUrl);
  const setToken = useGarlic((state) => state.setToken);
  const link = useGarlic((state) => state.link);
  const lastError = useGarlic((state) => state.lastError);
  const theme = useGarlic((state) => state.theme);
  const setTheme = useGarlic((state) => state.setTheme);
  const armed = useGarlic((state) => state.armed);
  const setArmed = useGarlic((state) => state.setArmed);
  const boot = useGarlic((state) => state.bootstrap);
  const [available, setAvailable] = useState<boolean | null>(null);
  const [localError, setLocalError] = useState("");

  useEffect(() => {
    let cancel = false;
    void fetch(appPath("/api/escalate"))
      .then((response) => response.json())
      .then((body: { available?: boolean }) => {
        if (!cancel) setAvailable(Boolean(body.available));
      })
      .catch(() => {
        if (!cancel) setAvailable(false);
      });
    return () => {
      cancel = true;
    };
  }, []);

  function commitUrl(value: string) {
    try {
      setBaseUrl(normalizeBase(value));
      setLocalError("");
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : "Bad address.");
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col gap-4 overflow-y-auto px-3 py-4">
      <figure className="cover-frame overflow-hidden rounded-md border border-line">
        <img
          src="/media/cover.jpg"
          alt="Garlic LLM Fork cover: cracked carbon steel, glowing garlic, a PS4 Pro, NucBox, Hailo board, and a GrapheneOS phone"
          className="aspect-video w-full object-cover"
        />
        <figcaption className="px-3 py-2 font-mono text-xs tracking-wide text-muted">
          DynoGatorLabs · PS4 Pro · NucBox G2 · Hailo-8 · GrapheneOS
        </figcaption>
      </figure>
      <div>
        <h2 className="font-sans text-xl font-semibold text-balance">On the phone</h2>
        <p className="mt-1 text-sm text-pretty text-muted">
          The travel router has no internet, so this page cannot load there. Install the APK while you still have signal. After that, Garlic LLM Fork opens with no network and talks to the hub on the LAN.
        </p>
        <a
          href="/garlic-llm-fork.apk"
          download="garlic-llm-fork.apk"
          className="mt-3 inline-flex min-h-11 items-center rounded-md bg-primary px-4 font-mono text-sm tracking-wide text-bg"
        >
          Download APK
        </a>
      </div>
      <div className="flex gap-2">
        {HUB_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            onClick={() => {
              setBaseUrl(preset.url);
              setLocalError("");
            }}
            className={cn(
              "min-h-11 flex-1 rounded-md border px-3 font-mono text-xs tracking-wide",
              baseUrl === preset.url ? "border-primary bg-primary text-bg" : "border-line text-fg",
            )}
          >
            {preset.label}
          </button>
        ))}
      </div>
      <label className="flex flex-col gap-1 text-sm" htmlFor="hub-url">
        Hub address
        <input
          id="hub-url"
          value={baseUrl}
          onChange={(event) => setBaseUrl(event.target.value)}
          onBlur={(event) => commitUrl(event.target.value)}
          inputMode="url"
          autoCapitalize="none"
          autoCorrect="off"
          spellCheck={false}
          className="min-h-11 rounded-md border border-line bg-surface px-3 font-mono text-base text-fg outline-none focus:border-primary"
        />
      </label>
      <label className="flex flex-col gap-1 text-sm" htmlFor="hub-token">
        LAN token
        <input
          id="hub-token"
          value={token}
          onChange={(event) => setToken(event.target.value)}
          placeholder={boot?.hub.auth_required ? "Required" : "Leave empty if the hub is open"}
          autoCapitalize="none"
          autoCorrect="off"
          spellCheck={false}
          className="min-h-11 rounded-md border border-line bg-surface px-3 font-mono text-base text-fg outline-none focus:border-primary"
        />
      </label>
      <p className="font-mono text-xs text-muted">
        Stored on this phone only. Do not reuse a high-value token on a shared device.
      </p>
      <button
        type="button"
        onClick={() => void probeHub()}
        className="min-h-11 rounded-md bg-primary px-4 font-mono text-sm tracking-wide text-bg"
      >
        {link === "probing" ? "Probing…" : "Probe hub"}
      </button>
      <p className="font-mono text-xs text-muted" role="status">
        {link === "live" && `Live${boot?.hub.version ? ` · hub ${boot.hub.version}` : ""}`}
        {link === "auth" && "Hub answered. It wants the LAN token."}
        {link === "bench" && (lastError ? "Bench. Hub did not answer." : "Not probed yet. Hit probe on the travel router.")}
        {link === "probing" && "Probing the travel router."}
        {link === "unknown" && "Not probed yet."}
      </p>
      {lastError ? <p className="text-sm text-pretty text-accent">{lastError}</p> : null}
      {localError ? <p className="text-sm text-accent">{localError}</p> : null}
      <section className="rounded-md border border-line bg-surface-2 p-3">
        <h3 className="font-sans text-base font-semibold">Grok escalation</h3>
        <p className="mt-1 text-sm text-pretty text-muted">
          Off-box leg for when the PS4 hub is dark, or when you deliberately leave the Vulkan node. Each send spends your xAI quota.
          This page can be opened by anyone who has the link — leave it disarmed unless this is your phone.
        </p>
        <button
          type="button"
          aria-pressed={armed}
          disabled={available === false}
          onClick={() => setArmed(!armed)}
          className={cn(
            "mt-3 min-h-11 rounded-md border px-4 font-mono text-xs tracking-wide",
            armed ? "border-accent bg-accent text-bg" : "border-line text-fg",
            available === false && "opacity-40",
          )}
        >
          {available === false ? "Escalation unavailable" : armed ? "Armed" : "Arm on this phone"}
        </button>
      </section>
      <section>
        <h3 className="font-sans text-base font-semibold">Phosphor</h3>
        <div className="mt-2 grid grid-cols-2 gap-2">
          {THEMES.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={theme === item.id}
              onClick={() => setTheme(item.id)}
              className={cn(
                "min-h-11 rounded-md border px-3 text-left font-mono text-xs",
                theme === item.id ? "border-primary text-primary" : "border-line text-muted",
              )}
            >
              {item.label}
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
