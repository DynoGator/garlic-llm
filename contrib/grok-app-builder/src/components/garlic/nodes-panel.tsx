import { useEffect, useState } from "react";
import { GarlicError, getModels, resyncPs4, switchModel, getPs4Status } from "@/lib/garlic/client";
import { coerceJob, formatTps } from "@/lib/garlic/format";
import { useGarlic } from "@/lib/garlic/store";
import type { Job } from "@/lib/garlic/types";

export function NodesPanel() {
  const link = useGarlic((state) => state.link);
  const boot = useGarlic((state) => state.bootstrap);
  const baseUrl = useGarlic((state) => state.baseUrl);
  const token = useGarlic((state) => state.token);
  const models = useGarlic((state) => state.models);
  const setModels = useGarlic((state) => state.setModels);
  const jobs = useGarlic((state) => state.jobs);
  const setJobs = useGarlic((state) => state.setJobs);
  const telemetry = useGarlic((state) => state.telemetry);
  const setTelemetry = useGarlic((state) => state.setTelemetry);
  const patchPs4 = useGarlic((state) => state.patchPs4);
  const metrics = useGarlic((state) => state.metrics);
  const [error, setError] = useState("");
  const [pending, setPending] = useState("");

  useEffect(() => {
    if (link !== "live") return;
    let cancel = false;
    void getModels(baseUrl, token)
      .then((body) => {
        if (!cancel) setModels(body.data ?? []);
      })
      .catch((err: unknown) => {
        if (!cancel) setError(err instanceof GarlicError ? err.message : "Model list failed.");
      });
    return () => {
      cancel = true;
    };
  }, [link, baseUrl, token, setModels]);

  useEffect(() => {
    if (link !== "live") {
      setTelemetry("off");
      return;
    }
    const url = new URL("/api/telemetry/stream", baseUrl);
    if (token) url.searchParams.set("token", token);
    const source = new EventSource(url.toString());
    setTelemetry("live");
    source.onmessage = (event) => {
      try {
        const body = JSON.parse(event.data) as { type?: string; jobs?: unknown[]; job?: unknown };
        if (body.type === "init" && Array.isArray(body.jobs)) {
          setJobs(body.jobs.map((job, index) => coerceJob(job, index)).filter((job): job is Job => Boolean(job)));
          return;
        }
        const job = coerceJob(body.job ?? body, 0);
        if (!job) return;
        const current = useGarlic.getState().jobs;
        if (body.type === "job_finished") {
          setJobs(current.map((item) => (item.id === job.id ? { ...item, ...job, status: job.status || "done" } : item)));
          return;
        }
        const exists = current.some((item) => item.id === job.id);
        setJobs(exists ? current.map((item) => (item.id === job.id ? { ...item, ...job } : item)) : [job, ...current].slice(0, 12));
      } catch {
        setTelemetry("dark");
      }
    };
    source.onerror = () => setTelemetry("dark");
    return () => {
      source.close();
      setTelemetry("off");
    };
  }, [link, baseUrl, token, setJobs, setTelemetry]);

  async function onResync() {
    setError("");
    setPending("resync");
    try {
      await resyncPs4(baseUrl, token);
      const status = await getPs4Status(baseUrl, token);
      patchPs4(status);
      const body = await getModels(baseUrl, token);
      setModels(body.data ?? []);
    } catch (err) {
      setError(err instanceof GarlicError ? err.message : "Resync failed.");
    } finally {
      setPending("");
    }
  }

  async function onSwitch(model: string) {
    setError("");
    setPending(model);
    try {
      const result = await switchModel(baseUrl, token, model);
      const eta = (result.retry_after_sec ?? 8) * 1000;
      const started = Date.now();
      while (Date.now() - started < Math.max(eta, 15000) + 60000) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
        const status = await getPs4Status(baseUrl, token);
        patchPs4(status);
        if (status.online && !status.switching_to && status.active_model_id === model) break;
      }
      const body = await getModels(baseUrl, token);
      setModels(body.data ?? []);
    } catch (err) {
      setError(err instanceof GarlicError ? err.message : "Switch failed.");
    } finally {
      setPending("");
    }
  }

  const ps4 = boot?.ps4;
  const voice = boot?.voice;
  const platform = boot?.platform;
  const hailo = (platform?.accelerator ?? "").toLowerCase().includes("hailo");

  return (
    <div className="flex h-full min-h-0 flex-col gap-3 overflow-y-auto px-3 py-4">
      <div>
        <h2 className="font-sans text-xl font-semibold text-balance">Nodes</h2>
        <p className="mt-1 text-sm text-muted">PS4 infers. The hub orchestrates. This phone only calls the hub.</p>
      </div>
      {ps4?.switching_to ? (
        <p className="rounded-md border border-accent bg-surface px-3 py-2 font-mono text-xs text-accent">
          Switching to {ps4.switching_to}
          {ps4.switch_eta_sec ? ` · ~${ps4.switch_eta_sec}s` : ""}
        </p>
      ) : null}
      {error ? <p className="font-mono text-xs text-accent">{error}</p> : null}
      <Node
        kicker="PS4 PRO HOST"
        title={ps4?.active_model_id || "No model"}
        state={link === "live" && ps4?.online ? "online" : "dark"}
        lines={[
          ps4?.host ? `${ps4.host}:${ps4.port ?? 8080}` : "192.168.8.50:8080",
          `ctx ${ps4?.context_length ?? "—"} · budget ${ps4?.max_context_budget ?? metrics?.context_budget ?? "—"}`,
          `${formatTps(ps4?.last_tps ?? metrics?.tps)} tok/s · cached ${ps4?.last_cached_tokens ?? metrics?.cached_tokens ?? "—"}`,
          ps4?.last_error ? ps4.last_error : "Vulkan inference, hot-swappable GGUF",
        ]}
      />
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => void onResync()}
          disabled={link !== "live" || pending === "resync"}
          className="min-h-11 rounded-md border border-line px-3 font-mono text-xs tracking-wide text-fg disabled:opacity-40"
        >
          {pending === "resync" ? "Resyncing" : "Resync PS4"}
        </button>
        {(models.length ? models : (ps4?.standby_models ?? []).map((id) => ({ id, loaded: false }))).map((model) => (
          <button
            key={model.id}
            type="button"
            disabled={link !== "live" || Boolean(pending) || model.loaded || model.id === ps4?.active_model_id}
            onClick={() => void onSwitch(model.id)}
            className="min-h-11 rounded-md border border-primary px-3 font-mono text-xs tracking-wide text-primary disabled:opacity-40"
          >
            {pending === model.id ? "Switching" : model.loaded || model.id === ps4?.active_model_id ? "Loaded" : `Load ${model.id}`}
          </button>
        ))}
      </div>
      <Node
        kicker={platform?.is_raspberry_pi ? "PI 5 HUB" : "NUC BOX G2"}
        title={boot?.hub.version ? `hub ${boot.hub.version}` : "Control plane"}
        state={link === "live" || link === "auth" ? "online" : "dark"}
        lines={[
          baseUrl,
          platform?.distro || "Debian / Pi",
          platform?.host_arch || "arch unknown",
          boot?.hub.auth_required ? "LAN token armed" : "LAN token open",
        ]}
      />
      <Node
        kicker="VOICE"
        title={voice?.stt_model || "Neural voice"}
        state={voice?.online ? "online" : "dark"}
        lines={[
          voice?.enabled ? `mode ${voice.mode ?? "local"}` : "voice backend off",
          voice?.default_voice || "piper:auto_bilingual",
          `buffer ${voice?.buffer_threshold_pct ?? 75}%`,
          voice?.tts_engines
            ? Object.entries(voice.tts_engines)
                .filter(([, on]) => on)
                .map(([name]) => name)
                .join(" · ") || "no engines"
            : "Piper · Kokoro · Chatterbox via hub proxy",
        ]}
      />
      <Node
        kicker="HAILO-8"
        title={hailo ? platform?.accelerator || "Hailo" : "Not in path"}
        state={hailo ? "online" : "dark"}
        lines={[
          platform?.accelerator || "cpu-only",
          platform?.voice_cpu_threads ? `${platform.voice_cpu_threads} voice threads` : "Accelerator reported by the hub",
          "Phone does not drive the Hailo directly",
        ]}
      />
      <Node
        kicker="GRAPHENEOS"
        title="This handset"
        state="online"
        lines={[
          link === "live" ? "Talking to the hub" : link === "auth" ? "Hub wants the token" : "Bench — hub not in range",
          "Chat, RAG, sessions, PTT, telemetry",
          `telemetry ${telemetry}`,
        ]}
      />
      <section className="rounded-md border border-line bg-surface p-3">
        <h3 className="font-mono text-xs tracking-wide text-primary">TOOL JOBS</h3>
        {jobs.length === 0 ? <p className="mt-2 text-sm text-muted">No live jobs.</p> : null}
        <ul className="mt-2 flex flex-col gap-2">
          {jobs.map((job) => (
            <li key={job.id} className="font-mono text-xs text-fg">
              <span className="text-primary">{job.status}</span> · {job.name}
              {job.detail ? <span className="block text-muted">{job.detail}</span> : null}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

function Node({
  kicker,
  title,
  state,
  lines,
}: {
  kicker: string;
  title: string;
  state: "online" | "dark";
  lines: string[];
}) {
  return (
    <article className="rounded-md border border-line bg-surface-2 p-3">
      <div className="flex items-center justify-between gap-3">
        <p className="font-mono text-xs tracking-wide text-muted">{kicker}</p>
        <p className={state === "online" ? "font-mono text-xs text-primary" : "font-mono text-xs text-accent"}>
          {state === "online" ? "ONLINE" : "DARK"}
        </p>
      </div>
      <h3 className="mt-1 font-sans text-lg font-semibold text-balance">{title}</h3>
      <ul className="mt-2 space-y-1 font-mono text-xs text-muted">
        {lines.filter(Boolean).map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </article>
  );
}
