export type Role = "user" | "assistant" | "tool";

export type ToolCard = {
  id: string;
  name: string;
  arguments: string;
  result?: string;
  done: boolean;
};

export type ChatMessage = {
  id: string;
  role: Role;
  content: string;
  reasoning?: string;
  tools?: ToolCard[];
  model?: string;
  pending?: boolean;
};

export type SessionSource = "phone" | "hub";

export type SessionDoc = {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  active_model_id: string;
  models_used: string[];
  message_count: number;
  messages: ChatMessage[];
  source: SessionSource;
};

export type Ps4State = {
  online: boolean;
  busy?: boolean;
  host?: string;
  port?: number;
  base_url?: string;
  active_model_id?: string;
  standby_models?: string[];
  switching_to?: string | null;
  switch_eta_sec?: number | null;
  context_length?: number;
  max_context_budget?: number;
  tool_calling_mode?: string;
  last_tps?: number;
  last_cached_tokens?: number;
  last_error?: string;
};

export type VoiceState = {
  enabled: boolean;
  online: boolean;
  ready: boolean;
  mode?: string;
  stt_model?: string;
  tts_engines?: Record<string, boolean>;
  default_voice?: string;
  buffer_threshold_pct?: number;
  error?: string | null;
};

export type Bootstrap = {
  ok: boolean;
  hub: {
    name: string;
    version: string;
    api_version: string;
    auth_required: boolean;
    auth_header: string;
  };
  platform: {
    host_arch: string;
    distro: string;
    is_raspberry_pi: boolean;
    voice_backend_mode: string;
    voice_cpu_threads?: number;
    accelerator?: string;
  };
  ps4: Ps4State;
  modes: { id: string; label: string; temperature?: number; top_p?: number }[];
  active_mode?: string;
  voice: VoiceState;
  endpoints?: Record<string, string>;
};

export type ModelRow = {
  id: string;
  object?: string;
  context_length?: number;
  loaded?: boolean;
};

export type ModelsResponse = {
  object: string;
  online: boolean;
  active_model_id?: string;
  switching_to?: string | null;
  standby_models?: string[];
  data: ModelRow[];
};

export type MemoryHit = {
  id: string;
  title: string;
  snippet: string;
  category: string;
  score?: number;
  source: SessionSource;
};

export type Note = {
  id: string;
  text: string;
  category: string;
  tags: string;
  at: number;
};

export type Job = {
  id: string;
  name: string;
  status: string;
  detail?: string;
};

export type Metrics = {
  tps?: number;
  ttft_ms?: number;
  prompt_tokens?: number;
  cached_tokens?: number;
  completion_tokens?: number;
  context_used?: number;
  context_budget?: number;
  model?: string;
  mode?: string;
};

export type SseEvent = {
  type: string;
  text?: string;
  id?: string;
  name?: string;
  arguments?: unknown;
  result?: unknown;
  message?: string;
  mode?: string;
  ps4?: Ps4State;
  used?: number;
  budget?: number;
  context_length?: number;
  model?: string;
  tps?: number;
  ttft_ms?: number;
  chunks?: number;
  prompt_tokens?: number;
  cached_tokens?: number;
  completion_tokens?: number;
  context_used?: number;
  context_budget?: number;
  session?: Partial<SessionDoc>;
};

export type Tab = "chat" | "memory" | "nodes" | "link";
export type ThemeName = "carbon" | "amber" | "crimson" | "ice" | "stealth";
export type ChatRoute = "hub" | "grok";
export type LinkPhase = "unknown" | "probing" | "live" | "bench" | "auth";
export type ChatMode = "chat" | "forge_code";

export const THEMES: { id: ThemeName; label: string }[] = [
  { id: "carbon", label: "Carbon CRT" },
  { id: "amber", label: "Amber phosphor" },
  { id: "crimson", label: "Crimson breach" },
  { id: "ice", label: "Ice cyan" },
  { id: "stealth", label: "Stealth" },
];

export const HUB_PRESETS = [
  { id: "nuc", label: "NucBox G2", url: "http://192.168.8.10:8787" },
  { id: "pi", label: "Pi 5", url: "http://192.168.8.11:8787" },
] as const;
