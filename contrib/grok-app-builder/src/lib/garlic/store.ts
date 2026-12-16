import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { makeThreadId } from "@/lib/garlic/format";
import type {
  Bootstrap,
  ChatMessage,
  ChatMode,
  ChatRoute,
  Job,
  LinkPhase,
  MemoryHit,
  Metrics,
  ModelRow,
  Note,
  SessionDoc,
  Tab,
  ThemeName,
} from "@/lib/garlic/types";

const SEED_ID = "2026-DEC-11-05:07_FIELD_MANUAL";
const SEED_AT = 1765440420;

function seedSession(): SessionDoc {
  return {
    id: SEED_ID,
    title: "FIELD MANUAL",
    created_at: SEED_AT,
    updated_at: SEED_AT,
    active_model_id: "bench",
    models_used: ["bench"],
    message_count: 1,
    source: "phone",
    messages: [
      {
        id: "seed-assistant",
        role: "assistant",
        model: "bench",
        content:
          "Control surface online.\n\nPS4 Pro runs the model. The NucBox or Pi 5 is the hub on port 8787. This phone only talks to the hub — chat, RAG, sessions, voice, telemetry.\n\nLink the travel router to go live. Until the hub answers, you are on the bench. Field notes stay on the phone.",
      },
    ],
  };
}

const seedNotes: Note[] = [
  {
    id: "note-ps4",
    text: "PS4 Pro Garlic LLM at 192.168.8.50:8080. Phone reaches it only through the hub.",
    category: "field",
    tags: "ps4,inference",
    at: SEED_AT * 1000,
  },
  {
    id: "note-hub",
    text: "NucBox is the only hub: http://192.168.8.10:8787. Pi 5 is Picto-Sight at http://192.168.8.186:8765. Pixel 9 Pro DSLV telemetry is http://192.168.8.179:8777/telemetry. Travel router is http://192.168.8.1. Auth header X-Garlic-Token.",
    category: "field",
    tags: "hub,lan",
    at: SEED_AT * 1000,
  },
  {
    id: "note-voice",
    text: "Voice proxy: STT Parakeet INT8, TTS Piper / Kokoro / Chatterbox. Hold mic for push-to-talk.",
    category: "field",
    tags: "voice",
    at: SEED_AT * 1000,
  },
];

type Persisted = {
  baseUrl: string;
  token: string;
  theme: ThemeName;
  armed: boolean;
  mode: ChatMode;
  route: ChatRoute;
  toolsEnabled: boolean;
  thinkingEnabled: boolean;
  speak: boolean;
  sessions: Record<string, SessionDoc>;
  order: string[];
  activeId: string;
  notes: Note[];
};

type GarlicState = Persisted & {
  hydrated: boolean;
  tab: Tab;
  link: LinkPhase;
  lastError: string;
  bootstrap: Bootstrap | null;
  models: ModelRow[];
  metrics: Metrics | null;
  jobs: Job[];
  telemetry: "off" | "live" | "dark";
  hits: MemoryHit[];
  searching: boolean;
  draft: string;
  busy: boolean;
  setHydrated: (value: boolean) => void;
  setTab: (tab: Tab) => void;
  setDraft: (draft: string) => void;
  setBaseUrl: (baseUrl: string) => void;
  setToken: (token: string) => void;
  setTheme: (theme: ThemeName) => void;
  setArmed: (armed: boolean) => void;
  setMode: (mode: ChatMode) => void;
  setRoute: (route: ChatRoute) => void;
  setToolsEnabled: (value: boolean) => void;
  setThinkingEnabled: (value: boolean) => void;
  setSpeak: (value: boolean) => void;
  setLink: (link: LinkPhase, lastError?: string) => void;
  setBootstrap: (bootstrap: Bootstrap | null) => void;
  patchPs4: (ps4: Bootstrap["ps4"]) => void;
  setModels: (models: ModelRow[]) => void;
  setMetrics: (metrics: Metrics | null) => void;
  setJobs: (jobs: Job[]) => void;
  setTelemetry: (telemetry: "off" | "live" | "dark") => void;
  setHits: (hits: MemoryHit[]) => void;
  setSearching: (searching: boolean) => void;
  setBusy: (busy: boolean) => void;
  addNote: (note: Note) => void;
  ensureSession: () => string;
  newSession: () => string;
  setActive: (id: string) => void;
  updateMessage: (sessionId: string, messageId: string, recipe: (message: ChatMessage) => ChatMessage) => void;
  appendMessage: (sessionId: string, message: ChatMessage) => void;
  adoptSession: (localId: string, saved: Partial<SessionDoc>) => void;
  replaceSession: (session: SessionDoc) => void;
  upsertSummaries: (sessions: SessionDoc[]) => void;
  renameLocal: (id: string, title: string) => void;
  removeLocal: (id: string) => void;
};

const memoryStorage = {
  getItem: (name: string) => (typeof window === "undefined" ? null : window.localStorage.getItem(name)),
  setItem: (name: string, value: string) => {
    if (typeof window !== "undefined") window.localStorage.setItem(name, value);
  },
  removeItem: (name: string) => {
    if (typeof window !== "undefined") window.localStorage.removeItem(name);
  },
};

const seed = seedSession();

export const useGarlic = create<GarlicState>()(
  persist(
    (set, get) => ({
      baseUrl: "http://192.168.8.10:8787",
      token: "",
      theme: "carbon",
      armed: false,
      mode: "chat",
      route: "hub",
      toolsEnabled: true,
      thinkingEnabled: true,
      speak: false,
      sessions: { [seed.id]: seed },
      order: [seed.id],
      activeId: seed.id,
      notes: seedNotes,
      hydrated: false,
      tab: "chat",
      link: "bench",
      lastError: "",
      bootstrap: null,
      models: [],
      metrics: null,
      jobs: [],
      telemetry: "off",
      hits: [],
      searching: false,
      draft: "",
      busy: false,
      setHydrated: (hydrated) => set({ hydrated }),
      setTab: (tab) => set({ tab }),
      setDraft: (draft) => set({ draft }),
      setBaseUrl: (baseUrl) => set({ baseUrl }),
      setToken: (token) => set({ token }),
      setTheme: (theme) => set({ theme }),
      setArmed: (armed) => set({ armed, route: armed ? get().route : "hub" }),
      setMode: (mode) => set({ mode }),
      setRoute: (route) => set({ route }),
      setToolsEnabled: (toolsEnabled) => set({ toolsEnabled }),
      setThinkingEnabled: (thinkingEnabled) => set({ thinkingEnabled }),
      setSpeak: (speak) => set({ speak }),
      setLink: (link, lastError = "") => set({ link, lastError }),
      setBootstrap: (bootstrap) => set({ bootstrap }),
      patchPs4: (ps4) =>
        set((state) => (state.bootstrap ? { bootstrap: { ...state.bootstrap, ps4 } } : state)),
      setModels: (models) => set({ models }),
      setMetrics: (metrics) => set({ metrics }),
      setJobs: (jobs) => set({ jobs }),
      setTelemetry: (telemetry) => set({ telemetry }),
      setHits: (hits) => set({ hits }),
      setSearching: (searching) => set({ searching }),
      setBusy: (busy) => set({ busy }),
      addNote: (note) => set((state) => ({ notes: [note, ...state.notes].slice(0, 80) })),
      ensureSession: () => {
        const state = get();
        if (state.sessions[state.activeId]) return state.activeId;
        return get().newSession();
      },
      newSession: () => {
        const id = makeThreadId("NEW PHONE THREAD");
        const now = Date.now() / 1000;
        const doc: SessionDoc = {
          id,
          title: "NEW PHONE THREAD",
          created_at: now,
          updated_at: now,
          active_model_id: "bench",
          models_used: [],
          message_count: 0,
          messages: [],
          source: "phone",
        };
        set((state) => ({
          sessions: { ...state.sessions, [id]: doc },
          order: [id, ...state.order.filter((item) => item !== id)].slice(0, 24),
          activeId: id,
          tab: "chat",
        }));
        return id;
      },
      setActive: (id) => set({ activeId: id, tab: "chat" }),
      updateMessage: (sessionId, messageId, recipe) =>
        set((state) => {
          const session = state.sessions[sessionId];
          if (!session) return state;
          const messages = session.messages.map((message) => (message.id === messageId ? recipe(message) : message));
          return {
            sessions: {
              ...state.sessions,
              [sessionId]: { ...session, messages, updated_at: Date.now() / 1000, message_count: messages.length },
            },
          };
        }),
      appendMessage: (sessionId, message) =>
        set((state) => {
          const session = state.sessions[sessionId];
          if (!session) return state;
          const messages = [...session.messages, message];
          const title =
            session.title === "NEW PHONE THREAD" && message.role === "user"
              ? message.content.replace(/\s+/g, " ").trim().slice(0, 48) || session.title
              : session.title;
          return {
            sessions: {
              ...state.sessions,
              [sessionId]: {
                ...session,
                title,
                messages,
                updated_at: Date.now() / 1000,
                message_count: messages.length,
              },
            },
          };
        }),
      adoptSession: (localId, saved) =>
        set((state) => {
          const current = state.sessions[localId];
          if (!current || !saved.id) return state;
          const nextId = saved.id;
          const next: SessionDoc = {
            ...current,
            id: nextId,
            title: saved.title || current.title,
            created_at: saved.created_at || current.created_at,
            updated_at: saved.updated_at || Date.now() / 1000,
            active_model_id: saved.active_model_id || current.active_model_id,
            models_used: saved.models_used?.length ? saved.models_used : current.models_used,
            source: "hub",
            message_count: saved.message_count || current.messages.length,
          };
          const sessions = { ...state.sessions };
          delete sessions[localId];
          sessions[nextId] = next;
          const order = [nextId, ...state.order.filter((id) => id !== localId && id !== nextId)];
          return { sessions, order, activeId: state.activeId === localId ? nextId : state.activeId };
        }),
      replaceSession: (session) =>
        set((state) => ({
          sessions: { ...state.sessions, [session.id]: session },
          order: [session.id, ...state.order.filter((id) => id !== session.id)].slice(0, 24),
        })),
      upsertSummaries: (incoming) =>
        set((state) => {
          const sessions = { ...state.sessions };
          for (const summary of incoming) {
            const prev = sessions[summary.id];
            sessions[summary.id] = {
              ...(prev ?? summary),
              ...summary,
              messages: prev?.messages?.length ? prev.messages : summary.messages,
              source: "hub",
            };
          }
          const incomingIds = incoming.map((session) => session.id);
          const phoneIds = state.order.filter((id) => sessions[id]?.source !== "hub" && !incomingIds.includes(id));
          return { sessions, order: [...incomingIds, ...phoneIds].slice(0, 24) };
        }),
      renameLocal: (id, title) =>
        set((state) => {
          const session = state.sessions[id];
          if (!session) return state;
          return { sessions: { ...state.sessions, [id]: { ...session, title } } };
        }),
      removeLocal: (id) =>
        set((state) => {
          const sessions = { ...state.sessions };
          delete sessions[id];
          const order = state.order.filter((item) => item !== id);
          const activeId = state.activeId === id ? (order[0] ?? state.activeId) : state.activeId;
          return { sessions, order, activeId: sessions[activeId] ? activeId : order[0] ?? "" };
        }),
    }),
    {
      name: "garlic-llm-fork",
      storage: createJSONStorage(() => memoryStorage),
      skipHydration: true,
      partialize: (state) => ({
        baseUrl: state.baseUrl,
        token: state.token,
        theme: state.theme,
        armed: state.armed,
        mode: state.mode,
        route: state.route,
        toolsEnabled: state.toolsEnabled,
        thinkingEnabled: state.thinkingEnabled,
        speak: state.speak,
        sessions: trimSessions(state.sessions),
        order: state.order.slice(0, 20),
        activeId: state.activeId,
        notes: state.notes.slice(0, 80),
      }),
    },
  ),
);

function trimSessions(sessions: Record<string, SessionDoc>): Record<string, SessionDoc> {
  const entries = Object.entries(sessions).slice(0, 20);
  return Object.fromEntries(
    entries.map(([id, session]) => [
      id,
      {
        ...session,
        messages: session.messages.slice(-40).map((message) => ({
          ...message,
          content: message.content.slice(0, 8000),
          reasoning: message.reasoning?.slice(0, 4000),
        })),
      },
    ]),
  );
}

export function activeSession(): SessionDoc | undefined {
  const state = useGarlic.getState();
  return state.sessions[state.activeId];
}
