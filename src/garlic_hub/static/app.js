/* ==========================================================================
   Garlic LLM Control Plane — Frontend Application Controller (Zero External Deps)
   Model-agnostic PS4 Pro streaming, Carbon CRT theme engine, colon-safe strict
   session autosave, live /proc telemetry HUD, RAG, research, web & AGY bridges.
   ========================================================================== */
(() => {
  "use strict";

  const THEME_PRESETS = {
    "carbon-crt-green": {
      label: "Carbon CRT Green (Default)",
      bg_canvas: "#000000",
      crt_text: "#33FF33",
      crt_muted: "#00CC44",
      selection_red: "#FF1E2D",
      accent_border: "#19AA44",
    },
    "amber-phosphor": {
      label: "Amber Phosphor",
      bg_canvas: "#000000",
      crt_text: "#FFB000",
      crt_muted: "#CC8400",
      selection_red: "#FF1E2D",
      accent_border: "#AA7000",
    },
    "crimson-breach": {
      label: "Crimson Breach",
      bg_canvas: "#000000",
      crt_text: "#FF3344",
      crt_muted: "#CC1F2F",
      selection_red: "#33FF33",
      accent_border: "#AA1C28",
    },
    "ice-cyan-netrunner": {
      label: "Ice Cyan Netrunner",
      bg_canvas: "#000000",
      crt_text: "#00F0FF",
      crt_muted: "#00A8B8",
      selection_red: "#FF1E2D",
      accent_border: "#118899",
    },
    "high-contrast-stealth": {
      label: "High-Contrast Stealth",
      bg_canvas: "#000000",
      crt_text: "#E6FFE6",
      crt_muted: "#82C882",
      selection_red: "#FF1E2D",
      accent_border: "#2E7D42",
    },
  };

  const DEFAULT_PREFS = {
    preset: "carbon-crt-green",
    bg_canvas: "#000000",
    crt_text: "#33FF33",
    crt_muted: "#00CC44",
    selection_red: "#FF1E2D",
    accent_border: "#19AA44",
    panel_alpha: 0.72,
    panel_blur: 8,
    font_scale: 1.0,
    carbon_texture: true,
    crt_scanlines: true,
    phosphor_glow: true,
    selection_bg_tint: false,
    compact_density: false,
    low_resource_mode: false,
    telemetry_enabled: true,
    tts_voice: "edge:en-US-AndrewMultilingualNeural",
    net_tts_enabled: true,
    net_tts_voice: "edge:en-US-AndrewMultilingualNeural",
    tts_buffer_pct: 75,
    ptt_auto_send: false,
    chat_mode: "chat",
  };

  const TTS_STORAGE_KEY = "garlic_tts_queue_state";
  const VOICE_STORAGE_KEY = "garlic_tts_voice";
  const NET_TTS_STORAGE_KEY = "garlic_net_tts_enabled";
  const NET_VOICE_STORAGE_KEY = "garlic_net_tts_voice";

  const state = {
    prefs: { ...DEFAULT_PREFS },
    ps4: null,
    activeThreadId: null,
    activeTitle: null,
    messages: [],
    sessions: [],
    chatAbortController: null,
    telemetryEnabled: true,
    telemetrySource: null,
    authPromptOpen: false,
    telemetryJobs: [],
    openLogJobs: new Set(),
    elapsedTimer: null,
    savePrefsTimer: null,
    voiceCatalog: [],
    ptt: {
      wantRecording: false,
      starting: false,
      recording: false,
      transcribing: false,
      mediaRecorder: null,
      mediaStream: null,
      chunks: [],
      triggerSource: null,
      pointerDownAt: 0,
      mimeType: "",
    },
    tts: {
      runId: 0,
      status: "IDLE", // IDLE | BUFFERING | PLAYING | PAUSED | ERROR
      messageId: null,
      chunks: [],
      currentIndex: 0,
      startIndex: 0,
      voice: "edge:en-US-AndrewMultilingualNeural",
      bufferRatio: 0.75,
      bufferPctTarget: 75,
      bufferedPct: 0,
      bufferedCount: 0,
      forcePlayNow: false,
      audioBlobs: new Map(),
      activeAudio: null,
      activeObjectUrl: null,
      prefetchAbort: null,
      selectionPayload: null,
      wakeGate: null,
      isLiveStreaming: false,
      lastComputeNode: null,
      lastVoiceEngine: null,
      lastSynthesisMs: null,
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function toast(msg) {
    const stack = $("#toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = "toast-item";
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // LAN AUTH TOKEN (client-side credential; hub value lives in config.toml)
  // =========================================================================
  const AUTH_TOKEN_KEY = "garlic_hub_token";

  function hubToken() {
    try {
      return (localStorage.getItem(AUTH_TOKEN_KEY) || "").trim();
    } catch (_e) {
      return "";
    }
  }

  function authHeaders(extra = {}) {
    const t = hubToken();
    return t ? { ...extra, "X-Garlic-Token": t } : extra;
  }

  function authedUrl(url) {
    const t = hubToken();
    return t ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(t)}` : url;
  }

  function promptForHubToken() {
    if (state.authPromptOpen) return Promise.resolve(false);
    state.authPromptOpen = true;
    openModal(
      "LAN Auth Token Required",
      `<p style="margin:0 0 10px 0;">This Garlic hub requires its shared LAN auth token
       (set on the host with <code>bash scripts/configure.sh --auth-token &lt;TOKEN&gt;</code>).
       Enter it below; it is stored only in this browser and sent as the
       <code>X-Garlic-Token</code> header.</p>
       <input type="password" id="modal-hub-token" class="crt-input" style="width:100%;" placeholder="LAN auth token" autocomplete="off" />
       <div class="inline-row" style="margin-top:10px; justify-content:flex-end; gap:8px;">
         <button type="button" class="crt-btn small" id="modal-hub-token-later">Later</button>
         <button type="button" class="crt-btn small primary" id="modal-hub-token-save">Save &amp; Reload</button>
       </div>`
    );
    return new Promise((resolve) => {
      const finish = (saved) => {
        state.authPromptOpen = false;
        closeModal();
        resolve(saved);
        if (saved) {
          toast("Token saved. Reloading...");
          setTimeout(() => location.reload(), 600);
        }
      };
      const save = () => {
        const v = ($("#modal-hub-token")?.value || "").trim();
        if (!v) {
          toast("Enter the token, or press Later.");
          return;
        }
        try {
          localStorage.setItem(AUTH_TOKEN_KEY, v);
        } catch (_e) {
          toast("localStorage unavailable; token not persisted.");
        }
        syncHubTokenControls();
        finish(true);
      };
      $("#modal-hub-token-save")?.addEventListener("click", save);
      $("#modal-hub-token")?.addEventListener("keydown", (e) => {
        if (e.key === "Enter") save();
      });
      $("#modal-hub-token-later")?.addEventListener("click", () => finish(false));
    });
  }

  function syncHubTokenControls() {
    const inp = $("#inp-hub-token");
    if (inp) inp.value = hubToken();
  }

  function renderFormattedText(raw) {
    // Safe lightweight code-fence & inline-code formatter
    const escaped = escapeHtml(raw);
    const withBlocks = escaped.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_m, _lang, code) => {
      return `<pre><code>${code}</code></pre>`;
    });
    return withBlocks.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  }

  async function apiJson(url, opts = {}) {
    const headers = authHeaders({ ...(opts.headers || {}) });
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, { ...opts, headers });
    if (!resp.ok) {
      if (resp.status === 401) {
        await promptForHubToken();
        throw new Error("HTTP 401: LAN auth token required.");
      }
      const errTxt = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errTxt.slice(0, 220)}`);
    }
    return resp.json();
  }

  // =========================================================================
  // 1. DEEP SETTINGS & CARBON CRT THEME ENGINE
  // =========================================================================
  function hexToRgba(hex, alpha) {
    const clean = (hex || "#FF1E2D").replace("#", "");
    if (clean.length !== 6) return `rgba(255, 30, 45, ${alpha})`;
    const r = parseInt(clean.slice(0, 2), 16) || 0;
    const g = parseInt(clean.slice(2, 4), 16) || 0;
    const b = parseInt(clean.slice(4, 6), 16) || 0;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function applyUiPrefs(prefs, syncControls = true) {
    state.prefs = { ...DEFAULT_PREFS, ...prefs };
    const p = state.prefs;
    const root = document.documentElement;

    root.style.setProperty("--bg-canvas", p.bg_canvas);
    root.style.setProperty("--crt-text", p.crt_text);
    root.style.setProperty("--crt-muted", p.crt_muted);
    root.style.setProperty("--selection-red", p.selection_red);
    root.style.setProperty(
      "--selection-bg",
      p.selection_bg_tint ? hexToRgba(p.selection_red, 0.16) : "transparent"
    );
    root.style.setProperty("--accent-border", p.accent_border);
    root.style.setProperty("--panel-alpha", String(p.panel_alpha));
    root.style.setProperty("--panel-blur", `${p.low_resource_mode ? 0 : p.panel_blur}px`);
    root.style.setProperty("--font-scale", String(p.font_scale));

    document.body.classList.toggle("no-carbon", !p.carbon_texture);
    document.body.classList.toggle("crt-scanlines", Boolean(p.crt_scanlines && !p.low_resource_mode));
    document.body.classList.toggle("phosphor-glow", Boolean(p.phosphor_glow && !p.low_resource_mode));
    document.body.classList.toggle("compact-density", Boolean(p.compact_density));
    document.body.classList.toggle("low-resource", Boolean(p.low_resource_mode));
    syncForgeModeUi(p.chat_mode);

    try {
      localStorage.setItem("garlic_ui_prefs", JSON.stringify(p));
    } catch (_e) {
      // Ignore private-browsing storage quota issues
    }

    if (syncControls) {
      syncSettingsControls();
    }
  }

  function persistUiPrefs(patch, immediate = false) {
    applyUiPrefs({ ...state.prefs, ...patch }, true);
    clearTimeout(state.savePrefsTimer);
    const send = async () => {
      try {
        await apiJson("/api/ui-prefs", { method: "PUT", body: state.prefs });
      } catch (_err) {
        // Offline or transient error; localStorage still holds state
      }
    };
    if (immediate) {
      return send();
    }
    state.savePrefsTimer = setTimeout(send, 180);
    return Promise.resolve();
  }

  function syncForgeModeUi(mode) {
    const isForge = mode === "forge_code";
    const pill = $("#btn-forge-mode");
    if (pill) {
      pill.textContent = isForge ? "FORGE-CODE: ON" : "FORGE-CODE: OFF";
      pill.setAttribute("aria-pressed", isForge ? "true" : "false");
    }
    const tgl = $("#tgl-forge-code");
    if (tgl) tgl.checked = isForge;
  }

  function setChatMode(mode, persist = true) {
    const next = mode === "forge_code" ? "forge_code" : "chat";
    const changed = state.prefs.chat_mode !== next;
    state.prefs.chat_mode = next;
    syncForgeModeUi(next);
    if (persist && changed) {
      persistUiPrefs({ chat_mode: next }, true);
    }
  }

  function renderPresetCards() {
    const container = $("#preset-cards-container");
    if (!container) return;
    container.innerHTML = "";
    for (const [id, spec] of Object.entries(THEME_PRESETS)) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `preset-card ${state.prefs.preset === id ? "active" : ""}`;
      card.dataset.presetId = id;
      card.innerHTML = `
        <strong style="color:${spec.crt_text}; text-align:left;">${escapeHtml(spec.label)}</strong>
        <div class="swatch-row">
          <span class="swatch" style="background:${spec.bg_canvas}" title="Canvas"></span>
          <span class="swatch" style="background:${spec.crt_text}" title="CRT Primary"></span>
          <span class="swatch" style="background:${spec.crt_muted}" title="CRT Muted"></span>
          <span class="swatch" style="background:${spec.selection_red}" title="Selection"></span>
          <span class="swatch" style="background:${spec.accent_border}" title="Border"></span>
        </div>
      `;
      card.addEventListener("click", () => selectPreset(id));
      container.appendChild(card);
    }
  }

  async function selectPreset(presetId) {
    const spec = THEME_PRESETS[presetId];
    if (!spec) return;
    await persistUiPrefs(
      {
        preset: presetId,
        bg_canvas: spec.bg_canvas,
        crt_text: spec.crt_text,
        crt_muted: spec.crt_muted,
        selection_red: spec.selection_red,
        accent_border: spec.accent_border,
      },
      true
    );
    toast(`Applied preset: ${spec.label}`);
  }

  function syncSettingsControls() {
    const p = state.prefs;
    const setVal = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.value = val;
    };
    const setTxt = (id, txt) => {
      const el = document.getElementById(id);
      if (el) el.textContent = txt;
    };
    const setChk = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.checked = Boolean(val);
    };

    setVal("clr-bg-canvas", p.bg_canvas);
    setTxt("hex-bg-canvas", p.bg_canvas);
    setVal("clr-crt-text", p.crt_text);
    setTxt("hex-crt-text", p.crt_text);
    setVal("clr-crt-muted", p.crt_muted);
    setTxt("hex-crt-muted", p.crt_muted);
    setVal("clr-selection-red", p.selection_red);
    setTxt("hex-selection-red", p.selection_red);
    setVal("clr-accent-border", p.accent_border);
    setTxt("hex-accent-border", p.accent_border);

    setVal("rng-panel-alpha", p.panel_alpha);
    setTxt("val-panel-alpha", Number(p.panel_alpha).toFixed(2));
    setVal("rng-panel-blur", p.panel_blur);
    setTxt("val-panel-blur", String(p.panel_blur));
    setVal("rng-font-scale", p.font_scale);
    setTxt("val-font-scale", Number(p.font_scale).toFixed(2));

    setChk("tgl-carbon-texture", p.carbon_texture);
    setChk("tgl-crt-scanlines", p.crt_scanlines);
    setChk("tgl-phosphor-glow", p.phosphor_glow);
    setChk("tgl-selection-tint", p.selection_bg_tint);
    setChk("tgl-compact-density", p.compact_density);
    setChk("tgl-low-resource", p.low_resource_mode);
    setChk("tgl-telemetry-enabled", state.telemetryEnabled);
    setChk("tgl-forge-code", p.chat_mode === "forge_code");
    setChk("tgl-net-tts", Boolean(p.net_tts_enabled));
    setChk("chk-net-tts", Boolean(p.net_tts_enabled));

    renderPresetCards();
  }

  function bindSettingsEvents() {
    const colorBindings = [
      ["clr-bg-canvas", "bg_canvas"],
      ["clr-crt-text", "crt_text"],
      ["clr-crt-muted", "crt_muted"],
      ["clr-selection-red", "selection_red"],
      ["clr-accent-border", "accent_border"],
    ];
    for (const [domId, key] of colorBindings) {
      const el = document.getElementById(domId);
      if (!el) continue;
      el.addEventListener("input", () => persistUiPrefs({ preset: "custom", [key]: el.value }));
      el.addEventListener("change", () => persistUiPrefs({ preset: "custom", [key]: el.value }, true));
    }

    $("#rng-panel-alpha")?.addEventListener("input", (e) =>
      persistUiPrefs({ panel_alpha: parseFloat(e.target.value) })
    );
    $("#rng-panel-blur")?.addEventListener("input", (e) =>
      persistUiPrefs({ panel_blur: parseInt(e.target.value, 10) })
    );
    $("#rng-font-scale")?.addEventListener("input", (e) =>
      persistUiPrefs({ font_scale: parseFloat(e.target.value) })
    );

    $("#tgl-carbon-texture")?.addEventListener("change", (e) =>
      persistUiPrefs({ carbon_texture: e.target.checked }, true)
    );
    $("#tgl-crt-scanlines")?.addEventListener("change", (e) =>
      persistUiPrefs({ crt_scanlines: e.target.checked }, true)
    );
    $("#tgl-phosphor-glow")?.addEventListener("change", (e) =>
      persistUiPrefs({ phosphor_glow: e.target.checked }, true)
    );
    $("#tgl-selection-tint")?.addEventListener("change", (e) =>
      persistUiPrefs({ selection_bg_tint: e.target.checked }, true)
    );
    $("#tgl-compact-density")?.addEventListener("change", (e) =>
      persistUiPrefs({ compact_density: e.target.checked }, true)
    );
    $("#tgl-low-resource")?.addEventListener("change", (e) =>
      persistUiPrefs({ low_resource_mode: e.target.checked }, true)
    );
    $("#tgl-telemetry-enabled")?.addEventListener("change", (e) =>
      setTelemetryPower(e.target.checked)
    );
    $("#tgl-forge-code")?.addEventListener("change", (e) => {
      setChatMode(e.target.checked ? "forge_code" : "chat");
      toast(e.target.checked ? "FORGE-CODE mode engaged (temp=0.15, top_p=0.85)." : "Chat mode restored.");
    });
    $("#tgl-net-tts")?.addEventListener("change", (e) => {
      setNetTtsMode(Boolean(e.target.checked), true);
    });
    $("#btn-forge-mode")?.addEventListener("click", () => {
      const next = state.prefs.chat_mode === "forge_code" ? "chat" : "forge_code";
      setChatMode(next);
      toast(next === "forge_code" ? "FORGE-CODE mode engaged (temp=0.15, top_p=0.85)." : "Chat mode restored.");
    });

    $("#btn-wm-compact")?.addEventListener("click", compactContextNow);
    $("#btn-wm-refresh")?.addEventListener("click", refreshContextNow);
    $("#btn-wm-promote")?.addEventListener("click", promoteMemoryNow);

    $("#btn-export-theme")?.addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(state.prefs, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `garlic-theme-${state.prefs.preset || "custom"}.json`;
      a.click();
      URL.revokeObjectURL(a.href);
    });

    $("#inp-import-theme")?.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        await persistUiPrefs(parsed, true);
        toast("Imported theme JSON successfully.");
      } catch (err) {
        toast(`Invalid theme JSON: ${err.message}`);
      }
      e.target.value = "";
    });

    $("#btn-reset-theme")?.addEventListener("click", async () => {
      try {
        const reset = await apiJson("/api/ui-prefs/reset", { method: "POST" });
        applyUiPrefs(reset, true);
        await setTelemetryPower(Boolean(reset.telemetry_enabled ?? true));
        toast("Reset UI to Carbon CRT Green defaults.");
      } catch (err) {
        applyUiPrefs(DEFAULT_PREFS, true);
        toast(`Reset locally: ${err.message}`);
      }
    });
  }

  // =========================================================================
  // 2. TOP MENU BAR DROPDOWNS & WORKSPACE TABS
  // =========================================================================
  function closeAllMenus() {
    for (const item of $$(".menu-item.open")) {
      item.classList.remove("open");
      item.querySelector(".menu-trigger")?.setAttribute("aria-expanded", "false");
    }
  }

  function switchTab(tabName) {
    for (const btn of $$(".tab-btn")) {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const pane of $$(".tab-pane")) {
      pane.classList.toggle("active", pane.id === `tab-${tabName}`);
    }
    if (tabName === "memory") refreshMemoryWorkspace();
    if (tabName === "server") refreshServerWorkspace();
    if (tabName === "escalation") refreshEscalationWorkspace();
    if (tabName === "settings") syncSettingsControls();
  }

  function bindMenusAndTabs() {
    for (const item of $$(".menu-item")) {
      const trigger = item.querySelector(".menu-trigger");
      const actions = Array.from(item.querySelectorAll(".dropdown-action"));
      trigger?.addEventListener("click", (e) => {
        e.stopPropagation();
        const wasOpen = item.classList.contains("open");
        closeAllMenus();
        if (!wasOpen) {
          item.classList.add("open");
          trigger.setAttribute("aria-expanded", "true");
        }
      });
      trigger?.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          closeAllMenus();
          item.classList.add("open");
          trigger.setAttribute("aria-expanded", "true");
          actions[0]?.focus();
        }
      });
      actions.forEach((btn, idx) => {
        btn.addEventListener("keydown", (e) => {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            actions[(idx + 1) % actions.length]?.focus();
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            actions[(idx - 1 + actions.length) % actions.length]?.focus();
          } else if (e.key === "Escape") {
            closeAllMenus();
            trigger?.focus();
          }
        });
        btn.addEventListener("click", () => {
          const act = btn.dataset.action;
          closeAllMenus();
          handleMenuAction(act);
        });
      });
    }

    document.addEventListener("click", () => closeAllMenus());
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeAllMenus();
        closeModal();
      }
      if (e.altKey && e.key.toLowerCase() === "n") {
        e.preventDefault();
        startNewSession();
      } else if (e.altKey && e.key.toLowerCase() === "s") {
        e.preventDefault();
        toggleSidebar();
      } else if (e.altKey && e.key.toLowerCase() === "r") {
        e.preventDefault();
        resyncPs4Model();
      } else if (e.altKey && e.key.toLowerCase() === "t") {
        e.preventDefault();
        toggleHudVisibility();
      }
    });

    for (const btn of $$(".tab-btn")) {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    }
  }

  async function handleMenuAction(action) {
    switch (action) {
      case "session-new":
        switchTab("chat");
        startNewSession();
        break;
      case "session-save":
        await forceSaveSession();
        break;
      case "session-rename":
        if (!state.activeThreadId) return toast("Save or load a session before renaming.");
        promptRenameSession(state.activeThreadId, state.activeTitle || state.activeThreadId);
        break;
      case "session-export-md":
        if (!state.activeThreadId) return toast("No active saved session to export.");
        window.open(`/api/sessions/${encodeURIComponent(state.activeThreadId)}/export.md`, "_blank");
        break;
      case "session-export-json":
        if (!state.activeThreadId) return toast("No active saved session to export.");
        window.open(`/api/sessions/${encodeURIComponent(state.activeThreadId)}/export.json`, "_blank");
        break;
      case "session-toggle-sidebar":
        switchTab("chat");
        toggleSidebar();
        break;
      case "session-delete":
        if (!state.activeThreadId) return toast("No active saved session to delete.");
        await deleteSessionById(state.activeThreadId);
        break;
      case "ps4-resync":
        await resyncPs4Model();
        break;
      case "ps4-open-catalog":
        switchTab("server");
        await refreshPs4Catalog();
        $("#ps4-catalog-panel")?.scrollIntoView({ behavior: "smooth", block: "start" });
        break;
      case "ps4-sync-ftp":
        switchTab("server");
        await syncStagedModelsToPs4Ftp();
        break;
      case "ps4-open-profile":
      case "ps4-open-endpoint":
        switchTab("server");
        $("#cfg-ps4-host")?.focus();
        break;
      case "ps4-cycle-toolmode":
        await cycleToolCallingMode();
        break;
      case "ps4-toggle-thinking": {
        const chk = $("#chk-enable-thinking");
        if (chk) {
          chk.checked = !chk.checked;
          toast(`Reasoning / Thinking: ${chk.checked ? "ENABLED" : "DISABLED"}`);
        }
        break;
      }
      case "goto-web-interact":
        switchTab("escalation");
        $("#web-url")?.focus();
        break;
      case "escalate-kimi":
      case "escalate-gemini":
      case "escalate-grok": {
        const prov = action.replace("escalate-", "");
        switchTab("escalation");
        if ($("#esc-provider")) $("#esc-provider").value = prov;
        $("#esc-llm-prompt")?.focus();
        break;
      }
      case "manage-logins":
        switchTab("escalation");
        break;
      case "escalate-agy":
        switchTab("escalation");
        $("#agy-task")?.focus();
        break;
      case "goto-rag-search":
        switchTab("memory");
        $("#rag-search-input")?.focus();
        break;
      case "goto-rag-add":
        switchTab("memory");
        $("#rag-note-text")?.focus();
        break;
      case "rag-ingest-now":
        await runMemoryIngest();
        break;
      case "goto-arxiv":
        switchTab("research");
        if ($("#res-source")) $("#res-source").value = "arxiv";
        $("#res-query")?.focus();
        break;
      case "goto-hn":
        switchTab("research");
        if ($("#res-source")) $("#res-source").value = "hn";
        $("#res-query")?.focus();
        break;
      case "sync-github-now":
        switchTab("research");
        await runGitHubSync();
        break;
      case "run-doctor":
        switchTab("server");
        await runDoctorDiagnostics();
        break;
      case "view-logs":
        switchTab("server");
        await refreshServerLogs();
        break;
      case "restart-voice":
        await controlService("restart-voice");
        setTimeout(loadAvailableVoices, 2500);
        break;
      case "restart-afterglow":
        await controlService("restart-afterglow");
        break;
      case "restart-hub":
        await controlService("restart-hub");
        break;
      case "toggle-hud-visibility":
        toggleHudVisibility();
        break;
      case "popout-hud":
        openTelemetryPopout();
        break;
      case "toggle-telemetry-engine":
        await setTelemetryPower(!state.telemetryEnabled);
        break;
      case "preset-carbon-crt-green":
      case "preset-amber-phosphor":
      case "preset-crimson-breach":
      case "preset-ice-cyan-netrunner":
      case "preset-high-contrast-stealth":
        await selectPreset(action.replace("preset-", ""));
        break;
      case "goto-settings":
        switchTab("settings");
        break;
    }
  }

  // =========================================================================
  // 3. MODEL-AGNOSTIC PS4 PRO STATUS, HOT-SWAP & PROFILE CONTROLS
  // =========================================================================
  function updatePs4Ui(ps4) {
    if (!ps4) return;
    const prevModel = state.ps4?.active_model_id;
    state.ps4 = ps4;

    const led = $("#ps4-led");
    const label = $("#ps4-model-label");
    const tpsEl = $("#ps4-tps-label");
    const toolBadge = $("#tool-mode-badge");

    if (led) {
      led.classList.toggle("online", Boolean(ps4.online));
      led.classList.toggle("warn", Boolean(ps4.online && ps4.busy));
    }
    if (label) {
      label.textContent = ps4.online
        ? `${ps4.active_model_id} [${ps4.context_length}]`
        : `PS4 OFFLINE (${ps4.host}:${ps4.port})`;
    }
    if (tpsEl) {
      tpsEl.textContent = `${Number(ps4.last_tps || 0).toFixed(1)} tok/s`;
    }
    if (toolBadge) {
      toolBadge.textContent = `Tools: ${ps4.tool_calling_mode || "auto"}`;
    }

    updateContextMeter(ps4.last_context_used || 0, ps4.max_context_budget || 14417, ps4.context_length || 16384);

    // Populate Server & Diagnostics PS4 editor inputs if not actively focused
    if (document.activeElement !== $("#cfg-ps4-host") && $("#cfg-ps4-host")) {
      $("#cfg-ps4-host").value = ps4.host || "";
    }
    if (document.activeElement !== $("#cfg-ps4-port") && $("#cfg-ps4-port")) {
      $("#cfg-ps4-port").value = ps4.port || 8080;
    }
    if ($("#srv-ps4-summary")) {
      const cacheNote = ps4.last_cached_tokens ? ` | PrefixCache=${ps4.last_cached_tokens}t` : "";
      const switchNote = ps4.switching_to ? ` | SWITCHING->${ps4.switching_to} (~${ps4.switch_eta_sec ?? "?"}s)` : "";
      $("#srv-ps4-summary").textContent = ps4.online
        ? `ONLINE :: Model='${ps4.active_model_id}' | Latency=${ps4.latency_ms ?? "--"}ms | Budget=${ps4.max_context_budget}/${ps4.context_length} | ToolCap=${ps4.tool_word_cap}w | Swaps=${ps4.swap_count}${cacheNote}${switchNote}`
        : `OFFLINE :: ${ps4.last_error || "Unreachable"}`;
    }
    const prof = ps4.profile || {};
    if (document.activeElement !== $("#prof-ctx") && $("#prof-ctx")) {
      $("#prof-ctx").value = prof.context_length || ps4.context_length || 16384;
    }
    if (document.activeElement !== $("#prof-max-out") && $("#prof-max-out")) {
      $("#prof-max-out").value = prof.max_output || 2048;
    }
    if (document.activeElement !== $("#prof-tool-mode") && $("#prof-tool-mode")) {
      $("#prof-tool-mode").value = prof.tool_calling_mode || "auto";
    }
    if (document.activeElement !== $("#prof-reasoning-tag") && $("#prof-reasoning-tag")) {
      $("#prof-reasoning-tag").value = prof.reasoning_tag || "auto";
    }

    if (prevModel && prevModel !== "disconnected" && ps4.online && ps4.active_model_id !== prevModel) {
      toast(`Hot-Swapped PS4 Model -> ${ps4.active_model_id} (ctx ${ps4.context_length})`);
    }
  }

  function updateContextMeter(used, budget, totalCtx) {
    const txt = $("#context-meter-text");
    const fill = $("#context-meter-fill");
    const pct = budget > 0 ? Math.min(100, Math.round((used / budget) * 100)) : 0;
    if (txt) txt.textContent = `Ctx: ${used} / ${budget} (${totalCtx})`;
    if (fill) {
      fill.style.width = `${pct}%`;
      fill.style.background = pct > 85 ? "var(--danger-red)" : "var(--crt-text)";
    }
  }

  // Working Memory badge: epoch, verified facts, KV prefix-cache hit ratio.
  const wmState = { epoch: null, facts: null, kvRatio: null, action: null };
  function updateWmBadge(detail) {
    if (!detail) return;
    if (detail.epoch != null) wmState.epoch = detail.epoch;
    if (detail.facts_count != null) wmState.facts = detail.facts_count;
    if (detail.kvRatio != null) wmState.kvRatio = detail.kvRatio;
    if (detail.action && detail.action !== "off") wmState.action = detail.action;
    const led = $("#wm-led");
    const txt = $("#wm-text");
    if (txt) {
      const kv = wmState.kvRatio == null ? "--" : `${Math.round(wmState.kvRatio * 100)}%`;
      const ep = wmState.epoch == null ? "--" : wmState.epoch;
      const fc = wmState.facts == null ? "--" : wmState.facts;
      txt.textContent = `WM: e${ep} | ${fc} facts | KV ${kv}`;
    }
    if (led) {
      const hot = wmState.kvRatio != null && wmState.kvRatio >= 0.5;
      led.className = `status-led ${hot ? "online" : ""}`;
    }
  }

  async function ensureSessionSavedForMemoryOp() {
    if (state.activeThreadId) return state.activeThreadId;
    if (!Array.isArray(state.messages) || !state.messages.length) return null;
    const created = await apiJson("/api/sessions", {
      method: "POST",
      body: {
        title: state.activeTitle || (state.messages[0]?.content || "Session").slice(0, 60),
        messages: state.messages,
      },
    });
    if (created?.session?.id) {
      state.activeThreadId = created.session.id;
      state.activeTitle = created.session.title;
      if ($("#active-thread-badge")) $("#active-thread-badge").textContent = created.session.id;
      await refreshSessions($("#session-search")?.value || "");
      return created.session.id;
    }
    return null;
  }

  async function compactContextNow() {
    try {
      const sid = await ensureSessionSavedForMemoryOp();
      if (!sid) return toast("Start or load a session before compacting memory.");
      const res = await apiJson(`/api/sessions/${encodeURIComponent(sid)}/compact`, {
        method: "POST",
        body: { messages: state.messages },
      });
      if (res.ok) {
        const doc = await apiJson(`/api/sessions/${encodeURIComponent(sid)}`);
        if (Array.isArray(doc?.messages)) {
          state.messages = doc.messages;
          renderChatMessages();
        }
        updateWmBadge({ epoch: res.epoch, facts_count: res.facts_count });
        const budget = state.ps4?.max_context_budget || 12800;
        const ctxLen = state.ps4?.context_length || 16384;
        if (typeof res.after_tokens === "number") updateContextMeter(res.after_tokens, budget, ctxLen);
        toast(
          `Memory compacted: ${res.digested_blocks ?? 0} block(s) shrunk (${res.before_tokens ?? "?"} -> ${res.after_tokens ?? "?"} tok, ${res.facts_count ?? 0} facts)`
        );
      } else {
        toast(`Compact failed: ${res.error || "unknown"}`);
      }
    } catch (err) {
      toast(`Compact failed: ${err.message}`);
    }
  }

  async function refreshContextNow() {
    try {
      const sid = await ensureSessionSavedForMemoryOp();
      if (!sid) return toast("Start or load a session before refreshing memory.");
      const res = await apiJson(`/api/sessions/${encodeURIComponent(sid)}/refresh-context`, {
        method: "POST",
        body: {
          inject_continuation: false,
          objective: state.activeTitle || "",
          messages: state.messages,
        },
      });
      if (res.ok) {
        updateWmBadge({ epoch: res.epoch, facts_count: res.facts_count });
        const budget = state.ps4?.max_context_budget || 12800;
        const ctxLen = state.ps4?.context_length || 16384;
        if (typeof res.window_tokens === "number") {
          updateContextMeter(res.window_tokens + (res.token_estimate || 0), budget, ctxLen);
        }
        toast(
          `Memory refreshed: epoch ${res.epoch} (${res.anchored_turns ?? 0} turn(s) anchored, ${res.facts_count ?? 0} facts, ${res.token_estimate ?? "?"} tok vector)`
        );
      } else {
        toast(`Refresh failed: ${res.error || "unknown"}`);
      }
    } catch (err) {
      toast(`Refresh failed: ${err.message}`);
    }
  }

  async function promoteMemoryNow() {
    if (!state.activeThreadId) return toast("Save or load a session before promoting memory.");
    try {
      const res = await apiJson(`/api/sessions/${encodeURIComponent(state.activeThreadId)}/memory/promote`, { method: "POST" });
      if (res.ok) toast(`L3 promotion: ${res.facts_promoted} durable fact(s) -> rag.db (${(res.files || []).length} file(s))`);
      else toast(`L3 promotion failed: ${res.error || "unknown"}`);
    } catch (err) {
      toast(`L3 promotion failed: ${err.message}`);
    }
  }

  async function resyncPs4Model() {
    try {
      const st = await apiJson("/api/ps4/resync", { method: "POST" });
      updatePs4Ui(st);
      toast(
        st.online
          ? `Synced PS4 Model: ${st.active_model_id} (ctx=${st.context_length})`
          : `PS4 Pro unreachable at ${st.host}:${st.port}`
      );
    } catch (err) {
      toast(`Resync failed: ${err.message}`);
    }
  }

  async function cycleToolCallingMode() {
    if (!state.ps4?.online) return toast("Connect PS4 Pro before editing active model profile.");
    const order = ["auto", "native", "json_fallback", "none"];
    const cur = state.ps4.tool_calling_mode || "auto";
    const next = order[(order.indexOf(cur) + 1) % order.length];
    const res = await apiJson("/api/ps4/profile", {
      method: "PUT",
      body: { model_id: state.ps4.active_model_id, tool_calling_mode: next },
    });
    updatePs4Ui(res.ps4);
    toast(`Tool calling mode for ${res.model_id}: ${next}`);
  }

  // =========================================================================
  // 4. CHAT STREAMING & STRICT COLON-SAFE SESSION AUTOSAVE
  // =========================================================================
  function toggleSidebar() {
    $("#session-sidebar")?.classList.toggle("collapsed");
  }

  function startNewSession() {
    state.activeThreadId = null;
    state.activeTitle = null;
    state.messages = [];
    if ($("#active-thread-badge")) $("#active-thread-badge").textContent = "(new unsaved session)";
    renderChatMessages();
    renderSessionList();
    $("#chat-input")?.focus();
  }

  async function refreshSessions(query = "") {
    try {
      const qParam = query ? `?q=${encodeURIComponent(query)}` : "";
      const data = await apiJson(`/api/sessions${qParam}`);
      state.sessions = data.sessions || [];
      renderSessionList();
    } catch (err) {
      console.warn("Failed to load sessions:", err);
    }
  }

  function renderSessionList() {
    const list = $("#session-list");
    if (!list) return;
    if (!state.sessions.length) {
      list.innerHTML = `<div class="muted-label">No saved sessions matching filter. Every chat turn autosaves here.</div>`;
      return;
    }
    list.innerHTML = "";
    for (const s of state.sessions) {
      const card = document.createElement("div");
      card.className = `session-card ${s.id === state.activeThreadId ? "active" : ""}`;
      const modelsBadge = (s.models_used || []).slice(-2).join(" -> ") || s.active_model_id || "local";
      card.innerHTML = `
        <div class="session-title-line">${escapeHtml(s.title || s.id)}</div>
        <div class="session-id-line">${escapeHtml(s.id)}</div>
        <div class="session-meta-row">
          <span>${s.message_count || 0} msgs | ${escapeHtml(modelsBadge)}</span>
          <div class="session-actions">
            <button type="button" class="crt-btn small" data-ref="${escapeHtml(s.id)}" title="Inject [Ref Session: ID] into composer">Ref</button>
            <button type="button" class="crt-btn small" data-ren="${escapeHtml(s.id)}" title="Rename 3-word slug">Ren</button>
            <button type="button" class="crt-btn small danger" data-del="${escapeHtml(s.id)}" title="Delete session">Del</button>
          </div>
        </div>
      `;
      card.addEventListener("click", (e) => {
        const target = e.target;
        if (target.closest("button")) return;
        loadSessionById(s.id);
      });
      card.querySelector("[data-ref]")?.addEventListener("click", (e) => {
        e.stopPropagation();
        const inp = $("#chat-input");
        if (inp) {
          const token = `[Ref Session: ${s.id}] `;
          inp.value = inp.value ? `${inp.value.trimEnd()} ${token}` : token;
          switchTab("chat");
          inp.focus();
          toast(`Inserted reference to ${s.id}`);
        }
      });
      card.querySelector("[data-ren]")?.addEventListener("click", (e) => {
        e.stopPropagation();
        promptRenameSession(s.id, s.title);
      });
      card.querySelector("[data-del]")?.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteSessionById(s.id);
      });
      list.appendChild(card);
    }
  }

  async function loadSessionById(threadId) {
    try {
      const doc = await apiJson(`/api/sessions/${encodeURIComponent(threadId)}`);
      state.activeThreadId = doc.id;
      state.activeTitle = doc.title;
      state.messages = doc.messages || [];
      if ($("#active-thread-badge")) $("#active-thread-badge").textContent = doc.id;
      renderChatMessages();
      renderSessionList();
      if (window.innerWidth <= 960) {
        $("#session-sidebar")?.classList.add("collapsed");
      }
    } catch (err) {
      toast(`Load session failed: ${err.message}`);
    }
  }

  async function forceSaveSession() {
    if (!state.messages.length) return toast("Send a message first to create a session.");
    try {
      const res = await apiJson("/api/sessions", {
        method: "POST",
        body: {
          thread_id: state.activeThreadId,
          title: state.activeTitle,
          messages: state.messages,
        },
      });
      state.activeThreadId = res.session.id;
      state.activeTitle = res.session.title;
      if ($("#active-thread-badge")) $("#active-thread-badge").textContent = res.session.id;
      await refreshSessions($("#session-search")?.value || "");
      toast(`Saved session: ${res.session.id}`);
    } catch (err) {
      toast(`Autosave error: ${err.message}`);
    }
  }

  function promptRenameSession(threadId, currentTitle) {
    openModal(
      "Rename Session (Updates 3-Word Description Slug)",
      `
      <div class="form-row">
        <label class="muted-label">Session: <code>${escapeHtml(threadId)}</code></label>
        <input type="text" id="modal-rename-input" class="crt-input" value="${escapeHtml(currentTitle || "")}" placeholder="Enter 3 descriptive words (e.g. VULKAN SHADER DEBUG)..." />
      </div>
      <div class="inline-row" style="justify-content:flex-end;">
        <button type="button" class="crt-btn primary" id="modal-rename-confirm">Rename</button>
      </div>
      `
    );
    const inp = $("#modal-rename-input");
    inp?.focus();
    inp?.select();
    $("#modal-rename-confirm")?.addEventListener("click", async () => {
      const val = inp?.value.trim();
      if (!val) return;
      try {
        const res = await apiJson(`/api/sessions/${encodeURIComponent(threadId)}/rename`, {
          method: "PUT",
          body: { title: val },
        });
        if (state.activeThreadId === threadId) {
          state.activeThreadId = res.session.id;
          state.activeTitle = res.session.title;
          if ($("#active-thread-badge")) $("#active-thread-badge").textContent = res.session.id;
        }
        closeModal();
        await refreshSessions($("#session-search")?.value || "");
        toast(`Renamed -> ${res.session.id}`);
      } catch (err) {
        toast(`Rename failed: ${err.message}`);
      }
    });
  }

  async function deleteSessionById(threadId) {
    try {
      await apiJson(`/api/sessions/${encodeURIComponent(threadId)}`, { method: "DELETE" });
      if (state.activeThreadId === threadId) {
        startNewSession();
      }
      await refreshSessions($("#session-search")?.value || "");
      toast(`Deleted ${threadId}`);
    } catch (err) {
      toast(`Delete failed: ${err.message}`);
    }
  }

  function renderChatMessages() {
    const box = $("#chat-messages");
    if (!box) return;
    box.innerHTML = "";

    if (!state.messages.length) {
      const activeModel = state.ps4?.online ? state.ps4.active_model_id : "PS4 Pro Model (Auto-Discovered)";
      box.innerHTML = `
        <div class="msg-card assistant" data-msg-id="welcome">
          <div class="msg-header">
            <span>GARLIC::CONTROL_PLANE</span>
            <div class="msg-header-actions">
              <span>MODEL-AGNOSTIC ENGINE READY</span>
              <button type="button" class="crt-btn small" data-speak-welcome="1" title="Read welcome status aloud">Read</button>
            </div>
          </div>
          <div class="msg-body">Connected to Host Control Plane. Active PS4 Pro target: <code>${escapeHtml(activeModel)}</code>.
Swap models anytime on the PS4 Pro — session history, dynamic context budgets, RAG memory (<code>mem.py</code>), webpage interaction, subscription web LLM escalation, local neural voice (<code>AltGr</code> PTT + 75% buffered TTS), and Antigravity CLI (<code>/agy</code>) persist seamlessly.</div>
        </div>
      `;
      box.querySelector("[data-speak-welcome]")?.addEventListener("click", () => {
        const txt = box.querySelector(".msg-body")?.textContent || "";
        enqueueTtsPassage(txt, { messageId: "welcome", startIndex: 0 });
      });
      return;
    }

    const toolOutputsById = new Map();
    for (const m of state.messages) {
      if (m.role === "tool" && m.tool_call_id) {
        toolOutputsById.set(String(m.tool_call_id), String(m.content || ""));
      }
    }

    state.messages.forEach((m, idx) => {
      if (m.role === "tool") return;
      const msgId = `${state.activeThreadId || "unsaved"}::msg-${idx}`;
      const card = document.createElement("div");
      const isTtsActive = state.tts.status !== "IDLE" && state.tts.messageId === msgId;
      card.className = `msg-card ${m.role === "user" ? "user" : "assistant"}${isTtsActive ? " tts-active-card" : ""}`;
      card.dataset.msgId = msgId;
      card.dataset.msgIdx = String(idx);

      const roleLabel = m.role === "user" ? "OPERATOR" : `PS4 :: ${m.model || "ASSISTANT"}`;
      let inner = `
        <div class="msg-header">
          <span>${escapeHtml(roleLabel)}</span>
          <div class="msg-header-actions">
            <button type="button" class="crt-btn small" data-speak-idx="${idx}" title="Read this message aloud via Neural TTS">Read</button>
          </div>
        </div>
      `;

      if (m.reasoning_content) {
        inner += `
          <details class="reasoning-box">
            <summary>Reasoning Trace</summary>
            <div class="reasoning-content">${escapeHtml(m.reasoning_content)}</div>
          </details>
        `;
      }
      if (Array.isArray(m.tool_calls) && m.tool_calls.length) {
        for (const tc of m.tool_calls) {
          const fn = tc.function || {};
          const tcId = tc.id ? String(tc.id) : "";
          const savedResult = tcId && toolOutputsById.has(tcId) ? `\n---\n${toolOutputsById.get(tcId)}` : "";
          const summaryPrefix = savedResult ? "Completed Tool" : "Tool Call";
          inner += `
            <details class="tool-box">
              <summary>${summaryPrefix} :: ${escapeHtml(fn.name || "tool")}</summary>
              <div class="tool-content">${escapeHtml((fn.arguments || "{}") + savedResult)}</div>
            </details>
          `;
        }
      }
      inner += `<div class="msg-body">${renderFormattedText(m.content || "")}</div>`;
      card.innerHTML = inner;
      card.querySelector("[data-speak-idx]")?.addEventListener("click", () => {
        if (m.content) {
          enqueueTtsPassage(m.content, { messageId: msgId, startIndex: 0 });
        }
      });
      box.appendChild(card);
    });
    box.scrollTop = box.scrollHeight;
  }

  async function sendChatMessage(text) {
    const clean = (text || "").trim();
    if (!clean || state.chatAbortController) return;

    if (/^(\/forge\b|forge mode\b)/i.test(clean) && state.prefs.chat_mode !== "forge_code") {
      setChatMode("forge_code");
      toast("FORGE-CODE trigger detected — mode locked to forge_code.");
    }

    state.messages.push({ role: "user", content: clean });
    renderChatMessages();

    const box = $("#chat-messages");
    const liveCard = document.createElement("div");
    liveCard.className = "msg-card assistant";
    const modelTag = state.ps4?.active_model_id || "PS4";
    liveCard.innerHTML = `
      <div class="msg-header"><span id="live-msg-model">PS4 :: ${escapeHtml(modelTag)}</span><span>STREAMING...</span></div>
      <details class="reasoning-box" id="live-reasoning-wrap" style="display:none;" open>
        <summary>Reasoning Trace</summary>
        <div class="reasoning-content" id="live-reasoning-body"></div>
      </details>
      <div id="live-tools-wrap"></div>
      <div class="msg-body" id="live-content-body"></div>
    `;
    box.appendChild(liveCard);
    box.scrollTop = box.scrollHeight;

    const ac = new AbortController();
    state.chatAbortController = ac;
    $("#btn-send-chat").style.display = "none";
    $("#btn-stop-chat").style.display = "inline-flex";

    let accContent = "";
    let accReasoning = "";
    let finalModel = modelTag;
    let sawActivity = false;
    const useLiveStreamTts = Boolean($("#chk-auto-tts")?.checked && isNetTtsActive());
    const liveStreamTts = useLiveStreamTts ? createLiveStreamTtsSession() : null;

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        signal: ac.signal,
        body: JSON.stringify({
          thread_id: state.activeThreadId,
          title: state.activeTitle,
          messages: state.messages,
          mode: state.prefs.chat_mode === "forge_code" ? "forge_code" : "chat",
          tools_enabled: Boolean($("#chk-enable-tools")?.checked ?? true),
          thinking_enabled: Boolean($("#chk-enable-thinking")?.checked ?? true),
        }),
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLn of lines) {
          const ln = rawLn.trim();
          if (!ln.startsWith("data:")) continue;
          let evt;
          try {
            evt = JSON.parse(ln.slice(5).trim());
          } catch (_e) {
            continue;
          }

          if (evt.type === "session_saved" || evt.type === "tool_start" || evt.type === "content_delta" || evt.type === "reasoning_delta") {
            sawActivity = true;
          }

          if (evt.type === "ps4_status" && evt.ps4) {
            updatePs4Ui(evt.ps4);
            if (evt.mode) setChatMode(evt.mode, false);
            finalModel = evt.ps4.active_model_id || finalModel;
            const mSpan = liveCard.querySelector("#live-msg-model");
            if (mSpan) mSpan.textContent = `PS4 :: ${finalModel}`;
          } else if (evt.type === "context_meter") {
            updateContextMeter(evt.used, evt.budget, evt.context_length);
          } else if (evt.type === "reasoning_delta") {
            accReasoning += evt.text || "";
            const rw = liveCard.querySelector("#live-reasoning-wrap");
            const rb = liveCard.querySelector("#live-reasoning-body");
            if (rw) rw.style.display = "block";
            if (rb) rb.textContent = accReasoning;
            box.scrollTop = box.scrollHeight;
          } else if (evt.type === "content_delta") {
            accContent += evt.text || "";
            const cb = liveCard.querySelector("#live-content-body");
            if (cb) cb.innerHTML = renderFormattedText(accContent);
            box.scrollTop = box.scrollHeight;
            if (liveStreamTts) {
              liveStreamTts.feed(accContent, false);
            }
          } else if (evt.type === "tool_start") {
            const tw = liveCard.querySelector("#live-tools-wrap");
            if (tw) {
              const d = document.createElement("details");
              d.className = "tool-box";
              d.dataset.toolCallId = evt.id || evt.name;
              d.innerHTML = `<summary>Running Tool :: ${escapeHtml(evt.name)}</summary><div class="tool-content">${escapeHtml(
                typeof evt.arguments === "string" ? evt.arguments : JSON.stringify(evt.arguments)
              )}</div>`;
              tw.appendChild(d);
            }
          } else if (evt.type === "tool_end") {
            const tw = liveCard.querySelector("#live-tools-wrap");
            const existing = tw?.querySelector(`[data-tool-call-id="${CSS.escape(evt.id || evt.name)}"]`);
            if (existing) {
              const s = existing.querySelector("summary");
              if (s) s.textContent = `Completed Tool :: ${evt.name}`;
              const c = existing.querySelector(".tool-content");
              if (c && evt.result) c.textContent += `\n---\n${evt.result}`;
            }
          } else if (evt.type === "metrics") {
            if ($("#ps4-tps-label")) $("#ps4-tps-label").textContent = `${Number(evt.tps || 0).toFixed(1)} tok/s`;
            if (evt.context_used && evt.context_budget) {
              updateContextMeter(evt.context_used, evt.context_budget, state.ps4?.context_length || evt.context_budget);
            }
            updateWmBadge({
              kvRatio: evt.prompt_tokens > 0 ? evt.cached_tokens / evt.prompt_tokens : null,
              promptTokens: evt.prompt_tokens,
              cachedTokens: evt.cached_tokens,
              ttftMs: evt.ttft_ms,
            });
            if (evt.model) finalModel = evt.model;
          } else if (evt.type === "working_memory") {
            updateWmBadge(evt.detail || {});
            const d = evt.detail || {};
            if (evt.event === "rollover_done") {
              toast(`Context refreshed: epoch ${d.epoch} (${d.tokens} tok vector${d.stage_b_used ? ", semantic pass" : ""})`);
            } else if (evt.event === "soft_compact") {
              toast(`Soft compaction: ${d.digested_blocks ?? 0} tool block(s) digested`);
            } else if (evt.event === "anti_thrash_nudge") {
              toast(`Anti-thrash: recovery nudge fired (${d.reasoning_chars} reasoning chars)`);
            }
          } else if (evt.type === "error") {
            accContent += `\n[ERROR] ${evt.message}`;
            const cb = liveCard.querySelector("#live-content-body");
            if (cb) cb.innerHTML = renderFormattedText(accContent);
          } else if (evt.type === "session_saved" && evt.session) {
            state.activeThreadId = evt.session.id;
            state.activeTitle = evt.session.title;
            if ($("#active-thread-badge")) $("#active-thread-badge").textContent = evt.session.id;
          }
        }
      }

      // Reload authoritative saved session from disk (includes tool turns & model tags)
      if (state.activeThreadId) {
        const doc = await apiJson(`/api/sessions/${encodeURIComponent(state.activeThreadId)}`);
        state.messages = doc.messages || state.messages;
      } else {
        state.messages.push({
          role: "assistant",
          content: accContent,
          reasoning_content: accReasoning || undefined,
          model: finalModel,
        });
      }
      renderChatMessages();
      await refreshSessions($("#session-search")?.value || "");

      const lastIdx = Math.max(0, state.messages.length - 1);
      const msgId = `${state.activeThreadId || "unsaved"}::msg-${lastIdx}`;
      if (liveStreamTts && accContent) {
        liveStreamTts.finish(accContent, msgId);
      } else if ($("#chk-auto-tts")?.checked && accContent) {
        enqueueTtsPassage(accContent, { messageId: msgId, startIndex: 0 });
      }
    } catch (err) {
      if (liveStreamTts) {
        liveStreamTts.abort();
      }
      const restoreDraft = () => {
        const last = state.messages[state.messages.length - 1];
        if (last && last.role === "user" && last.content === clean) {
          state.messages.pop();
          const inp = $("#chat-input");
          if (inp && !inp.value) inp.value = clean;
        }
      };
      if (err.name === "AbortError") {
        if (sawActivity && (accContent.trim() || accReasoning.trim())) {
          state.messages.push({
            role: "assistant",
            content: accContent.trim(),
            reasoning_content: accReasoning.trim() || undefined,
            model: finalModel,
          });
          toast("Transmission aborted. Partial reply kept.");
        } else if (!sawActivity) {
          restoreDraft();
          toast("Transmission aborted. Draft restored.");
        } else {
          toast("Transmission aborted.");
        }
      } else {
        toast(`Stream error: ${err.message}`);
        if (!sawActivity) restoreDraft();
      }
      renderChatMessages();
    } finally {
      state.chatAbortController = null;
      $("#btn-send-chat").style.display = "inline-flex";
      $("#btn-stop-chat").style.display = "none";
    }
  }

  // =========================================================================
  // 5. LIVE AGENT OPERATIONS TELEMETRY HUD & RESOURCE-SAVING TOGGLE
  // =========================================================================
  function connectTelemetryStream() {
    disconnectTelemetryStream();
    if (!state.telemetryEnabled) return;

    const es = new EventSource(authedUrl("/api/telemetry/stream"));
    state.telemetrySource = es;

    es.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch (_e) {
        return;
      }
      if (data.type === "telemetry_paused") {
        state.telemetryEnabled = false;
        disconnectTelemetryStream();
        renderTelemetryHud();
        return;
      }
      if (data.type === "init" && data.snapshot) {
        state.telemetryJobs = data.snapshot.jobs || [];
        renderTelemetryHud();
      } else if (data.type === "job_started" && data.job) {
        state.telemetryJobs = [data.job, ...state.telemetryJobs.filter((j) => j.job_id !== data.job.job_id)].slice(0, 150);
        renderTelemetryHud();
      } else if ((data.type === "job_updated" || data.type === "job_metrics" || data.type === "job_finished") && data.job) {
        const idx = state.telemetryJobs.findIndex((j) => j.job_id === data.job.job_id);
        if (idx >= 0) {
          const prevLogs = state.telemetryJobs[idx].logs || [];
          state.telemetryJobs[idx] = { ...state.telemetryJobs[idx], ...data.job, logs: data.job.logs || prevLogs };
        } else {
          state.telemetryJobs.unshift(data.job);
        }
        renderTelemetryHud();
      } else if (data.type === "job_log") {
        const target = state.telemetryJobs.find((j) => j.job_id === data.job_id);
        if (target) {
          target.logs = [...(target.logs || []), data.line].slice(-400);
          target.elapsed_sec = data.elapsed_sec;
          const logBox = document.getElementById(`log-${data.job_id}`);
          if (logBox) {
            logBox.textContent = target.logs.join("\n");
            logBox.scrollTop = logBox.scrollHeight;
          }
        }
      } else if (data.type === "jobs_cleared") {
        state.telemetryJobs = state.telemetryJobs.filter((j) => j.status === "RUNNING");
        renderTelemetryHud();
      } else if ((data.type === "ps4_model_changed" || data.type === "ps4_metrics" || data.type === "ps4_offline") && data.ps4) {
        updatePs4Ui(data.ps4);
      }
    };

    es.onerror = () => {
      // Browser EventSource reconnects automatically while open; if toggled OFF, close cleanly
      if (!state.telemetryEnabled) {
        disconnectTelemetryStream();
      }
    };

    state.elapsedTimer = setInterval(() => {
      if (!state.telemetryEnabled) return;
      let anyRunning = false;
      const nowSec = Date.now() / 1000;
      for (const j of state.telemetryJobs) {
        if (j.status === "RUNNING" && j.started_at) {
          anyRunning = true;
          j.elapsed_sec = Math.max(0, nowSec - j.started_at).toFixed(1);
          const el = document.getElementById(`elap-${j.job_id}`);
          if (el) el.textContent = `${j.elapsed_sec}s`;
        }
      }
      if (!anyRunning && !state.telemetryJobs.length) return;
    }, 1000);
  }

  function disconnectTelemetryStream() {
    if (state.telemetrySource) {
      state.telemetrySource.close();
      state.telemetrySource = null;
    }
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  async function setTelemetryPower(enabled) {
    state.telemetryEnabled = Boolean(enabled);
    if (!state.telemetryEnabled) {
      disconnectTelemetryStream();
    }
    try {
      await apiJson("/api/telemetry/toggle", { method: "POST", body: { enabled: state.telemetryEnabled } });
    } catch (_e) {
      // Ignore transient network errors
    }
    state.prefs.telemetry_enabled = state.telemetryEnabled;
    if ($("#tgl-telemetry-enabled")) $("#tgl-telemetry-enabled").checked = state.telemetryEnabled;
    if (state.telemetryEnabled) {
      connectTelemetryStream();
    }
    renderTelemetryHud();
    toast(`Agent Telemetry Engine: ${state.telemetryEnabled ? "ON (Live SSE + /proc)" : "OFF (Resource-Saving Pause)"}`);
  }

  function renderTelemetryHud() {
    const runningCount = state.telemetryJobs.filter((j) => j.status === "RUNNING").length;
    if ($("#telemetry-state-label")) $("#telemetry-state-label").textContent = state.telemetryEnabled ? "ON" : "OFF";
    if ($("#telemetry-running-count")) $("#telemetry-running-count").textContent = String(runningCount);
    if ($("#btn-hud-toggle-power")) $("#btn-hud-toggle-power").textContent = state.telemetryEnabled ? "ON" : "OFF";
    if ($("#hud-led")) $("#hud-led").classList.toggle("online", state.telemetryEnabled);
    if ($("#hud-subcount")) {
      $("#hud-subcount").textContent = state.telemetryEnabled ? `(${runningCount} active)` : "(PAUSED — 0 CPU/SSE)";
    }

    const list = $("#hud-jobs-list");
    if (!list) return;

    if (!state.telemetryEnabled) {
      list.innerHTML = `<div class="muted-label">Telemetry Engine is OFF (SSE disconnected &amp; /proc polling halted to save CPU/RAM). Click <strong>OFF</strong> above to resume live tracking.</div>`;
      return;
    }
    if (!state.telemetryJobs.length) {
      list.innerHTML = `<div class="muted-label">Telemetry stream active. Waiting for shell, RAG, browser, or escalation jobs...</div>`;
      return;
    }

    list.innerHTML = "";
    for (const j of state.telemetryJobs.slice(0, 40)) {
      const card = document.createElement("div");
      card.className = `job-card ${j.status}`;
      const isOpen = state.openLogJobs.has(j.job_id);
      const pidInfo = j.pid ? `PID ${j.pid} | CPU ${j.cpu_sec ?? 0}s | RSS ${j.rss_mb ?? 0}MB` : j.kind;
      card.innerHTML = `
        <div class="job-top">
          <strong style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(j.title)}</strong>
          <div class="inline-row" style="gap:4px; flex-shrink:0;">
            <span class="job-badge ${j.status}">${escapeHtml(j.status)}</span>
            ${
              j.status === "RUNNING"
                ? `<button type="button" class="crt-btn small danger" data-kill="${escapeHtml(j.job_id)}">KILL</button>`
                : ""
            }
            <button type="button" class="crt-btn small" data-logs="${escapeHtml(j.job_id)}">Logs</button>
          </div>
        </div>
        <div class="job-metrics-line">
          <span>[${escapeHtml(j.kind)}]</span>
          <span>${escapeHtml(pidInfo)}</span>
          <span id="elap-${escapeHtml(j.job_id)}">${j.elapsed_sec ?? 0}s</span>
        </div>
        <div class="job-logs" id="log-${escapeHtml(j.job_id)}" style="display:${isOpen ? "block" : "none"};">${escapeHtml(
        (j.logs || []).join("\n") || j.command || "(no output yet)"
      )}</div>
      `;
      card.querySelector("[data-kill]")?.addEventListener("click", async () => {
        await apiJson(`/api/telemetry/jobs/${encodeURIComponent(j.job_id)}/kill`, { method: "POST" });
        toast(`Sent SIGTERM -> SIGKILL to ${j.job_id}`);
      });
      card.querySelector("[data-logs]")?.addEventListener("click", () => {
        if (state.openLogJobs.has(j.job_id)) state.openLogJobs.delete(j.job_id);
        else state.openLogJobs.add(j.job_id);
        renderTelemetryHud();
      });
      list.appendChild(card);
    }
  }

  function toggleHudVisibility() {
    $("#telemetry-hud")?.classList.toggle("hidden");
  }

  function openTelemetryPopout() {
    window.open("/?popout=telemetry", "GarlicTelemetryHUD", "width=620,height=540,menubar=no,toolbar=no");
  }

  function bindHudControls() {
    $("#btn-telemetry-master")?.addEventListener("click", () => setTelemetryPower(!state.telemetryEnabled));
    $("#btn-hud-toggle-power")?.addEventListener("click", () => setTelemetryPower(!state.telemetryEnabled));
    $("#btn-hud-clear")?.addEventListener("click", async () => {
      await apiJson("/api/telemetry/clear", { method: "POST" });
    });
    $("#btn-hud-popout")?.addEventListener("click", openTelemetryPopout);
    $("#btn-hud-min")?.addEventListener("click", () => $("#telemetry-hud")?.classList.toggle("minimized"));
    $("#btn-hud-close")?.addEventListener("click", toggleHudVisibility);

    // Pointer-based floating drag
    const hud = $("#telemetry-hud");
    const handle = $("#hud-drag-handle");
    if (!hud || !handle) return;
    let dragging = false;
    let offsetX = 0;
    let offsetY = 0;

    handle.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button") || document.body.classList.contains("popout-telemetry")) return;
      dragging = true;
      const rect = hud.getBoundingClientRect();
      offsetX = e.clientX - rect.left;
      offsetY = e.clientY - rect.top;
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const x = Math.max(0, Math.min(window.innerWidth - 180, e.clientX - offsetX));
      const y = Math.max(0, Math.min(window.innerHeight - 48, e.clientY - offsetY));
      hud.style.left = `${x}px`;
      hud.style.top = `${y}px`;
      hud.style.right = "auto";
      hud.style.bottom = "auto";
    });
    handle.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  // =========================================================================
  // 6. MEMORY & RAG, RESEARCH & GITHUB, ESCALATION & WEB, SERVER & DOCTOR
  // =========================================================================
  async function refreshMemoryWorkspace() {
    try {
      const stats = await apiJson("/api/memory/stats");
      if ($("#mem-stat-docs")) $("#mem-stat-docs").textContent = String(stats.docs ?? 0);
      if ($("#mem-stat-chunks")) $("#mem-stat-chunks").textContent = String(stats.chunks ?? 0);
      if ($("#mem-stat-size")) $("#mem-stat-size").textContent = `${stats.size_kb ?? 0} KB (${stats.db_path})`;
      if ($("#mem-stat-core")) $("#mem-stat-core").textContent = `${stats.core_md_words ?? 0} words`;
      const cats = Object.entries(stats.categories || {})
        .map(([k, v]) => `${k}: ${v}`)
        .join(" | ");
      if ($("#mem-stat-cats")) $("#mem-stat-cats").textContent = cats || "No indexed files yet";

      const docsRes = await apiJson("/api/memory/docs");
      const sel = $("#mem-doc-selector");
      if (sel) {
        sel.innerHTML = `<option value="">-- Select Markdown Document (${docsRes.documents.length}) --</option>`;
        for (const d of docsRes.documents) {
          const opt = document.createElement("option");
          opt.value = d.source;
          opt.textContent = `${d.source} (${Math.round(d.size_bytes / 1024) || 1} KB)`;
          sel.appendChild(opt);
        }
      }
    } catch (err) {
      toast(`Memory stats failed: ${err.message}`);
    }
  }

  async function runMemoryIngest() {
    try {
      const res = await apiJson("/api/memory/ingest", { method: "POST" });
      toast(`FTS5 Ingest: ${res.updated_files} updated, ${res.new_chunks} new chunks`);
      await refreshMemoryWorkspace();
    } catch (err) {
      toast(`Ingest failed: ${err.message}`);
    }
  }

  async function runGitHubSync() {
    const username = $("#gh-username")?.value.trim() || "DynoGator";
    const noForks = Boolean($("#gh-noforks")?.checked);
    const out = $("#research-console");
    if (out) out.textContent = `Syncing GitHub portfolio for '${username}'... (Streaming live in Telemetry HUD)`;
    try {
      const res = await apiJson("/api/research/sync-github", {
        method: "POST",
        body: { username, no_forks: noForks },
      });
      if (out) out.textContent = res.output || JSON.stringify(res, null, 2);
      toast(`GitHub sync complete for ${username}`);
    } catch (err) {
      if (out) out.textContent = `Error: ${err.message}`;
    }
  }

  async function refreshEscalationWorkspace() {
    try {
      const data = await apiJson("/api/escalation/providers");
      if ($("#agy-cli-badge")) {
        $("#agy-cli-badge").textContent = data.agy?.available
          ? `agy: READY (${data.agy.binary})`
          : "agy: NOT FOUND ON PATH";
      }
      if ($("#agy-workspace") && !$("#agy-workspace").value) {
        $("#agy-workspace").value = data.agy?.workspace || "";
      }
    } catch (_e) {
      // Ignore
    }
  }

  async function refreshServerWorkspace() {
    try {
      const st = await apiJson("/api/system/status");
      if ($("#srv-hub-state")) {
        $("#srv-hub-state").textContent = `ONLINE (:${st.services.control_plane.port})`;
      }
      if ($("#srv-uptime")) {
        $("#srv-uptime").textContent = `PID ${st.pid} | Uptime ${st.uptime_sec}s | ${st.services.control_plane.systemd_state}`;
      }
      if ($("#srv-voice-state")) {
        const vs = st.services.voice || {};
        $("#srv-voice-state").textContent = vs.listening
          ? `VOICE ONLINE (:${vs.port || 8788})`
          : `VOICE STOPPED (:${vs.port || 8788})`;
      }
      if ($("#srv-afterglow-state")) {
        $("#srv-afterglow-state").textContent = st.services.afterglow.listening
          ? "Afterglow (:8000): ONLINE"
          : "Afterglow (:8000): STOPPED";
      }
      if ($("#srv-arch-label")) {
        $("#srv-arch-label").textContent = `${st.platform.arch} :: ${st.platform.accelerator}`;
      }
      await refreshLanFleet();
      if ($("#srv-res-label")) {
        const r = st.resources;
        $("#srv-res-label").textContent = `RAM ${r.ram_used_mb}/${r.ram_total_mb} MB | Disk Free ${r.disk_free_gb} GB | Load ${r.load_avg.join(", ")}`;
      }
      await refreshPs4Catalog();
      await refreshServerLogs();
    } catch (err) {
      toast(`System status error: ${err.message}`);
    }
  }

  async function refreshPs4Catalog() {
    const box = $("#ps4-catalog-box");
    const badge = $("#ps4-ftp-badge");
    const dualRow = $("#ps4-dual-switch-row");
    try {
      const cat = await apiJson("/api/ps4/catalog");
      if (badge) {
        badge.textContent = cat.ftp_online
          ? `FTP ${cat.ps4_host}:${cat.ps4_ftp_port} ONLINE`
          : `FTP ${cat.ps4_host}:${cat.ps4_ftp_port} STANDBY (Auto-Sync Armed)`;
      }
      if (dualRow) {
        const standby = cat.standby_models || [];
        if (standby.length) {
          dualRow.style.display = "flex";
          dualRow.innerHTML = `<span class="muted-label">Dual 9B/27B Hot-Switch Available:</span>`;
          for (const sm of standby) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "crt-btn small primary";
            b.textContent = `Switch PS4 Engine -> ${sm}`;
            b.addEventListener("click", async () => {
              toast(`Requesting PS4 engine switch to ${sm}...`);
              const r = await apiJson("/api/ps4/switch", { method: "POST", body: { model: sm } });
              toast(r.ok ? r.message || `Switching to ${sm}` : r.error);
              await refreshPs4Catalog();
            });
            dualRow.appendChild(b);
          }
        } else {
          dualRow.style.display = "none";
          dualRow.innerHTML = "";
        }
      }
      if (box) {
        const lines = [];
        for (const m of cat.roster || []) {
          const flags = [];
          if (m.active_now) flags.push("ACTIVE NOW (:8080)");
          else if (m.on_ps4) flags.push("ON PS4 (/data/garlic/models)");
          if (m.staged_locally) flags.push("STAGED READY ON HOST");
          const statusStr = flags.length ? flags.join(" | ") : "PENDING CONVERSION";
          lines.push(`[${m.family}] ${m.id}  ::  ${statusStr}\n    Source: ${m.source}\n    ${m.notes}`);
        }
        if ((cat.staged_pkgs || []).length) {
          lines.push("\n--- Verified PS4 Fake PKGs Staged on Host ---");
          for (const p of cat.staged_pkgs) {
            const gb = (p.size_bytes / 1073741824).toFixed(2);
            const vtag = p.verified ? `SHA-256 VERIFIED (${p.sha256.slice(0, 12)}...)` : "UNVERIFIED";
            const rtag = cat.remote_pkgs && cat.remote_pkgs[p.name] ? " | UPLOADED TO /data/pkg/" : "";
            lines.push(`  • ${p.name} (${gb} GiB) — ${vtag}${rtag}`);
          }
        }
        box.textContent = lines.join("\n\n");
      }
    } catch (err) {
      if (box) box.textContent = `Catalog load error: ${err.message}`;
    }
  }

  async function syncStagedModelsToPs4Ftp() {
    toast("Probing GoldHEN FTP (:2121) and syncing staged models...");
    try {
      const res = await apiJson("/api/ps4/sync-ftp", { method: "POST", body: { upload_pkgs: true } });
      if (res.ok) {
        toast(res.summary || "PS4 FTP model sync complete!");
      } else {
        toast(res.error || "GoldHEN FTP (:2121) not reachable yet.");
      }
      await refreshPs4Catalog();
    } catch (err) {
      toast(`FTP sync failed: ${err.message}`);
    }
  }

  async function refreshServerLogs() {
    const unit = $("#srv-log-unit")?.value || "garlic-ps4-hub.service";
    const box = $("#server-logs-box");
    try {
      const res = await apiJson(`/api/system/logs?unit=${encodeURIComponent(unit)}&lines=120`);
      if (box) box.textContent = (res.lines || []).join("\n") || "(no log lines)";
      if (box) box.scrollTop = box.scrollHeight;
    } catch (err) {
      if (box) box.textContent = `Failed to load logs: ${err.message}`;
    }
  }

  async function runDoctorDiagnostics() {
    const box = $("#doctor-output");
    if (box) box.textContent = "Running scripts/doctor.sh health diagnostics...";
    try {
      const res = await apiJson("/api/system/doctor", { method: "POST" });
      if (box) box.textContent = res.report || JSON.stringify(res, null, 2);
      toast(res.ok ? "System Doctor: ALL CHECKS PASSED" : "System Doctor reported warnings");
    } catch (err) {
      if (box) box.textContent = `Doctor error: ${err.message}`;
    }
  }

  async function controlService(action) {
    try {
      const res = await apiJson(`/api/system/service/${encodeURIComponent(action)}`, { method: "POST" });
      toast(res.message || `${action}: ${res.ok ? "OK" : res.error}`);
      setTimeout(refreshServerWorkspace, 1400);
    } catch (err) {
      toast(`Service action failed: ${err.message}`);
    }
  }

  // =========================================================================
  // 7. MODAL & EVENT WIRING
  // =========================================================================
  function openModal(title, htmlContent) {
    if ($("#modal-title")) $("#modal-title").textContent = title;
    if ($("#modal-body")) $("#modal-body").innerHTML = htmlContent;
    $("#modal-backdrop")?.classList.add("open");
  }

  function closeModal() {
    $("#modal-backdrop")?.classList.remove("open");
  }

  function bindWorkspaceControls() {
    $("#btn-modal-close")?.addEventListener("click", closeModal);
    $("#modal-backdrop")?.addEventListener("click", (e) => {
      if (e.target.id === "modal-backdrop") closeModal();
    });

    $("#btn-resync-ps4")?.addEventListener("click", resyncPs4Model);
    $("#btn-srv-resync")?.addEventListener("click", resyncPs4Model);
    $("#btn-new-session")?.addEventListener("click", startNewSession);
    $("#btn-hide-sidebar")?.addEventListener("click", toggleSidebar);
    $("#btn-open-sidebar")?.addEventListener("click", toggleSidebar);

    $("#session-search")?.addEventListener("input", (e) => refreshSessions(e.target.value));

    $("#chat-composer")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = $("#chat-input");
      if (!inp) return;
      const val = inp.value;
      if (!val.trim()) return;
      if (state.chatAbortController) {
        toast("A reply is still streaming. Abort it before sending another.");
        return;
      }
      inp.value = "";
      sendChatMessage(val);
    });

    $("#chat-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chat-composer")?.requestSubmit();
      }
    });

    $("#btn-stop-chat")?.addEventListener("click", () => {
      state.chatAbortController?.abort();
    });

    // Hub Security & LAN Access (client-side token storage)
    syncHubTokenControls();
    $("#btn-save-hub-token")?.addEventListener("click", () => {
      const v = ($("#inp-hub-token")?.value || "").trim();
      try {
        if (v) localStorage.setItem(AUTH_TOKEN_KEY, v);
        else localStorage.removeItem(AUTH_TOKEN_KEY);
      } catch (_e) {
        toast("localStorage unavailable; token not persisted.");
      }
      toast(v ? "Token saved for this browser. Reconnecting..." : "Token cleared.");
      setTimeout(() => location.reload(), 400);
    });
    $("#btn-clear-hub-token")?.addEventListener("click", () => {
      try {
        localStorage.removeItem(AUTH_TOKEN_KEY);
      } catch (_e) {
        /* ignore */
      }
      syncHubTokenControls();
      toast("Token cleared for this browser. Reloading...");
      setTimeout(() => location.reload(), 400);
    });

    // Neural Voice Stack Controls (AltGr Push-to-Talk + 75% Buffered TTS Queue + Selection Reader)
    bindNeuralVoiceControls();

    // Memory & RAG Tab Controls
    $("#btn-mem-ingest")?.addEventListener("click", runMemoryIngest);
    $("#btn-mem-refresh")?.addEventListener("click", refreshMemoryWorkspace);
    $("#btn-rag-search")?.addEventListener("click", async () => {
      const q = $("#rag-search-input")?.value.trim() || "";
      const cat = $("#rag-search-cat")?.value || "";
      const box = $("#rag-search-results");
      if (!q) return;
      try {
        const res = await apiJson(
          `/api/memory/search?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&limit=8`
        );
        if (!res.results.length) {
          box.textContent = `No FTS5 matches for '${q}'.`;
          return;
        }
        box.textContent = res.results
          .map(
            (r, i) =>
              `[${i + 1}] ${r.source} (${r.category} | bm25=${r.score})${r.tags ? ` [tags: ${r.tags}]` : ""}\n${r.content}`
          )
          .join("\n\n---\n\n");
      } catch (err) {
        box.textContent = `Search failed: ${err.message}`;
      }
    });
    $("#rag-search-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") $("#btn-rag-search")?.click();
    });

    $("#btn-rag-add-note")?.addEventListener("click", async () => {
      const text = $("#rag-note-text")?.value.trim() || "";
      if (!text) return toast("Enter note text first.");
      const category = $("#rag-note-cat")?.value || "technical_docs";
      const tags = $("#rag-note-tags")?.value || "";
      try {
        const res = await apiJson("/api/memory/add", {
          method: "POST",
          body: { text, category, tags },
        });
        $("#rag-note-text").value = "";
        toast(`Saved & indexed into ${res.file}`);
        await refreshMemoryWorkspace();
      } catch (err) {
        toast(`Save note failed: ${err.message}`);
      }
    });

    $("#mem-doc-selector")?.addEventListener("change", async (e) => {
      const src = e.target.value;
      const box = $("#mem-doc-viewer");
      if (!src || !box) return;
      try {
        const res = await apiJson(`/api/memory/doc?source=${encodeURIComponent(src)}`);
        box.textContent = res.content;
      } catch (err) {
        box.textContent = `Error reading ${src}: ${err.message}`;
      }
    });

    // Research & GitHub Tab Controls
    $("#btn-run-research")?.addEventListener("click", async () => {
      const source = $("#res-source")?.value || "arxiv";
      const query = $("#res-query")?.value.trim() || "";
      const tags = $("#res-tags")?.value.trim() || "";
      const limit = parseInt($("#res-limit")?.value || "5", 10);
      if (!query) return toast("Enter a research query first.");
      const out = $("#research-console");
      if (out) out.textContent = `Fetching ${source.toUpperCase()} for '${query}'...`;
      try {
        const res = await apiJson("/api/research/fetch", {
          method: "POST",
          body: { source, query, tags, limit },
        });
        if (out) out.textContent = res.output || JSON.stringify(res, null, 2);
        toast(`Indexed ${source.toUpperCase()} results into RAG.`);
      } catch (err) {
        if (out) out.textContent = `Error: ${err.message}`;
      }
    });

    $("#btn-run-gh-sync")?.addEventListener("click", runGitHubSync);

    // Escalation & Web Tab Controls
    $("#btn-web-run")?.addEventListener("click", async () => {
      const url = $("#web-url")?.value.trim() || "";
      if (!url) return toast("Enter a target URL.");
      const action = $("#web-action")?.value || "extract";
      const selector = $("#web-selector")?.value.trim() || "";
      const value = $("#web-value")?.value || "";
      const out = $("#web-output");
      const img = $("#web-screenshot-img");
      if (out) out.textContent = `Running Playwright ${action} on ${url}...`;
      if (img) img.style.display = "none";
      try {
        const res = await apiJson("/api/web/interact", {
          method: "POST",
          body: { url, action, selector, value },
        });
        if (out) out.textContent = res.ok ? res.summary : `Error: ${res.error}`;
        if (res.screenshot_url && img) {
          img.src = `${res.screenshot_url}?t=${Date.now()}`;
          img.style.display = "block";
        }
      } catch (err) {
        if (out) out.textContent = `Error: ${err.message}`;
      }
    });

    for (const btn of $$("[data-login-provider]")) {
      btn.addEventListener("click", async () => {
        const prov = btn.dataset.loginProvider;
        try {
          const res = await apiJson(`/api/escalation/login/${encodeURIComponent(prov)}`, { method: "POST" });
          toast(res.ok ? res.message : res.error);
        } catch (err) {
          toast(`Login browser error: ${err.message}`);
        }
      });
    }

    $("#btn-esc-llm")?.addEventListener("click", async () => {
      const provider = $("#esc-provider")?.value || "kimi";
      const prompt = $("#esc-llm-prompt")?.value.trim() || "";
      if (!prompt) return toast("Enter a prompt to escalate.");
      const out = $("#esc-llm-output");
      if (out) out.textContent = `Escalating to ${provider.toUpperCase()} via persistent Chromium session...`;
      try {
        const res = await apiJson("/api/escalation/llm", {
          method: "POST",
          body: { provider, prompt },
        });
        if (out) out.textContent = res.ok ? res.summary : `Action Needed: ${res.error}`;
      } catch (err) {
        if (out) out.textContent = `Error: ${err.message}`;
      }
    });

    $("#btn-esc-agy")?.addEventListener("click", async () => {
      const task = $("#agy-task")?.value.trim() || "";
      if (!task) return toast("Describe the coding or operations task for agy.");
      const mode = $("#agy-mode")?.value || "accept-edits";
      const workspace = $("#agy-workspace")?.value.trim() || undefined;
      const out = $("#agy-output");
      if (out) out.textContent = `Delegating to Antigravity CLI (agy --mode ${mode})... Watch live stream in Telemetry HUD.`;
      try {
        const res = await apiJson("/api/escalation/agy", {
          method: "POST",
          body: { task, mode, workspace },
        });
        if (out) out.textContent = res.summary || res.error || JSON.stringify(res, null, 2);
      } catch (err) {
        if (out) out.textContent = `Error: ${err.message}`;
      }
    });

    // Server & Diagnostics Controls
    $("#btn-save-ps4-endpoint")?.addEventListener("click", async () => {
      const host = $("#cfg-ps4-host")?.value.trim() || "";
      const port = parseInt($("#cfg-ps4-port")?.value || "8080", 10);
      if (!host) return toast("Enter PS4 IP or hostname.");
      try {
        const res = await apiJson("/api/config", {
          method: "PUT",
          body: { ps4: { host, port } },
        });
        updatePs4Ui(res.ps4_status);
        toast(`Updated PS4 endpoint -> ${host}:${port}`);
      } catch (err) {
        toast(`Save endpoint failed: ${err.message}`);
      }
    });

    $("#btn-save-model-profile")?.addEventListener("click", async () => {
      if (!state.ps4?.active_model_id || state.ps4.active_model_id === "disconnected") {
        return toast("No active PS4 model detected to save profile for.");
      }
      try {
        const res = await apiJson("/api/ps4/profile", {
          method: "PUT",
          body: {
            model_id: state.ps4.active_model_id,
            context_length: parseInt($("#prof-ctx")?.value || "16384", 10),
            max_output: parseInt($("#prof-max-out")?.value || "2048", 10),
            tool_calling_mode: $("#prof-tool-mode")?.value || "auto",
            reasoning_tag: $("#prof-reasoning-tag")?.value || "auto",
          },
        });
        updatePs4Ui(res.ps4);
        toast(`Saved profile overrides for ${res.model_id}`);
      } catch (err) {
        toast(`Save profile failed: ${err.message}`);
      }
    });

    $("#btn-run-doctor")?.addEventListener("click", runDoctorDiagnostics);
    $("#btn-refresh-catalog")?.addEventListener("click", refreshPs4Catalog);
    $("#btn-sync-ps4-ftp")?.addEventListener("click", syncStagedModelsToPs4Ftp);
    $("#btn-refresh-logs")?.addEventListener("click", refreshServerLogs);
    $("#srv-log-unit")?.addEventListener("change", refreshServerLogs);
    $("#btn-srv-restart-voice")?.addEventListener("click", async () => {
      await controlService("restart-voice");
      setTimeout(loadAvailableVoices, 2500);
    });
    $("#btn-srv-restart-afterglow")?.addEventListener("click", () => controlService("restart-afterglow"));
    $("#btn-srv-restart-hub")?.addEventListener("click", () => controlService("restart-hub"));
    $("#btn-lan-refresh")?.addEventListener("click", () => refreshLanFleet(true));
    $("#btn-pi5-realscan")?.addEventListener("click", () => runPi5Action({ action: "realscan", mode: "quick" }));
    $("#btn-pi5-doctor")?.addEventListener("click", () => runPi5Action({ action: "doctor" }));
    $("#btn-radio-platform")?.addEventListener("click", loadRadioPlatform);
    $("#btn-lan-exec")?.addEventListener("click", runLanExec);
    $("#lan-exec-cmd")?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") runLanExec();
    });
  }

  function formatLanFleet(data) {
    const lines = [];
    for (const dev of data.devices || []) {
      const state = dev.online ? "ONLINE" : "OFFLINE";
      lines.push(`${dev.name || dev.id}  ${dev.host || ""}  ${state}  ${dev.role || ""}`);
      if (dev.id === "nucbox") {
        for (const svc of dev.services || []) {
          const proc = svc.process ? ` (${svc.process})` : "";
          lines.push(`  :${svc.port} ${svc.name}${proc}`);
        }
      }
      if (dev.id === "pi5") {
        const picto = dev.picto || {};
        const listen = picto.listen_port == null ? "not seen in ss" : String(picto.listen_port);
        lines.push(`  picto-sight listen ${listen}  configured ${picto.configured_port}  match ${picto.port_matches_listener ? "yes" : "no"}`);
        if (picto.deck_reported_port) lines.push(`  deck page reports port ${picto.deck_reported_port}`);
        const hack = dev.hackrf || {};
        if (hack.present) {
          const bits = ["HackRF"];
          if (hack.board_id) bits.push(hack.board_id);
          if (hack.revision) bits.push(`rev ${hack.revision}`);
          if (hack.firmware) bits.push(`fw ${hack.firmware}`);
          lines.push(`  ${bits.join("  ")}`);
          if (hack.serial) lines.push(`  serial ${hack.serial}  source ${hack.source || "hackrf_info"}`);
          if (hack.open_error) lines.push(`  ${hack.open_error}`);
        } else if (dev.ssh && dev.ssh.ok) {
          lines.push("  hackrf_info did not find a HackRF");
        }
        const hailo = dev.hailo || {};
        if (hailo.present) {
          lines.push(`  ${hailo.board || "Hailo"}  ${hailo.architecture || ""}  fw ${hailo.firmware || ""}`);
        }
        const bridge = picto.bridge || {};
        if (Object.keys(bridge).length) {
          lines.push(`  bridge sdr ${bridge.active_sdr || ""}  gqrx ${bridge.gqrx || ""}  scanning ${bridge.scanning ? "yes" : "no"}`);
          if (bridge.hackrf_serial) lines.push(`  bridge serial ${bridge.hackrf_serial}`);
        }
        const units = dev.systemd || {};
        if (units["picto-sight-bridge.service"]) lines.push(`  picto-sight-bridge.service ${units["picto-sight-bridge.service"]}`);
        if (units["hailort.service"]) lines.push(`  hailort.service ${units["hailort.service"]}`);
        if (dev.ssh && dev.ssh.error) lines.push(`  ssh ${dev.ssh.error}`);
      }
      if (dev.id === "pixel9") {
        const tel = dev.telemetry || {};
        const c2 = dev.c2 || {};
        lines.push(`  DSLV ${c2.version || tel.version || ""}  ${c2.model || tel.node_id || ""}  node ${tel.node_id || c2.node_id || ""}`);
        lines.push(`  ports telemetry ${dev.ports?.telemetry}  c2 ${dev.ports?.c2}  receiver ${dev.ports?.receiver} (${dev.receiver_health_online ? "up" : "down"})`);
        if (tel.front_end) lines.push(`  front_end label ${tel.front_end}`);
        const sdr = tel.sdr || {};
        if (Object.keys(sdr).length) {
          lines.push(`  sdr open ${sdr.open ? "yes" : "no"}  rx ${sdr.rx ? "yes" : "no"}  kind ${sdr.kind || ""}  board ${sdr.board || ""}`);
        }
        const pipe = tel.pipeline || {};
        if (Object.keys(pipe).length) {
          lines.push(`  pipeline running ${pipe.running ? "yes" : "no"}  route ${pipe.route || ""}  primary ${pipe.primaryWritten ?? ""}`);
        }
        if (tel.baro_hpa != null) lines.push(`  baro ${tel.baro_hpa} hPa  heading ${tel.heading_deg}`);
        if (tel.gps) lines.push(`  gps ${JSON.stringify(tel.gps)}`);
      }
      if (dev.id === "ps4") {
        const health = dev.health || {};
        lines.push(`  inference :${dev.port} ${health.status || (dev.online ? "up" : "down")}  busy ${health.busy === true ? "yes" : "no"}  ftp :${dev.ftp_port} ${dev.ftp_open ? "open" : "closed"}`);
      }
      if (dev.id === "router") {
        lines.push(`  model ${dev.model || ""}  http ${dev.http ? "up" : "down"}  ssh ${dev.ssh?.ok ? "authenticated" : dev.ssh?.auth_failed ? "password rejected" : "not checked"}`);
      }
      lines.push("");
    }
    return lines.join("\n").trim();
  }

  async function refreshLanFleet(force) {
    const box = $("#lan-fleet-box");
    if (box && force) box.textContent = "Reading live devices...";
    try {
      const data = await apiJson("/api/lan/fleet" + (force ? "?refresh=true" : ""));
      if (box) box.textContent = formatLanFleet(data) || "No devices answered.";
      const pi = (data.devices || []).find((dev) => dev.id === "pi5");
      const link = $("#edge-pi5-link");
      if (link && pi?.picto?.deck_url) link.href = pi.picto.deck_url;
    } catch (err) {
      if (box) box.textContent = `LAN read failed: ${err.message}`;
    }
  }

  async function loadRadioPlatform() {
    const box = $("#radio-platform-box");
    if (box) {
      box.hidden = false;
      box.textContent = "Probing radios...";
    }
    try {
      const data = await apiJson("/api/radio/platform?host=both");
      if (box) box.textContent = data.summary || "Radio probe returned no summary.";
    } catch (err) {
      if (box) box.textContent = `Radio probe failed: ${err.message}`;
    }
  }

  async function runPi5Action(body) {
    const out = $("#lan-exec-out");
    if (out) out.textContent = `Pi 5 ${body.action}...`;
    try {
      const res = await apiJson("/api/lan/pi5/action", { method: "POST", body });
      if (out) out.textContent = res.output || res.error || JSON.stringify(res.device?.hackrf || res, null, 2);
      if (body.action === "hardware") await refreshLanFleet(true);
    } catch (err) {
      if (out) out.textContent = err.message;
    }
  }

  async function runLanExec() {
    const out = $("#lan-exec-out");
    const command = ($("#lan-exec-cmd")?.value || "").trim();
    if (!command) return;
    const device = $("#lan-exec-device")?.value || "pi5";
    const sudo = Boolean($("#lan-exec-sudo")?.checked);
    if (out) out.textContent = `Running on ${device}...`;
    try {
      const res = await apiJson("/api/lan/exec", { method: "POST", body: { device, command, sudo } });
      if (out) out.textContent = res.output || res.error || JSON.stringify(res);
    } catch (err) {
      if (out) out.textContent = err.message;
    }
  }

  // =========================================================================
  // 7B. LOCAL NEURAL VOICE STACK (AltGr Push-to-Talk + 75% Buffered TTS Queue)
  // =========================================================================
  const ABBREV_PROTECT_RE = /\b(Mr|Mrs|Ms|Dr|Prof|Sr|Sra|vs|etc|e\.g|i\.e|No|Fig|Eq|Vol|v\d+)\./gi;

  function cleanTextForSpeech(rawText) {
    let txt = String(rawText || "");
    txt = txt.replace(/<think>[\s\S]*?<\/think>/gi, " ");
    txt = txt.replace(/<thought>[\s\S]*?<\/thought>/gi, " ");
    txt = txt.replace(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/g, (_m, code) => {
      const trimmed = String(code || "").trim();
      return trimmed.length > 260 ? " Code block omitted for speech. " : ` ${trimmed} `;
    });
    txt = txt.replace(/`([^`]+)`/g, "$1");
    txt = txt.replace(/\[([^\]]+)\]\((https?:\/\/[^\)]+|file:\/\/[^\)]+)\)/g, "$1");
    txt = txt.replace(/https?:\/\/\S+/g, " link ");
    txt = txt.replace(/^#{1,6}\s+/gm, "");
    txt = txt.replace(/[*_~]{1,3}/g, "");
    txt = txt.replace(/[ \t]+/g, " ");
    return txt.trim();
  }

  function splitIntoTtsChunks(rawText) {
    const cleaned = cleanTextForSpeech(rawText);
    if (!cleaned) return [];

    const token = "\u0000DOT\u0000";
    const protectedTxt = cleaned.replace(ABBREV_PROTECT_RE, (m) => m.slice(0, -1) + token);

    const paragraphs = protectedTxt.split(/\n{2,}/);
    const rawSentences = [];
    for (const para of paragraphs) {
      const lineJoined = para.replace(/\n+/g, " ").trim();
      if (!lineJoined) continue;
      // Split at sentence-ending punctuation followed by whitespace (supports EN & ES ¿¡)
      const parts = lineJoined.split(/(?<=[.!?…]+)\s+(?=[¿¡"'(A-ZÁÉÍÓÚÜÑa-záéíóúüñ0-9])/);
      for (const p of parts) {
        const restored = p.replaceAll(token, ".").trim();
        if (!restored) continue;
        if (restored.length <= 260) {
          rawSentences.push(restored);
        } else {
          // Break very long sentences cleanly at clause boundaries
          const clauses = restored.split(/(?<=[,;:\u2014-])\s+/);
          let curClause = "";
          for (const cl of clauses) {
            if (curClause && (curClause.length + 1 + cl.length) > 230) {
              rawSentences.push(curClause.trim());
              curClause = cl;
            } else {
              curClause = curClause ? `${curClause} ${cl}` : cl;
            }
          }
          if (curClause.trim()) rawSentences.push(curClause.trim());
        }
      }
    }

    // Group into ~1-2 sentence chunks (~90-190 chars) for natural prosody & smooth prefetching
    const chunks = [];
    let acc = "";
    let accCount = 0;
    for (const sent of rawSentences) {
      if (!acc) {
        acc = sent;
        accCount = 1;
      } else if (accCount < 2 && (acc.length + 1 + sent.length) <= 195) {
        acc = `${acc} ${sent}`;
        accCount += 1;
      } else {
        chunks.push(acc);
        acc = sent;
        accCount = 1;
      }
    }
    if (acc) chunks.push(acc);
    return chunks;
  }

  function isDistributedVoiceId(voiceId) {
    return /^(edge|pi5|pixel|net|web):/i.test(String(voiceId || "").trim());
  }

  function isNetTtsActive(voiceId = "") {
    const v = String(voiceId || $("#sel-tts-voice")?.value || state.tts.voice || "").trim();
    // An explicit local or cloned voice always stays on the NucBox engine, even
    // while the Web+LAN toggle is on. Distributed ids (edge:/pi5:/pixel:) use the fast path.
    if (isDistributedVoiceId(v)) return true;
    if (v) return false;
    return Boolean($("#chk-net-tts")?.checked || state.prefs.net_tts_enabled);
  }

  async function setNetTtsMode(enabled, userInitiated = false) {
    const on = Boolean(enabled);
    state.prefs.net_tts_enabled = on;
    if ($("#chk-net-tts")) $("#chk-net-tts").checked = on;
    if ($("#tgl-net-tts")) $("#tgl-net-tts").checked = on;
    try {
      localStorage.setItem(NET_TTS_STORAGE_KEY, on ? "1" : "0");
    } catch (_e) {
      // Ignore
    }
    if (on && userInitiated && $("#chk-auto-tts") && !$("#chk-auto-tts").checked) {
      $("#chk-auto-tts").checked = true;
      try {
        localStorage.setItem("garlic_auto_tts", "1");
      } catch (_e) {
        // Ignore
      }
    }
    await persistUiPrefs({ net_tts_enabled: on }, true);
    await loadAvailableVoices();
    if (userInitiated) {
      toast(
        on
          ? `Distributed Web+LAN Fast TTS enabled (${state.tts.voice}) — early-start live audio active.`
          : "Switched to Local NucBox TTS (:8788)."
      );
    }
  }

  async function loadAvailableVoices() {
    const sel = $("#sel-tts-voice");
    if (!sel) return;

    const netMode = Boolean($("#chk-net-tts")?.checked || state.prefs.net_tts_enabled);
    let savedLocalVoice = state.prefs.tts_voice || "kokoro:af_heart";
    let savedNetVoice = state.prefs.net_tts_voice || "edge:en-US-AndrewMultilingualNeural";
    let activeVoice = "";
    try {
      savedLocalVoice = localStorage.getItem(VOICE_STORAGE_KEY) || savedLocalVoice;
      savedNetVoice = localStorage.getItem(NET_VOICE_STORAGE_KEY) || savedNetVoice;
      activeVoice = localStorage.getItem("garlic_tts_active_voice") || "";
    } catch (_e) {
      // Ignore storage error
    }
    const targetVoice = activeVoice || (netMode ? savedNetVoice : savedLocalVoice);

    try {
      const endpoint = netMode ? "/api/tts/voices" : "/v1/audio/voices";
      const data = await apiJson(endpoint);
      const voices = Array.isArray(data.voices) ? data.voices : [];
      if (!voices.length) return;
      state.voiceCatalog = voices;

      sel.innerHTML = "";
      if (netMode) {
        const webVoices = voices.filter((v) => v.tier === "lan_web" || String(v.id || "").startsWith("edge:"));
        const lanEdgeVoices = voices.filter((v) => v.tier === "lan_edge" || String(v.id || "").startsWith("pi5:"));
        const localVoices = voices.filter((v) => !webVoices.includes(v) && !lanEdgeVoices.includes(v));

        if (webVoices.length) {
          const grpWeb = document.createElement("optgroup");
          grpWeb.label = "Fast Web + LAN Neural Voices (Edge HD • Instant Stream)";
          for (const v of webVoices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.name;
            grpWeb.appendChild(opt);
          }
          sel.appendChild(grpWeb);
        }
        if (lanEdgeVoices.length) {
          const grpLan = document.createElement("optgroup");
          grpLan.label = "RasPi 5 LAN Hardware Neural Voices (Piper ONNX • Offline)";
          for (const v of lanEdgeVoices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.name;
            grpLan.appendChild(opt);
          }
          sel.appendChild(grpLan);
        }
        if (localVoices.length) {
          const grpLoc = document.createElement("optgroup");
          grpLoc.label = "Local NucBox Neural Voices (:8788)";
          for (const v of localVoices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.name;
            grpLoc.appendChild(opt);
          }
          sel.appendChild(grpLoc);
        }
      } else {
        const naturalVoices = voices.filter((v) => v.natural !== false);
        const synthVoices = voices.filter((v) => v.natural === false);

        if (naturalVoices.length) {
          const grpNatural = document.createElement("optgroup");
          grpNatural.label = "Natural Neural Voices (Kokoro / Chatterbox • 75% Pre-Buffer)";
          for (const v of naturalVoices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.name;
            grpNatural.appendChild(opt);
          }
          sel.appendChild(grpNatural);
        }

        if (synthVoices.length) {
          const grpSynth = document.createElement("optgroup");
          grpSynth.label = "Legacy Synthetic CPU Voices (Instant • Non-Natural)";
          for (const v of synthVoices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.name;
            grpSynth.appendChild(opt);
          }
          sel.appendChild(grpSynth);
        }
      }

      const validIds = new Set(voices.map((v) => v.id));
      const chosen = validIds.has(targetVoice) ? targetVoice : (data.default_voice || voices[0].id);
      sel.value = chosen;
      state.tts.voice = chosen;
    } catch (_err) {
      // Keep fallback options if voice backend is warming up
      state.tts.voice = targetVoice;
    }
  }

  function saveTtsQueueSnapshot() {
    try {
      if (state.tts.status === "IDLE" || !state.tts.chunks.length) {
        localStorage.removeItem(TTS_STORAGE_KEY);
        return;
      }
      const payload = {
        messageId: state.tts.messageId,
        chunks: state.tts.chunks,
        currentIndex: state.tts.currentIndex,
        voice: state.tts.voice,
        status: state.tts.status === "PLAYING" || state.tts.status === "BUFFERING" ? "PAUSED" : state.tts.status,
        updatedAt: Date.now(),
      };
      localStorage.setItem(TTS_STORAGE_KEY, JSON.stringify(payload));
    } catch (_e) {
      // Ignore storage quota issues
    }
  }

  function restoreSavedTtsQueueSnapshot() {
    try {
      const raw = localStorage.getItem(TTS_STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (
        !saved ||
        !Array.isArray(saved.chunks) ||
        !saved.chunks.length ||
        typeof saved.currentIndex !== "number" ||
        saved.currentIndex >= saved.chunks.length
      ) {
        localStorage.removeItem(TTS_STORAGE_KEY);
        return;
      }
      state.tts.messageId = saved.messageId || null;
      state.tts.chunks = saved.chunks;
      state.tts.currentIndex = Math.max(0, saved.currentIndex);
      state.tts.startIndex = state.tts.currentIndex;
      state.tts.voice = saved.voice || state.tts.voice;
      state.tts.status = "PAUSED";
      state.tts.bufferedPct = 0;
      state.tts.bufferedCount = 0;
      updateTtsTransportUi(`READY TO RESUME :: Sentence ${state.tts.currentIndex + 1}/${state.tts.chunks.length}`);
    } catch (_e) {
      // Ignore corrupt snapshot
    }
  }

  function updateActiveMessageHighlight() {
    for (const card of $$("#chat-messages .msg-card")) {
      const active = state.tts.status !== "IDLE" && state.tts.messageId && card.dataset.msgId === state.tts.messageId;
      card.classList.toggle("tts-active-card", Boolean(active));
    }
  }

  function updateTtsTransportUi(customText = "") {
    const bar = $("#tts-transport-bar");
    if (!bar) return;

    const st = state.tts.status;
    if (st === "IDLE") {
      bar.style.display = "none";
      updateActiveMessageHighlight();
      return;
    }

    bar.style.display = "flex";
    const led = $("#tts-status-led");
    const txt = $("#tts-status-text");
    const fill = $("#tts-buffer-fill");
    const badge = $("#tts-chunk-badge");
    const playNowBtn = $("#btn-tts-play-now");
    const pauseResumeBtn = $("#btn-tts-pause-resume");

    if (led) {
      led.classList.toggle("online", st === "PLAYING");
      led.classList.toggle("warn", st === "BUFFERING" || st === "PAUSED");
    }
    if (fill) {
      fill.style.width = `${Math.max(0, Math.min(100, state.tts.bufferedPct))}%`;
      fill.classList.toggle("buffering", st === "BUFFERING");
    }
    if (badge) {
      const idxDisp = Math.min(state.tts.chunks.length, state.tts.currentIndex + 1);
      badge.textContent = `${idxDisp}/${state.tts.chunks.length} (${state.tts.bufferedPct}% buf)`;
    }
    if (playNowBtn) {
      playNowBtn.style.display = st === "BUFFERING" && state.tts.bufferedCount > 0 ? "inline-flex" : "none";
    }
    if (pauseResumeBtn) {
      pauseResumeBtn.textContent = st === "PAUSED" || st === "ERROR" ? "Resume" : "Pause";
      pauseResumeBtn.classList.toggle("primary", st === "PAUSED" || st === "ERROR");
    }
    if (txt) {
      if (customText) {
        txt.textContent = customText;
      } else if (st === "BUFFERING") {
        txt.textContent = `BUFFERING NEURAL AUDIO: ${state.tts.bufferedPct}% / ${state.tts.bufferPctTarget}% (${state.tts.bufferedCount} ready)...`;
      } else if (st === "PLAYING") {
        const nodeTag = state.tts.lastComputeNode
          ? ` [${state.tts.lastComputeNode}${state.tts.lastSynthesisMs ? ` • ${state.tts.lastSynthesisMs}ms` : ""}]`
          : "";
        const liveTag = state.tts.isLiveStreaming ? " • LIVE STREAM" : "";
        txt.textContent = `SPEAKING${nodeTag}${liveTag} :: Sentence ${state.tts.currentIndex + 1}/${state.tts.chunks.length}`;
      } else if (st === "PAUSED") {
        txt.textContent = `PAUSED :: Sentence ${state.tts.currentIndex + 1}/${state.tts.chunks.length} (Click Resume)`;
      } else if (st === "ERROR") {
        txt.textContent = `INTERRUPTED :: Sentence ${state.tts.currentIndex + 1}/${state.tts.chunks.length} (Click Resume)`;
      }
    }
    updateActiveMessageHighlight();
  }

  function cleanupActiveAudioElement() {
    if (state.tts.activeAudio) {
      try {
        state.tts.activeAudio.onended = null;
        state.tts.activeAudio.onerror = null;
        state.tts.activeAudio.pause();
        state.tts.activeAudio.removeAttribute("src");
      } catch (_e) {
        // Ignore
      }
      state.tts.activeAudio = null;
    }
    if (state.tts.activeObjectUrl) {
      try {
        URL.revokeObjectURL(state.tts.activeObjectUrl);
      } catch (_e) {
        // Ignore
      }
      state.tts.activeObjectUrl = null;
    }
  }

  function stopTtsQueue(clearSaved = true) {
    state.tts.runId += 1;
    if (state.tts.prefetchAbort) {
      try {
        state.tts.prefetchAbort.abort();
      } catch (_e) {
        // Ignore
      }
      state.tts.prefetchAbort = null;
    }
    cleanupActiveAudioElement();
    state.tts.audioBlobs.clear();
    state.tts.status = "IDLE";
    state.tts.isLiveStreaming = false;
    state.tts.bufferedPct = 0;
    state.tts.bufferedCount = 0;
    state.tts.forcePlayNow = false;
    if (state.tts.wakeGate) {
      const fn = state.tts.wakeGate;
      state.tts.wakeGate = null;
      fn();
    }
    if (clearSaved) {
      state.tts.chunks = [];
      state.tts.currentIndex = 0;
      state.tts.messageId = null;
      try {
        localStorage.removeItem(TTS_STORAGE_KEY);
      } catch (_e) {
        // Ignore
      }
    }
    updateTtsTransportUi();
  }

  async function synthesizeChunkWithRetry(chunkText, voiceId, signal, onRetryStatus) {
    const maxRetries = 2; // 3 total attempts (initial + 2 auto-retries)
    const useNetTts = isNetTtsActive(voiceId);
    let lastErr = null;

    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      if (signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      try {
        const resp = await fetch("/v1/audio/speech", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          signal,
          body: JSON.stringify({
            input: chunkText,
            voice: voiceId || "default",
            language: "auto",
            net_tts: useNetTts,
            // MP3 skips the ffmpeg WAV transcode (~12x smaller, first byte much sooner).
            response_format: useNetTts ? "mp3" : "wav",
            speed: 1.0,
          }),
        });
        if (!resp.ok) {
          const errTxt = await resp.text();
          throw new Error(`HTTP ${resp.status}: ${errTxt.slice(0, 160)}`);
        }
        const cNode = resp.headers.get("x-compute-node");
        const vEng = resp.headers.get("x-voice-engine");
        const sMs = resp.headers.get("x-synthesis-ms");
        if (cNode) state.tts.lastComputeNode = cNode;
        if (vEng) state.tts.lastVoiceEngine = vEng;
        if (sMs) state.tts.lastSynthesisMs = sMs;
        const blob = await resp.blob();
        if (!blob || blob.size < 32) {
          throw new Error("Received empty audio payload");
        }
        return blob;
      } catch (err) {
        if (err.name === "AbortError" || signal?.aborted) throw err;
        lastErr = err;
        if (attempt < maxRetries) {
          onRetryStatus?.(attempt + 1, maxRetries, err);
          await new Promise((r) => setTimeout(r, (useNetTts ? 220 : 550) * (attempt + 1)));
        }
      }
    }
    throw lastErr || new Error("TTS synthesis failed");
  }

  function speakViaBrowserWebSpeechFallback(text, runId) {
    return new Promise((resolve) => {
      if (state.tts.runId !== runId || !("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") {
        resolve("skipped");
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance(text);
        utt.rate = 1.04;
        utt.onend = () => resolve("ended");
        utt.onerror = () => resolve("error");
        window.speechSynthesis.speak(utt);
      } catch (_e) {
        resolve("error");
      }
    });
  }

  function createLiveStreamTtsSession() {
    const voiceId = $("#sel-tts-voice")?.value || state.tts.voice || "edge:en-US-AndrewMultilingualNeural";
    stopTtsQueue(false);
    const runId = state.tts.runId + 1;
    state.tts.runId = runId;
    state.tts.chunks = [];
    state.tts.currentIndex = 0;
    state.tts.startIndex = 0;
    state.tts.voice = voiceId;
    state.tts.messageId = "live-streaming";
    state.tts.status = "IDLE";
    state.tts.isLiveStreaming = true;
    state.tts.bufferPctTarget = 0;
    state.tts.bufferedPct = 0;
    state.tts.bufferedCount = 0;
    state.tts.audioBlobs = new Map();

    const abortCtrl = new AbortController();
    state.tts.prefetchAbort = abortCtrl;

    let consumedCleanLen = 0;
    let streamComplete = false;
    let nextSynthIndex = 0;
    let activeSynthWorkers = 0;
    let playbackLoopStarted = false;
    const MAX_PARALLEL_SYNTH = 2;

    const wakePlayback = () => {
      if (state.tts.wakeGate) {
        const fn = state.tts.wakeGate;
        state.tts.wakeGate = null;
        fn();
      }
    };

    const waitPlaybackWake = () =>
      new Promise((resolve) => {
        state.tts.wakeGate = resolve;
      });

    function stripOpenCodeFence(raw) {
      const fences = raw.split("```");
      // Odd number of segments = all fences closed; even number = trailing fence still open!
      if (fences.length % 2 === 1) {
        return raw;
      }
      return fences.slice(0, -1).join("```");
    }

    function pumpPrefetchWorkers() {
      while (
        activeSynthWorkers < MAX_PARALLEL_SYNTH &&
        nextSynthIndex < state.tts.chunks.length &&
        state.tts.runId === runId &&
        !abortCtrl.signal.aborted
      ) {
        const idx = nextSynthIndex;
        nextSynthIndex += 1;
        if (idx < state.tts.currentIndex || state.tts.audioBlobs.has(idx)) continue;
        activeSynthWorkers += 1;
        const textToSpeak = state.tts.chunks[idx];

        (async () => {
          try {
            const blob = await synthesizeChunkWithRetry(textToSpeak, voiceId, abortCtrl.signal);
            if (state.tts.runId !== runId || abortCtrl.signal.aborted) return;
            state.tts.audioBlobs.set(idx, blob);
            state.tts.bufferedCount = state.tts.audioBlobs.size;
            state.tts.bufferedPct = Math.min(
              100,
              Math.round(((state.tts.currentIndex + state.tts.audioBlobs.size) / Math.max(1, state.tts.chunks.length)) * 100)
            );
            updateTtsTransportUi();
            wakePlayback();
          } catch (_err) {
            if (state.tts.runId !== runId || abortCtrl.signal.aborted) return;
            // Mark fallback marker so playback loop uses Web Speech API or skips cleanly without hanging
            state.tts.audioBlobs.set(idx, { browserFallbackText: textToSpeak });
            wakePlayback();
          } finally {
            activeSynthWorkers = Math.max(0, activeSynthWorkers - 1);
            if (state.tts.runId === runId && !abortCtrl.signal.aborted) {
              pumpPrefetchWorkers();
              wakePlayback();
            }
          }
        })();
      }
    }

    async function runLivePlaybackLoop() {
      if (playbackLoopStarted) return;
      playbackLoopStarted = true;
      state.tts.status = "BUFFERING";
      updateTtsTransportUi("STREAMING VOICE :: Synthesizing opening sentence...");

      while (state.tts.runId === runId && !abortCtrl.signal.aborted) {
        if (state.tts.status === "PAUSED") {
          await waitPlaybackWake();
          if (state.tts.runId !== runId) return;
          continue;
        }
        const idx = state.tts.currentIndex;
        if (idx >= state.tts.chunks.length) {
          if (streamComplete && activeSynthWorkers === 0) {
            break;
          }
          await waitPlaybackWake();
          continue;
        }
        if (!state.tts.audioBlobs.has(idx)) {
          state.tts.status = "BUFFERING";
          updateTtsTransportUi(`STREAMING VOICE :: Buffering sentence ${idx + 1}...`);
          pumpPrefetchWorkers();
          await waitPlaybackWake();
          continue;
        }
        if (state.tts.runId !== runId) return;
        if (state.tts.status === "PAUSED") continue;

        const item = state.tts.audioBlobs.get(idx);
        state.tts.status = "PLAYING";
        updateTtsTransportUi();

        try {
          if (item && item.browserFallbackText) {
            await speakViaBrowserWebSpeechFallback(item.browserFallbackText, runId);
          } else if (item) {
            const outcome = await playSingleBlob(item, runId);
            if (state.tts.runId !== runId || outcome === "cancelled") return;
          }
        } catch (_playErr) {
          if (state.tts.runId !== runId) return;
          if (state.tts.status === "PAUSED") continue;
        }

        state.tts.audioBlobs.delete(idx);
        state.tts.currentIndex = idx + 1;
      }

      if (state.tts.runId === runId) {
        stopTtsQueue(true);
      }
    }

    function pushNewChunk(chunkStr) {
      const c = (chunkStr || "").trim();
      if (!c) return;
      state.tts.chunks.push(c);
      pumpPrefetchWorkers();
      runLivePlaybackLoop();
      wakePlayback();
    }

    return {
      feed(rawAccText, isFinal = false) {
        if (state.tts.runId !== runId || abortCtrl.signal.aborted) return;
        const safeRaw = isFinal ? rawAccText : stripOpenCodeFence(rawAccText || "");
        const cleaned = cleanTextForSpeech(safeRaw);
        if (cleaned.length <= consumedCleanLen && !isFinal) return;

        let unconsumed = cleaned.slice(consumedCleanLen);
        while (unconsumed.length > 0) {
          const isFirstChunk = state.tts.chunks.length === 0;
          // Fast First Breath: speak opening sentence or clause >= 38 chars right away,
          // including word-final sentence punctuation before the next token's leading space arrives!
          const boundaryRe = isFirstChunk
            ? /([.!?…]+\s+|\n+|(?<=.{38,})[,;:\u2014-]\s+|(?<=.{36,})(?<!\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|Inc|Ltd|St|Fig|No))(?<=[A-Za-z]{2})[.!?…]+$)/
            : /([.!?…]+\s+|\n{2,}|(?<=.{150,})[,;:\u2014-]\s+|(?<=.{60,})(?<!\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|Inc|Ltd|St|Fig|No))(?<=[A-Za-z]{2})[.!?…]+$)/;
          const m = boundaryRe.exec(unconsumed);
          if (!m) break;
          const cutEnd = m.index + m[0].length;
          const piece = unconsumed.slice(0, cutEnd).trim();
          consumedCleanLen += cutEnd;
          unconsumed = unconsumed.slice(cutEnd);
          if (piece) pushNewChunk(piece);
        }

        if (isFinal) {
          const tail = cleaned.slice(consumedCleanLen).trim();
          if (tail) {
            consumedCleanLen = cleaned.length;
            pushNewChunk(tail);
          }
          streamComplete = true;
          state.tts.isLiveStreaming = false;
          wakePlayback();
          if (state.tts.chunks.length === 0) {
            stopTtsQueue(true);
          }
        }
      },
      finish(finalText, msgId) {
        if (state.tts.runId !== runId) return;
        if (msgId) state.tts.messageId = msgId;
        this.feed(finalText || "", true);
      },
      abort() {
        if (state.tts.runId === runId) {
          stopTtsQueue(true);
        }
      },
    };
  }

  function playSingleBlob(blob, runId) {
    return new Promise((resolve, reject) => {
      if (state.tts.runId !== runId) return resolve("cancelled");
      cleanupActiveAudioElement();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      state.tts.activeObjectUrl = url;
      state.tts.activeAudio = audio;

      audio.onended = () => {
        cleanupActiveAudioElement();
        resolve("ended");
      };
      audio.onerror = () => {
        cleanupActiveAudioElement();
        reject(new Error("Browser audio decode/playback error"));
      };

      const playPromise = audio.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch((err) => {
          cleanupActiveAudioElement();
          reject(err);
        });
      }
    });
  }

  async function enqueueTtsPassage(rawText, opts = {}) {
    const prebuiltChunks = Array.isArray(opts.chunks) ? opts.chunks : splitIntoTtsChunks(rawText);
    if (!prebuiltChunks.length) {
      return toast("No speakable text found.");
    }

    const startIdx = Math.max(0, Math.min(prebuiltChunks.length - 1, Number(opts.startIndex || 0)));
    const voiceId = opts.voice || $("#sel-tts-voice")?.value || state.tts.voice || "edge:en-US-AndrewMultilingualNeural";
    const msgId = opts.messageId ?? null;

    // Stop any previous run cleanly without wiping our new state
    stopTtsQueue(false);

    const runId = state.tts.runId + 1;
    state.tts.runId = runId;
    state.tts.chunks = prebuiltChunks;
    state.tts.currentIndex = startIdx;
    state.tts.startIndex = startIdx;
    state.tts.voice = voiceId;
    state.tts.messageId = msgId;
    state.tts.status = "BUFFERING";
    state.tts.bufferedPct = 0;
    state.tts.bufferedCount = 0;
    state.tts.forcePlayNow = false;
    state.tts.audioBlobs = new Map();

    const abortCtrl = new AbortController();
    state.tts.prefetchAbort = abortCtrl;

    const remainingSlices = prebuiltChunks.slice(startIdx);
    const totalCharsToRead = Math.max(1, remainingSlices.reduce((acc, c) => acc + c.length, 0));
    // Per-engine pre-buffer target: realtime engines (Piper/Kokoro) synthesize faster than
    // playback, so ~25% is enough to start speaking immediately; CPU zero-shot cloning
    // (Chatterbox) still wants 75%. A user-customized tts_buffer_pct pref (anything != the
    // 75 factory default) overrides the engine recommendation.
    const voiceMeta = state.voiceCatalog.find((v) => v.id === voiceId);
    const useFastNet = isNetTtsActive(voiceId);
    const enginePct =
      useFastNet
        ? 0
        : voiceMeta?.recommended_buffer_pct !== undefined
          ? Number(voiceMeta.recommended_buffer_pct)
          : 75;
    const userPct = Number(state.prefs?.tts_buffer_pct) || 75;
    const effBufferPct = useFastNet ? 0 : userPct !== 75 ? userPct : enginePct;
    state.tts.bufferPctTarget = effBufferPct;
    const targetCharsBuf = Math.ceil(totalCharsToRead * (effBufferPct / 100));
    let bufferedChars = 0;
    let prefetchDone = false;
    let prefetchError = null;

    const notifyWaiters = () => {
      if (state.tts.wakeGate) {
        const fn = state.tts.wakeGate;
        state.tts.wakeGate = null;
        fn();
      }
    };

    const waitForWake = () =>
      new Promise((resolve) => {
        state.tts.wakeGate = resolve;
      });

    saveTtsQueueSnapshot();
    updateTtsTransportUi();

    // Background Prefetch Pool (2 parallel workers across RasPi 5 + Pixel/Web when Net TTS is active;
    // 1 sequential worker for legacy local NucBox voices).
    const workerConcurrency = useFastNet ? 2 : 1;
    let nextQueueIdx = startIdx;
    const prefetchTask = (async () => {
      const runWorker = async () => {
        while (state.tts.runId === runId && !abortCtrl.signal.aborted) {
          if (nextQueueIdx < state.tts.currentIndex) {
            nextQueueIdx = state.tts.currentIndex;
          }
          const i = nextQueueIdx;
          if (i >= prebuiltChunks.length) return;
          nextQueueIdx += 1;
          if (state.tts.audioBlobs.has(i)) continue;

          try {
            const blob = await synthesizeChunkWithRetry(
              prebuiltChunks[i],
              voiceId,
              abortCtrl.signal,
              (retryNum, maxRet) => {
                if (state.tts.runId === runId) {
                  updateTtsTransportUi(
                    `RETRYING CHUNK ${i + 1}/${prebuiltChunks.length} (${retryNum}/${maxRet})...`
                  );
                }
              }
            );
            if (state.tts.runId !== runId || abortCtrl.signal.aborted) return;
            state.tts.audioBlobs.set(i, blob);
            bufferedChars += prebuiltChunks[i].length;
            state.tts.bufferedCount = state.tts.audioBlobs.size;
            state.tts.bufferedPct = Math.min(100, Math.round((bufferedChars / totalCharsToRead) * 100));
            updateTtsTransportUi();
            notifyWaiters();
          } catch (err) {
            if (err.name === "AbortError" || abortCtrl.signal.aborted || state.tts.runId !== runId) return;
            prefetchError = err;
            notifyWaiters();
            return;
          }
        }
      };
      await Promise.all(Array.from({ length: workerConcurrency }, () => runWorker()));
      prefetchDone = true;
      state.tts.bufferedPct = 100;
      if (state.tts.runId === runId) updateTtsTransportUi();
      notifyWaiters();
    })();

    // Wait until >= 75% of the text to be read is buffered (or 100% if finished, or Play Now clicked)
    while (state.tts.runId === runId && !abortCtrl.signal.aborted) {
      const hasFirstChunk = state.tts.audioBlobs.has(state.tts.currentIndex);
      const reachedBufferTarget = bufferedChars >= targetCharsBuf || prefetchDone;
      if (hasFirstChunk && (reachedBufferTarget || state.tts.forcePlayNow)) {
        break;
      }
      if (prefetchError && !hasFirstChunk) {
        state.tts.status = "ERROR";
        saveTtsQueueSnapshot();
        updateTtsTransportUi(`TTS ERROR at Sentence ${state.tts.currentIndex + 1} — Click Resume to Retry`);
        toast(`TTS synthesis paused: ${prefetchError.message}`);
        return;
      }
      await waitForWake();
    }

    // Seamless Sentence Playback Loop
    while (state.tts.runId === runId && state.tts.currentIndex < prebuiltChunks.length) {
      if (state.tts.status === "PAUSED") {
        await waitForWake();
        if (state.tts.runId !== runId) return;
        continue;
      }

      const idx = state.tts.currentIndex;
      while (state.tts.runId === runId && !state.tts.audioBlobs.has(idx)) {
        if (prefetchError || prefetchDone) {
          state.tts.status = "ERROR";
          saveTtsQueueSnapshot();
          updateTtsTransportUi(`TTS PAUSED at Sentence ${idx + 1} — Click Resume`);
          if (prefetchError) toast(`TTS error: ${prefetchError.message}`);
          return;
        }
        state.tts.status = "BUFFERING";
        updateTtsTransportUi(`BUFFERING SENTENCE ${idx + 1}/${prebuiltChunks.length}...`);
        await waitForWake();
      }
      if (state.tts.runId !== runId) return;
      if (state.tts.status === "PAUSED") continue;

      const blob = state.tts.audioBlobs.get(idx);
      state.tts.status = "PLAYING";
      saveTtsQueueSnapshot();
      updateTtsTransportUi();

      try {
        const outcome = await playSingleBlob(blob, runId);
        if (state.tts.runId !== runId || outcome === "cancelled") return;
      } catch (err) {
        if (state.tts.runId !== runId) return;
        // If pause/skip happened mid-play, handle gracefully
        if (state.tts.status === "PAUSED") continue;
        state.tts.status = "ERROR";
        saveTtsQueueSnapshot();
        updateTtsTransportUi(`AUDIO INTERRUPTED at Sentence ${idx + 1} — Click Resume`);
        toast(`Audio playback interrupted: ${err.message}`);
        return;
      }

      // Free played blob behind current cursor to cap browser RAM usage
      state.tts.audioBlobs.delete(idx);
      state.tts.currentIndex = idx + 1;
      saveTtsQueueSnapshot();
    }

    await prefetchTask.catch(() => {});
    if (state.tts.runId === runId && state.tts.currentIndex >= prebuiltChunks.length) {
      stopTtsQueue(true);
    }
  }

  function pauseOrResumeTtsQueue() {
    const st = state.tts.status;
    if (st === "PLAYING") {
      if (state.tts.activeAudio && !state.tts.activeAudio.paused) {
        state.tts.activeAudio.pause();
      }
      state.tts.status = "PAUSED";
      saveTtsQueueSnapshot();
      updateTtsTransportUi();
      return;
    }

    if (st === "BUFFERING") {
      state.tts.status = "PAUSED";
      saveTtsQueueSnapshot();
      updateTtsTransportUi();
      return;
    }

    if (st === "PAUSED" || st === "ERROR") {
      // If activeAudio element is still loaded and merely paused mid-sentence, resume instantaneously
      if (state.tts.activeAudio && state.tts.activeAudio.paused && state.tts.activeObjectUrl) {
        state.tts.status = "PLAYING";
        state.tts.activeAudio.play().catch(() => {
          enqueueTtsPassage("", {
            chunks: state.tts.chunks,
            startIndex: state.tts.currentIndex,
            voice: state.tts.voice,
            messageId: state.tts.messageId,
          });
        });
        updateTtsTransportUi();
        return;
      }
      // Otherwise re-enter queue cleanly from exact saved sentence index
      if (state.tts.chunks.length && state.tts.currentIndex < state.tts.chunks.length) {
        enqueueTtsPassage("", {
          chunks: state.tts.chunks,
          startIndex: state.tts.currentIndex,
          voice: $("#sel-tts-voice")?.value || state.tts.voice,
          messageId: state.tts.messageId,
        });
      }
    }
  }

  function skipTtsSentence() {
    if (!state.tts.chunks.length) return;
    const nextIdx = state.tts.currentIndex + 1;
    if (nextIdx >= state.tts.chunks.length) {
      stopTtsQueue(true);
      return;
    }
    // If next chunk is already buffered in RAM, switch immediately without losing prefetched cache!
    if (state.tts.audioBlobs.has(nextIdx) && state.tts.status === "PLAYING") {
      state.tts.audioBlobs.delete(state.tts.currentIndex);
      state.tts.currentIndex = nextIdx;
      saveTtsQueueSnapshot();
      if (state.tts.activeAudio) {
        // Trigger onended path cleanly
        const onEnded = state.tts.activeAudio.onended;
        cleanupActiveAudioElement();
        state.tts.currentIndex = nextIdx - 1; // Loop increments by 1 after playSingleBlob resolves
        if (onEnded) onEnded();
      }
      return;
    }
    enqueueTtsPassage("", {
      chunks: state.tts.chunks,
      startIndex: nextIdx,
      voice: $("#sel-tts-voice")?.value || state.tts.voice,
      messageId: state.tts.messageId,
    });
  }

  // --- Single-Key AltGr (e.code === "AltRight") & Pointer Hold Push-to-Talk ---
  function updateMicUi() {
    const btn = $("#btn-voice-input");
    const lbl = $("#mic-btn-label");
    if (!btn || !lbl) return;
    btn.classList.toggle("recording", state.ptt.recording);
    btn.classList.toggle("transcribing", state.ptt.transcribing);
    if (state.ptt.recording) {
      lbl.textContent = state.ptt.triggerSource === "toggle" ? "REC [Tap Stop]" : "REC [AltGr]";
    } else if (state.ptt.transcribing) {
      lbl.textContent = "Transcribing...";
    } else {
      lbl.textContent = "Mic [AltGr]";
    }
  }

  function pickRecorderMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const c of candidates) {
      if (typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(c)) {
        return c;
      }
    }
    return "";
  }

  async function startPushToTalk(source = "AltGr") {
    if (state.ptt.recording || state.ptt.starting || state.ptt.transcribing) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast("Microphone capture requires a secure context (http://127.0.0.1:8787 or HTTPS).");
      return;
    }

    state.ptt.wantRecording = true;
    state.ptt.starting = true;
    state.ptt.triggerSource = source;

    try {
      let stream = state.ptt.mediaStream;
      const streamAlive = stream && stream.getAudioTracks().some((t) => t.readyState === "live");
      if (!streamAlive) {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
        state.ptt.mediaStream = stream;
      }

      // If key/button was already released while getUserMedia prompt/init was resolving, abort cleanly
      if (!state.ptt.wantRecording) {
        state.ptt.starting = false;
        updateMicUi();
        return;
      }

      const mimeType = pickRecorderMimeType();
      const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.ptt.chunks = [];
      state.ptt.mimeType = rec.mimeType || mimeType || "audio/webm";
      state.ptt.mediaRecorder = rec;
      state.ptt.recording = true;
      state.ptt.starting = false;
      updateMicUi();

      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          state.ptt.chunks.push(ev.data);
        }
      };

      rec.onstop = async () => {
        state.ptt.recording = false;
        state.ptt.wantRecording = false;
        const chunks = state.ptt.chunks.slice();
        state.ptt.chunks = [];
        if (!chunks.length) {
          updateMicUi();
          return;
        }
        const blob = new Blob(chunks, { type: state.ptt.mimeType || "audio/webm" });
        if (blob.size < 32) {
          updateMicUi();
          return;
        }
        await submitAudioForTranscription(blob);
      };

      rec.start(100);
    } catch (err) {
      state.ptt.starting = false;
      state.ptt.recording = false;
      state.ptt.wantRecording = false;
      updateMicUi();
      toast(`Microphone error: ${err.message}`);
    }
  }

  function stopPushToTalk() {
    state.ptt.wantRecording = false;
    if (!state.ptt.recording || !state.ptt.mediaRecorder) return;
    try {
      if (state.ptt.mediaRecorder.state !== "inactive") {
        state.ptt.mediaRecorder.stop();
      }
    } catch (_e) {
      state.ptt.recording = false;
      updateMicUi();
    }
  }

  function insertTranscriptIntoComposer(transcript) {
    const clean = String(transcript || "").trim();
    const inp = $("#chat-input");
    if (!inp || !clean) return;

    const start = typeof inp.selectionStart === "number" ? inp.selectionStart : inp.value.length;
    const end = typeof inp.selectionEnd === "number" ? inp.selectionEnd : inp.value.length;
    const before = inp.value.slice(0, start);
    const after = inp.value.slice(end);
    const needLeadSpace = before.length > 0 && !/\s$/.test(before);
    const needTrailSpace = after.length > 0 && !/^\s/.test(after);
    const piece = `${needLeadSpace ? " " : ""}${clean}${needTrailSpace ? " " : ""}`;

    inp.value = before + piece + after;
    const newCursor = (before + piece).length;
    inp.focus();
    inp.setSelectionRange(newCursor, newCursor);

    if ($("#chk-ptt-autosend")?.checked) {
      $("#chat-composer")?.requestSubmit();
    }
  }

  async function submitAudioForTranscription(blob) {
    state.ptt.transcribing = true;
    updateMicUi();
    try {
      const ext = (blob.type || "").includes("ogg")
        ? "ogg"
        : (blob.type || "").includes("mp4")
        ? "m4a"
        : (blob.type || "").includes("wav")
        ? "wav"
        : "webm";
      const fd = new FormData();
      fd.append("file", blob, `ptt_capture.${ext}`);

      const resp = await fetch("/v1/audio/transcriptions", {
        method: "POST",
        headers: authHeaders({}),
        body: fd,
      });
      if (!resp.ok) {
        const errTxt = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errTxt.slice(0, 160)}`);
      }
      const data = await resp.json();
      const transcript = String(data.text || "").trim();
      if (transcript) {
        switchTab("chat");
        insertTranscriptIntoComposer(transcript);
        toast(`Transcribed (${(data.language || "auto").toUpperCase()}): "${transcript.slice(0, 64)}"`);
      } else {
        toast("No speech detected in audio clip.");
        $("#chat-input")?.focus();
      }
    } catch (err) {
      toast(`STT transcription failed: ${err.message}`);
      $("#chat-input")?.focus();
    } finally {
      state.ptt.transcribing = false;
      updateMicUi();
    }
  }

  // --- Floating Text Selection Context Menu ("Read Selection" & "Read From Here -> End") ---
  function hideSelectionPopover() {
    const pop = $("#tts-selection-popover");
    if (pop) pop.style.display = "none";
    state.tts.selectionPayload = null;
  }

  function evaluateChatTextSelection() {
    const pop = $("#tts-selection-popover");
    if (!pop) return;

    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      hideSelectionPopover();
      return;
    }

    const selectedText = sel.toString().trim();
    if (selectedText.length < 2) {
      hideSelectionPopover();
      return;
    }

    const range = sel.getRangeAt(0);
    const startEl = range.startContainer.nodeType === 1 ? range.startContainer : range.startContainer.parentElement;
    const endEl = range.endContainer.nodeType === 1 ? range.endContainer : range.endContainer.parentElement;
    const bodyEl = startEl?.closest("#chat-messages .msg-body");
    if (!bodyEl || endEl?.closest("#chat-messages .msg-body") !== bodyEl) {
      hideSelectionPopover();
      return;
    }

    // Slice accurately from user's selection start to the end of the message body
    const tailRange = document.createRange();
    tailRange.selectNodeContents(bodyEl);
    tailRange.setStart(range.startContainer, range.startOffset);
    const fromHereText = tailRange.toString().trim() || selectedText;
    const cardEl = bodyEl.closest(".msg-card");
    const messageId = cardEl?.dataset.msgId || null;

    state.tts.selectionPayload = { selectedText, fromHereText, messageId };

    const rect = range.getBoundingClientRect();
    pop.style.display = "inline-flex";
    const popRect = pop.getBoundingClientRect();
    const topCandidate = rect.top - (popRect.height || 34) - 8;
    const topPos = topCandidate >= 8 ? topCandidate : Math.min(window.innerHeight - 44, rect.bottom + 8);
    const leftPos = Math.max(8, Math.min(window.innerWidth - (popRect.width || 270) - 8, rect.left));
    pop.style.top = `${Math.round(topPos)}px`;
    pop.style.left = `${Math.round(leftPos)}px`;
  }

  function bindNeuralVoiceControls() {
    // 1. Global Single-Key AltGr (e.code === "AltRight") Hold-to-Record / Release-to-Transcribe
    window.addEventListener(
      "keydown",
      (e) => {
        if (e.code === "AltRight") {
          e.preventDefault();
          e.stopPropagation();
          if (e.repeat) return;
          startPushToTalk("AltGr");
        }
      },
      true
    );

    window.addEventListener(
      "keyup",
      (e) => {
        if (e.code === "AltRight") {
          e.preventDefault();
          e.stopPropagation();
          if ((state.ptt.recording || state.ptt.starting) && state.ptt.triggerSource === "AltGr") {
            stopPushToTalk();
          }
        }
      },
      true
    );

    window.addEventListener("blur", () => {
      if (state.ptt.recording && state.ptt.triggerSource === "AltGr") {
        stopPushToTalk();
      }
    });

    // 2. Mic Button Pointer Hold (with tap-toggle fallback on mobile/mouse)
    const micBtn = $("#btn-voice-input");
    micBtn?.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      if (state.ptt.recording && state.ptt.triggerSource === "toggle") {
        stopPushToTalk();
        return;
      }
      state.ptt.pointerDownAt = performance.now();
      startPushToTalk("pointer");
    });

    window.addEventListener("pointerup", () => {
      if (!state.ptt.recording || state.ptt.triggerSource !== "pointer") return;
      const heldMs = performance.now() - state.ptt.pointerDownAt;
      if (heldMs < 220) {
        // Short click/tap enters toggle-record mode until clicked again
        state.ptt.triggerSource = "toggle";
        updateMicUi();
      } else {
        stopPushToTalk();
      }
    });

    window.addEventListener("pointercancel", () => {
      if (state.ptt.recording && state.ptt.triggerSource === "pointer") {
        stopPushToTalk();
      }
    });

    // 3. Voice Selector & Toggles Persistence
    try {
      const savedAutoTts = localStorage.getItem("garlic_auto_tts");
      if (savedAutoTts !== null && $("#chk-auto-tts")) {
        $("#chk-auto-tts").checked = savedAutoTts === "1";
      }
      const savedAutoSend = localStorage.getItem("garlic_ptt_autosend");
      if (savedAutoSend !== null && $("#chk-ptt-autosend")) {
        $("#chk-ptt-autosend").checked = savedAutoSend === "1";
      }
      const savedNetTts = localStorage.getItem(NET_TTS_STORAGE_KEY);
      if (savedNetTts !== null) {
        const netOn = savedNetTts === "1";
        state.prefs.net_tts_enabled = netOn;
        if ($("#chk-net-tts")) $("#chk-net-tts").checked = netOn;
        if ($("#tgl-net-tts")) $("#tgl-net-tts").checked = netOn;
      }
    } catch (_e) {
      // Ignore
    }

    $("#chk-net-tts")?.addEventListener("change", (e) => {
      setNetTtsMode(Boolean(e.target.checked), true);
    });

    $("#chk-auto-tts")?.addEventListener("change", (e) => {
      try {
        localStorage.setItem("garlic_auto_tts", e.target.checked ? "1" : "0");
      } catch (_err) {
        // Ignore
      }
    });

    $("#chk-ptt-autosend")?.addEventListener("change", (e) => {
      const val = Boolean(e.target.checked);
      try {
        localStorage.setItem("garlic_ptt_autosend", val ? "1" : "0");
      } catch (_err) {
        // Ignore
      }
      persistUiPrefs({ ptt_auto_send: val });
    });

    $("#sel-tts-voice")?.addEventListener("change", (e) => {
      const v = e.target.value;
      state.tts.voice = v;
      const isDist = isDistributedVoiceId(v);
      try {
        localStorage.setItem("garlic_tts_active_voice", v);
        if (isDist) localStorage.setItem(NET_VOICE_STORAGE_KEY, v);
        else localStorage.setItem(VOICE_STORAGE_KEY, v);
      } catch (_err) {
        // Ignore
      }
      if (isDist) {
        state.prefs.net_tts_enabled = true;
        if ($("#chk-net-tts")) $("#chk-net-tts").checked = true;
        if ($("#tgl-net-tts")) $("#tgl-net-tts").checked = true;
        try {
          localStorage.setItem(NET_TTS_STORAGE_KEY, "1");
        } catch (_err) {
          // Ignore
        }
        persistUiPrefs({ net_tts_voice: v, net_tts_enabled: true });
      } else {
        // A local/cloned voice is honored as selected. Turn the fast-path toggle off
        // so reload restores this voice instead of jumping back to the network default.
        state.prefs.net_tts_enabled = false;
        if ($("#chk-net-tts")) $("#chk-net-tts").checked = false;
        if ($("#tgl-net-tts")) $("#tgl-net-tts").checked = false;
        try {
          localStorage.setItem(NET_TTS_STORAGE_KEY, "0");
        } catch (_err) {
          // Ignore
        }
        persistUiPrefs({ tts_voice: v, net_tts_enabled: false });
      }
      toast(`Active Neural Voice: ${e.target.selectedOptions?.[0]?.textContent || v}`);
    });

    // 4. TTS Transport Controls (Play Now, Pause/Resume, Skip Sentence, Stop)
    $("#btn-tts-play-now")?.addEventListener("click", () => {
      state.tts.forcePlayNow = true;
      if (state.tts.wakeGate) {
        const fn = state.tts.wakeGate;
        state.tts.wakeGate = null;
        fn();
      }
    });
    $("#btn-tts-pause-resume")?.addEventListener("click", pauseOrResumeTtsQueue);
    $("#btn-tts-skip")?.addEventListener("click", skipTtsSentence);
    $("#btn-tts-stop")?.addEventListener("click", () => stopTtsQueue(true));

    // 5. Floating Highlight Selection Context Toolbar ("Read Selection" / "Read From Here -> End")
    $("#chat-messages")?.addEventListener("mouseup", () => setTimeout(evaluateChatTextSelection, 15));
    $("#chat-messages")?.addEventListener("keyup", () => setTimeout(evaluateChatTextSelection, 15));
    $("#chat-messages")?.addEventListener("touchend", () => setTimeout(evaluateChatTextSelection, 60));
    $("#chat-messages")?.addEventListener("scroll", hideSelectionPopover);

    document.addEventListener("mousedown", (e) => {
      if (!e.target.closest("#tts-selection-popover")) {
        const sel = window.getSelection();
        if (!sel || sel.isCollapsed) hideSelectionPopover();
      }
    });

    $("#btn-tts-read-selection")?.addEventListener("mousedown", (e) => {
      // Prevent mousedown from collapsing text selection before click fires
      e.preventDefault();
    });
    $("#btn-tts-read-from-here")?.addEventListener("mousedown", (e) => {
      e.preventDefault();
    });

    $("#btn-tts-read-selection")?.addEventListener("click", () => {
      const payload = state.tts.selectionPayload;
      if (!payload?.selectedText) return;
      const { selectedText, messageId } = payload;
      hideSelectionPopover();
      enqueueTtsPassage(selectedText, { messageId, startIndex: 0 });
    });

    $("#btn-tts-read-from-here")?.addEventListener("click", () => {
      const payload = state.tts.selectionPayload;
      if (!payload?.fromHereText) return;
      const { fromHereText, messageId } = payload;
      hideSelectionPopover();
      enqueueTtsPassage(fromHereText, { messageId, startIndex: 0 });
    });

    // Expose clean programmatic hook for E2E verification tests
    window.__garlicVoice = {
      splitIntoTtsChunks,
      enqueueTtsPassage,
      pauseOrResumeTtsQueue,
      skipTtsSentence,
      stopTtsQueue,
      submitAudioForTranscription,
      insertTranscriptIntoComposer,
      evaluateChatTextSelection,
      getState: () => ({
        status: state.tts.status,
        voice: state.tts.voice,
        chunks: state.tts.chunks,
        currentIndex: state.tts.currentIndex,
        bufferedPct: state.tts.bufferedPct,
        bufferedCount: state.tts.bufferedCount,
        bufferPctTarget: state.tts.bufferPctTarget,
        isLiveStreaming: state.tts.isLiveStreaming,
        lastComputeNode: state.tts.lastComputeNode,
        lastVoiceEngine: state.tts.lastVoiceEngine,
        pttRecording: state.ptt.recording,
        pttTranscribing: state.ptt.transcribing,
      }),
      setNetTtsMode,
    };
  }

  // =========================================================================
  // 8. BOOTSTRAP
  // =========================================================================
  async function init() {
    const params = new URLSearchParams(window.location.search);
    if (params.get("popout") === "telemetry") {
      document.body.classList.add("popout-telemetry");
    }

    // Apply cached localStorage theme immediately to avoid any flash
    try {
      const cached = localStorage.getItem("garlic_ui_prefs");
      if (cached) {
        applyUiPrefs(JSON.parse(cached), false);
      } else {
        applyUiPrefs(DEFAULT_PREFS, false);
      }
    } catch (_e) {
      applyUiPrefs(DEFAULT_PREFS, false);
    }

    bindMenusAndTabs();
    bindSettingsEvents();
    bindHudControls();
    bindWorkspaceControls();

    // Auto-collapse session sidebar on narrow mobile screens initially
    if (window.innerWidth <= 960) {
      $("#session-sidebar")?.classList.add("collapsed");
    }

    try {
      const serverPrefs = await apiJson("/api/ui-prefs");
      state.telemetryEnabled = Boolean(serverPrefs.telemetry_enabled ?? true);
      applyUiPrefs(serverPrefs, true);
    } catch (_e) {
      syncSettingsControls();
    }

    // Web+LAN TTS reads the answer aloud unless the operator explicitly turned Read Aloud off.
    if (state.prefs.net_tts_enabled && $("#chk-auto-tts")) {
      let savedAuto = null;
      try {
        savedAuto = localStorage.getItem("garlic_auto_tts");
      } catch (_e) {
        savedAuto = null;
      }
      if (savedAuto !== "0") {
        $("#chk-auto-tts").checked = true;
        try {
          localStorage.setItem("garlic_auto_tts", "1");
        } catch (_err) {
          // Ignore
        }
      }
    }

    try {
      const health = await apiJson("/api/health");
      updatePs4Ui(health.ps4);
      state.telemetryEnabled = Boolean(health.telemetry_enabled ?? state.telemetryEnabled);
    } catch (_e) {
      // Server still booting
    }

    if (state.telemetryEnabled) {
      connectTelemetryStream();
    } else {
      renderTelemetryHud();
    }

    await loadAvailableVoices();
    await refreshSessions();
    renderChatMessages();
    restoreSavedTtsQueueSnapshot();

    // Lightweight fallback PS4 status poll every 12s (keeps status fresh even when Telemetry is OFF)
    setInterval(async () => {
      if (document.hidden || state.chatAbortController) return;
      try {
        const ps4 = await apiJson("/api/ps4/status");
        updatePs4Ui(ps4);
      } catch (_e) {
        // Ignore transient offline
      }
    }, 12000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
