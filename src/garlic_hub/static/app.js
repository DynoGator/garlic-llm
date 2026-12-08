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
  };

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
    telemetryJobs: [],
    openLogJobs: new Set(),
    elapsedTimer: null,
    savePrefsTimer: null,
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

  function renderFormattedText(raw) {
    // Safe lightweight code-fence & inline-code formatter
    const escaped = escapeHtml(raw);
    const withBlocks = escaped.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_m, _lang, code) => {
      return `<pre><code>${code}</code></pre>`;
    });
    return withBlocks.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  }

  async function apiJson(url, opts = {}) {
    const headers = { ...(opts.headers || {}) };
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, { ...opts, headers });
    if (!resp.ok) {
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
        <div class="msg-card assistant">
          <div class="msg-header">
            <span>GARLIC::CONTROL_PLANE</span>
            <span>MODEL-AGNOSTIC ENGINE READY</span>
          </div>
          <div class="msg-body">Connected to Host Control Plane. Active PS4 Pro target: <code>${escapeHtml(activeModel)}</code>.
Swap models anytime on the PS4 Pro — session history, dynamic context budgets, RAG memory (<code>mem.py</code>), webpage interaction, subscription web LLM escalation, and Antigravity CLI (<code>/agy</code>) persist seamlessly.</div>
        </div>
      `;
      return;
    }

    for (const m of state.messages) {
      if (m.role === "tool") continue; // Rendered inline inside preceding assistant card or tool trace
      const card = document.createElement("div");
      card.className = `msg-card ${m.role === "user" ? "user" : "assistant"}`;
      const roleLabel = m.role === "user" ? "OPERATOR" : `PS4 :: ${m.model || "ASSISTANT"}`;
      let inner = `<div class="msg-header"><span>${escapeHtml(roleLabel)}</span></div>`;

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
          inner += `
            <details class="tool-box">
              <summary>Tool Call :: ${escapeHtml(fn.name || "tool")}</summary>
              <div class="tool-content">${escapeHtml(fn.arguments || "{}")}</div>
            </details>
          `;
        }
      }
      inner += `<div class="msg-body">${renderFormattedText(m.content || "")}</div>`;
      card.innerHTML = inner;
      box.appendChild(card);
    }
    box.scrollTop = box.scrollHeight;
  }

  async function sendChatMessage(text) {
    const clean = (text || "").trim();
    if (!clean || state.chatAbortController) return;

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

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ac.signal,
        body: JSON.stringify({
          thread_id: state.activeThreadId,
          title: state.activeTitle,
          messages: state.messages,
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

          if (evt.type === "ps4_status" && evt.ps4) {
            updatePs4Ui(evt.ps4);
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
            if (evt.model) finalModel = evt.model;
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

      if ($("#chk-auto-tts")?.checked && accContent && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance(accContent.slice(0, 600));
        window.speechSynthesis.speak(utt);
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        toast(`Stream error: ${err.message}`);
      }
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

    const es = new EventSource("/api/telemetry/stream");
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
      if ($("#srv-afterglow-state")) {
        $("#srv-afterglow-state").textContent = st.services.afterglow.listening ? "ONLINE (:8000)" : "STOPPED";
      }
      if ($("#srv-arch-label")) {
        $("#srv-arch-label").textContent = `${st.platform.arch} :: ${st.platform.accelerator}`;
      }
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

    // Optional Browser Speech-to-Text Voice Input
    $("#btn-voice-input")?.addEventListener("click", () => {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        return toast("Browser SpeechRecognition API is unavailable in this browser.");
      }
      const rec = new SR();
      rec.lang = "en-US";
      rec.interimResults = false;
      toast("Listening via microphone...");
      rec.onresult = (ev) => {
        const transcript = ev.results?.[0]?.[0]?.transcript || "";
        const inp = $("#chat-input");
        if (inp && transcript) {
          inp.value = inp.value ? `${inp.value} ${transcript}` : transcript;
          inp.focus();
        }
      };
      rec.onerror = (ev) => toast(`Voice input: ${ev.error}`);
      rec.start();
    });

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
    $("#btn-srv-restart-afterglow")?.addEventListener("click", () => controlService("restart-afterglow"));
    $("#btn-srv-restart-hub")?.addEventListener("click", () => controlService("restart-hub"));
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

    await refreshSessions();
    renderChatMessages();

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
