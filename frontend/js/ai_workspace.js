/**
 * AI Score Assistant Drawer + Unified Google Gemini / Custom API / Local MLX Account Modal.
 */
const LLM_STORAGE_KEY = "strumcraft_llm_cfg_v1";

export function createAiWorkspace({
  $,
  state,
  player,
  escHtml,
  renderAll,
  syncLoopStateToPlayer,
  syncSectionBarLoopState,
}) {
  let localLlmStatus = { installed: false, cached: false, display_name: "本地 Qwen2.5" };
  let aiAccountState = {
    provider: "local",
    model: "",
    base_url: "",
    account_label: "本地离线模型",
    account_email: "",
    masked_key: "",
    connected: false,
    display_name: "本地 Qwen2.5",
    oauth_configured: false,
  };
  let selectedAcctTab = "google";
  let selectedGoogleModel = "gemini-2.5-flash";

  function loadLlmConfig() {
    try {
      const raw = localStorage.getItem(LLM_STORAGE_KEY);
      return raw ? JSON.parse(raw) : { base_url: "", model: "", api_key: "" };
    } catch (_) {
      return { base_url: "", model: "", api_key: "" };
    }
  }

  function updateAiFocusBar() {
    const txt = $("aiFocusText");
    if (!txt) return;
    if (!state.spec) {
      txt.textContent = "等待加载曲谱";
      return;
    }
    const idx = state.activeMeasureIdx;
    if (idx >= 0 && state.spec.measures?.[idx]) {
      const m = state.spec.measures[idx];
      const ch = (m.play_chords || []).map((c) => c.symbol).join(" / ") || "N";
      txt.textContent = `当前聚焦：第 ${idx + 1} 小节（${ch} · ${m.events?.length || 0} 拍点）`;
    } else {
      txt.textContent = `已同步全曲 ${state.spec.measures?.length || 0} 小节六线谱 · 点选小节可精准精修`;
    }
  }

  function updateAiModeBadge(cfg) {
    const badge = $("aiModeBadge");
    const hdrBtn = $("btnOpenAiAccount");
    const hdrDot = $("headerAiAcctDot");
    const hdrLbl = $("headerAiAcctLabel");
    const isCloud = aiAccountState.provider === "google" || aiAccountState.provider === "openai_compat";
    const hasExt = Boolean(cfg?.base_url && cfg?.model);
    const label = isCloud
      ? aiAccountState.display_name
      : hasExt
        ? cfg.model
        : localLlmStatus.installed
          ? localLlmStatus.display_name || "本地 Qwen2.5"
          : "内置引擎";

    if (badge) {
      badge.textContent = label;
      badge.classList.toggle("is-llm", isCloud || hasExt || Boolean(localLlmStatus.installed));
    }
    if (hdrBtn && hdrLbl && hdrDot) {
      hdrBtn.classList.toggle("is-cloud", isCloud);
      hdrDot.classList.toggle("connected", Boolean(aiAccountState.connected || isCloud));
      hdrLbl.textContent = isCloud ? label : "模型登录";
    }
  }

  function renderAiAccountModalState() {
    const acct = aiAccountState;
    const isCloud = acct.provider === "google" || acct.provider === "openai_compat";
    if ($("modalAiAcctDot")) $("modalAiAcctDot").classList.toggle("connected", Boolean(acct.connected));
    if ($("modalAiAcctName")) $("modalAiAcctName").textContent = acct.display_name || "本地离线模型";
    if ($("modalAiAcctMeta")) {
      if (acct.provider === "google") {
        const who = acct.account_email || acct.account_label || "Google Gemini";
        const keyPart = acct.masked_key
          ? ` · Key ${acct.masked_key}`
          : acct.auth_mode === "oauth"
            ? " · Google OAuth 已授权"
            : "";
        $("modalAiAcctMeta").textContent = `当前已连接 ${who}${keyPart}`;
      } else if (acct.provider === "openai_compat") {
        $("modalAiAcctMeta").textContent = `当前已连接 ${acct.base_url || "自定义 API"}${acct.masked_key ? ` · Key ${acct.masked_key}` : ""}`;
      } else {
        $("modalAiAcctMeta").textContent = acct.connected
          ? "本地 Apple Silicon 离线模型已就绪，无需 API Key"
          : "未连接外部大模型，建议连接 Google Gemini 获得最强编曲审修";
      }
    }
    $("btnLogoutAiAccount")?.classList.toggle("hidden", !isCloud);

    if ($("googleOAuthHint")) {
      $("googleOAuthHint").textContent = acct.oauth_configured
        ? "点击上方按钮直接使用你的 Google 账号授权登录 Gemini"
        : "未配置服务端 OAuth Client ID，可直接粘贴 Google AI Studio 免费 Key 一键连接";
    }
    if ($("localModelTitle")) {
      $("localModelTitle").textContent = localLlmStatus.display_name || "本地 Qwen2.5-3B";
    }

    if ($("acctGoogleKey")) {
      $("acctGoogleKey").value = "";
      $("acctGoogleKey").placeholder =
        acct.provider === "google" && acct.masked_key
          ? `已保存 Key（${acct.masked_key}），留空则保持不变`
          : "AIzaSy...（仅受限保存在本机）";
    }
    if ($("acctGoogleEmail") && acct.provider === "google") {
      $("acctGoogleEmail").value = acct.account_email || "";
    }
    if (acct.provider === "google" && acct.model) {
      selectedGoogleModel = acct.model;
    }
    document.querySelectorAll("#googleModelCards .ai-model-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.model === selectedGoogleModel);
    });

    if (acct.provider === "openai_compat") {
      if ($("acctCompatUrl")) $("acctCompatUrl").value = acct.base_url || "";
      if ($("acctCompatModel")) $("acctCompatModel").value = acct.model || "";
      if ($("acctCompatKey")) {
        $("acctCompatKey").value = "";
        $("acctCompatKey").placeholder = acct.masked_key
          ? `已保存 Key（${acct.masked_key}），留空则保持不变`
          : "sk-...";
      }
    }
  }

  function switchAiAcctTab(provider) {
    selectedAcctTab = provider;
    document.querySelectorAll("#aiAcctTabs .ai-acct-tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.provider === provider);
    });
    $("aiPaneGoogle")?.classList.toggle("hidden", provider !== "google");
    $("aiPaneCompat")?.classList.toggle("hidden", provider !== "openai_compat");
    $("aiPaneLocal")?.classList.toggle("hidden", provider !== "local");
    $("aiAcctTestStatus")?.classList.add("hidden");
  }

  function buildAiAccountPayloadFromModal() {
    if (selectedAcctTab === "google") {
      return {
        provider: "google",
        model: selectedGoogleModel,
        api_key: $("acctGoogleKey")?.value.trim() || undefined,
        account_email: $("acctGoogleEmail")?.value.trim() || undefined,
      };
    }
    if (selectedAcctTab === "openai_compat") {
      return {
        provider: "openai_compat",
        base_url: $("acctCompatUrl")?.value.trim() || "",
        model: $("acctCompatModel")?.value.trim() || "",
        api_key: $("acctCompatKey")?.value.trim() || undefined,
      };
    }
    return { provider: "local" };
  }

  function showAiAcctStatus(kind, msg) {
    const el = $("aiAcctTestStatus");
    if (!el) return;
    el.className = `ai-acct-test-status ${kind}`;
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function openAiAccountModal() {
    renderAiAccountModalState();
    switchAiAcctTab(aiAccountState.provider === "openai_compat" ? "openai_compat" : "google");
    $("aiAccountModal")?.classList.remove("hidden");
  }

  async function refreshAiLocalStatus() {
    try {
      const res = await fetch("/api/ai/status");
      if (res.ok) {
        const data = await res.json();
        localLlmStatus = data;
        if (data.account) aiAccountState = data.account;
        updateAiModeBadge(loadLlmConfig());
        renderAiAccountModalState();
      }
    } catch (_) {}
  }

  function formatAiMarkdown(raw) {
    let s = escHtml(raw || "");
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\n/g, "<br />");
    return s;
  }

  function appendAiBubble(role, text, appliedChanges = [], opts = {}) {
    const log = $("aiChatLog");
    if (!log) return null;
    const div = document.createElement("div");
    div.className = `ai-msg ${role}`;
    let html = role === "assistant" ? formatAiMarkdown(text) : escHtml(text);
    if (appliedChanges && appliedChanges.length) {
      const pills = appliedChanges.map((c) => `<span class="ai-change-pill">✓ ${escHtml(c)}</span>`).join("");
      html += `<div class="ai-change-pills">${pills}</div>`;
    }
    if (role === "assistant" && (opts.modelLabel || opts.canUndo)) {
      html += `<div class="ai-msg-foot"><span class="ai-model-tag">${escHtml(opts.modelLabel || "")}</span>${
        opts.canUndo ? `<button type="button" class="ai-msg-undo-btn">↩ 撤回这次修改</button>` : ""
      }</div>`;
    }
    div.innerHTML = html;
    const undoBtn = div.querySelector(".ai-msg-undo-btn");
    if (undoBtn) {
      undoBtn.addEventListener("click", () => triggerAiUndo(undoBtn));
    }
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return div;
  }

  async function triggerAiUndo(triggerBtn = null) {
    if (!state.spec || state.aiBusy) return;
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      const res = await fetch(`/api/songs/${state.spec.meta.song_id}/undo`, { method: "POST" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "没有可撤回的记录");
      }
      const data = await res.json();
      if (data.spec) {
        state.spec = data.spec;
        renderAll(false);
      }
      $("btnAiUndo")?.classList.toggle("hidden", !(data.remaining_undo > 0));
      if (triggerBtn) triggerBtn.textContent = "已撤回";
      appendAiBubble("assistant", "已撤回上一步曲谱修改，恢复至修改前状态。");
    } catch (err) {
      if (triggerBtn) triggerBtn.disabled = false;
      appendAiBubble("assistant", `撤回未成功：${err.message}`);
    }
  }

  async function triggerFullSongAiReview() {
    if (!state.spec || state.aiBusy) return;
    const btn = $("btnRunAiReview");
    state.aiBusy = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "审修中...";
    }
    const modelTxt = aiAccountState.display_name || "当前模型";
    const thinkingEl = appendAiBubble("assistant", `正在使用 **${modelTxt}** 对全曲进行编曲、指法与连弹高音深度复核...`);
    try {
      const res = await fetch(`/api/songs/${state.spec.meta.song_id}/ai-review`, { method: "POST" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      thinkingEl?.remove();
      const rev = data.review || {};
      const summary = rev.summary_zh || "全曲编曲审修已完成。";
      const changes = [];
      if (rev.fixed_bars > 0) changes.push(`自动修正 ${rev.fixed_bars} 个小节`);
      if (rev.restored_repeated_high_notes > 0) changes.push(`补回 ${rev.restored_repeated_high_notes} 个连弹高音`);
      appendAiBubble("assistant", summary, changes, {
        modelLabel: rev.model_label || modelTxt,
        canUndo: Boolean(data.can_undo),
      });
      $("btnAiUndo")?.classList.toggle("hidden", !(data.undo_depth > 0));
      if (data.spec_updated && data.spec) {
        state.spec = data.spec;
        renderAll(false);
        updateAiFocusBar();
      }
    } catch (err) {
      thinkingEl?.remove();
      appendAiBubble("assistant", `全曲审修未完成：${err.message}`);
    } finally {
      state.aiBusy = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "全曲审修";
      }
    }
  }

  function applyAiPlayerActions(actions = []) {
    for (const act of actions) {
      if (act.speed) {
        const rate = Number(act.speed);
        player.setPlaybackRate(rate);
        document.querySelectorAll("#speedPresetGroup .speed-chip").forEach((b) => {
          b.classList.toggle("active", Number(b.dataset.rate) === rate);
        });
      }
      if (act.count_in === true) {
        state.countInEnabled = true;
        $("btnToggleCountIn")?.classList.add("active");
      }
      if (typeof act.loop_start_bar === "number" && typeof act.loop_end_bar === "number") {
        state.loopStartBar = act.loop_start_bar;
        state.loopEndBar = act.loop_end_bar;
        state.loopEnabled = act.loop_enabled !== false;
        if ($("loopStartSelect")) $("loopStartSelect").value = String(state.loopStartBar);
        if ($("loopEndSelect")) $("loopEndSelect").value = String(state.loopEndBar);
        syncLoopStateToPlayer();
        syncSectionBarLoopState();
      }
      if (typeof act.seek_bar === "number" && state.spec?.measures?.[act.seek_bar]) {
        const m = state.spec.measures[act.seek_bar];
        player.seek(m.start_time);
        const cell = document.querySelector(`.measure-cell[data-measure-index="${act.seek_bar}"]`);
        cell?.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }

  async function sendAiMessage(message) {
    if (!state.spec || state.aiBusy) return;
    state.aiBusy = true;
    if ($("btnAiSend")) $("btnAiSend").disabled = true;

    appendAiBubble("user", message);
    const cfg = loadLlmConfig();
    const isCloudAccount = aiAccountState.provider === "google" || aiAccountState.provider === "openai_compat";
    const llmPayload = !isCloudAccount && cfg.base_url && cfg.model ? cfg : null;
    const activeName = isCloudAccount
      ? aiAccountState.display_name
      : llmPayload
        ? llmPayload.model
        : localLlmStatus.display_name || "本地 Qwen2.5";
    const thinkingEl = appendAiBubble("assistant", `正在调用 ${activeName} 读谱分析...`);

    try {
      const res = await fetch(`/api/songs/${state.spec.meta.song_id}/assistant`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          history: state.aiHistory.slice(-6),
          selected_measure: state.activeMeasureIdx >= 0 ? state.activeMeasureIdx : null,
          llm_config: llmPayload,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      thinkingEl?.remove();
      appendAiBubble("assistant", data.reply || "已完成。", data.applied_changes || [], {
        modelLabel: data.model_label || "",
        canUndo: Boolean(data.can_undo),
      });
      $("btnAiUndo")?.classList.toggle("hidden", !(data.undo_depth > 0));

      state.aiHistory.push({ role: "user", content: message });
      state.aiHistory.push({ role: "assistant", content: data.reply || "" });

      if (data.spec_updated && data.spec) {
        state.spec = data.spec;
        renderAll(false);
        updateAiFocusBar();
      }
      if (data.player_actions && data.player_actions.length) {
        applyAiPlayerActions(data.player_actions);
      }
    } catch (err) {
      thinkingEl?.remove();
      appendAiBubble("assistant", `请求未成功：${err.message}`);
    } finally {
      state.aiBusy = false;
      if ($("btnAiSend")) $("btnAiSend").disabled = false;
    }
  }

  function resetAiChatForSong(spec) {
    state.aiHistory = [];
    $("btnAiUndo")?.classList.add("hidden");
    updateAiFocusBar();
    const log = $("aiChatLog");
    if (!log) return;
    log.innerHTML = `
      <div class="ai-welcome">
        <h4>一起打磨《${escHtml(spec?.meta?.title || "当前曲谱")}》</h4>
        <p>我能看懂每一小节的弦、品、拍弦与和弦走向。直接告诉我哪一小节太挤、哪里要加拍弦，或把某段指法同步到重复乐句。</p>
      </div>
    `;
  }

  function initLlmConfigUI() {
    const cfg = loadLlmConfig();
    if ($("llmBaseUrl")) $("llmBaseUrl").value = cfg.base_url || "";
    if ($("llmModel")) $("llmModel").value = cfg.model || "";
    if ($("llmApiKey")) $("llmApiKey").value = cfg.api_key || "";
    updateAiModeBadge(cfg);
    refreshAiLocalStatus();

    $("btnAiUndo")?.addEventListener("click", () => triggerAiUndo());
    $("btnRunAiReview")?.addEventListener("click", () => triggerFullSongAiReview());
    $("btnOpenAiAccount")?.addEventListener("click", () => openAiAccountModal());
    $("aiModeBadge")?.addEventListener("click", () => openAiAccountModal());
    $("btnCloseAiAccount")?.addEventListener("click", () => $("aiAccountModal")?.classList.add("hidden"));
    $("aiAccountModal")?.querySelector(".modal-backdrop")?.addEventListener("click", () => {
      $("aiAccountModal")?.classList.add("hidden");
    });

    document.querySelectorAll("#aiAcctTabs .ai-acct-tab").forEach((tab) => {
      tab.addEventListener("click", () => switchAiAcctTab(tab.dataset.provider));
    });
    document.querySelectorAll("#googleModelCards .ai-model-card").forEach((card) => {
      card.addEventListener("click", () => {
        selectedGoogleModel = card.dataset.model;
        document.querySelectorAll("#googleModelCards .ai-model-card").forEach((c) => {
          c.classList.toggle("active", c === card);
        });
      });
    });
    document.querySelectorAll(".ai-compat-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("acctCompatUrl")) $("acctCompatUrl").value = btn.dataset.url || "";
        if ($("acctCompatModel")) $("acctCompatModel").value = btn.dataset.model || "";
      });
    });

    $("btnGoogleOAuth")?.addEventListener("click", () => {
      if (!aiAccountState.oauth_configured) {
        showAiAcctStatus(
          "info",
          "当前本地服务未配置 Google OAuth Client ID：点击下方「免费获取 Key ↗」用你的 Google 账号生成 Gemini API Key，粘贴后即可 10 秒直连！"
        );
        $("acctGoogleKey")?.focus();
        return;
      }
      window.open("/api/ai/oauth/google/start", "strumcraft_google_oauth", "width=520,height=640");
    });

    window.addEventListener("message", (ev) => {
      if (!ev.data || typeof ev.data !== "object") return;
      if (ev.data.type === "google-oauth-success" && ev.data.account) {
        aiAccountState = ev.data.account;
        updateAiModeBadge(loadLlmConfig());
        renderAiAccountModalState();
        showAiAcctStatus("ok", `✓ 已成功登录 Google 账号并启用 ${aiAccountState.display_name}`);
      } else if (ev.data.type === "google-oauth-error") {
        showAiAcctStatus("err", `Google 登录未完成：${ev.data.error || "已取消"}`);
      }
    });

    $("btnTestAiAccount")?.addEventListener("click", async () => {
      const payload = buildAiAccountPayloadFromModal();
      showAiAcctStatus("info", "正在测试模型连通性...");
      try {
        const res = await fetch("/api/ai/account/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (data.ok) {
          showAiAcctStatus(
            "ok",
            `✓ 已连通 ${data.model_label || ""}（延迟 ${data.latency_ms || 0}ms）：${data.reply_preview || "OK"}`
          );
        } else {
          showAiAcctStatus("err", `连接失败：${data.error || "请检查 API Key 或网络"}`);
        }
      } catch (err) {
        showAiAcctStatus("err", `测试异常：${err.message}`);
      }
    });

    $("btnSaveAiAccount")?.addEventListener("click", async () => {
      const payload = buildAiAccountPayloadFromModal();
      try {
        const res = await fetch("/api/ai/account", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        aiAccountState = await res.json();
        updateAiModeBadge(loadLlmConfig());
        renderAiAccountModalState();
        showAiAcctStatus("ok", `✓ 已保存并启用：${aiAccountState.display_name}`);
        setTimeout(() => $("aiAccountModal")?.classList.add("hidden"), 650);
      } catch (err) {
        showAiAcctStatus("err", `保存失败：${err.message}`);
      }
    });

    $("btnLogoutAiAccount")?.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/ai/account/logout", { method: "POST" });
        if (res.ok) {
          aiAccountState = await res.json();
          updateAiModeBadge(loadLlmConfig());
          renderAiAccountModalState();
          showAiAcctStatus("info", "已退出云端账号并清除本地凭据，已切换回本地离线模型。");
        }
      } catch (_) {}
    });

    // Legacy quick-preset buttons inside hidden inline panel (kept for compatibility)
    const presets = {
      builtin: { base_url: "", model: "", api_key: "" },
      deepseek: { base_url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
      openai: { base_url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
      ollama: { base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b" },
    };
    document.querySelectorAll(".ai-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        if ($("llmBaseUrl")) $("llmBaseUrl").value = p.base_url;
        if ($("llmModel")) $("llmModel").value = p.model;
        if (btn.dataset.preset === "builtin" && $("llmApiKey")) $("llmApiKey").value = "";
      });
    });

    $("btnSaveLlmConfig")?.addEventListener("click", () => {
      const next = {
        base_url: $("llmBaseUrl")?.value.trim() || "",
        model: $("llmModel")?.value.trim() || "",
        api_key: $("llmApiKey")?.value.trim() || "",
      };
      try {
        localStorage.setItem(LLM_STORAGE_KEY, JSON.stringify(next));
      } catch (_) {}
      updateAiModeBadge(next);
      $("llmConfigPanel")?.classList.add("hidden");
    });
  }

  return {
    initLlmConfigUI,
    openAiAccountModal,
    updateAiFocusBar,
    resetAiChatForSong,
    sendAiMessage,
    triggerAiUndo,
    triggerFullSongAiReview,
  };
}
