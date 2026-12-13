import { createAiWorkspace } from "/static/js/ai_workspace.js?v=atelier27";
import { BrowserWavRecorder } from "/static/js/audio_capture.js?v=atelier8";
import { initSplitResizers } from "/static/js/layout_resizers.js?v=atelier27";
import { LiveFretboardView } from "/static/js/fretboard_view.js?v=atelier21";
import { AcousticGuitarSynth, SyncedSongPlayer } from "/static/js/guitar_synth.js?v=atelier9";
import { GuitarKnowledgeHub } from "/static/js/knowledge_hub.js?v=atelier14";
import {
  clearMeasureHighlights,
  renderChordDiagramSVG,
  renderSheetMeasures,
  updateMeasurePlayhead,
} from "/static/js/tab_renderer.js?v=atelier22";

const SECTION_COLORS = {
  intro: "#5a527a",
  verse: "#2c6b4f",
  pre_chorus: "#b86819",
  chorus: "#a8322d",
  interlude: "#6b4e71",
  bridge: "#365f82",
  outro: "#59524a",
};

const LISTEN_MODES = {
  guitar_only: { orig: 0.0, guitar: 0.95 },
  mix: { orig: 0.5, guitar: 0.9 },
  original_only: { orig: 0.9, guitar: 0.0 },
};

const STEM_LABELS = {
  original: "原曲完整",
  accompaniment: "纯伴奏（无人声）",
  vocals: "原唱人声",
  guitar: "原曲吉他",
  piano: "钢琴声部",
  bass: "贝斯声部",
  drums: "鼓组声部",
  other: "其他乐器",
};

const state = {
  spec: null,
  patterns: [],
  viewMode: "tab",
  notationStyle: "traditional", // "traditional" (× + strum arrows) | "frets" (0 1 2 3)
  listenMode: "guitar_only",
  activeMeasureIdx: -1,
  lastScrolledRowTop: -1,
  captureSource: "desktop",
  isRecording: false,
  desktopPollTimer: null,
  capturePeakLevel: 0,
  loopEnabled: false,
  loopStartBar: 0,
  loopEndBar: 3,
  showFretboard: true,
  showSidebar: true,
  showAiDrawer: false,
  aiHistory: [],
  aiBusy: false,
  countInEnabled: false,
  countInTimers: [],
  isCountingIn: false,
  autoScroll: true,
  sectionSpans: [],
  voicingOptionCounts: {},
};



const synth = new AcousticGuitarSynth();
const player = new SyncedSongPlayer(synth, handlePlayerTick);
const aiWorkspace = createAiWorkspace({
  $: (id) => document.getElementById(id),
  state,
  player,
  escHtml: (s) => _escHtml(s),
  renderAll: (autoReset) => renderAll(autoReset),
  syncLoopStateToPlayer: () => syncLoopStateToPlayer(),
  syncSectionBarLoopState: () => syncSectionBarLoopState(),
});
const {
  initLlmConfigUI,
  openAiAccountModal,
  updateAiFocusBar,
  resetAiChatForSong,
  sendAiMessage,
} = aiWorkspace;
const fretboard = new LiveFretboardView(
  document.getElementById("fretboardDock"),
  (stringNum, relFret) => {
    const capo = state.spec?.meta?.capo || 0;
    synth.pluckString(stringNum, relFret, capo, 0, 0.86);
  }
);

function syncBodySongState(isStudioVisible) {
  document.body.classList.toggle("has-active-song", Boolean(isStudioVisible && state.spec));
}

function switchMainView(target, opts = {}) {
  const academyEl = document.getElementById("knowledgeAcademyView");
  const navStudio = document.getElementById("navStudioBtn");
  const navAcademy = document.getElementById("navAcademyBtn");
  if (target === "academy") {
    cancelCountIn();
    if (player.isPlaying) player.pause();
    document.getElementById("emptyState")?.classList.add("hidden");
    document.getElementById("studioWorkspace")?.classList.add("hidden");
    syncBodySongState(false);
    navStudio?.classList.remove("active");
    navAcademy?.classList.add("active");
    knowledgeHub.open(opts);
  } else {
    knowledgeHub.close();
    academyEl?.classList.add("hidden");
    navAcademy?.classList.remove("active");
    navStudio?.classList.add("active");
    if (state.spec) {
      document.getElementById("emptyState")?.classList.add("hidden");
      document.getElementById("studioWorkspace")?.classList.remove("hidden");
      syncBodySongState(true);
    } else {
      document.getElementById("studioWorkspace")?.classList.add("hidden");
      document.getElementById("emptyState")?.classList.remove("hidden");
      syncBodySongState(false);
    }
  }
}

const knowledgeHub = new GuitarKnowledgeHub(
  document.getElementById("knowledgeAcademyView"),
  synth,
  () => switchMainView("studio")
);
const browserRecorder = new BrowserWavRecorder(({ seconds, level }) => {
  updateRecorderMeter(seconds, level);
});

const $ = (id) => document.getElementById(id);

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function showLoading(title, sub = "") {
  cancelCountIn();
  $("emptyState").classList.add("hidden");
  $("studioWorkspace").classList.add("hidden");
  syncBodySongState(false);
  $("loadingTitle").textContent = title;
  if (sub) $("loadingSub").textContent = sub;
  $("loadingState").classList.remove("hidden");
}

function hideLoadingShowStudio() {
  $("loadingState").classList.add("hidden");
  $("emptyState").classList.add("hidden");
  $("studioWorkspace").classList.remove("hidden");
  syncBodySongState(true);
  $("btnExportMenu").disabled = false;
  if ($("btnQuickPrint")) $("btnQuickPrint").disabled = false;
}

function applyListenMode(mode, autoStartIfIdle = false) {
  const preset = LISTEN_MODES[mode];
  if (!preset) return;
  state.listenMode = mode;

  player.setOriginalVolume(preset.orig);
  player.setGuitarVolume(preset.guitar);
  $("volOriginal").value = String(preset.orig);
  $("volGuitar").value = String(preset.guitar);
  if ($("valVolOriginal")) $("valVolOriginal").textContent = `${Math.round(preset.orig * 100)}%`;
  if ($("valVolGuitar")) $("valVolGuitar").textContent = `${Math.round(preset.guitar * 100)}%`;

  document.querySelectorAll("#listenModePills .mode-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });

  if (autoStartIfIdle && state.spec && !player.isPlaying) {
    player.play();
  }
}

async function initSystemStatus() {
  try {
    const [hRes, pRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/patterns"),
    ]);
    const h = await hRes.json();
    const p = await pRes.json();
    state.patterns = p.patterns || [];

    const statusEl = $("sysStatusLine");
    if (statusEl) statusEl.textContent = "本地曲谱工作台已就绪 · 离线可用";
    loadHeroShowcase();
  } catch (err) {
    const statusEl = $("sysStatusLine");
    if (statusEl) statusEl.textContent = "等待本地服务连接...";
  }
}

function _escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function loadHeroShowcase() {
  const grid = $("heroShowcaseGrid");
  if (!grid) return;
  try {
    const res = await fetch("/api/songs");
    const data = await res.json();
    const songs = (data.songs || []).filter(
      (s) => s.song_id !== "demo_starlight" && !String(s.title || "").includes("实时录制")
    );
    const picked = songs.slice(0, 3);
    if (!picked.length) {
      grid.innerHTML = "";
      return;
    }
    grid.innerHTML = "";
    for (const item of picked) {
      const cleanTitle = String(item.title || "Untitled").replace(/\s*\(BTC.*?\)\s*/g, "").trim();
      const card = document.createElement("button");
      card.type = "button";
      card.className = "showcase-card";
      card.innerHTML = `
        <div class="sc-top">
          <span class="sc-title">${_escHtml(cleanTitle)}</span>
          <span class="sc-play">▶</span>
        </div>
        <div class="sc-artist">${_escHtml(item.artist || "吉他谱")}</div>
        <div class="sc-meta">
          <span class="sc-chip">${_escHtml(item.play_key)} · Capo ${item.capo}</span>
          <span class="sc-chip">${Math.round(item.bpm || 80)} BPM</span>
        </div>
      `;
      card.addEventListener("click", async () => {
        const r = await fetch(`/api/songs/${item.song_id}`);
        if (r.ok) {
          state.spec = await r.json();
          switchMainView("studio");
          hideLoadingShowStudio();
          renderAll(true);
        }
      });
      grid.appendChild(card);
    }
  } catch (_) {}
}

function renderAll(resetAudio = true) {
  const spec = state.spec;
  if (!spec) return;

  if (resetAudio) {
    player.load(spec);
    // Auto-select authentic guitar tone based on song genre & arrangement style
    const toneSel = $("guitarToneSelect");
    const strumEvCount = (spec.measures || []).reduce(
      (acc, m) => acc + (m.events || []).filter((e) => e.event_type === "strum_down" || e.event_type === "strum_up").length,
      0
    );
    const totalEvCount = (spec.measures || []).reduce((acc, m) => acc + (m.events || []).length, 0);
    const isMostlyStrum = totalEvCount > 0 && strumEvCount / totalEvCount >= 0.45;
    const isCleanRnb =
      spec.meta.arrangement_style === "transcribe" &&
      !isMostlyStrum &&
      ["rnb_soul", "bossa_jazz", "indie_alt"].includes(spec.music_profile?.genre_id || "");
    const autoTone =
      spec.meta.guitar_tone || (isCleanRnb ? "clean_electric" : "acoustic_steel");
    player.userToneOverride = false;
    synth.setTone(autoTone);
    if (toneSel) toneSel.value = autoTone;
    applyListenMode(state.listenMode, false);
  } else {
    player.updateSpecKeepPosition(spec);
  }

  // 1. Capo pills (0..7)
  const capoWrap = $("capoPills");
  capoWrap.innerHTML = "";
  const bestCapo = spec.capo_candidates?.[0]?.capo ?? 0;
  const candByCapo = new Map((spec.capo_candidates || []).map((c) => [c.capo, c]));

  for (let c = 0; c <= 7; c++) {
    const cand = candByCapo.get(c);
    const btn = document.createElement("button");
    btn.className = "pill";
    if (c === spec.meta.capo) btn.classList.add("active");
    if (c === bestCapo) btn.classList.add("recommended");
    btn.textContent = c === 0 ? "0品" : `${c}品`;
    if (cand) {
      btn.title = `${cand.reason} (得分 ${cand.score})`;
    }
    btn.addEventListener("click", () => rearrange({ capo: c }));
    capoWrap.appendChild(btn);
  }

  // 2. Arrangement Style, Difficulty & View pills
  document.querySelectorAll("#stylePills .pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.style === spec.meta.arrangement_style);
  });
  document.querySelectorAll("#difficultyPills .pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.diff === spec.meta.difficulty);
  });
  document.querySelectorAll("#viewModePills .pill[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === state.viewMode);
  });

  // 3. Capo Recommendation & Clean Musical Summary
  const topCand = spec.capo_candidates?.[0];
  $("capoRecommendation").textContent = topCand ? `推荐：${topCand.reason}` : "";

  const d = spec.diagnostics;
  $("diagnosticsStrip").innerHTML = `<span>${d.total_measures} 小节 · ${Math.round(spec.meta.bpm)} BPM</span>`;

  // 4. Player metadata, stem switcher & section timeline markers
  $("totalTime").textContent = fmtTime(spec.meta.duration);
  $("seekBar").max = String(spec.meta.duration);

  const stemSel = $("stemTrackSelect");
  if (stemSel) {
    stemSel.innerHTML = "";
    const origOpt = document.createElement("option");
    origOpt.value = "original";
    origOpt.textContent = STEM_LABELS.original;
    stemSel.appendChild(origOpt);
    for (const [k] of Object.entries(spec.meta.stem_urls || {})) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = STEM_LABELS[k] || k;
      stemSel.appendChild(opt);
    }
  }

  const markers = $("sectionMarkers");
  markers.innerHTML = "";
  for (const m of spec.measures) {
    const seg = document.createElement("div");
    seg.className = "sec-seg";
    seg.style.flex = String(Math.max(0.1, m.end_time - m.start_time));
    seg.style.background = SECTION_COLORS[m.section] || "#64748b";
    seg.title = `#${m.index + 1} ${m.section_label_zh}`;
    markers.appendChild(seg);
  }

  // 5. Sheet Header
  $("sheetTitle").textContent = spec.meta.title;
  const modeDesc =
    spec.meta.arrangement_style === "transcribe"
      ? "原曲吉他逐音还原"
      : spec.meta.arrangement_mode === "hybrid"
      ? "吉他原轨混合"
      : "弹唱编配";
  $("sheetArtist").textContent = `${spec.meta.artist} · ${modeDesc}`;

  const diffLabel =
    spec.meta.difficulty === "beginner"
      ? "新手零横按"
      : spec.meta.difficulty === "advanced"
      ? "进阶原味"
      : "标准弹唱";
  $("sheetMetaGrid").innerHTML = `
    <span class="meta-chip">原调 ${spec.meta.original_key}</span>
    <span class="meta-chip highlight">选调 ${spec.meta.play_key} · Capo ${spec.meta.capo}品</span>
    <span class="meta-chip">♩= ${Math.round(spec.meta.bpm)} BPM</span>
    <span class="meta-chip">${spec.meta.time_signature} 拍</span>
    <span class="meta-chip">${diffLabel}</span>
  `;

  // 5b. Song Genre & Music-Theory Profile Card
  renderMusicProfileCard(spec.music_profile);

  // 6. Chord Diagrams Strip (with interactive alternate-voicing switcher ⇄)
  renderChordCards(spec);

  // Sync Live 6-String Fretboard Dock
  fretboard.setCapo(spec.meta.capo, spec.meta.play_key || spec.meta.original_key || "");
  const firstChord =
    spec.measures?.find((m) => m.play_chords?.[0]?.symbol && m.play_chords[0].symbol !== "N")
      ?.play_chords?.[0]?.symbol || Object.keys(spec.chord_diagrams || {})[0];
  if (firstChord && spec.chord_diagrams?.[firstChord]) {
    fretboard.showVoicing(firstChord, spec.chord_diagrams[firstChord], `第 1 小节 · Capo ${spec.meta.capo}品`);
  }
  fretboard.clearActive();
  $("fretboardDock")?.classList.toggle("hidden", !state.showFretboard);

  // Sync A-B Practice Loop bar dropdowns, Section Quick-Jump Bar & Sidebar Recents
  populateLoopSelectors(spec, resetAudio);
  renderSectionQuickBar(spec);
  renderSidebarRecents();
  if (resetAudio) {
    resetAiChatForSong(spec);
  }
  syncBodySongState(true);

  // Fetch alternate voicing counts asynchronously & enhance cards
  fetchVoicingOptionCounts(spec.meta.song_id);

  // 7. Measures (Traditional Chinese TAB + inline chord boxes + Jianpu + lyrics)
  state.activeMeasureIdx = -1;
  renderSheetMeasures(
    $("sheetMeasures"),
    spec,
    state.viewMode,
    openMeasureEditor,
    (mIdx) => player.playFromMeasure(mIdx),
    (voicing) => {
      synth.previewChord(voicing, spec.meta.capo);
      fretboard.showVoicing(voicing.symbol, voicing, `和弦试听 · ${voicing.symbol}`);
    },
    state.notationStyle
  );
  applyLoopHighlightToSheet();
  if (!resetAudio) {
    player.refreshVisual();
  }
  hideLoadingShowStudio();
}

function renderMusicProfileCard(profile) {
  const card = $("musicProfileCard");
  if (!card) return;
  if (!profile) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");

  const tagsText = (profile.tags || []).join(" · ");
  const romanHtml = profile.progression_roman
    ? `<span class="mp-roman-badge">级数 ${profile.progression_roman}</span>`
    : "";

  const mixOrder = [
    ["guitar", "吉他"],
    ["vocals", "人声"],
    ["bass", "贝斯"],
    ["drums", "鼓组"],
    ["piano", "钢琴"],
  ];
  const mix = profile.stem_mix || {};
  const mixRows = mixOrder
    .map(([key, lbl]) => {
      const pct = Math.round((mix[key] || 0) * 100);
      return `
        <div class="mp-mix-row">
          <span class="mp-mix-lbl">${lbl}</span>
          <div class="mp-mix-track"><div class="mp-mix-fill ${key}" style="width:${Math.max(2, pct)}%"></div></div>
          <span class="mp-mix-pct">${pct}%</span>
        </div>
      `;
    })
    .join("");

  const rawPlayKey = state.spec?.meta?.play_key || "G";
  const playKey = rawPlayKey.replace(/m$/i, "");

  card.innerHTML = `
    <div class="mp-left">
      <div class="mp-header-row">
        <span class="mp-genre-kicker">${profile.genre_en}</span>
        <span class="mp-genre-sep">/</span>
        <span class="mp-genre-zh">${profile.genre_zh}</span>
        ${tagsText ? `<span class="mp-tags-inline">${tagsText}</span>` : ""}
      </div>
      <p class="mp-summary">${profile.summary_zh || ""}</p>
      <div class="mp-theory-row">
        ${romanHtml}
        <span class="mp-prior-note">${profile.theory_prior_note || ""}</span>
      </div>
      <div class="mp-learn-links no-print">
        <button type="button" class="mp-learn-btn" id="btnMpOpenDiatonic">在 ${rawPlayKey} 调顺阶对照中试听级数 ↗</button>
        <button type="button" class="mp-learn-btn" id="btnMpOpenChordGuide">查阅相关和弦与手法手册 ↗</button>
      </div>
    </div>
    <div class="mp-right">
      <div class="mp-mix-title">原曲声部配器分布</div>
      ${mixRows}
    </div>
  `;

  card.querySelector("#btnMpOpenDiatonic")?.addEventListener("click", () => {
    switchMainView("academy", { lessonId: "diatonic-lab", key: playKey });
  });
  card.querySelector("#btnMpOpenChordGuide")?.addEventListener("click", () => {
    const isSeventhRich = (profile.seventh_ratio || 0) >= 0.25 || /R&B|Jazz/i.test(profile.genre_en || "");
    const targetLesson = isSeventhRich ? "tensions-and-rootless" : "non-diatonic-and-slash";
    switchMainView("academy", { lessonId: targetLesson, key: playKey });
  });
}

function renderChordCards(spec) {
  const diagWrap = $("chordDiagrams");
  diagWrap.innerHTML = "";
  for (const [sym, voicing] of Object.entries(spec.chord_diagrams || {})) {
    const card = document.createElement("div");
    card.className = "chord-card";
    card.title = `点击试听 ${sym} 和弦`;
    card.innerHTML = `<div class="chord-card-name">${sym}</div>`;
    card.appendChild(renderChordDiagramSVG(voicing));

    const footer = document.createElement("div");
    footer.className = "chord-card-footer";
    const tag = document.createElement("span");
    tag.className = "chord-card-tag";
    tag.textContent = voicing.is_barre ? "横按" : "开放";
    footer.appendChild(tag);

    const optCount = state.voicingOptionCounts[sym] || 0;
    if (optCount > 1) {
      const swapBtn = document.createElement("button");
      swapBtn.type = "button";
      swapBtn.className = "btn-swap-voicing no-print";
      swapBtn.textContent = "⇄";
      swapBtn.title = `切换 ${sym} 备选把位指法（共 ${optCount} 种）`;
      swapBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        cycleChordVoicing(sym);
      });
      footer.appendChild(swapBtn);
    }

    card.appendChild(footer);
    card.addEventListener("click", () => {
      synth.previewChord(voicing, spec.meta.capo);
      fretboard.showVoicing(sym, voicing, `和弦试听 · ${sym}`);
    });
    diagWrap.appendChild(card);
  }
}

async function fetchVoicingOptionCounts(songId) {
  try {
    const res = await fetch(`/api/songs/${songId}/voicing-options`);
    if (!res.ok) return;
    const data = await res.json();
    state.voicingOptionCounts = data.counts || {};
    if (state.spec && state.spec.meta.song_id === songId) {
      renderChordCards(state.spec);
    }
  } catch (_) {}
}

async function cycleChordVoicing(symbol) {
  if (!state.spec) return;
  try {
    const res = await fetch(`/api/songs/${state.spec.meta.song_id}/voicing`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol }),
    });
    if (!res.ok) return;
    const data = await res.json();
    state.spec = data.spec;
    renderAll(false);
    const v = state.spec.chord_diagrams?.[symbol];
    if (v) {
      synth.previewChord(v, state.spec.meta.capo);
      fretboard.showVoicing(
        symbol,
        v,
        `已切换 ${symbol} 指法 (${data.selected_index + 1}/${data.total_options})`
      );
    }
  } catch (_) {}
}

function populateLoopSelectors(spec, resetRange = false) {
  const sSel = $("loopStartSelect");
  const eSel = $("loopEndSelect");
  if (!sSel || !eSel || !spec.measures.length) return;
  const total = spec.measures.length;
  if (resetRange) {
    state.loopEnabled = false;
    state.loopStartBar = 0;
    state.loopEndBar = Math.min(3, total - 1);
  } else {
    state.loopStartBar = Math.min(state.loopStartBar, total - 1);
    state.loopEndBar = Math.max(state.loopStartBar, Math.min(state.loopEndBar, total - 1));
  }
  sSel.innerHTML = "";
  eSel.innerHTML = "";
  for (let i = 0; i < total; i++) {
    const o1 = document.createElement("option");
    o1.value = String(i);
    o1.textContent = `A:${i + 1}`;
    if (i === state.loopStartBar) o1.selected = true;
    sSel.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = String(i);
    o2.textContent = `B:${i + 1}`;
    if (i === state.loopEndBar) o2.selected = true;
    eSel.appendChild(o2);
  }
  syncLoopStateToPlayer();
}

function syncLoopStateToPlayer() {
  if (!state.spec || !state.spec.measures.length) return;
  const btn = $("btnToggleLoop");
  btn?.classList.toggle("active", state.loopEnabled);
  if (state.loopEnabled) {
    const mA = state.spec.measures[state.loopStartBar];
    const mB = state.spec.measures[state.loopEndBar];
    if (mA && mB) {
      player.setLoopRange(true, mA.start_time, mB.end_time);
    }
  } else {
    player.setLoopRange(false, 0, 0);
  }
  applyLoopHighlightToSheet();
}

function applyLoopHighlightToSheet() {
  document.querySelectorAll(".measure-cell[data-measure-index]").forEach((el) => {
    const idx = Number(el.dataset.measureIndex);
    const inLoop = state.loopEnabled && idx >= state.loopStartBar && idx <= state.loopEndBar;
    el.classList.toggle("loop-active", inLoop);
  });
}

function cancelCountIn() {
  state.countInTimers.forEach((t) => clearTimeout(t));
  state.countInTimers = [];
  state.isCountingIn = false;
  $("countInOverlay")?.classList.add("hidden");
}

function togglePlayWithCountIn() {
  if (!state.spec) return;
  if (state.isCountingIn) {
    cancelCountIn();
    $("btnPlay").textContent = "▶";
    return;
  }
  if (player.isPlaying) {
    player.pause();
    return;
  }
  if (!state.countInEnabled) {
    player.play();
    return;
  }
  // 1-bar rhythmic count-in matched to song BPM & current slow-practice speed
  const beats = state.spec.meta.beats_per_measure || 4;
  const bpm = Math.max(40, Number(state.spec.meta.bpm || 80));
  const rate = Number(player.playbackRate || 1);
  const beatMs = (60000 / bpm) / rate;
  const overlay = $("countInOverlay");
  const numEl = $("countInNum");

  state.isCountingIn = true;
  $("btnPlay").textContent = "⏸";
  overlay?.classList.remove("hidden");

  for (let i = 0; i < beats; i++) {
    const tid = setTimeout(() => {
      if (!state.isCountingIn) return;
      if (numEl) {
        numEl.textContent = String(i + 1);
        numEl.classList.remove("pop");
        void numEl.offsetWidth;
        numEl.classList.add("pop");
      }
      synth.playClick(i === 0, 0, 0.92);
    }, Math.round(i * beatMs));
    state.countInTimers.push(tid);
  }
  const goTid = setTimeout(() => {
    if (!state.isCountingIn) return;
    cancelCountIn();
    player.play();
  }, Math.round(beats * beatMs));
  state.countInTimers.push(goTid);
}

function renderSectionQuickBar(spec) {
  const bar = $("sectionQuickBar");
  if (!bar) return;
  const measures = spec.measures || [];
  if (!measures.length) {
    bar.classList.add("hidden");
    return;
  }
  // Merge consecutive measures sharing the same section into clean navigable spans
  const spans = [];
  const labelCounts = {};
  for (const m of measures) {
    const prev = spans[spans.length - 1];
    if (prev && prev.section === m.section) {
      prev.endIdx = m.index;
      prev.endTime = m.end_time;
    } else {
      const baseLbl = m.section_label_zh || m.section;
      labelCounts[baseLbl] = (labelCounts[baseLbl] || 0) + 1;
      spans.push({
        section: m.section,
        baseLabel: baseLbl,
        occurrence: labelCounts[baseLbl],
        startIdx: m.index,
        endIdx: m.index,
        startTime: m.start_time,
        endTime: m.end_time,
      });
    }
  }
  // Append occurrence number only when a section repeats (e.g. 主歌 1 / 主歌 2)
  spans.forEach((sp) => {
    sp.displayLabel = labelCounts[sp.baseLabel] > 1 ? `${sp.baseLabel} ${sp.occurrence}` : sp.baseLabel;
  });
  state.sectionSpans = spans;

  const loopSvg = `<svg class="ui-ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>`;
  bar.innerHTML = `<div class="sb-section-head"><span>段落导航</span><span class="sq-tip">右侧循环整段</span></div><div class="sq-pills"></div>`;
  const wrap = bar.querySelector(".sq-pills");
  spans.forEach((sp, sIdx) => {
    const chip = document.createElement("div");
    chip.className = "sq-chip";
    chip.dataset.spanIdx = String(sIdx);
    const color = SECTION_COLORS[sp.section] || "#64748b";
    chip.innerHTML = `
      <button type="button" class="sq-jump" title="跳转到 ${sp.displayLabel}（第 ${sp.startIdx + 1}–${sp.endIdx + 1} 小节）">
        <span class="sq-dot" style="background:${color}"></span>
        <span>${sp.displayLabel}</span>
        <span class="sq-bars">${sp.startIdx + 1}–${sp.endIdx + 1}</span>
      </button>
      <button type="button" class="sq-loop" title="循环练习整个「${sp.displayLabel}」" aria-label="循环 ${sp.displayLabel}">${loopSvg}</button>
    `;
    chip.querySelector(".sq-jump").addEventListener("click", () => {
      cancelCountIn();
      player.seek(sp.startTime);
      const targetEl = document.querySelector(`.measure-cell[data-measure-index="${sp.startIdx}"]`);
      targetEl?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
    chip.querySelector(".sq-loop").addEventListener("click", () => {
      const alreadyLoopingThis =
        state.loopEnabled && state.loopStartBar === sp.startIdx && state.loopEndBar === sp.endIdx;
      if (alreadyLoopingThis) {
        state.loopEnabled = false;
      } else {
        state.loopStartBar = sp.startIdx;
        state.loopEndBar = sp.endIdx;
        state.loopEnabled = true;
        if ($("loopStartSelect")) $("loopStartSelect").value = String(sp.startIdx);
        if ($("loopEndSelect")) $("loopEndSelect").value = String(sp.endIdx);
        player.seek(sp.startTime);
      }
      syncLoopStateToPlayer();
      syncSectionBarLoopState();
    });
    wrap.appendChild(chip);
  });
  bar.classList.remove("hidden");
  syncSectionBarLoopState();
}

function syncSectionBarLoopState() {
  document.querySelectorAll("#sectionQuickBar .sq-chip").forEach((chip) => {
    const sp = state.sectionSpans[Number(chip.dataset.spanIdx)];
    if (!sp) return;
    const isLooped = state.loopEnabled && state.loopStartBar === sp.startIdx && state.loopEndBar === sp.endIdx;
    chip.classList.toggle("is-looped", isLooped);
  });
}

function handlePlayerTick({ timeSec, measureIdx, measureProgress, beatInMeasure, isPlaying }) {
  $("currTime").textContent = fmtTime(timeSec);
  $("seekBar").value = String(timeSec);
  $("btnPlay").textContent = isPlaying || state.isCountingIn ? "⏸" : "▶";

  const showCursor = isPlaying || timeSec > 0.01;
  const targetIdx = showCursor ? measureIdx : -1;

  if (targetIdx !== state.activeMeasureIdx) {
    if (state.activeMeasureIdx >= 0) {
      document
        .querySelectorAll(`[data-measure-index="${state.activeMeasureIdx}"]`)
        .forEach((el) => clearMeasureHighlights(el));
    }
    state.activeMeasureIdx = targetIdx;
    updateAiFocusBar();
    if (targetIdx >= 0) {
      document
        .querySelectorAll(`[data-measure-index="${targetIdx}"]`)
        .forEach((el) => {
          el.classList.add("active-playing");
          if (isPlaying && state.autoScroll) {
            const rowTop = Math.round(el.offsetTop);
            if (Math.abs(rowTop - state.lastScrolledRowTop) > 40) {
              state.lastScrolledRowTop = rowTop;
              el.scrollIntoView({ behavior: "smooth", block: "center" });
            }
          }
        });
      // Highlight active section chip
      document.querySelectorAll("#sectionQuickBar .sq-chip").forEach((chip) => {
        const sp = state.sectionSpans[Number(chip.dataset.spanIdx)];
        chip.classList.toggle("is-active", Boolean(sp && targetIdx >= sp.startIdx && targetIdx <= sp.endIdx));
      });
    } else {
      state.lastScrolledRowTop = -1;
    }
  }

  if (targetIdx >= 0) {
    document
      .querySelectorAll(`[data-measure-index="${targetIdx}"]`)
      .forEach((el) => updateMeasurePlayhead(el, beatInMeasure, measureProgress));
    if (state.showFretboard && state.spec) {
      fretboard.updatePlayback(state.spec, targetIdx, beatInMeasure);
    }
  } else if (!isPlaying) {
    fretboard.clearActive();
  }
}

async function runDemo() {
  showLoading(
    "正在准备示例曲谱《星海晚风》...",
    "生成伴奏音频 → 识别和弦与节拍 → 排版吉他六线谱"
  );
  try {
    const res = await fetch("/api/demo", { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    state.spec = await res.json();
    renderAll(true);
  } catch (err) {
    alert("生成示例失败：" + err.message);
    $("loadingState").classList.add("hidden");
    $("emptyState").classList.remove("hidden");
  }
}

async function rearrange(payload) {
  if (!state.spec) return;
  try {
    const res = await fetch(`/api/songs/${state.spec.meta.song_id}/rearrange`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    state.spec = await res.json();
    renderAll(false);
  } catch (err) {
    alert("实时变调失败：" + err.message);
  }
}

function openMeasureEditor(measure) {
  $("editMeasureIdx").value = String(measure.index);
  $("editMeasureTitle").textContent = `精修第 ${measure.index + 1} 小节（${measure.section_label_zh}）`;
  const chords = measure.play_chords || [];
  $("editChord1").value = chords[0]?.symbol || "";
  $("editChord2").value = chords[1]?.symbol || "";
  $("editSection").value = measure.section;
  $("editLyrics").value = (measure.lyrics || []).map((l) => l.text).join("");

  const patSel = $("editPattern");
  patSel.innerHTML = "";
  const bpmBeats = String(state.spec?.meta.beats_per_measure || 4);
  for (const p of state.patterns) {
    if (p.beats_per_measure !== bpmBeats) continue;
    const opt = document.createElement("option");
    opt.value = p.pattern_id;
    opt.textContent = `${p.name_zh} (${p.notation_hint})`;
    if (p.pattern_id === measure.pattern_id) opt.selected = true;
    patSel.appendChild(opt);
  }
  $("measureModal").classList.remove("hidden");
}

async function saveMeasureEdit(e) {
  e.preventDefault();
  if (!state.spec) return;
  const idx = Number($("editMeasureIdx").value);
  const c1 = $("editChord1").value.trim();
  const c2 = $("editChord2").value.trim();
  const beats = state.spec.meta.beats_per_measure || 4;

  const playChords = c2
    ? [
        { symbol: c1, beat_offset: 0, duration_beats: beats / 2, confidence: 1.0 },
        { symbol: c2, beat_offset: beats / 2, duration_beats: beats / 2, confidence: 1.0 },
      ]
    : [{ symbol: c1, beat_offset: 0, duration_beats: beats, confidence: 1.0 }];

  const body = {
    play_chords: playChords,
    pattern_id: $("editPattern").value,
    section: $("editSection").value,
    lyrics_text: $("editLyrics").value,
    apply_scope: $("editApplyScope")?.value || "measure",
  };

  try {
    const res = await fetch(
      `/api/songs/${state.spec.meta.song_id}/measures/${idx}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    state.spec = await res.json();
    $("measureModal").classList.add("hidden");
    renderAll(false);
  } catch (err) {
    alert("保存小节修改失败：" + err.message);
  }
}

async function quickAnalyzeAudioFile(file) {
  if (!file) return;
  const baseTitle = file.name.replace(/\.[^.]+$/, "");
  const fd = new FormData();
  fd.append("audio", file);
  fd.append("title", baseTitle);
  fd.append("artist", "Unknown Artist");
  fd.append("lyrics", "");
  fd.append("beats_per_measure", "4");
  fd.append("difficulty", "standard");
  fd.append("prefer_demucs", "true");

  showLoading(
    `正在分析《${baseTitle}》...`,
    "分离人声与伴奏 → 识别节拍与和弦 → 还原吉他指法与排版"
  );
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }
    state.spec = await res.json();
    renderAll(true);
  } catch (err) {
    alert("分析失败：" + err.message);
    $("loadingState").classList.add("hidden");
    if (state.spec) $("studioWorkspace").classList.remove("hidden");
    else $("emptyState").classList.remove("hidden");
  }
}

async function submitUpload(e) {
  e.preventDefault();
  const fileInput = $("inputAudioFile");
  if (!fileInput.files || !fileInput.files[0]) return;

  const fd = new FormData();
  fd.append("audio", fileInput.files[0]);
  fd.append("title", $("inputTitle").value);
  fd.append("artist", $("inputArtist").value || "Unknown Artist");
  fd.append("lyrics", $("inputLyrics").value);
  fd.append("beats_per_measure", $("inputBeats").value);
  fd.append("difficulty", $("inputDifficulty").value);
  const engineVal = $("inputEngine").value;
  if (engineVal === "llm_direct") {
    fd.append("arrangement_style", "llm_direct");
    fd.append("prefer_demucs", "false");
  } else {
    fd.append("prefer_demucs", engineVal);
  }

  $("uploadModal").classList.add("hidden");
  showLoading(
    `正在分析《${$("inputTitle").value || fileInput.files[0].name}》...`,
    engineVal === "llm_direct"
      ? "正在将音频直接发送给已连接的多模态音频大模型（无规则覆盖，直出原曲还原/情感编配谱）..."
      : "音频解码 → 谐波/低音/打击乐分离 → 重拍与曲式分析 → 和弦解码与智能 Capo 编配"
  );

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }
    state.spec = await res.json();
    renderAll(true);
  } catch (err) {
    alert("分析失败：" + err.message);
    $("loadingState").classList.add("hidden");
    if (state.spec) $("studioWorkspace").classList.remove("hidden");
    else $("emptyState").classList.remove("hidden");
  }
}

// === LRCLIB Open-Source Lyrics Search ===
async function runLrcSearch(queryElId, resultsElId, titleElId, artistElId, lyricsElId) {
  const q = $(queryElId).value.trim();
  const box = $(resultsElId);
  if (!q) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = `<div class="lrc-item"><span>正在搜索歌词...</span></div>`;

  try {
    const res = await fetch(`/api/lyrics/search?q=${encodeURIComponent(q)}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    const list = data.results || [];
    if (list.length === 0) {
      box.innerHTML = `<div class="lrc-item"><span>未找到匹配歌词，可换关键词或手动粘贴</span></div>`;
      return;
    }

    box.innerHTML = "";
    for (const item of list) {
      const row = document.createElement("div");
      row.className = "lrc-item";
      const durStr = item.duration ? fmtTime(item.duration) : "";
      row.innerHTML = `
        <span><strong>${item.track_name}</strong> · ${item.artist_name} ${durStr ? `(${durStr})` : ""}</span>
        <span class="lrc-badge ${item.has_synced ? "" : "plain"}">${item.has_synced ? "带时间戳 LRC" : "纯文本"}</span>
      `;
      row.addEventListener("click", () => {
        if ($(titleElId) && !$(titleElId).value.trim()) $(titleElId).value = item.track_name;
        if ($(artistElId) && !$(artistElId).value.trim()) $(artistElId).value = item.artist_name;
        $(lyricsElId).value = item.synced_lyrics || item.plain_lyrics || "";
        box.classList.add("hidden");
      });
      box.appendChild(row);
    }
  } catch (err) {
    box.innerHTML = "";
    const row = document.createElement("div");
    row.className = "lrc-item";
    row.style.color = "#fca5a5";
    row.textContent = `搜索失败：${err.message}`;
    box.appendChild(row);
  }
}

// === Audio Capture Console (Desktop QQ/NetEase + Browser Tab + Mic) ===
function fmtDeciTime(sec) {
  const s = Math.max(0, sec || 0);
  const m = Math.floor(s / 60);
  const rem = (s - m * 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${rem}`;
}

function updateRecorderMeter(seconds, level) {
  $("recTimer").textContent = fmtDeciTime(seconds);
  const lvl = level || 0;
  $("recVuFill").style.width = `${Math.min(100, Math.round(lvl * 100))}%`;

  if (lvl > state.capturePeakLevel) {
    state.capturePeakLevel = lvl;
  }
  if (state.isRecording) {
    if (state.capturePeakLevel >= 0.005) {
      setRecError("");
      $("recStatusText").textContent = "✅ 已检测到音频信号，正在录制中...";
    } else if (seconds >= 3.0) {
      setRecError(
        "⚠️ 已录制超过 3 秒但暂未检测到声音信号！请确认音乐正在播放；若单选某个 App 无声（Chrome/QQ音乐常由子进程发声），请先放弃并切换为「🔊 全部系统音频」重试。"
      );
    }
  }
}

function setRecError(msg) {
  const box = $("recErrorBox");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

function setRecordingUI(active, statusText = "") {
  state.isRecording = active;
  if (active) {
    state.capturePeakLevel = 0;
  }
  $("recDot").classList.toggle("live", active);
  $("recStatusText").textContent =
    statusText || (active ? "正在录制音频... 请在音乐软件中播放歌曲" : "就绪 · 等待开始录制");
  $("btnStartCapture").classList.toggle("hidden", active);
  $("btnStopCapture").classList.toggle("hidden", !active);
  $("btnAbortCapture").classList.toggle("hidden", !active);
  if (!active) {
    updateRecorderMeter(0, 0);
  }
}

async function loadDesktopApps() {
  const sel = $("desktopAppSelect");
  try {
    const res = await fetch("/api/capture/apps");
    const data = await res.json();
    sel.innerHTML = "";
    const apps = data.apps || [];
    const musicApps = apps.filter((a) => a.isMusicApp);
    const otherApps = apps.filter((a) => !a.isMusicApp);

    // Put Full System Audio FIRST as the default: Chrome/Safari/QQMusic/NetEase often emit
    // audio from helper subprocesses that single-app ScreenCaptureKit filters miss!
    const allOpt = document.createElement("option");
    allOpt.value = "all";
    allOpt.dataset.appName = "全部系统音频";
    allOpt.textContent = "🔊 全部系统音频（推荐 · 自动捕获 QQ音乐 / 网易云 / 浏览器等所有声音）";
    allOpt.selected = true;
    sel.appendChild(allOpt);

    if (musicApps.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "🎵 指定单个音乐 / 浏览器应用（部分应用由子进程发声，若无声请选上方全部系统音频）";
      for (const a of musicApps) {
        const opt = document.createElement("option");
        opt.value = a.bundleId;
        opt.dataset.appName = a.name;
        opt.textContent = `🎵 ${a.name} (${a.bundleId})`;
        grp.appendChild(opt);
      }
      sel.appendChild(grp);
    }

    if (otherApps.length > 0) {
      const grp2 = document.createElement("optgroup");
      grp2.label = "其他运行中的应用";
      for (const a of otherApps) {
        const opt = document.createElement("option");
        opt.value = a.bundleId;
        opt.dataset.appName = a.name;
        opt.textContent = a.name;
        grp2.appendChild(opt);
      }
      sel.appendChild(grp2);
    }
  } catch (err) {
    setRecError("无法获取桌面应用列表：" + err.message);
  }
}

function setCaptureSource(src) {
  if (state.isRecording) return;
  state.captureSource = src;
  setRecError("");
  document.querySelectorAll("#captureTabs .cap-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.source === src);
  });
  $("panelDesktop").classList.toggle("hidden", src !== "desktop");
  $("panelTab").classList.toggle("hidden", src !== "tab");
  $("panelMic").classList.toggle("hidden", src !== "mic");
}

function stopDesktopPolling() {
  if (state.desktopPollTimer) {
    clearInterval(state.desktopPollTimer);
    state.desktopPollTimer = null;
  }
}

async function startCapture() {
  setRecError("");
  if (state.captureSource === "desktop") {
    const sel = $("desktopAppSelect");
    const bundleId = sel.value || "all";
    const appName = sel.selectedOptions[0]?.dataset.appName || "系统音频";
    try {
      const res = await fetch("/api/capture/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bundle_id: bundleId, app_name: appName }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      setRecordingUI(true, `正在直采「${appName}」... 请在音乐软件点播放`);
      stopDesktopPolling();
      state.desktopPollTimer = setInterval(async () => {
        try {
          const stRes = await fetch("/api/capture/status");
          const st = await stRes.json();
          updateRecorderMeter(st.seconds || 0, st.level || 0);
          if (st.error_message) {
            setRecError(st.error_message);
          }
          if (!st.active) {
            stopDesktopPolling();
            setRecordingUI(false);
          }
        } catch (_) {}
      }, 200);
    } catch (err) {
      setRecError(err.message);
      setRecordingUI(false);
    }
  } else if (state.captureSource === "tab") {
    try {
      await browserRecorder.startTabCapture();
      setRecordingUI(true, "正在捕获浏览器标签页音频...");
    } catch (err) {
      setRecError(err.message);
      setRecordingUI(false);
    }
  } else {
    try {
      await browserRecorder.startMicCapture();
      setRecordingUI(true, "正在通过麦克风录制...");
    } catch (err) {
      setRecError(err.message);
      setRecordingUI(false);
    }
  }
}

async function stopAndAnalyzeCapture() {
  setRecError("");
  const title = $("capTitle").value.trim() || "实时录制曲目";
  const artist = $("capArtist").value.trim() || "Unknown Artist";
  const lyrics = $("capLyrics").value || "";
  const beats = Number($("capBeats").value || 4);
  const difficulty = $("capDifficulty").value || "standard";

  if (state.captureSource === "desktop") {
    stopDesktopPolling();
    setRecordingUI(false);
    $("captureModal").classList.add("hidden");
    showLoading(
      `正在分析录制的《${title}》...`,
      "分离人声与伴奏 → 识别节拍与和弦 → 还原吉他指法与排版"
    );
    try {
      const res = await fetch("/api/capture/stop-and-analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          artist,
          lyrics,
          beats_per_measure: beats,
          difficulty,
          prefer_demucs: true,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      state.spec = await res.json();
      renderAll(true);
    } catch (err) {
      $("loadingState").classList.add("hidden");
      $("captureModal").classList.remove("hidden");
      setRecError(err.message);
    }
  } else {
    const wavBlob = browserRecorder.stop();
    setRecordingUI(false);
    if (!wavBlob || wavBlob.size <= 44) {
      setRecError("未录到有效音频，请确认音频源正在播放声音。");
      return;
    }
    $("captureModal").classList.add("hidden");
    showLoading(
      `正在分析录制音频《${title}》...`,
      "上传 WAV → 分轨分离 → 重拍校准 → 和弦与 Bass 线解码 → 智能 Capo 编配"
    );
    const fd = new FormData();
    fd.append("audio", wavBlob, "captured.wav");
    fd.append("title", title);
    fd.append("artist", artist);
    fd.append("lyrics", lyrics);
    fd.append("beats_per_measure", String(beats));
    fd.append("difficulty", difficulty);
    fd.append("prefer_demucs", "true");
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      state.spec = await res.json();
      renderAll(true);
    } catch (err) {
      $("loadingState").classList.add("hidden");
      $("captureModal").classList.remove("hidden");
      setRecError(err.message);
    }
  }
}

async function abortCapture() {
  stopDesktopPolling();
  browserRecorder.cancel();
  if (state.captureSource === "desktop") {
    fetch("/api/capture/cancel", { method: "POST" }).catch(() => {});
  }
  setRecordingUI(false);
  setRecError("");
}

function wireEvents() {
  $("btnDemo").addEventListener("click", () => {
    switchMainView("studio");
    runDemo();
  });
  $("brandHomeBtn")?.addEventListener("click", () => {
    cancelCountIn();
    player.stop();
    state.mainView = "studio";
    $("navStudioBtn")?.classList.add("active");
    $("navAcademyBtn")?.classList.remove("active");
    $("knowledgeAcademyView")?.classList.add("hidden");
    $("studioWorkspace")?.classList.add("hidden");
    $("loadingState")?.classList.add("hidden");
    $("emptyState")?.classList.remove("hidden");
    syncBodySongState(false);
    loadHeroShowcase();
  });
  $("btnHeroDemo")?.addEventListener("click", runDemo);
  const openAcademyHome = () => {
    const key = state.spec?.meta?.play_key || "G";
    switchMainView("academy", { view: "home", key });
  };
  $("navStudioBtn")?.addEventListener("click", () => switchMainView("studio"));
  $("navAcademyBtn")?.addEventListener("click", openAcademyHome);
  $("btnHeroKnowledge")?.addEventListener("click", openAcademyHome);

  const openUpload = () => $("uploadModal").classList.remove("hidden");
  const closeUpload = () => $("uploadModal").classList.add("hidden");
  $("btnOpenUpload").addEventListener("click", openUpload);
  $("btnHeroUpload").addEventListener("click", openUpload);
  $("btnSbUpload")?.addEventListener("click", openUpload);
  $("btnCloseUpload").addEventListener("click", closeUpload);
  $("btnCancelUpload").addEventListener("click", closeUpload);
  $("uploadForm").addEventListener("submit", submitUpload);

  // External TAB Importer Modal (Codex / GPT-6.3 Astra / ASCII TAB / JSON / MusicXML)
  const closeImportModal = () => $("importTabModal")?.classList.add("hidden");
  $("btnHeroImportTab")?.addEventListener("click", () => {
    $("importTabModal")?.classList.remove("hidden");
  });
  $("btnCloseImportTab")?.addEventListener("click", closeImportModal);
  $("btnCancelImportTab")?.addEventListener("click", closeImportModal);
  $("importTabModal")?.querySelector(".modal-backdrop")?.addEventListener("click", closeImportModal);
  $("importTabForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const txt = ($("impTabText")?.value || "").trim();
    const tabFile = $("impTabFile")?.files?.[0];
    if (!txt && !tabFile) {
      alert("请粘贴六线谱/JSON/MusicXML 内容，或选择一个谱面文件。");
      return;
    }
    const fd = new FormData();
    fd.append("tab_text", txt);
    if (tabFile) fd.append("tab_file", tabFile);
    const audFile = $("impAudioFile")?.files?.[0];
    if (audFile) fd.append("audio", audFile);
    fd.append("title", $("impTitle")?.value || "");
    fd.append("artist", $("impArtist")?.value || "Unknown Artist");
    fd.append("bpm", $("impBpm")?.value || "90");
    fd.append("play_key", $("impKey")?.value || "C");
    fd.append("capo", $("impCapo")?.value || "0");

    closeImportModal();
    showLoading("正在解析导入的六线谱...", "完整保留原始指法、和弦与技法（零规则改写）");
    try {
      const res = await fetch("/api/import-tab", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      state.spec = await res.json();
      renderAll(true);
    } catch (err) {
      alert("导入失败：" + err.message);
      $("loadingState").classList.add("hidden");
      if (state.spec) $("studioWorkspace").classList.remove("hidden");
      else $("emptyState").classList.remove("hidden");
    }
  });

  const openCapture = () => {
    $("captureModal").classList.remove("hidden");
    loadDesktopApps();
  };
  const closeCapture = () => {
    if (state.isRecording) abortCapture();
    $("captureModal").classList.add("hidden");
  };
  $("btnOpenCapture").addEventListener("click", openCapture);
  $("btnHeroCapture").addEventListener("click", openCapture);
  $("btnSbCapture")?.addEventListener("click", openCapture);
  $("btnCloseCapture").addEventListener("click", closeCapture);
  $("btnRefreshApps").addEventListener("click", loadDesktopApps);
  document.querySelectorAll("#captureTabs .cap-tab").forEach((b) => {
    b.addEventListener("click", () => setCaptureSource(b.dataset.source));
  });
  $("btnStartCapture").addEventListener("click", startCapture);
  $("btnStopCapture").addEventListener("click", stopAndAnalyzeCapture);
  $("btnAbortCapture").addEventListener("click", abortCapture);

  // LRCLIB lyrics search in both Upload & Capture modals
  $("btnUploadLrcSearch").addEventListener("click", () =>
    runLrcSearch("uploadLrcQuery", "uploadLrcResults", "inputTitle", "inputArtist", "inputLyrics")
  );
  $("btnCapLrcSearch").addEventListener("click", () =>
    runLrcSearch("capLrcQuery", "capLrcResults", "capTitle", "capArtist", "capLyrics")
  );

  // Guitar tone switcher (steel acoustic / warm clean electric / nylon fingerstyle)
  $("guitarToneSelect")?.addEventListener("change", (e) => {
    player.userToneOverride = true;
    synth.setTone(e.target.value);
  });

  // Stem audio switcher (audition separated accompaniment / bass / drums stems!)
  $("stemTrackSelect").addEventListener("change", (e) => {
    if (!state.spec) return;
    const key = e.target.value;
    const url = key === "original" ? state.spec.meta.audio_url : state.spec.meta.stem_urls?.[key];
    player.setAudioTrackUrl(url);
    // If user switches to a separated stem while in guitar_only mode, unmute audio so they can hear the stem!
    if (key !== "original" && state.listenMode === "guitar_only") {
      applyListenMode("original_only", false);
    }
  });

  const closeMeasure = () => $("measureModal").classList.add("hidden");
  $("btnCloseMeasure").addEventListener("click", closeMeasure);
  $("btnCancelMeasure").addEventListener("click", closeMeasure);
  $("measureForm").addEventListener("submit", saveMeasureEdit);

  // Listen mode pills (🎸 纯吉他谱试听 / 🤝 原曲+吉他 / 🎵 仅原曲)
  document.querySelectorAll("#listenModePills .mode-pill").forEach((b) => {
    b.addEventListener("click", () => applyListenMode(b.dataset.mode, false));
  });

  // Arrangement Style, Difficulty & View toggles
  document.querySelectorAll("#stylePills .pill").forEach((b) => {
    b.addEventListener("click", async () => {
      const targetStyle = b.dataset.style;
      if (targetStyle === "transcribe") {
        b.textContent = "分析中...";
        b.disabled = true;
        try {
          await rearrange({ arrangement_style: targetStyle });
        } finally {
          b.textContent = "原轨还原";
          b.disabled = false;
        }
      } else {
        rearrange({ arrangement_style: targetStyle });
      }
    });
  });
  document.querySelectorAll("#difficultyPills .pill").forEach((b) => {
    b.addEventListener("click", () => rearrange({ difficulty: b.dataset.diff }));
  });
  document.querySelectorAll("#viewModePills .pill[data-view]").forEach((b) => {
    b.addEventListener("click", () => {
      state.viewMode = b.dataset.view;
      renderAll(false);
    });
  });
  $("btnToggleNotation")?.addEventListener("click", () => {
    state.notationStyle = state.notationStyle === "traditional" ? "frets" : "traditional";
    const btn = $("btnToggleNotation");
    btn.textContent = state.notationStyle === "traditional" ? "× 传统" : "数字";
    btn.classList.toggle("active", state.notationStyle === "traditional");
    renderAll(false);
  });

  // Collapsible Left Studio Sidebar toggle
  $("btnToggleSidebar")?.addEventListener("click", () => {
    state.showSidebar = !state.showSidebar;
    $("btnToggleSidebar").classList.toggle("active", state.showSidebar);
    $("studioShell")?.classList.toggle("sidebar-collapsed", !state.showSidebar);
  });

  // Zero-friction Hero Drag-and-Drop Zone
  const dropzone = $("heroDropzone");
  const quickInput = $("heroQuickFile");
  if (dropzone && quickInput) {
    dropzone.addEventListener("click", () => quickInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        quickInput.click();
      }
    });
    quickInput.addEventListener("change", () => {
      if (quickInput.files?.[0]) {
        quickAnalyzeAudioFile(quickInput.files[0]);
        quickInput.value = "";
      }
    });
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) quickAnalyzeAudioFile(file);
    });
  }

  // Player controls
  $("btnPlay").addEventListener("click", togglePlayWithCountIn);
  $("btnStop").addEventListener("click", () => {
    cancelCountIn();
    player.stop();
  });
  $("btnToggleCountIn")?.addEventListener("click", () => {
    state.countInEnabled = !state.countInEnabled;
    $("btnToggleCountIn").classList.toggle("active", state.countInEnabled);
  });
  $("btnToggleAutoScroll")?.addEventListener("click", () => {
    state.autoScroll = !state.autoScroll;
    $("btnToggleAutoScroll").classList.toggle("active", state.autoScroll);
  });
  $("seekBar").addEventListener("input", (e) => player.seek(Number(e.target.value)));
  $("volOriginal").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    player.setOriginalVolume(v);
    if ($("valVolOriginal")) $("valVolOriginal").textContent = `${Math.round(v * 100)}%`;
  });
  $("volGuitar").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    player.setGuitarVolume(v);
    if ($("valVolGuitar")) $("valVolGuitar").textContent = `${Math.round(v * 100)}%`;
  });
  $("volClick").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    player.setClickVolume(v);
    if ($("valVolClick")) $("valVolClick").textContent = `${Math.round(v * 100)}%`;
  });

  // Floating Mixer Popover toggle
  const setMixerOpen = (open) => {
    const pop = $("mixerPopover");
    const btn = $("btnToggleMixer");
    if (!pop || !btn) return;
    pop.classList.toggle("hidden", !open);
    btn.classList.toggle("active", open);
  };
  $("btnToggleMixer")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const isHidden = $("mixerPopover")?.classList.contains("hidden");
    setMixerOpen(Boolean(isHidden));
  });
  $("btnCloseMixer")?.addEventListener("click", () => setMixerOpen(false));
  $("mixerPopover")?.addEventListener("click", (e) => e.stopPropagation());

  // Discrete speed preset chips (0.5x / 0.75x / 1x / 1.25x)
  document.querySelectorAll("#speedPresetGroup .speed-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const rate = Number(chip.dataset.rate || 1);
      document
        .querySelectorAll("#speedPresetGroup .speed-chip")
        .forEach((b) => b.classList.toggle("active", b === chip));
      player.setPlaybackRate(rate);
    });
  });

  // A-B Practice Loop controls
  $("btnToggleLoop")?.addEventListener("click", () => {
    if (!state.spec) return;
    state.loopEnabled = !state.loopEnabled;
    syncLoopStateToPlayer();
    syncSectionBarLoopState();
  });
  $("loopStartSelect")?.addEventListener("change", (e) => {
    state.loopStartBar = Number(e.target.value);
    if (state.loopEndBar < state.loopStartBar) {
      state.loopEndBar = state.loopStartBar;
      $("loopEndSelect").value = String(state.loopEndBar);
    }
    state.loopEnabled = true;
    syncLoopStateToPlayer();
    syncSectionBarLoopState();
  });
  $("loopEndSelect")?.addEventListener("change", (e) => {
    state.loopEndBar = Number(e.target.value);
    if (state.loopStartBar > state.loopEndBar) {
      state.loopStartBar = state.loopEndBar;
      $("loopStartSelect").value = String(state.loopStartBar);
    }
    state.loopEnabled = true;
    syncLoopStateToPlayer();
    syncSectionBarLoopState();
  });

  // Live 6-String Fretboard Dock toggle
  const setFretboardVisible = (show) => {
    state.showFretboard = Boolean(show);
    $("btnToggleFretboard")?.classList.toggle("active", state.showFretboard);
    $("fretboardDock")?.classList.toggle("hidden", !state.showFretboard);
    $("performanceDock")?.classList.toggle("is-folded", !state.showFretboard);
  };
  $("btnToggleFretboard")?.addEventListener("click", () => setFretboardVisible(!state.showFretboard));

  // Right Collapsible AI Score Assistant Drawer + LLM Config
  const setAiDrawerOpen = (open) => {
    state.showAiDrawer = Boolean(open);
    $("aiDrawer")?.classList.toggle("hidden", !state.showAiDrawer);
    $("resizerRight")?.classList.toggle("hidden", !state.showAiDrawer);
    $("btnToggleAiDrawer")?.classList.toggle("active", state.showAiDrawer);
    if (state.showAiDrawer) {
      $("aiChatInput")?.focus();
    }
  };
  $("btnToggleAiDrawer")?.addEventListener("click", () => setAiDrawerOpen(!state.showAiDrawer));
  $("btnCloseAiDrawer")?.addEventListener("click", () => setAiDrawerOpen(false));
  initSplitResizers({ $, state, setFretboardVisible, setAiDrawerOpen });
  $("btnToggleLlmConfig")?.addEventListener("click", () => {
    openAiAccountModal();
  });
  initLlmConfigUI();
  document.querySelectorAll("#aiPromptChips .ai-prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = chip.dataset.prompt || chip.textContent?.trim();
      if (p) sendAiMessage(p);
    });
  });
  $("aiChatForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("aiChatInput");
    const msg = inp?.value.trim();
    if (!msg) return;
    inp.value = "";
    sendAiMessage(msg);
  });

  // Quick Print / PDF export button
  $("btnQuickPrint")?.addEventListener("click", () => {
    if (state.spec) window.print();
  });

  // Keyboard shortcuts for smooth practice workflow (ignored when typing in forms)
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;

    if (e.code === "Escape") {
      if (knowledgeHub.isOpen()) {
        switchMainView("studio");
        return;
      }
      $("uploadModal")?.classList.add("hidden");
      $("captureModal")?.classList.add("hidden");
      $("measureModal")?.classList.add("hidden");
      setMixerOpen(false);
      return;
    }
    if (e.key === "k" || e.key === "K") {
      if (knowledgeHub.isOpen()) switchMainView("studio");
      else switchMainView("academy", { view: "home", key: state.spec?.meta?.play_key || "G" });
      return;
    }
    if (knowledgeHub.isOpen()) return;
    if (!state.spec) return;

    if (e.code === "Space") {
      e.preventDefault();
      togglePlayWithCountIn();
    } else if (e.key === "c" || e.key === "C") {
      $("btnToggleCountIn")?.click();
    } else if (e.key === "a" || e.key === "A") {
      $("btnToggleAutoScroll")?.click();
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      const next = Math.min(state.spec.measures.length - 1, Math.max(0, state.activeMeasureIdx + 1));
      player.seek(state.spec.measures[next].start_time);
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      const prev = Math.max(0, state.activeMeasureIdx - 1);
      player.seek(state.spec.measures[prev].start_time);
    } else if (e.key === "g" || e.key === "G") {
      const nextMode = state.listenMode === "guitar_only" ? "mix" : "guitar_only";
      applyListenMode(nextMode, false);
    } else if (e.key === "p" || e.key === "P") {
      $("btnToggleNotation")?.click();
    } else if (e.key === "l" || e.key === "L") {
      $("btnToggleLoop")?.click();
    } else if (e.key === "b" || e.key === "B") {
      $("btnToggleSidebar")?.click();
    } else if (e.key === "m" || e.key === "M") {
      $("btnToggleMixer")?.click();
    } else if (e.key === "i" || e.key === "I") {
      $("btnToggleAiDrawer")?.click();
    } else if (e.key === "f" || e.key === "F") {
      $("btnToggleFretboard")?.click();
    }
  });

async function loadHistoryMenu() {
  const menu = $("historyMenu");
  if (!menu) return;
  try {
    const res = await fetch("/api/songs");
    const data = await res.json();
    const list = data.songs || [];
    menu.innerHTML = "";
    if (!list.length) {
      menu.innerHTML = `<button disabled>暂无历史记录</button>`;
      return;
    }
    for (const item of list) {
      const btn = document.createElement("button");
      const cleanT = String(item.title || "Untitled").replace(/\s*\(BTC.*?\)\s*/g, "").trim();
      btn.textContent = `${cleanT}  (${item.play_key} · Capo ${item.capo})`;
      btn.addEventListener("click", async () => {
        $("historyDropdown").classList.remove("open");
        const r = await fetch(`/api/songs/${item.song_id}`);
        if (r.ok) {
          state.spec = await r.json();
          switchMainView("studio");
          hideLoadingShowStudio();
          renderAll(true);
        }
      });
      menu.appendChild(btn);
    }
  } catch (_) {}
}

  // Export & History dropdowns
  $("btnHistoryMenu").addEventListener("click", (e) => {
    e.stopPropagation();
    $("exportDropdown").classList.remove("open");
    $("historyDropdown").classList.toggle("open");
    loadHistoryMenu();
  });
  $("btnExportMenu").addEventListener("click", (e) => {
    e.stopPropagation();
    $("historyDropdown").classList.remove("open");
    $("exportDropdown").classList.toggle("open");
  });
  document.addEventListener("click", () => {
    $("exportDropdown").classList.remove("open");
    $("historyDropdown").classList.remove("open");
    setMixerOpen(false);
  });
  document.querySelectorAll("#exportMenu button").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.spec) return;
      const fmt = btn.dataset.export;
      if (fmt === "print") {
        window.print();
      } else {
        window.location.href = `/api/songs/${state.spec.meta.song_id}/export/${fmt}`;
      }
    });
  });
}

wireEvents();
initSystemStatus();

// Optional Studio Theme Toggle (Dark Rosewood Studio <-> Warm Ivory Paper)
(function initThemeToggle() {
  const btn = $("btnToggleTheme");
  if (!btn) return;
  const applyTheme = (mode) => {
    const isLight = mode === "light";
    if (isLight) {
      document.documentElement.setAttribute("data-theme", "light");
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
    }
    btn.title = isLight
      ? "当前：暖白纸本模式 · 点击切回深色工作室"
      : "当前：深色工作室模式 · 点击切换暖白纸本";
    btn.setAttribute("aria-pressed", String(isLight));
  };
  let initial = "dark";
  try {
    const saved = localStorage.getItem("strumcraft_theme");
    if (saved === "light" || saved === "dark") initial = saved;
  } catch (_) {}
  applyTheme(initial);
  btn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
    const next = cur === "light" ? "dark" : "light";
    applyTheme(next);
    try {
      localStorage.setItem("strumcraft_theme", next);
    } catch (_) {}
  });
})();

// ============================================================================
// Sidebar Recents Library & AI Score Copilot Drawer
// ============================================================================
async function renderSidebarRecents() {
  const listEl = $("sbRecentsList");
  const countEl = $("sbRecentsCount");
  if (!listEl) return;
  try {
    const res = await fetch("/api/songs");
    const data = await res.json();
    const songs = data.songs || [];
    if (countEl) countEl.textContent = `${songs.length} 首`;
    listEl.innerHTML = "";
    const curId = state.spec?.meta?.song_id;
    for (const item of songs.slice(0, 8)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sb-recent-item${item.song_id === curId ? " active" : ""}`;
      const cleanT = String(item.title || "Untitled").replace(/\s*\(BTC.*?\)\s*/g, "").trim();
      btn.innerHTML = `
        <span class="sb-recent-title">${_escHtml(cleanT)}</span>
        <span class="sb-recent-meta">${_escHtml(item.play_key)} · C${item.capo}</span>
      `;
      btn.addEventListener("click", async () => {
        if (item.song_id === state.spec?.meta?.song_id) return;
        const r = await fetch(`/api/songs/${item.song_id}`);
        if (r.ok) {
          state.spec = await r.json();
          switchMainView("studio");
          hideLoadingShowStudio();
          renderAll(true);
        }
      });
      listEl.appendChild(btn);
    }
  } catch (_) {}
}
