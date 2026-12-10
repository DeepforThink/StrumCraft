/**
 * StrumCraft Atelier · 吉他乐理与演奏学院 (Full-Page Interactive Academy)
 * Inspired by Lightnote (story-first clarity), Ableton Learning Music (instant sound),
 * and Muted.io (visual SVG diagrams).
 */

import {
  KNOWLEDGE_STAGES,
  KNOWLEDGE_LESSONS,
  INTERVALS_LAB,
  NOTE_NAMES_SHARP,
  NOTE_NAMES_FLAT,
  DIATONIC_KEYS,
  DIATONIC_DEGREES,
  CLASSIC_PROGRESSIONS,
  SCALES_LAB,
} from "./knowledge_data.js?v=atelier14";
import { renderChordDiagramSVG } from "./tab_renderer.js?v=atelier14";

const SVG_NS = "http://www.w3.org/2000/svg";
const STRING_OPEN_PC = [4, 9, 2, 7, 11, 4]; // 6th E -> 1st e
const STRING_LABELS = ["6弦 E₂", "5弦 A₂", "4弦 D₃", "3弦 G₃", "2弦 B₃", "1弦 E₄"];
const STRING_SOLFEGE = ["低音 3", "低音 6", "中音 2", "中音 5", "中音 7", "高音 3"];

function svgEl(tag, attrs = {}, text = null) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = String(text);
  return n;
}

function formatRichText(raw) {
  return String(raw || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code class="ka-inline-code">$1</code>');
}

function buildDiatonicVoicing(rootPc, quality) {
  const OPEN_MAP = {
    "0:":     { frets: [-1, 3, 2, 0, 1, 0], fingers: [0, 3, 2, 0, 1, 0], base_fret: 1 },
    "0:maj7": { frets: [-1, 3, 2, 0, 0, 0], fingers: [0, 3, 2, 0, 0, 0], base_fret: 1 },
    "0:7":    { frets: [-1, 3, 2, 3, 1, 0], fingers: [0, 3, 2, 4, 1, 0], base_fret: 1 },
    "2:":     { frets: [-1, -1, 0, 2, 3, 2], fingers: [0, 0, 0, 1, 3, 2], base_fret: 1 },
    "2:m":    { frets: [-1, -1, 0, 2, 3, 1], fingers: [0, 0, 0, 2, 3, 1], base_fret: 1 },
    "2:m7":   { frets: [-1, -1, 0, 2, 1, 1], fingers: [0, 0, 0, 2, 1, 1], base_fret: 1 },
    "2:maj7": { frets: [-1, -1, 0, 2, 2, 2], fingers: [0, 0, 0, 1, 2, 3], base_fret: 1 },
    "2:7":    { frets: [-1, -1, 0, 2, 1, 2], fingers: [0, 0, 0, 2, 1, 3], base_fret: 1 },
    "4:":     { frets: [0, 2, 2, 1, 0, 0], fingers: [0, 2, 3, 1, 0, 0], base_fret: 1 },
    "4:m":    { frets: [0, 2, 2, 0, 0, 0], fingers: [0, 2, 3, 0, 0, 0], base_fret: 1 },
    "4:m7":   { frets: [0, 2, 2, 0, 3, 0], fingers: [0, 1, 2, 0, 3, 0], base_fret: 1 },
    "4:7":    { frets: [0, 2, 0, 1, 0, 0], fingers: [0, 2, 0, 1, 0, 0], base_fret: 1 },
    "5:maj7": { frets: [-1, -1, 3, 2, 1, 0], fingers: [0, 0, 3, 2, 1, 0], base_fret: 1 },
    "7:":     { frets: [3, 2, 0, 0, 0, 3], fingers: [2, 1, 0, 0, 0, 3], base_fret: 1 },
    "7:maj7": { frets: [3, -1, 4, 4, 3, -1], fingers: [1, 0, 3, 4, 2, 0], base_fret: 3 },
    "7:7":    { frets: [3, 2, 0, 0, 0, 1], fingers: [3, 2, 0, 0, 0, 1], base_fret: 1 },
    "9:":     { frets: [-1, 0, 2, 2, 2, 0], fingers: [0, 0, 1, 2, 3, 0], base_fret: 1 },
    "9:m":    { frets: [-1, 0, 2, 2, 1, 0], fingers: [0, 0, 2, 3, 1, 0], base_fret: 1 },
    "9:m7":   { frets: [-1, 0, 2, 0, 1, 0], fingers: [0, 0, 2, 0, 1, 0], base_fret: 1 },
    "9:maj7": { frets: [-1, 0, 2, 1, 2, 0], fingers: [0, 0, 2, 1, 3, 0], base_fret: 1 },
    "9:7":    { frets: [-1, 0, 2, 0, 2, 0], fingers: [0, 0, 1, 0, 2, 0], base_fret: 1 },
  };
  const exact = OPEN_MAP[`${rootPc}:${quality}`];
  if (exact) return exact;

  const f6 = (rootPc - 4 + 12) % 12 || 12;
  const f5 = (rootPc - 9 + 12) % 12 || 12;

  if (quality === "dim") {
    if (f5 <= 8) return { frets: [-1, f5, f5 + 1, f5 + 2, f5 + 1, -1], fingers: [0, 1, 2, 4, 3, 0], base_fret: f5 };
    return { frets: [f6, -1, f6 + 1, f6 + 1, f6, -1], fingers: [1, 0, 3, 4, 2, 0], base_fret: f6 };
  }
  if (quality === "m7b5") {
    if (f5 <= 9) return { frets: [-1, f5, f5 + 1, f5, f5 + 1, -1], fingers: [0, 1, 3, 2, 4, 0], base_fret: f5 };
    return { frets: [f6, -1, f6, f6, f6 - 1, -1], fingers: [2, 0, 3, 4, 1, 0], base_fret: Math.max(1, f6 - 1) };
  }

  const use5 = f5 <= f6 && f5 <= 8;
  if (use5) {
    const f = f5;
    if (quality === "")     return { frets: [-1, f, f + 2, f + 2, f + 2, f], fingers: [0, 1, 2, 3, 4, 1], base_fret: f, barre: { fret: f, from_string: 5, to_string: 1 }, is_barre: true };
    if (quality === "m")    return { frets: [-1, f, f + 2, f + 2, f + 1, f], fingers: [0, 1, 3, 4, 2, 1], base_fret: f, barre: { fret: f, from_string: 5, to_string: 1 }, is_barre: true };
    if (quality === "maj7") return { frets: [-1, f, f + 2, f + 1, f + 2, f], fingers: [0, 1, 3, 2, 4, 1], base_fret: f, barre: { fret: f, from_string: 5, to_string: 1 }, is_barre: true };
    if (quality === "m7")   return { frets: [-1, f, f + 2, f, f + 1, f], fingers: [0, 1, 3, 1, 2, 1], base_fret: f, barre: { fret: f, from_string: 5, to_string: 1 }, is_barre: true };
    if (quality === "7")    return { frets: [-1, f, f + 2, f, f + 2, f], fingers: [0, 1, 3, 1, 4, 1], base_fret: f, barre: { fret: f, from_string: 5, to_string: 1 }, is_barre: true };
  }

  const f = f6 <= 9 ? f6 : f5;
  if (quality === "")     return { frets: [f, f + 2, f + 2, f + 1, f, f], fingers: [1, 3, 4, 2, 1, 1], base_fret: f, barre: { fret: f, from_string: 6, to_string: 1 }, is_barre: true };
  if (quality === "m")    return { frets: [f, f + 2, f + 2, f, f, f], fingers: [1, 3, 4, 1, 1, 1], base_fret: f, barre: { fret: f, from_string: 6, to_string: 1 }, is_barre: true };
  if (quality === "maj7") return { frets: [f, -1, f + 1, f + 1, f, -1], fingers: [1, 0, 3, 4, 2, 0], base_fret: f };
  if (quality === "m7")   return { frets: [f, -1, f, f, f, -1], fingers: [1, 0, 2, 3, 4, 0], base_fret: f };
  if (quality === "7")    return { frets: [f, f + 2, f, f + 1, f, f], fingers: [1, 3, 1, 2, 1, 1], base_fret: f, barre: { fret: f, from_string: 6, to_string: 1 }, is_barre: true };
  return { frets: [f, f + 2, f + 2, f + 1, f, f], fingers: [1, 3, 4, 2, 1, 1], base_fret: f };
}

export class GuitarKnowledgeHub {
  constructor(mountEl, synth, onReturnStudio) {
    this.mountEl = mountEl;
    this.synth = synth;
    this.onReturnStudio = onReturnStudio;

    this.view = "home"; // "home" | "lesson"
    this.activeLessonId = KNOWLEDGE_LESSONS[0].id;
    this.stageFilter = "all";
    this.searchQuery = "";

    // Interactive lab states
    this.diatonicKey = "G";
    this.diatonicUse7th = true;
    this.scaleId = "min_pent";
    this.scaleRootPc = 9;
    this._timers = [];
  }

  _clearTimers() {
    this._timers.forEach((t) => clearTimeout(t));
    this._timers = [];
  }

  _pluckMidi(midi, when = 0, gain = 0.78) {
    const STANDARD_MIDI = [40, 45, 50, 55, 59, 64]; // string 6..1
    let chosenS = 3;
    let chosenF = 0;
    for (let idx = 5; idx >= 0; idx--) {
      const f = midi - STANDARD_MIDI[idx];
      if (f >= 0 && f <= 14) {
        chosenS = 6 - idx;
        chosenF = f;
        break;
      }
    }
    this.synth.pluckString(chosenS, chosenF, 0, when, gain);
  }

  open(opts = {}) {
    if (!this.mountEl) return;
    this._clearTimers();
    if (opts.key) {
      const norm = String(opts.key).replace(/m$/i, "").trim();
      const found = DIATONIC_KEYS.find((k) => k.key.toLowerCase() === norm.toLowerCase());
      if (found) {
        this.diatonicKey = found.key;
        this.scaleRootPc = found.rootPc;
      }
    }
    if (opts.lessonId) {
      // Map legacy IDs gracefully
      const legacyMap = {
        "sevenths-and-sixths": "triads-and-sevenths",
        "slash-and-power-chords": "non-diatonic-and-slash",
        "scale-fretboard-lab": "open-strings-and-modes",
      };
      const targetId = legacyMap[opts.lessonId] || opts.lessonId;
      if (KNOWLEDGE_LESSONS.some((l) => l.id === targetId)) {
        this.activeLessonId = targetId;
        this.view = "lesson";
      }
    } else if (opts.view) {
      this.view = opts.view;
    }

    this.mountEl.classList.remove("hidden");
    this.render();
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  close() {
    this._clearTimers();
    if (this.mountEl) this.mountEl.classList.add("hidden");
  }

  isOpen() {
    return Boolean(this.mountEl && !this.mountEl.classList.contains("hidden"));
  }

  render() {
    if (!this.mountEl) return;
    this._clearTimers();
    if (this.view === "home") {
      this._renderHome();
    } else {
      this._renderLessonReader();
    }
  }

  // =========================================================================
  // VIEW A: Academy Home (Serene 4-Stage Learning Roadmap)
  // =========================================================================
  _renderHome() {
    const q = this.searchQuery.toLowerCase();
    const matchLesson = (l) => {
      if (this.stageFilter !== "all" && l.stageId !== this.stageFilter) return false;
      if (!q) return true;
      const hay = `${l.title} ${l.tagline} ${l.bookLabel} ${(l.tags || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    };

    this.mountEl.innerHTML = `
      <div class="ka-page">
        <header class="ka-preface">
          <div class="ka-preface-main">
            <div class="ka-preface-kicker">GUITAR THEORY &amp; HARMONY · 十二课</div>
            <h2>吉他乐理与和弦手册</h2>
            <p class="ka-preface-lead">
              从空弦识谱、和弦构成到高把位编配与调式音阶，按循序渐进的十二课编排，每课均可在页面上直接拨弦试听。
            </p>
          </div>
          <div class="ka-preface-actions">
            <button type="button" class="ka-btn-ink" id="kaBtnStartFirst">从第 01 课开始</button>
            <button type="button" class="ka-btn-outline" id="kaBtnJumpDiatonic">十二调顺阶对照</button>
            <button type="button" class="ka-btn-text" id="kaBtnBackStudio">返回工作台</button>
          </div>
        </header>

        <div class="ka-toolbar">
          <div class="ka-stage-tabs" id="kaStageTabs">
            <button type="button" class="ka-tab ${this.stageFilter === "all" ? "active" : ""}" data-stage="all">全部十二课</button>
            ${KNOWLEDGE_STAGES.map(
              (st) => `<button type="button" class="ka-tab ${this.stageFilter === st.id ? "active" : ""}" data-stage="${st.id}">${st.number} · ${st.title}</button>`
            ).join("")}
          </div>
          <div class="ka-search-box">
            <input id="kaSearchInput" type="search" value="${this.searchQuery.replace(/"/g, "&quot;")}" placeholder="筛选关键词：半音、变调夹、七和弦、拍弦..." />
          </div>
        </div>

        <div id="kaRoadmapBody" class="ka-roadmap"></div>
        <footer class="ka-colophon">
          参考书目：《吉他自学从入门到精通》（陈飞）、《吉他和弦完全攻略》（山口和也）
        </footer>
      </div>
    `;

    this.mountEl.querySelector("#kaBtnStartFirst").addEventListener("click", () => {
      this.activeLessonId = KNOWLEDGE_LESSONS[0].id;
      this.view = "lesson";
      this.render();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    this.mountEl.querySelector("#kaBtnJumpDiatonic").addEventListener("click", () => {
      this.activeLessonId = "diatonic-lab";
      this.view = "lesson";
      this.render();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    this.mountEl.querySelector("#kaBtnBackStudio").addEventListener("click", () => {
      if (typeof this.onReturnStudio === "function") this.onReturnStudio();
    });

    this.mountEl.querySelectorAll("#kaStageTabs .ka-tab").forEach((b) => {
      b.addEventListener("click", () => {
        this.stageFilter = b.dataset.stage;
        this.render();
      });
    });

    const sInput = this.mountEl.querySelector("#kaSearchInput");
    sInput.addEventListener("input", () => {
      this.searchQuery = sInput.value.trim();
      this._populateRoadmap(matchLesson);
    });

    this._populateRoadmap(matchLesson);
  }

  _populateRoadmap(matchLesson) {
    const body = this.mountEl.querySelector("#kaRoadmapBody");
    if (!body) return;
    body.innerHTML = "";
    let totalShown = 0;

    for (const stage of KNOWLEDGE_STAGES) {
      const lessons = KNOWLEDGE_LESSONS.filter((l) => l.stageId === stage.id && matchLesson(l));
      if (!lessons.length) continue;
      totalShown += lessons.length;

      const sec = document.createElement("section");
      sec.className = "ka-stage-section";
      sec.innerHTML = `
        <div class="ka-stage-head">
          <div class="ka-stage-title-row">
            <span class="ka-stage-vol">${stage.number}</span>
            <h3>${stage.title}</h3>
          </div>
          <p>${stage.subtitle}</p>
        </div>
        <div class="ka-toc-list"></div>
      `;

      const list = sec.querySelector(".ka-toc-list");
      for (const l of lessons) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "ka-toc-row";
        row.innerHTML = `
          <span class="ka-toc-num">${l.num}</span>
          <span class="ka-toc-body">
            <span class="ka-toc-title">${l.title}</span>
            <span class="ka-toc-desc">${l.tagline}</span>
          </span>
          <span class="ka-toc-meta">
            <span class="ka-toc-arrow" aria-hidden="true">→</span>
          </span>
        `;
        row.addEventListener("click", () => {
          this.activeLessonId = l.id;
          this.view = "lesson";
          this.render();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
        list.appendChild(row);
      }

      body.appendChild(sec);
    }

    if (totalShown === 0) {
      body.innerHTML = `<div class="ka-empty">没有找到匹配的课程，试试搜索「半音」「和弦」「Capo」「拍弦」或「调式」。</div>`;
    }
  }

  // =========================================================================
  // VIEW B: Calm Editorial Lesson Reader (Lightnote × Stripe Docs Layout)
  // =========================================================================
  _renderLessonReader() {
    const lesson = KNOWLEDGE_LESSONS.find((l) => l.id === this.activeLessonId) || KNOWLEDGE_LESSONS[0];
    const stage = KNOWLEDGE_STAGES.find((s) => s.id === lesson.stageId) || KNOWLEDGE_STAGES[0];
    const idx = KNOWLEDGE_LESSONS.findIndex((l) => l.id === lesson.id);
    const prevL = idx > 0 ? KNOWLEDGE_LESSONS[idx - 1] : null;
    const nextL = idx < KNOWLEDGE_LESSONS.length - 1 ? KNOWLEDGE_LESSONS[idx + 1] : null;

    this.mountEl.innerHTML = `
      <div class="ka-reader-layout">
        <aside class="ka-rail">
          <button type="button" class="ka-back-link" id="kaBtnToHome">← 返回目录</button>
          <nav class="ka-rail-nav" id="kaRailNav"></nav>
        </aside>

        <article class="ka-article-canvas" id="kaArticleCanvas">
          <div class="ka-art-eyebrow">
            <span>${stage.number} · ${stage.title}</span>
          </div>
          <h2 class="ka-art-title"><span class="ka-art-num">${lesson.num}</span> ${lesson.title}</h2>
          <p class="ka-art-tagline">${lesson.tagline}</p>
          <div class="ka-art-divider"></div>
          <div id="kaSectionsMount" class="ka-sections-flow"></div>
          <footer class="ka-pager" id="kaPager"></footer>
        </article>
      </div>
    `;

    this.mountEl.querySelector("#kaBtnToHome").addEventListener("click", () => {
      this.view = "home";
      this.render();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    // Populate minimalist left rail
    const rail = this.mountEl.querySelector("#kaRailNav");
    for (const st of KNOWLEDGE_STAGES) {
      const grp = document.createElement("div");
      grp.className = "ka-rail-group";
      grp.innerHTML = `<div class="ka-rail-stage">${st.title}</div>`;
      for (const l of KNOWLEDGE_LESSONS.filter((x) => x.stageId === st.id)) {
        const a = document.createElement("button");
        a.type = "button";
        a.className = `ka-rail-item ${l.id === lesson.id ? "active" : ""}`;
        a.innerHTML = `<span class="ka-ri-num">${l.num}</span><span class="ka-ri-txt">${l.title.split("：")[0]}</span>`;
        a.addEventListener("click", () => {
          this.activeLessonId = l.id;
          this.render();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
        grp.appendChild(a);
      }
      rail.appendChild(grp);
    }

    // Populate narrative sections + inline SVG diagrams + interactive labs
    const mount = this.mountEl.querySelector("#kaSectionsMount");
    for (const sec of lesson.sections || []) {
      const block = document.createElement("section");
      block.className = "ka-story-block";
      if (sec.heading) {
        const h3 = document.createElement("h3");
        h3.className = "ka-story-h3";
        h3.textContent = sec.heading;
        block.appendChild(h3);
      }
      for (const pText of sec.paragraphs || []) {
        const p = document.createElement("p");
        p.className = "ka-story-p";
        p.innerHTML = formatRichText(pText);
        block.appendChild(p);
      }
      if (sec.diagram) {
        const diagNode = this._buildDiagram(sec.diagram);
        if (diagNode) block.appendChild(diagNode);
      }
      if (sec.interactiveType === "tuner") block.appendChild(this._buildTunerLab());
      if (sec.interactiveType === "intervals") block.appendChild(this._buildIntervalsLab());
      if (sec.interactiveType === "diatonic") block.appendChild(this._buildDiatonicLab());
      if (sec.interactiveType === "scales") block.appendChild(this._buildScalesLab());
      if (sec.chords && sec.chords.length) block.appendChild(this._buildChordGallery(sec.chords));
      if (sec.demoSnippets && sec.demoSnippets.length) block.appendChild(this._buildDemoSnippets(sec.demoSnippets));
      if (sec.callout) {
        const callout = document.createElement("div");
        callout.className = "ka-callout";
        callout.innerHTML = `
          <div class="ka-callout-title">${sec.callout.title}</div>
          <div class="ka-callout-body">${formatRichText(sec.callout.text)}</div>
        `;
        block.appendChild(callout);
      }
      mount.appendChild(block);
    }

    // Prev / Next lesson pager
    const pager = this.mountEl.querySelector("#kaPager");
    if (prevL) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ka-pager-card";
      btn.innerHTML = `<span>← 上一课</span><strong>第 ${prevL.num} 课 · ${prevL.title.split("：")[0]}</strong>`;
      btn.addEventListener("click", () => {
        this.activeLessonId = prevL.id;
        this.render();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      pager.appendChild(btn);
    } else {
      pager.appendChild(document.createElement("div"));
    }
    if (nextL) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ka-pager-card next";
      btn.innerHTML = `<span>下一课 →</span><strong>第 ${nextL.num} 课 · ${nextL.title.split("：")[0]}</strong>`;
      btn.addEventListener("click", () => {
        this.activeLessonId = nextL.id;
        this.render();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      pager.appendChild(btn);
    }
  }

  // =========================================================================
  // 7 CUSTOM INTERACTIVE CONCEPTUAL SVG DIAGRAMS
  // =========================================================================
  _buildDiagram(name) {
    switch (name) {
      case "chromatic_piano_fretboard": return this._diagPianoVsFretboard();
      case "chord_tab_anatomy":         return this._diagChordTabAnatomy();
      case "rhythm_pyramid":            return this._diagRhythmPyramid();
      case "major_scale_staircase":     return this._diagMajorScaleCapo();
      case "chord_stacking_blocks":     return this._diagChordStackingBlocks();
      case "harmony_function_cycle":    return this._diagHarmonyFunctionCycle();
      case "rootless_synthesis_diagram":return this._diagRootlessSynthesis();
      default: return null;
    }
  }

  // Diagram 1: Piano Black/White Keys <-> Guitar 0-12 Frets (Interactive Click-to-Play!)
  _diagPianoVsFretboard() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 01 · 钢琴黑白键与吉他 5 弦（从 C 起步）半音对照</span>
        <span class="ka-fig-hint">点击任意琴键或品格直接发声 · 绿色标注「天生半音 E–F / B–C」</span>
      </div>
    `;

    const W = 780, H = 228;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "ka-svg" });

    const steps = [
      { lbl: "C",  black: false, midi: 48, halfNext: false },
      { lbl: "C#/Db", black: true, midi: 49, halfNext: false },
      { lbl: "D",  black: false, midi: 50, halfNext: false },
      { lbl: "D#/Eb", black: true, midi: 51, halfNext: false },
      { lbl: "E",  black: false, midi: 52, halfNext: true },
      { lbl: "F",  black: false, midi: 53, halfNext: false },
      { lbl: "F#/Gb", black: true, midi: 54, halfNext: false },
      { lbl: "G",  black: false, midi: 55, halfNext: false },
      { lbl: "G#/Ab", black: true, midi: 56, halfNext: false },
      { lbl: "A",  black: false, midi: 57, halfNext: false },
      { lbl: "A#/Bb", black: true, midi: 58, halfNext: false },
      { lbl: "B",  black: false, midi: 59, halfNext: true },
      { lbl: "C'", black: false, midi: 60, halfNext: false },
    ];

    const colW = (W - 60) / 13;
    const x0 = 30;

    // Top row: Piano key representation aligned 1-to-1 with 13 semitone slots
    svg.appendChild(svgEl("text", { x: x0, y: 18, "font-size": 11, "font-weight": 700, fill: "#6f6153" }, "钢琴视角（白键 = 自然音，黑键 = 升降音）"));
    // Bottom row: Guitar single string frets
    svg.appendChild(svgEl("text", { x: x0, y: 144, "font-size": 11, "font-weight": 700, fill: "#6f6153" }, "吉他视角（每向右移 1 格 = +1 个半音，全部均匀排开！）"));

    // Fretboard background bar
    svg.appendChild(svgEl("rect", { x: x0, y: 154, width: colW * 13, height: 48, rx: 7, fill: "#2a1e16" }));
    svg.appendChild(svgEl("line", { x1: x0, y1: 178, x2: x0 + colW * 13, y2: 178, stroke: "#d9b07a", "stroke-width": 2.2 }));

    steps.forEach((st, i) => {
      const cx = x0 + i * colW + colW / 2;
      const x = x0 + i * colW;

      // Piano tile
      const pg = svgEl("g", { class: "ka-click-key", style: "cursor:pointer" });
      pg.appendChild(svgEl("rect", {
        x: x + 2, y: 28, width: colW - 4, height: st.black ? 58 : 78, rx: 5,
        fill: st.black ? "#2b221b" : "#fffef9",
        stroke: st.black ? "#1a1410" : "#cfc4b2",
        "stroke-width": 1.2,
      }));
      pg.appendChild(svgEl("text", {
        x: cx, y: st.black ? 61 : 94, "text-anchor": "middle",
        "font-size": st.black ? 9 : 12, "font-weight": 700,
        fill: st.black ? "#f5d5a8" : "#211913",
      }, st.lbl));
      pg.addEventListener("click", () => this._pluckMidi(st.midi));
      svg.appendChild(pg);

      // Dashed vertical alignment guide
      svg.appendChild(svgEl("line", { x1: cx, y1: 108, x2: cx, y2: 154, stroke: "#d8ccb8", "stroke-dasharray": "3 3", "stroke-width": 1 }));

      // Highlight E-F and B-C natural half-step bridges!
      if (st.halfNext) {
        const bx = x + colW;
        svg.appendChild(svgEl("rect", { x: bx - 22, y: 111, width: 44, height: 18, rx: 9, fill: "#2c6b4f" }));
        svg.appendChild(svgEl("text", { x: bx, y: 123, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#ffffff" }, "无黑键!"));
      }

      // Fret divider
      if (i > 0) {
        svg.appendChild(svgEl("line", { x1: x, y1: 154, x2: x, y2: 202, stroke: "#8a7a68", "stroke-width": 1.2 }));
      }

      // Guitar fret pill
      const fg = svgEl("g", { class: "ka-click-key", style: "cursor:pointer" });
      fg.appendChild(svgEl("circle", {
        cx, cy: 178, r: 14,
        fill: st.black ? "#47372b" : (i === 0 || i === 12 ? "#cf6d22" : "#f7f1e6"),
        stroke: st.black ? "#8c745c" : "#211913",
        "stroke-width": 1.2,
      }));
      fg.appendChild(svgEl("text", {
        x: cx, y: 182, "text-anchor": "middle",
        "font-size": st.black ? 8 : 11, "font-weight": 700,
        fill: st.black || i === 0 || i === 12 ? "#ffffff" : "#211913",
      }, st.lbl));
      fg.addEventListener("click", () => this._pluckMidi(st.midi));
      svg.appendChild(fg);

      svg.appendChild(svgEl("text", { x: cx, y: 218, "text-anchor": "middle", "font-size": 10, fill: "#7a6d5f", "font-weight": 600 }, `+${i}品`));
    });

    wrap.appendChild(svg);
    return wrap;
  }

  // Diagram 2: Annotated Chord Box + TAB Anatomy
  _diagChordTabAnatomy() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 02 · 和弦图（左手按位）与六线谱（右手拨弦）对应说明</span>
        <span class="ka-fig-hint">一眼分清 6 弦/1 弦方向、空弦 ○、闷弦 × 与手指编号</span>
      </div>
    `;
    const W = 780, H = 248;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "ka-svg" });

    // LEFT CARD: Chord Box Anatomy (G Major)
    svg.appendChild(svgEl("rect", { x: 10, y: 10, width: 355, height: 228, rx: 12, fill: "#fcf9f3", stroke: "#dfd4c3" }));
    svg.appendChild(svgEl("text", { x: 26, y: 34, "font-size": 13, "font-weight": 700, fill: "#b85d19" }, "① 和弦图：左手怎么按（竖看琴颈）"));

    const gx = 108, gy = 74, gw = 120, gh = 112;
    const sGap = gw / 5, fGap = gh / 4;
    // Nut
    svg.appendChild(svgEl("rect", { x: gx - 2, y: gy - 4, width: gw + 4, height: 6, rx: 1, fill: "#1a1613" }));
    for (let f = 0; f <= 4; f++) {
      svg.appendChild(svgEl("line", { x1: gx, y1: gy + f * fGap, x2: gx + gw, y2: gy + f * fGap, stroke: "#8f8172", "stroke-width": 1.1 }));
      if (f > 0) {
        svg.appendChild(svgEl("text", { x: gx - 14, y: gy + (f - 0.35) * fGap, "text-anchor": "end", "font-size": 10, fill: "#6f6153", "font-weight": 600 }, `${f}品`));
      }
    }
    for (let s = 0; s < 6; s++) {
      svg.appendChild(svgEl("line", { x1: gx + s * sGap, y1: gy, x2: gx + s * sGap, y2: gy + gh, stroke: "#3a2f26", "stroke-width": 2.2 - s * 0.25 }));
      svg.appendChild(svgEl("text", { x: gx + s * sGap, y: gy + gh + 16, "text-anchor": "middle", "font-size": 10, fill: "#6f6153", "font-weight": 700 }, `${6 - s}弦`));
    }
    // G chord dots: [3,2,0,0,0,3] fingers [2,1,0,0,0,3]
    const gDots = [
      { s: 0, f: 3, fin: "2" },
      { s: 1, f: 2, fin: "1" },
      { s: 5, f: 3, fin: "3" },
    ];
    for (const d of gDots) {
      const cx = gx + d.s * sGap, cy = gy + (d.f - 0.5) * fGap;
      svg.appendChild(svgEl("circle", { cx, cy, r: 9.5, fill: "#b85d19" }));
      svg.appendChild(svgEl("text", { x: cx, y: cy + 3.5, "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: "#fff" }, d.fin));
    }
    // Open string O marks on strings 4,3,2 (idx 2,3,4)
    [2, 3, 4].forEach((idx) => {
      svg.appendChild(svgEl("circle", { cx: gx + idx * sGap, cy: gy - 14, r: 5, fill: "none", stroke: "#2c6b4f", "stroke-width": 1.8 }));
    });
    // Labels with pointers
    svg.appendChild(svgEl("text", { x: 246, y: 63, "font-size": 10.5, "font-weight": 700, fill: "#2c6b4f" }, "○ 空弦（直接弹，不用按）"));
    svg.appendChild(svgEl("text", { x: 246, y: 82, "font-size": 10.5, "font-weight": 700, fill: "#6f6153" }, "✕ 闷弦（这根弦不要弹）"));
    svg.appendChild(svgEl("text", { x: 246, y: 120, "font-size": 10.5, "font-weight": 700, fill: "#b85d19" }, "● 橙色圆点 = 左手按弦"));
    svg.appendChild(svgEl("text", { x: 246, y: 138, "font-size": 10, fill: "#5a4d41" }, "1=食指  2=中指"));
    svg.appendChild(svgEl("text", { x: 246, y: 154, "font-size": 10, fill: "#5a4d41" }, "3=无名指  4=小指"));
    svg.appendChild(svgEl("text", { x: 108, y: 222, "font-size": 10, fill: "#6f6153" }, "← 最粗 6 弦            最细 1 弦 →"));

    // RIGHT CARD: 6-String TAB Anatomy
    svg.appendChild(svgEl("rect", { x: 382, y: 10, width: 388, height: 228, rx: 12, fill: "#fcf9f3", stroke: "#dfd4c3" }));
    svg.appendChild(svgEl("text", { x: 398, y: 34, "font-size": 13, "font-weight": 700, fill: "#2c6b4f" }, "② 六线谱：右手怎么弹（时间从左到右 →）"));

    const tx = 458, ty = 64, tw = 286, th = 105;
    const tGap = th / 5;
    const strNames = ["1弦(细e)", "2弦(B)", "3弦(G)", "4弦(D)", "5弦(A)", "6弦(粗E)"];
    for (let s = 0; s < 6; s++) {
      const y = ty + s * tGap;
      svg.appendChild(svgEl("line", { x1: tx, y1: y, x2: tx + tw, y2: y, stroke: "#8f8172", "stroke-width": 0.9 + s * 0.16 }));
      svg.appendChild(svgEl("text", { x: tx - 6, y: y + 3.5, "text-anchor": "end", "font-size": 9.5, "font-weight": 700, fill: s === 0 ? "#2c6b4f" : s === 5 ? "#b85d19" : "#6f6153" }, strNames[s]));
    }
    // Bar lines
    svg.appendChild(svgEl("line", { x1: tx, y1: ty, x2: tx, y2: ty + th, stroke: "#1a1613", "stroke-width": 1.6 }));
    svg.appendChild(svgEl("line", { x1: tx + tw, y1: ty, x2: tx + tw, y2: ty + th, stroke: "#1a1613", "stroke-width": 1.6 }));

    // Example symbols: pluck '×', slap '拍✕', pinch, strum arrow ↓
    const drawMark = (x, sIdx, txt, color) => {
      const y = ty + sIdx * tGap;
      svg.appendChild(svgEl("rect", { x: x - 11, y: y - 7, width: 22, height: 14, rx: 3, fill: "#fcf9f3" }));
      svg.appendChild(svgEl("text", { x, y: y + 4, "text-anchor": "middle", "font-size": 12.5, "font-weight": 800, fill: color }, txt));
    };
    drawMark(tx + 36, 5, "×", "#1a1613");
    drawMark(tx + 96, 2, "×", "#1a1613");
    drawMark(tx + 96, 1, "×", "#1a1613");
    // Slap
    svg.appendChild(svgEl("text", { x: tx + 165, y: ty - 9, "text-anchor": "middle", "font-size": 9.5, "font-weight": 800, fill: "#b85d19" }, "拍弦"));
    drawMark(tx + 165, 3, "✕", "#b85d19");
    drawMark(tx + 165, 2, "✕", "#b85d19");
    // Down strum arrow
    svg.appendChild(svgEl("line", { x1: tx + 240, y1: ty + 4, x2: tx + 240, y2: ty + th - 6, stroke: "#2c6b4f", "stroke-width": 2.4 }));
    svg.appendChild(svgEl("polygon", { points: `${tx + 234},${ty + 12} ${tx + 246},${ty + 12} ${tx + 240},${ty + 2}`, fill: "#2c6b4f" }));

    // Bottom legend
    svg.appendChild(svgEl("text", { x: tx + 36,  y: ty + th + 20, "text-anchor": "middle", "font-size": 9.5, fill: "#5a4d41" }, "拨低音"));
    svg.appendChild(svgEl("text", { x: tx + 96,  y: ty + th + 20, "text-anchor": "middle", "font-size": 9.5, fill: "#5a4d41" }, "同时抓弦"));
    svg.appendChild(svgEl("text", { x: tx + 165, y: ty + th + 20, "text-anchor": "middle", "font-size": 9.5, fill: "#b85d19", "font-weight": 700 }, "拇指拍弦"));
    svg.appendChild(svgEl("text", { x: tx + 240, y: ty + th + 20, "text-anchor": "middle", "font-size": 9.5, fill: "#2c6b4f", "font-weight": 700 }, "向下扫弦"));
    svg.appendChild(svgEl("text", { x: 398, y: 222, "font-size": 10.5, fill: "#6f6153" }, "提示：六线谱最上面是细 1 弦，正好对应你低头看吉他的视角！"));

    wrap.appendChild(svg);
    return wrap;
  }

  // Diagram 3: Interactive 4/4 Rhythm Subdivision Pyramid
  _diagRhythmPyramid() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 03 · 4/4 拍音符时值切分对照（1 小节 = 4 拍）</span>
        <span class="ka-fig-hint">点击任意一行，立即听该密度的木吉他节拍示范！</span>
      </div>
    `;

    const rows = [
      { name: "全音符", sub: "1 个占满 4 拍", count: 1, labels: ["1  —  2  —  3  —  4"], color: "#2c6b4f" },
      { name: "二分音符", sub: "每个 2 拍", count: 2, labels: ["1 — 2", "3 — 4"], color: "#3b7a5e" },
      { name: "四分音符", sub: "每拍 1 下（走路步点）", count: 4, labels: ["1", "2", "3", "4"], color: "#b85d19" },
      { name: "八分音符", sub: "每拍 2 下（民谣扫弦）", count: 8, labels: ["1", "&", "2", "&", "3", "&", "4", "&"], color: "#c97428" },
      { name: "十六分音符", sub: "每拍 4 下（R&B/精细律动）", count: 16, labels: ["1","e","&","a","2","e","&","a","3","e","&","a","4","e","&","a"], color: "#8c4a27" },
    ];

    const list = document.createElement("div");
    list.className = "ka-pyr-list";
    const G_VOICING = { frets: [3, 2, 0, 0, 0, 3] };

    for (const r of rows) {
      const rowBtn = document.createElement("button");
      rowBtn.type = "button";
      rowBtn.className = "ka-pyr-row";
      rowBtn.innerHTML = `
        <div class="ka-pyr-meta">
          <strong>${r.name}</strong>
          <span>${r.sub}</span>
        </div>
        <div class="ka-pyr-cells" style="grid-template-columns: repeat(${r.count}, minmax(0, 1fr))">
          ${r.labels.map((lb) => `<span class="ka-pyr-cell" style="--cell-bg:${r.color}">${lb}</span>`).join("")}
        </div>
        <span class="ka-pyr-play">▶ 听</span>
      `;
      rowBtn.addEventListener("click", () => {
        this._clearTimers();
        const cells = rowBtn.querySelectorAll(".ka-pyr-cell");
        const barSec = 2.6; // ~92 BPM
        const stepMs = (barSec / r.count) * 1000;
        for (let i = 0; i < r.count; i++) {
          const tid = setTimeout(() => {
            cells.forEach((c) => c.classList.remove("lit"));
            cells[i]?.classList.add("lit");
            const isDown = i % 2 === 0;
            const notes = isDown
              ? [{ string: 6, fret: 3 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }]
              : [{ string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }];
            this.synth.playTabEvent(
              { event_type: isDown ? "strum_down" : "strum_up", notes, accent: i === 0 ? 0.95 : 0.72 },
              0, 0, 0.85
            );
            if (i === r.count - 1) {
              this._timers.push(setTimeout(() => cells.forEach((c) => c.classList.remove("lit")), Math.max(250, stepMs)));
            }
          }, i * stepMs);
          this._timers.push(tid);
        }
      });
      list.appendChild(rowBtn);
    }

    wrap.appendChild(list);
    return wrap;
  }

  // Diagram 4: Major Scale Staircase (W-W-H-W-W-W-H) + Capo Magic
  _diagMajorScaleCapo() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 04 · 自然大调全半音阶梯与变调夹换调示意</span>
        <span class="ka-fig-hint">点击任意音阶圆点试听 Do-Re-Mi-Fa-Sol-La-Si-Do</span>
      </div>
    `;
    const W = 780, H = 220;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "ka-svg" });

    const scale = [
      { deg: "1 (Do)", note: "G", ab: "Ab", midi: 55, step: "全(+2品)" },
      { deg: "2 (Re)", note: "A", ab: "Bb", midi: 57, step: "全(+2品)" },
      { deg: "3 (Mi)", note: "B", ab: "C",  midi: 59, step: "半(+1品)" },
      { deg: "4 (Fa)", note: "C", ab: "Db", midi: 60, step: "全(+2品)" },
      { deg: "5 (Sol)",note: "D", ab: "Eb", midi: 62, step: "全(+2品)" },
      { deg: "6 (La)", note: "E", ab: "F",  midi: 64, step: "全(+2品)" },
      { deg: "7 (Si)", note: "F#",ab: "G",  midi: 66, step: "半(+1品)" },
      { deg: "1' (Do)",note: "G'",ab: "Ab'",midi: 67, step: "" },
    ];

    const left = 52, gap = 96;
    scale.forEach((n, i) => {
      const cx = left + i * gap;
      const cy = 112 - i * 9;

      if (i < scale.length - 1) {
        const nx = left + (i + 1) * gap;
        const ny = 112 - (i + 1) * 9;
        const isHalf = n.step.startsWith("半");
        svg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: isHalf ? "#2c6b4f" : "#b85d19", "stroke-width": 2.4, "stroke-dasharray": isHalf ? "4 3" : "none" }));
        svg.appendChild(svgEl("rect", { x: (cx + nx) / 2 - 24, y: (cy + ny) / 2 - 22, width: 48, height: 17, rx: 8, fill: isHalf ? "#2c6b4f" : "#f4e6d4" }));
        svg.appendChild(svgEl("text", { x: (cx + nx) / 2, y: (cy + ny) / 2 - 10, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: isHalf ? "#fff" : "#9a4a11" }, n.step));
      }

      const g = svgEl("g", { style: "cursor:pointer" });
      g.appendChild(svgEl("circle", { cx, cy, r: 17, fill: i === 0 || i === 7 ? "#b85d19" : "#fffef9", stroke: "#b85d19", "stroke-width": 2 }));
      g.appendChild(svgEl("text", { x: cx, y: cy + 4, "text-anchor": "middle", "font-size": 12.5, "font-weight": 800, fill: i === 0 || i === 7 ? "#fff" : "#211913" }, n.note));
      g.addEventListener("click", () => this._pluckMidi(n.midi));
      svg.appendChild(g);

      svg.appendChild(svgEl("text", { x: cx, y: cy + 31, "text-anchor": "middle", "font-size": 10, "font-weight": 600, fill: "#6f6153" }, n.deg));
    });

    // Bottom Capo explanation strip
    svg.appendChild(svgEl("rect", { x: 24, y: 158, width: W - 48, height: 50, rx: 10, fill: "#2a1f18" }));
    svg.appendChild(svgEl("text", { x: 44, y: 180, "font-size": 12, "font-weight": 700, fill: "#e49b48" }, "变调夹 Capo +1 品换调示例"));
    svg.appendChild(svgEl("text", { x: 44, y: 198, "font-size": 11, fill: "#f7f1e6" }, "左手按 G 调指法（G · Am7 · D · Em7）  +  夹 Capo 1 品（整体 +1 半音）  =  实际发出 Ab 调（Ab · Bbm7 · Eb · Fm7）"));

    wrap.appendChild(svg);
    return wrap;
  }

  // Diagram 5: Chord Stacking Building Blocks (Interactive!)
  _diagChordStackingBlocks() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 05 · 三度叠置构成常见和弦（点击对比各和弦声响）</span>
        <span class="ka-fig-hint">只需看清每一层相隔「大三度(4半音)」还是「小三度(3半音)」</span>
      </div>
    `;

    const towers = [
      {
        name: "C 大三",
        mood: "阳光明亮",
        color: "#b85d19",
        blocks: [
          { deg: "5 音 (G)", gap: "小三度 +3" },
          { deg: "3 音 (E)", gap: "大三度 +4" },
          { deg: "1 根音 (C)", gap: "地基" },
        ],
        voicing: { frets: [-1, 3, 2, 0, 1, 0] },
      },
      {
        name: "Cm 小三",
        mood: "温柔忧郁",
        color: "#365f82",
        blocks: [
          { deg: "5 音 (G)", gap: "大三度 +4" },
          { deg: "♭3 音 (Eb)", gap: "小三度 +3" },
          { deg: "1 根音 (C)", gap: "地基" },
        ],
        voicing: { frets: [-1, 3, 5, 5, 4, 3] },
      },
      {
        name: "Cmaj7 大七",
        mood: "梦幻都会",
        color: "#2c6b4f",
        blocks: [
          { deg: "7 音 (B)", gap: "大三度 +4" },
          { deg: "5 音 (G)", gap: "小三度 +3" },
          { deg: "3 音 (E)", gap: "大三度 +4" },
          { deg: "1 根音 (C)", gap: "地基" },
        ],
        voicing: { frets: [-1, 3, 2, 0, 0, 0] },
      },
      {
        name: "C7 属七",
        mood: "强张力",
        color: "#a8322d",
        blocks: [
          { deg: "♭7 音 (Bb)", gap: "小三度 +3" },
          { deg: "5 音 (G)", gap: "小三度 +3" },
          { deg: "3 音 (E)", gap: "大三度 +4" },
          { deg: "1 根音 (C)", gap: "地基" },
        ],
        voicing: { frets: [-1, 3, 2, 3, 1, 0] },
      },
      {
        name: "Cm7 小七",
        mood: "R&B 丝滑",
        color: "#6b4e71",
        blocks: [
          { deg: "♭7 音 (Bb)", gap: "小三度 +3" },
          { deg: "5 音 (G)", gap: "大三度 +4" },
          { deg: "♭3 音 (Eb)", gap: "小三度 +3" },
          { deg: "1 根音 (C)", gap: "地基" },
        ],
        voicing: { frets: [-1, 3, 5, 3, 4, 3] },
      },
    ];

    const grid = document.createElement("div");
    grid.className = "ka-tower-grid";
    for (const tw of towers) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ka-tower-card";
      btn.innerHTML = `
        <div class="ka-tw-stack">
          ${tw.blocks
            .map(
              (b, i) => `
              <div class="ka-tw-block" style="background:${tw.color}; opacity:${1 - i * 0.14}">
                <strong>${b.deg}</strong>
                <span>${b.gap}</span>
              </div>
            `
            )
            .join("")}
        </div>
        <div class="ka-tw-name">${tw.name}</div>
        <div class="ka-tw-mood">🔊 ${tw.mood}</div>
      `;
      btn.addEventListener("click", () => {
        grid.querySelectorAll(".ka-tower-card.playing").forEach((c) => c.classList.remove("playing"));
        btn.classList.add("playing");
        this.synth.previewChord(tw.voicing, 0);
        setTimeout(() => btn.classList.remove("playing"), 850);
      });
      grid.appendChild(btn);
    }
    wrap.appendChild(grid);
    return wrap;
  }

  // Diagram 6: Harmony Function Cycle T -> SD -> D -> T
  _diagHarmonyFunctionCycle() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 06 · 流行和声进行中的三大功能循环（T → SD → D → T）</span>
      </div>
    `;
    const W = 780, H = 176;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "ka-svg" });

    const boxes = [
      { x: 24,  w: 210, title: "T · 主功能（起点 / 回家）", degs: "I  ·  vi  ·  iii", desc: "最稳定安稳，歌曲从这里出发，最后回到这里", fill: "#edf6f1", stroke: "#2c6b4f", color: "#2c6b4f" },
      { x: 285, w: 210, title: "SD · 下属功能（离开 / 推进）", degs: "IV  ·  ii", desc: "把情绪推开、拉高，常见于副歌与桥段起势", fill: "#fdf3e7", stroke: "#b85d19", color: "#b85d19" },
      { x: 546, w: 210, title: "D · 属功能（张力 / 渴望回归）", degs: "V7  ·  viiø7", desc: "自带三全音紧绷感，听众耳朵迫切期待回到 T！", fill: "#fbeeed", stroke: "#a8322d", color: "#a8322d" },
    ];

    for (const b of boxes) {
      svg.appendChild(svgEl("rect", { x: b.x, y: 18, width: b.w, height: 108, rx: 12, fill: b.fill, stroke: b.stroke, "stroke-width": 1.6 }));
      svg.appendChild(svgEl("text", { x: b.x + b.w / 2, y: 42, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: b.color }, b.title));
      svg.appendChild(svgEl("text", { x: b.x + b.w / 2, y: 74, "text-anchor": "middle", "font-size": 19, "font-weight": 800, fill: "#211913" }, b.degs));
      svg.appendChild(svgEl("text", { x: b.x + b.w / 2, y: 104, "text-anchor": "middle", "font-size": 10.2, fill: "#5a4d41" }, b.desc));
    }
    // Arrows T -> SD -> D
    svg.appendChild(svgEl("line", { x1: 236, y1: 72, x2: 279, y2: 72, stroke: "#6f6153", "stroke-width": 2.2 }));
    svg.appendChild(svgEl("polygon", { points: "276,66 285,72 276,78", fill: "#6f6153" }));
    svg.appendChild(svgEl("line", { x1: 497, y1: 72, x2: 540, y2: 72, stroke: "#6f6153", "stroke-width": 2.2 }));
    svg.appendChild(svgEl("polygon", { points: "537,66 546,72 537,78", fill: "#6f6153" }));
    // Return arc D -> T
    svg.appendChild(svgEl("path", { d: "M 651 128 C 651 164, 129 164, 129 130", fill: "none", stroke: "#a8322d", "stroke-width": 2, "stroke-dasharray": "5 4" }));
    svg.appendChild(svgEl("polygon", { points: "123,136 129,126 135,136", fill: "#a8322d" }));
    svg.appendChild(svgEl("rect", { x: 300, y: 145, width: 180, height: 22, rx: 11, fill: "#fffef9", stroke: "#e3dacb" }));
    svg.appendChild(svgEl("text", { x: 390, y: 160, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#a8322d" }, "强烈解决回归（V7 → I）"));

    wrap.appendChild(svg);
    return wrap;
  }

  // Diagram 7: Yamaguchi Rootless & Self Control Bass + Upper Triad Synthesis
  _diagRootlessSynthesis() {
    const wrap = document.createElement("figure");
    wrap.className = "ka-figure";
    wrap.innerHTML = `
      <div class="ka-fig-head">
        <span class="ka-fig-title">图 07 · 低音根音与上层三和弦叠加形成七/九和弦</span>
        <span class="ka-fig-hint">先点「只听上层」，再点「加上低音」，对比七和弦合成听感</span>
      </div>
    `;

    const formulas = [
      {
        bass: "低音 Bb",
        upper: "上层 Db 大三 (Db-F-Ab)",
        result: "Bbm7（小七和弦）",
        capoNote: "Capo 1 指法：Am7（低音 A + 上层 C）",
        upperVoicing: { frets: [-1, -1, 3, 1, 2, 1] },
        fullVoicing:  { frets: [-1, 1, 3, 1, 2, 1] },
      },
      {
        bass: "低音 Ab",
        upper: "上层 Cm 小三 (C-Eb-G)",
        result: "Abmaj7（大七和弦）",
        capoNote: "Capo 1 指法：Gmaj7（低音 G + 上层 Bm）",
        upperVoicing: { frets: [-1, -1, 5, 5, 4, 3] },
        fullVoicing:  { frets: [4, -1, 5, 5, 4, -1] },
      },
      {
        bass: "低音 F",
        upper: "上层 Ab 大三 (Ab-C-Eb)",
        result: "Fm7（小七和弦）",
        capoNote: "Capo 1 指法：Em7（低音 E + 上层 G）",
        upperVoicing: { frets: [-1, -1, 1, 1, 1, 4] },
        fullVoicing:  { frets: [1, -1, 1, 1, 1, -1] },
      },
      {
        bass: "低音 C",
        upper: "上层 Em7 (E-G-B-D)",
        result: "Cmaj9（大九和弦）",
        capoNote: "乐队中由贝斯弹 C，吉他抓 Em7 即可构成 Cmaj9",
        upperVoicing: { frets: [-1, -1, 2, 4, 3, 3] },
        fullVoicing:  { frets: [-1, 3, 2, 4, 3, 3] },
      },
    ];

    const grid = document.createElement("div");
    grid.className = "ka-synth-grid";
    for (const f of formulas) {
      const card = document.createElement("div");
      card.className = "ka-synth-card";
      card.innerHTML = `
        <div class="ka-sy-eq">
          <span class="ka-sy-bass">${f.bass}</span>
          <span class="ka-sy-op">+</span>
          <span class="ka-sy-upper">${f.upper}</span>
        </div>
        <div class="ka-sy-res">= ${f.result}</div>
        <div class="ka-sy-capo">${f.capoNote}</div>
        <div class="ka-sy-btns">
          <button type="button" class="ka-sy-btn" data-act="upper">① 只听上层</button>
          <button type="button" class="ka-sy-btn primary" data-act="full">② 加上低音合体</button>
        </div>
      `;
      card.querySelector('[data-act="upper"]').addEventListener("click", () => {
        this.synth.previewChord(f.upperVoicing, 0);
      });
      card.querySelector('[data-act="full"]').addEventListener("click", () => {
        this.synth.previewChord(f.fullVoicing, 0);
      });
      grid.appendChild(card);
    }
    wrap.appendChild(grid);
    return wrap;
  }

  // =========================================================================
  // 4 INTERACTIVE ACOUSTIC LABS (Tuner, Intervals, 12-Key Diatonic, Scales)
  // =========================================================================
  _buildTunerLab() {
    const box = document.createElement("section");
    box.className = "kh-lab-card";
    box.innerHTML = `
      <div class="kh-lab-header">
        <div>
          <h4>试听 · 六弦标准定音（E – A – D – G – B – e）</h4>
          <p>点击任意琴弦听基准空弦音，或一键从粗到细依次拨响。</p>
        </div>
        <button type="button" class="btn btn-primary btn-sm" id="khBtnStrumOpen">▶ 依次试听 6 根空弦</button>
      </div>
      <div class="kh-tuner-grid" id="khTunerGrid"></div>
    `;
    const grid = box.querySelector("#khTunerGrid");
    const buttons = [];
    for (let idx = 0; idx < 6; idx++) {
      const stringNum = 6 - idx;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kh-tuner-peg";
      btn.innerHTML = `
        <span class="kh-peg-string">${STRING_LABELS[idx]}</span>
        <span class="kh-peg-solfege">${STRING_SOLFEGE[idx]}</span>
        <span class="kh-peg-hint">点击拨响</span>
      `;
      btn.addEventListener("click", () => {
        this.synth.pluckString(stringNum, 0, 0, 0, 0.85, false);
        btn.classList.add("ringing");
        setTimeout(() => btn.classList.remove("ringing"), 700);
      });
      buttons.push({ btn, stringNum });
      grid.appendChild(btn);
    }
    box.querySelector("#khBtnStrumOpen").addEventListener("click", () => {
      this._clearTimers();
      buttons.forEach(({ btn, stringNum }, i) => {
        this._timers.push(setTimeout(() => {
          this.synth.pluckString(stringNum, 0, 0, 0, 0.85, false);
          btn.classList.add("ringing");
          setTimeout(() => btn.classList.remove("ringing"), 600);
        }, i * 320));
      });
    });
    return box;
  }

  _buildIntervalsLab() {
    const box = document.createElement("section");
    box.className = "kh-lab-card";
    box.innerHTML = `
      <div class="kh-lab-header">
        <div>
          <h4>🎧 交互实验室：12 音程听觉色彩 &amp; 指板距离速查</h4>
          <p>点击任意音程卡片，先听单音分解、再听双音共鸣，立即记住它的情绪味道。</p>
        </div>
      </div>
      <div class="kh-interval-grid" id="khIntervalGrid"></div>
    `;
    const grid = box.querySelector("#khIntervalGrid");
    for (const iv of INTERVALS_LAB) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "kh-interval-card";
      card.innerHTML = `
        <div class="kh-iv-top">
          <span class="kh-iv-name">${iv.name}</span>
          <span class="kh-iv-en">${iv.en}</span>
        </div>
        <div class="kh-iv-meta">
          <span>${iv.semitones} 半音</span>
          <span>级数 ${iv.degree}</span>
        </div>
        <div class="kh-iv-feel">${iv.feel}</div>
        <div class="kh-iv-offset">${iv.guitarOffset}</div>
      `;
      card.addEventListener("click", () => {
        this._clearTimers();
        grid.querySelectorAll(".kh-interval-card.active").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
        const [n1, n2] = iv.demoNotes;
        const ctx = this.synth.ensureContext();
        const t = ctx.currentTime + 0.02;
        this.synth.chokeAllStrings(t, 0.015);
        this.synth.pluckString(n1.s, n1.f, 0, t, 0.78);
        this.synth.pluckString(n2.s, n2.f, 0, t + 0.34, 0.78);
        this.synth.pluckString(n1.s, n1.f, 0, t + 0.85, 0.68);
        this.synth.pluckString(n2.s, n2.f, 0, t + 0.87, 0.68);
      });
      grid.appendChild(card);
    }
    return box;
  }

  _buildDiatonicLab() {
    const box = document.createElement("section");
    box.className = "kh-lab-card";
    const keyObj = DIATONIC_KEYS.find((k) => k.key === this.diatonicKey) || DIATONIC_KEYS[1];
    const names = keyObj.useFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;

    box.innerHTML = `
      <div class="kh-lab-header">
        <div>
          <h4>实操 · 十二调顺阶和弦与常见进行</h4>
          <p>切换调性立即换算 1–7 级和弦图与 Capo 建议，点击任意卡片或下方进行直接试听。</p>
        </div>
        <div class="kh-lab-controls">
          <select id="khDiatonicKeySel" class="kh-select"></select>
          <div class="kh-seg-toggle">
            <button type="button" class="kh-seg-btn ${!this.diatonicUse7th ? "active" : ""}" data-mode="triad">三和弦</button>
            <button type="button" class="kh-seg-btn ${this.diatonicUse7th ? "active" : ""}" data-mode="seventh">七和弦 (R&amp;B)</button>
          </div>
        </div>
      </div>
      <div class="kh-capo-tip"><strong>${keyObj.key} 大调弹唱参考：</strong>${keyObj.capoTip}</div>
      <div class="kh-diatonic-row" id="khDiatonicRow"></div>
      <div class="kh-prog-section">
        <div class="kh-prog-heading">常见和弦进行试听（已换算为 ${keyObj.key} 大调）</div>
        <div class="kh-prog-list" id="khProgList"></div>
      </div>
    `;

    const sel = box.querySelector("#khDiatonicKeySel");
    for (const dk of DIATONIC_KEYS) {
      const opt = document.createElement("option");
      opt.value = dk.key;
      opt.textContent = dk.label;
      if (dk.key === keyObj.key) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.addEventListener("change", () => {
      this.diatonicKey = sel.value;
      this.render();
    });
    box.querySelectorAll(".kh-seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        this.diatonicUse7th = b.dataset.mode === "seventh";
        this.render();
      });
    });

    const row = box.querySelector("#khDiatonicRow");
    for (const deg of DIATONIC_DEGREES) {
      const pc = (keyObj.rootPc + deg.semi) % 12;
      const quality = this.diatonicUse7th ? deg.q7 : deg.qTriad;
      const symbol = `${names[pc]}${quality}`;
      const roman = this.diatonicUse7th ? deg.roman7 : deg.romanTriad;
      const voicing = buildDiatonicVoicing(pc, quality);

      const card = document.createElement("div");
      card.className = "kh-diatonic-card";
      card.dataset.degree = String(deg.degree);
      card.innerHTML = `
        <div class="kh-dia-roman">${roman}</div>
        <div class="kh-dia-symbol">${symbol}</div>
        <div class="kh-dia-svg"></div>
        <div class="kh-dia-func">${deg.func}</div>
        <div class="kh-dia-desc">${deg.desc}</div>
      `;
      card.querySelector(".kh-dia-svg").appendChild(renderChordDiagramSVG(voicing, true));
      card.addEventListener("click", () => {
        this._clearTimers();
        row.querySelectorAll(".kh-diatonic-card.playing").forEach((c) => c.classList.remove("playing"));
        card.classList.add("playing");
        this.synth.previewChord(voicing, 0);
        setTimeout(() => card.classList.remove("playing"), 850);
      });
      row.appendChild(card);
    }

    const progList = box.querySelector("#khProgList");
    for (const prog of CLASSIC_PROGRESSIONS) {
      const chordsInProg = prog.degrees.map((d) => {
        const deg = DIATONIC_DEGREES.find((x) => x.degree === d);
        const pc = (keyObj.rootPc + deg.semi) % 12;
        const q = prog.use7 ? deg.q7 : deg.qTriad;
        return { degree: d, symbol: `${names[pc]}${q}`, voicing: buildDiatonicVoicing(pc, q) };
      });
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kh-prog-btn";
      btn.innerHTML = `
        <div class="kh-prog-top">
          <span class="kh-prog-name">▶ ${prog.name}</span>
          <span class="kh-prog-chords">${chordsInProg.map((c) => c.symbol).join(" → ")}</span>
        </div>
        <div class="kh-prog-note">${prog.note}</div>
      `;
      btn.addEventListener("click", () => {
        this._clearTimers();
        progList.querySelectorAll(".kh-prog-btn.active").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        chordsInProg.forEach((ch, stepIdx) => {
          this._timers.push(setTimeout(() => {
            row.querySelectorAll(".kh-diatonic-card.playing").forEach((c) => c.classList.remove("playing"));
            const mc = row.querySelector(`.kh-diatonic-card[data-degree="${ch.degree}"]`);
            if (mc) mc.classList.add("playing");
            this.synth.previewChord(ch.voicing, 0);
            if (stepIdx === chordsInProg.length - 1) {
              this._timers.push(setTimeout(() => {
                if (mc) mc.classList.remove("playing");
                btn.classList.remove("active");
              }, 1150));
            }
          }, stepIdx * 1050));
        });
      });
      progList.appendChild(btn);
    }
    return box;
  }

  _buildScalesLab() {
    const box = document.createElement("section");
    box.className = "kh-lab-card";
    const scale = SCALES_LAB.find((s) => s.id === this.scaleId) || SCALES_LAB[0];
    const rootName = NOTE_NAMES_SHARP[this.scaleRootPc];
    const scaleNotes = scale.intervals.map((iv) => NOTE_NAMES_SHARP[(this.scaleRootPc + iv) % 12]);

    box.innerHTML = `
      <div class="kh-lab-header">
        <div>
          <h4>实操 · 十二品音阶与调式指板图</h4>
          <p>橙点 = 主音 <strong>${rootName}</strong> · 青绿点 = 调式特征音 · 象牙点 = 音阶内音（点击任意品位可单音发声）。</p>
        </div>
        <div class="kh-lab-controls">
          <select id="khScaleRootSel" class="kh-select kh-select-sm"></select>
          <select id="khScaleTypeSel" class="kh-select"></select>
          <button type="button" class="btn btn-primary btn-sm" id="khBtnPlayScale">▶ 上行试听音阶</button>
        </div>
      </div>
      <div class="kh-scale-meta">
        <span><strong>公式：</strong><code>${scale.formula}</code></span>
        <span><strong>${rootName} 组成音：</strong><code>${scaleNotes.join(" – ")}</code></span>
        <span><strong>情绪：</strong>${scale.mood}</span>
      </div>
      <div class="kh-scale-board" id="khScaleBoard"></div>
      <div class="kh-capo-tip"><strong>应用参考：</strong>${scale.chords}。${scale.tip}</div>
    `;

    const rootSel = box.querySelector("#khScaleRootSel");
    ["C", "D", "E", "F", "G", "A", "B", "Ab", "Bb"].forEach((rn) => {
      const pc = NOTE_NAMES_FLAT.includes(rn) ? NOTE_NAMES_FLAT.indexOf(rn) : NOTE_NAMES_SHARP.indexOf(rn);
      const opt = document.createElement("option");
      opt.value = String(pc);
      opt.textContent = `主音 ${rn}`;
      if (pc === this.scaleRootPc) opt.selected = true;
      rootSel.appendChild(opt);
    });
    rootSel.addEventListener("change", () => {
      this.scaleRootPc = Number(rootSel.value);
      this.render();
    });

    const typeSel = box.querySelector("#khScaleTypeSel");
    for (const sc of SCALES_LAB) {
      const opt = document.createElement("option");
      opt.value = sc.id;
      opt.textContent = sc.name;
      if (sc.id === scale.id) opt.selected = true;
      typeSel.appendChild(opt);
    }
    typeSel.addEventListener("change", () => {
      this.scaleId = typeSel.value;
      this.render();
    });

    const boardMount = box.querySelector("#khScaleBoard");
    const W = 820, H = 178, leftPad = 56, rightPad = 18, topPad = 24, bottomPad = 26, numFrets = 12;
    const fretX = (f) => leftPad + ((W - leftPad - rightPad) * f) / numFrets;
    const fretMid = (f) => (f === 0 ? leftPad - 18 : 0.5 * (fretX(f - 1) + fretX(f)));
    const stringY = (s) => topPad + ((s - 1) / 5) * (H - topPad - bottomPad);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "kh-scale-svg" });
    svg.appendChild(svgEl("rect", { x: leftPad, y: topPad - 10, width: W - leftPad - rightPad, height: H - topPad - bottomPad + 20, rx: 6, fill: "#2a1e16" }));
    svg.appendChild(svgEl("rect", { x: leftPad - 3, y: topPad - 10, width: 5, height: H - topPad - bottomPad + 20, rx: 1, fill: "#efe5d4" }));

    [1,2,3,4,5,6,7,8,9,10,11,12].forEach((f) => {
      const x = fretX(f);
      svg.appendChild(svgEl("line", { x1: x, y1: topPad - 10, x2: x, y2: H - bottomPad + 10, stroke: "#8a7a68", "stroke-width": 1.3 }));
      svg.appendChild(svgEl("text", { x: fretMid(f), y: H - 6, "text-anchor": "middle", "font-size": 10, fill: "#7a6d5f", "font-weight": 600 }, `${f}`));
      if ([3,5,7,9,12].includes(f)) {
        const mx = fretMid(f);
        if (f === 12) {
          svg.appendChild(svgEl("circle", { cx: mx, cy: topPad + 30, r: 4, fill: "rgba(247,241,230,0.22)" }));
          svg.appendChild(svgEl("circle", { cx: mx, cy: H - bottomPad - 30, r: 4, fill: "rgba(247,241,230,0.22)" }));
        } else {
          svg.appendChild(svgEl("circle", { cx: mx, cy: 0.5 * (topPad + H - bottomPad), r: 4.5, fill: "rgba(247,241,230,0.22)" }));
        }
      }
    });

    const strLetters = ["e", "B", "G", "D", "A", "E"];
    for (let s = 1; s <= 6; s++) {
      const y = stringY(s);
      svg.appendChild(svgEl("line", { x1: leftPad, y1: y, x2: W - rightPad, y2: y, stroke: s >= 4 ? "#d4aa75" : "#e6dfd5", "stroke-width": 0.9 + s * 0.25, opacity: 0.85 }));
      svg.appendChild(svgEl("text", { x: 10, y: y + 4, "font-size": 11, "font-weight": 700, fill: "#6f6153" }, strLetters[s - 1]));
    }

    const ivSet = new Set(scale.intervals);
    const hlSet = new Set(scale.highlightIntervals || []);
    for (let s = 1; s <= 6; s++) {
      const openPc = STRING_OPEN_PC[6 - s];
      const y = stringY(s);
      for (let f = 0; f <= numFrets; f++) {
        const pc = (openPc + f) % 12;
        const rel = (pc - this.scaleRootPc + 12) % 12;
        if (!ivSet.has(rel)) continue;
        const isRoot = rel === 0;
        const isHl = hlSet.has(rel);
        const cx = fretMid(f);
        const g = svgEl("g", { class: "kh-fret-dot", style: "cursor:pointer" });
        g.appendChild(svgEl("circle", {
          cx, cy: y, r: isRoot ? 9.5 : 8.5,
          fill: isRoot ? "#cf6d22" : isHl ? "#2c8a66" : "#f7f1e6",
          stroke: isRoot ? "#fde6c4" : "#3a2b20",
          "stroke-width": isRoot ? 1.8 : 1.1,
        }));
        g.appendChild(svgEl("text", { x: cx, y: y + 3.4, "text-anchor": "middle", "font-size": 8.5, "font-weight": 700, fill: isRoot || isHl ? "#fff" : "#211913" }, NOTE_NAMES_SHARP[pc]));
        g.addEventListener("click", () => this.synth.pluckString(s, f, 0, 0, 0.82));
        svg.appendChild(g);
      }
    }
    boardMount.appendChild(svg);

    box.querySelector("#khBtnPlayScale").addEventListener("click", () => {
      this._clearTimers();
      const baseMidi = 48 + this.scaleRootPc;
      [...scale.intervals, 12].forEach((iv, i) => {
        this._timers.push(setTimeout(() => this._pluckMidi(baseMidi + iv), i * 250));
      });
    });

    return box;
  }

  _buildChordGallery(chords) {
    const grid = document.createElement("div");
    grid.className = "kh-chord-grid";
    for (const ch of chords) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "kh-chord-card";
      card.innerHTML = `
        <div class="kh-cc-top">
          <span class="kh-cc-sym">${ch.symbol}</span>
          <span class="kh-cc-play">🔊 试听</span>
        </div>
        <div class="kh-cc-svg"></div>
        <div class="kh-cc-formula">${ch.formula}</div>
        <div class="kh-cc-notes">组成音：${ch.notes}</div>
        <div class="kh-cc-desc">${ch.desc}</div>
      `;
      card.querySelector(".kh-cc-svg").appendChild(renderChordDiagramSVG(ch.voicing, false));
      card.addEventListener("click", () => {
        grid.querySelectorAll(".kh-chord-card.playing").forEach((c) => c.classList.remove("playing"));
        card.classList.add("playing");
        this.synth.previewChord(ch.voicing, 0);
        setTimeout(() => card.classList.remove("playing"), 900);
      });
      grid.appendChild(card);
    }
    return grid;
  }

  _buildDemoSnippets(snippets) {
    const list = document.createElement("div");
    list.className = "kh-snippet-list";
    for (const sn of snippets) {
      const card = document.createElement("div");
      card.className = "kh-snippet-card";
      card.innerHTML = `
        <div class="kh-sn-info">
          <div class="kh-sn-title">${sn.title} <span class="kh-sn-bpm">${sn.bpm} BPM</span></div>
          <div class="kh-sn-desc">${sn.desc}</div>
        </div>
        <button type="button" class="btn btn-primary btn-sm">▶ 试听示范</button>
      `;
      const btn = card.querySelector("button");
      btn.addEventListener("click", () => {
        this._clearTimers();
        const secPerBeat = 60 / (sn.bpm || 84);
        btn.textContent = "🔊 播放中...";
        btn.disabled = true;
        const maxBeat = Math.max(...sn.events.map((e) => e.beat));
        sn.events.forEach((ev) => {
          this._timers.push(setTimeout(() => {
            this.synth.playTabEvent(
              { event_type: ev.type, technique: ev.technique, notes: ev.notes, accent: 0.9 },
              0, 0, 0.92
            );
          }, ev.beat * secPerBeat * 1000));
        });
        this._timers.push(setTimeout(() => {
          btn.textContent = "▶ 试听示范";
          btn.disabled = false;
        }, (maxBeat + 1.2) * secPerBeat * 1000));
      });
      list.appendChild(card);
    }
    return list;
  }
}
