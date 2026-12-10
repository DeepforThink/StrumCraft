/**
 * Live 6-String Kinetic Rosewood Acoustic Guitar Fretboard Stage
 * (Acoustic guitar counterpart to a pinned kinetic piano roll):
 *  - Physical SVG string vibration + directional pick-sweep shimmer on strums
 *  - Expanding luminous brass ripple rings + floating note-name / technique badges
 *  - 1-beat-ahead Next-Chord preview badge + ghost fret indicators
 *  - Live rhythmic beat pulse dots synchronized to playback
 *  - Interactive click-to-pluck directly on any string & fret
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const STRING_NAMES = ["e", "B", "G", "D", "A", "E"]; // top (1st) -> bottom (6th)
const STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64]; // string 6 (E2) -> string 1 (E4)
const NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
const NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLAT_KEYS = new Set(["F", "Bb", "Eb", "Ab", "Db", "Gb", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm"]);
const INLAY_FRETS = [3, 5, 7, 9, 12, 15];
const NUM_FRETS = 15;

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = String(text);
  return node;
}

const ACTION_LABELS = {
  strum_down: { icon: "↓", text: "下扫", cls: "act-down" },
  strum_up: { icon: "↑", text: "上扫", cls: "act-up" },
  mute: { icon: "×", text: "切音", cls: "act-mute" },
  arpeggio: { icon: "↕", text: "琶音", cls: "act-arp" },
  pluck: { icon: "♪", text: "拨弦", cls: "act-pluck" },
};

const TECH_SHORT = {
  hammer: "H",
  pull: "P",
  slide: "S",
  slap: "✕",
};

export class LiveFretboardView {
  constructor(mountEl, onPluck = null) {
    this.mountEl = mountEl;
    this.onPluck = typeof onPluck === "function" ? onPluck : null;
    this.capo = 0;
    this.useFlats = false;
    this.currentSymbol = "—";
    this.currentVoicing = null;
    this.nextSymbol = "";
    this.lastGhostKey = "";
    this.lastEventKey = "";
    this.lastBeatIdx = -1;
    this.beatsPerMeasure = 4;
    this._vibeTimers = new Map();

    this.svg = null;
    this.layerCapo = null;
    this.layerGhost = null;
    this.layerVoicing = null;
    this.layerVibe = null;
    this.layerActive = null;
    this.layerHit = null;
    this.stringLines = [];
    this.chordLabelEl = null;
    this.nextChordEl = null;
    this.actionBadgeEl = null;
    this.barInfoEl = null;
    this.beatDotsWrap = null;

    this._layout = {
      W: 1120,
      H: 142,
      leftPad: 46,
      rightPad: 18,
      topPad: 22,
      bottomPad: 22,
    };

    if (this.mountEl) {
      this._buildDOM();
    }
  }

  _fretX(fretNum) {
    const { W, leftPad, rightPad } = this._layout;
    const usable = W - leftPad - rightPad;
    const ratio = (1 - Math.pow(0.954, fretNum)) / (1 - Math.pow(0.954, NUM_FRETS));
    return leftPad + ratio * usable;
  }

  _fretMidX(fretNum) {
    if (fretNum <= 0) return this._layout.leftPad - 13;
    return 0.5 * (this._fretX(fretNum - 1) + this._fretX(fretNum));
  }

  _stringY(stringNum) {
    // stringNum: 1 (high e, top) -> 6 (low E, bottom)
    const { H, topPad, bottomPad } = this._layout;
    const usable = H - topPad - bottomPad;
    return topPad + ((stringNum - 1) / 5) * usable;
  }

  _noteName(stringNum, absFret) {
    const midi = STANDARD_TUNING_MIDI[6 - stringNum] + absFret;
    const names = this.useFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
    return names[((midi % 12) + 12) % 12];
  }

  _buildDOM() {
    this.mountEl.innerHTML = `
      <div class="fb-hud">
        <div class="fb-hud-left">
          <span class="fb-hud-label">当前和弦</span>
          <div class="fb-chord-name" id="fbChordName">—</div>
          <div class="fb-next-chord hidden" id="fbNextChord" title="下一和弦预告"></div>
          <span class="fb-hud-sep"></span>
          <div class="fb-beat-dots" id="fbBeatDots" aria-hidden="true"></div>
          <div class="fb-action-pill" id="fbActionBadge">就绪 · 点指板可试音</div>
        </div>
        <div class="fb-bar-info" id="fbBarInfo">第 1 小节 · 实时同步指板</div>
      </div>
      <div class="fb-neck-wrap" id="fbNeckWrap"></div>
    `;

    this.chordLabelEl = this.mountEl.querySelector("#fbChordName");
    this.nextChordEl = this.mountEl.querySelector("#fbNextChord");
    this.actionBadgeEl = this.mountEl.querySelector("#fbActionBadge");
    this.barInfoEl = this.mountEl.querySelector("#fbBarInfo");
    this.beatDotsWrap = this.mountEl.querySelector("#fbBeatDots");
    this._renderBeatDots(4);

    const neckWrap = this.mountEl.querySelector("#fbNeckWrap");
    const { W, H, leftPad, topPad, bottomPad } = this._layout;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "fb-svg" });

    // Defs: Rich Rosewood Woodgrain, Metallic Fret Wire, Soft Active Glow
    const defs = el("defs");

    const woodGrad = el("linearGradient", { id: "fbWoodGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    woodGrad.appendChild(el("stop", { offset: "0%", "stop-color": "#3c2a1f" }));
    woodGrad.appendChild(el("stop", { offset: "28%", "stop-color": "#2f2118" }));
    woodGrad.appendChild(el("stop", { offset: "65%", "stop-color": "#261a13" }));
    woodGrad.appendChild(el("stop", { offset: "100%", "stop-color": "#1c130e" }));
    defs.appendChild(woodGrad);

    const sheenGrad = el("linearGradient", { id: "fbWoodSheen", x1: "0", y1: "0", x2: "1", y2: "0" });
    sheenGrad.appendChild(el("stop", { offset: "0%", "stop-color": "#ffffff", "stop-opacity": "0.06" }));
    sheenGrad.appendChild(el("stop", { offset: "45%", "stop-color": "#f3cfa0", "stop-opacity": "0.02" }));
    sheenGrad.appendChild(el("stop", { offset: "100%", "stop-color": "#000000", "stop-opacity": "0.14" }));
    defs.appendChild(sheenGrad);

    const capoGrad = el("linearGradient", { id: "fbCapoGrad", x1: "0", y1: "0", x2: "1", y2: "0" });
    capoGrad.appendChild(el("stop", { offset: "0%", "stop-color": "#c97a2c" }));
    capoGrad.appendChild(el("stop", { offset: "50%", "stop-color": "#f3bc6c" }));
    capoGrad.appendChild(el("stop", { offset: "100%", "stop-color": "#b56920" }));
    defs.appendChild(capoGrad);

    const glowFilter = el("filter", { id: "fbGlow", x: "-40%", y: "-40%", width: "180%", height: "180%" });
    glowFilter.appendChild(el("feGaussianBlur", { stdDeviation: "2.6", result: "blur" }));
    const merge = el("feMerge");
    merge.appendChild(el("feMergeNode", { in: "blur" }));
    merge.appendChild(el("feMergeNode", { in: "SourceGraphic" }));
    glowFilter.appendChild(merge);
    defs.appendChild(glowFilter);

    svg.appendChild(defs);

    // Fretboard rosewood body + subtle satin sheen
    const boardTop = topPad - 8;
    const boardH = H - topPad - bottomPad + 16;
    svg.appendChild(
      el("rect", {
        x: leftPad,
        y: boardTop,
        width: W - leftPad - 12,
        height: boardH,
        rx: 5,
        fill: "url(#fbWoodGrad)",
        stroke: "rgba(242, 219, 189, 0.2)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      el("rect", {
        x: leftPad,
        y: boardTop,
        width: W - leftPad - 12,
        height: boardH,
        rx: 5,
        fill: "url(#fbWoodSheen)",
        "pointer-events": "none",
      })
    );

    // Ivory bone nut at fret 0
    svg.appendChild(
      el("rect", {
        x: leftPad - 3.5,
        y: boardTop,
        width: 6,
        height: boardH,
        rx: 1.5,
        fill: "#f4ead7",
        stroke: "rgba(60,40,24,0.4)",
        "stroke-width": 0.6,
      })
    );

    // Fret wires + pearloid inlay dots + fret numbers
    for (let f = 1; f <= NUM_FRETS; f++) {
      const fx = this._fretX(f);
      svg.appendChild(
        el("line", {
          x1: fx,
          y1: boardTop + 1,
          x2: fx,
          y2: boardTop + boardH - 1,
          stroke: "#d3c6b2",
          "stroke-width": 1.35,
          opacity: 0.62,
        })
      );

      if (INLAY_FRETS.includes(f)) {
        const mx = this._fretMidX(f);
        if (f === 12) {
          svg.appendChild(el("circle", { cx: mx, cy: boardTop + boardH * 0.3, r: 3.2, fill: "#efe5d1", opacity: 0.44 }));
          svg.appendChild(el("circle", { cx: mx, cy: boardTop + boardH * 0.7, r: 3.2, fill: "#efe5d1", opacity: 0.44 }));
        } else {
          svg.appendChild(el("circle", { cx: mx, cy: boardTop + boardH * 0.5, r: 3.5, fill: "#efe5d1", opacity: 0.44 }));
        }
        svg.appendChild(
          el(
            "text",
            {
              x: mx,
              y: H - 3,
              "font-size": 9.5,
              "font-weight": 700,
              "text-anchor": "middle",
              fill: "#bcae9c",
              "font-family": "ui-monospace, Menlo, monospace",
            },
            String(f)
          )
        );
      }
    }

    // 6 Strings (1=high e on top -> 6=low E on bottom) + open string labels
    this.stringLines = [];
    for (let s = 1; s <= 6; s++) {
      const y = this._stringY(s);
      svg.appendChild(
        el(
          "text",
          {
            x: 11,
            y: y + 3.5,
            "font-size": 10,
            "font-weight": 700,
            "text-anchor": "middle",
            fill: "#c5b5a2",
            "font-family": "ui-monospace, Menlo, monospace",
          },
          STRING_NAMES[s - 1]
        )
      );
      const line = el("line", {
        x1: leftPad - 2,
        y1: y,
        x2: W - 12,
        y2: y,
        stroke: s >= 4 ? "#d9a66c" : "#dcd8d0",
        "stroke-width": 0.85 + (s - 1) * 0.3,
        opacity: 0.76,
        class: "fb-string-line",
      });
      svg.appendChild(line);
      this.stringLines.push(line);
    }

    // Dynamic layers: Capo -> Next-Chord Ghost -> Current Voicing -> Vibrating Strings -> Active Hit Ripples -> Interactive Click Grid
    this.layerCapo = el("g", { class: "fb-layer-capo" });
    this.layerGhost = el("g", { class: "fb-layer-ghost" });
    this.layerVoicing = el("g", { class: "fb-layer-voicing" });
    this.layerVibe = el("g", { class: "fb-layer-vibe" });
    this.layerActive = el("g", { class: "fb-layer-active" });
    this.layerHit = el("g", { class: "fb-layer-hit" });

    svg.appendChild(this.layerCapo);
    svg.appendChild(this.layerGhost);
    svg.appendChild(this.layerVoicing);
    svg.appendChild(this.layerVibe);
    svg.appendChild(this.layerActive);
    svg.appendChild(this.layerHit);

    this._buildInteractiveHitGrid();

    this.svg = svg;
    neckWrap.appendChild(svg);
  }

  _buildInteractiveHitGrid() {
    if (!this.layerHit) return;
    this.layerHit.innerHTML = "";
    const rowH = (this._layout.H - this._layout.topPad - this._layout.bottomPad) / 5;
    for (let s = 1; s <= 6; s++) {
      const y = this._stringY(s) - rowH * 0.48;
      // Fret 0 (open string zone) + Frets 1..NUM_FRETS
      for (let f = 0; f <= NUM_FRETS; f++) {
        const x1 = f === 0 ? this._layout.leftPad - 24 : this._fretX(f - 1);
        const x2 = f === 0 ? this._layout.leftPad - 2 : this._fretX(f);
        const cell = el("rect", {
          x: x1,
          y,
          width: Math.max(12, x2 - x1),
          height: rowH * 0.96,
          rx: 3,
          fill: "transparent",
          class: "fb-hit-cell",
        });
        cell.addEventListener("click", (e) => {
          e.stopPropagation();
          this._handleInteractivePluck(s, f);
        });
        this.layerHit.appendChild(cell);
      }
    }
  }

  _handleInteractivePluck(stringNum, absFret) {
    const effectiveAbs = absFret === 0 ? this.capo : Math.max(this.capo, absFret);
    const relFret = Math.max(0, effectiveAbs - this.capo);
    if (this.onPluck) {
      this.onPluck(stringNum, relFret, effectiveAbs);
    }
    const noteLbl = this._noteName(stringNum, effectiveAbs);
    if (this.layerActive) this.layerActive.innerHTML = "";
    this._triggerStringVibe(stringNum, effectiveAbs, false, 0);
    this._spawnHitRipple(stringNum, effectiveAbs, false, noteLbl, 0);
    if (this.actionBadgeEl) {
      this.actionBadgeEl.className = "fb-action-pill act-pluck";
      this.actionBadgeEl.textContent = `♪ ${STRING_NAMES[stringNum - 1]}弦 ${effectiveAbs}品 (${noteLbl})`;
    }
  }

  _renderBeatDots(beats = 4) {
    if (!this.beatDotsWrap) return;
    this.beatsPerMeasure = beats;
    this.beatDotsWrap.innerHTML = "";
    for (let i = 0; i < beats; i++) {
      const dot = document.createElement("span");
      dot.className = `fb-beat-dot${i === 0 ? " is-downbeat" : ""}`;
      dot.dataset.beat = String(i);
      this.beatDotsWrap.appendChild(dot);
    }
  }

  _updateBeatPulse(beatOffset, beatsPerMeasure = 4) {
    if (!this.beatDotsWrap) return;
    if (beatsPerMeasure !== this.beatsPerMeasure) {
      this._renderBeatDots(beatsPerMeasure);
    }
    const beatIdx = Math.max(0, Math.min(beatsPerMeasure - 1, Math.floor(beatOffset + 0.06)));
    if (beatIdx === this.lastBeatIdx) return;
    this.lastBeatIdx = beatIdx;
    this.beatDotsWrap.querySelectorAll(".fb-beat-dot").forEach((dot, idx) => {
      dot.classList.toggle("active", idx === beatIdx);
    });
  }

  setCapo(capo = 0, playKey = "") {
    this.capo = Math.max(0, Math.min(9, Number(capo) || 0));
    if (playKey) {
      this.useFlats = FLAT_KEYS.has(playKey);
    }
    if (!this.layerCapo) return;
    this.layerCapo.innerHTML = "";
    if (this.capo <= 0) return;

    const { H, topPad, bottomPad } = this._layout;
    const cx = this._fretMidX(this.capo);
    const boardTop = topPad - 10;
    const boardH = H - topPad - bottomPad + 20;

    this.layerCapo.appendChild(
      el("rect", {
        x: cx - 5,
        y: boardTop,
        width: 10,
        height: boardH,
        rx: 4,
        fill: "url(#fbCapoGrad)",
        stroke: "#fff3db",
        "stroke-width": 1.0,
        opacity: 0.94,
      })
    );
    this.layerCapo.appendChild(
      el(
        "text",
        {
          x: cx,
          y: 10,
          "font-size": 8.5,
          "font-weight": 800,
          "text-anchor": "middle",
          fill: "#f0ae60",
          "letter-spacing": "0.04em",
        },
        `CAPO ${this.capo}`
      )
    );
  }

  showVoicing(symbol, voicing, barText = "") {
    if (!this.layerVoicing) return;
    this.currentSymbol = symbol || "—";
    this.currentVoicing = voicing || null;

    if (this.chordLabelEl) {
      this.chordLabelEl.textContent = symbol && symbol !== "N" ? symbol : "休止";
    }
    if (barText && this.barInfoEl) {
      this.barInfoEl.textContent = barText;
    }

    this.layerVoicing.innerHTML = "";
    if (!voicing || !voicing.frets || symbol === "N") return;

    const frets = voicing.frets; // [6th..1st]
    const fingers = voicing.fingers || [0, 0, 0, 0, 0, 0];

    // Optional Barre indicator
    if (voicing.barre) {
      const absFret = this.capo + voicing.barre.fret;
      if (absFret >= 1 && absFret <= NUM_FRETS) {
        const x = this._fretMidX(absFret);
        const yTop = this._stringY(voicing.barre.to_string);
        const yBot = this._stringY(voicing.barre.from_string);
        this.layerVoicing.appendChild(
          el("rect", {
            x: x - 6.5,
            y: Math.min(yTop, yBot) - 6.5,
            width: 13,
            height: Math.abs(yBot - yTop) + 13,
            rx: 6.5,
            fill: "rgba(228, 155, 72, 0.28)",
            stroke: "#e49b48",
            "stroke-width": 1.3,
          })
        );
      }
    }

    for (let idx = 0; idx < 6; idx++) {
      const stringNum = 6 - idx;
      const relFret = frets[idx];
      const y = this._stringY(stringNum);
      const nutX = this.capo > 0 ? this._fretMidX(this.capo) : this._layout.leftPad - 13;

      if (relFret < 0) {
        this.layerVoicing.appendChild(
          el(
            "text",
            {
              x: this._layout.leftPad - 13,
              y: y + 3.5,
              "font-size": 10,
              "font-weight": 800,
              "text-anchor": "middle",
              fill: "#9c8b78",
            },
            "×"
          )
        );
      } else if (relFret === 0) {
        this.layerVoicing.appendChild(
          el("circle", {
            cx: nutX,
            cy: y,
            r: 4.0,
            fill: "#251c16",
            stroke: "#f0ae60",
            "stroke-width": 1.5,
          })
        );
      } else {
        const absFret = this.capo + relFret;
        if (absFret > NUM_FRETS) continue;
        const cx = this._fretMidX(absFret);
        this.layerVoicing.appendChild(
          el("circle", {
            cx,
            cy: y,
            r: 6.4,
            fill: "#c9661d",
            stroke: "#fff4e2",
            "stroke-width": 1.25,
          })
        );
        const fing = fingers[idx];
        if (fing > 0) {
          this.layerVoicing.appendChild(
            el(
              "text",
              {
                x: cx,
                y: y + 3.0,
                "font-size": 8.5,
                "font-weight": 800,
                "text-anchor": "middle",
                fill: "#fffdf9",
              },
              String(fing)
            )
          );
        }
      }
    }
  }

  _renderNextChordGhost(nextSym, voicing, showOnNeck) {
    const key = `${nextSym || ""}:${showOnNeck ? 1 : 0}`;
    if (key === this.lastGhostKey) return;
    this.lastGhostKey = key;

    if (this.nextChordEl) {
      if (nextSym && nextSym !== "N" && nextSym !== this.currentSymbol) {
        this.nextChordEl.textContent = `→ ${nextSym}`;
        this.nextChordEl.classList.remove("hidden");
        this.nextChordEl.classList.toggle("is-imminent", Boolean(showOnNeck));
      } else {
        this.nextChordEl.classList.add("hidden");
      }
    }

    if (!this.layerGhost) return;
    this.layerGhost.innerHTML = "";
    if (!showOnNeck || !voicing || !voicing.frets || !nextSym || nextSym === "N") return;

    for (let idx = 0; idx < 6; idx++) {
      const relFret = voicing.frets[idx];
      if (relFret <= 0) continue;
      const absFret = this.capo + relFret;
      if (absFret > NUM_FRETS) continue;
      const cx = this._fretMidX(absFret);
      const cy = this._stringY(6 - idx);
      this.layerGhost.appendChild(
        el("circle", {
          cx,
          cy,
          r: 6.8,
          fill: "rgba(94, 234, 212, 0.12)",
          stroke: "#6ee7b7",
          "stroke-width": 1.3,
          "stroke-dasharray": "2.6 2.2",
          opacity: 0.85,
          class: "fb-ghost-dot",
        })
      );
    }
  }

  _findUpcomingChord(spec, measureIdx, beatOffset, currentSym) {
    const measures = spec.measures || [];
    const beatsPerBar = spec.meta?.beats_per_measure || 4;
    const curr = measures[measureIdx];
    if (curr) {
      for (const c of curr.play_chords || []) {
        if (c.beat_offset > beatOffset + 0.08 && c.symbol && c.symbol !== "N" && c.symbol !== currentSym) {
          return { symbol: c.symbol, beatsUntil: c.beat_offset - beatOffset };
        }
      }
    }
    let accBeats = Math.max(0, beatsPerBar - beatOffset);
    for (let i = measureIdx + 1; i < Math.min(measures.length, measureIdx + 3); i++) {
      const m = measures[i];
      for (const c of m.play_chords || []) {
        if (c.symbol && c.symbol !== "N" && c.symbol !== currentSym) {
          return { symbol: c.symbol, beatsUntil: accBeats + (c.beat_offset || 0) };
        }
      }
      accBeats += beatsPerBar;
    }
    return null;
  }

  /**
   * Physical vibrating string path from fretted point (or nut/capo) to bridge edge.
   */
  _triggerStringVibe(stringNum, absFret, isMute = false, delayMs = 0) {
    if (!this.layerVibe) return;
    const { W, leftPad } = this._layout;
    const y = this._stringY(stringNum);
    const startX = absFret <= 0 ? leftPad - 2 : this._fretX(Math.min(NUM_FRETS, absFret));
    const endX = W - 12;
    const midX = 0.5 * (startX + endX);
    const amp = isMute ? 1.6 : Math.max(2.2, 4.4 - (stringNum - 1) * 0.25);

    const existingTimer = this._vibeTimers.get(stringNum);
    if (existingTimer) clearTimeout(existingTimer);

    const spawn = () => {
      const old = this.layerVibe.querySelector(`[data-vibe-str="${stringNum}"]`);
      if (old) old.remove();

      const strokeCol = isMute ? "#f87171" : stringNum >= 4 ? "#f7c26b" : "#fef08a";
      const g = el("g", { "data-vibe-str": String(stringNum), class: "fb-vibe-group" });
      // Upper and lower vibration envelope arcs
      const pathUp = el("path", {
        d: `M ${startX} ${y} Q ${midX} ${y - amp} ${endX} ${y}`,
        fill: "none",
        stroke: strokeCol,
        "stroke-width": 1.5 + (stringNum - 1) * 0.22,
        opacity: 0.92,
        filter: "url(#fbGlow)",
        class: "fb-vibe-wave-a",
      });
      const pathDn = el("path", {
        d: `M ${startX} ${y} Q ${midX} ${y + amp} ${endX} ${y}`,
        fill: "none",
        stroke: strokeCol,
        "stroke-width": 1.1 + (stringNum - 1) * 0.16,
        opacity: 0.65,
        class: "fb-vibe-wave-b",
      });
      g.appendChild(pathUp);
      g.appendChild(pathDn);
      this.layerVibe.appendChild(g);

      const line = this.stringLines[stringNum - 1];
      if (line) {
        line.setAttribute("stroke", strokeCol);
        line.setAttribute("opacity", "1");
      }

      const tid = setTimeout(() => {
        g.remove();
        if (line) {
          line.setAttribute("stroke", stringNum >= 4 ? "#d9a66c" : "#dcd8d0");
          line.setAttribute("opacity", "0.76");
        }
      }, isMute ? 220 : 420);
      this._vibeTimers.set(stringNum, tid);
    };

    if (delayMs > 0) {
      const preTid = setTimeout(spawn, delayMs);
      this._vibeTimers.set(stringNum, preTid);
    } else {
      spawn();
    }
  }

  _spawnHitRipple(stringNum, absFret, isMute, badgeText, delayMs = 0) {
    if (!this.layerActive) return;
    const cx = absFret <= 0 ? this._layout.leftPad - 13 : this._fretMidX(Math.min(NUM_FRETS, absFret));
    const cy = this._stringY(stringNum);
    const strokeCol = isMute ? "#f87171" : "#fbbf24";
    const fillCol = isMute ? "#ef4444" : "#fef08a";

    const g = el("g", {
      class: "fb-hit-burst",
      style: delayMs > 0 ? `animation-delay:${delayMs}ms` : "",
    });

    // Expanding luminous ripple ring
    g.appendChild(
      el("circle", {
        cx,
        cy,
        r: 9,
        fill: "none",
        stroke: strokeCol,
        "stroke-width": 2.2,
        class: "fb-ripple-ring",
        style: `transform-origin:${cx}px ${cy}px;${delayMs > 0 ? `animation-delay:${delayMs}ms;` : ""}`,
      })
    );

    // Core glowing hit dot
    g.appendChild(
      el("circle", {
        cx,
        cy,
        r: 5.2,
        fill: fillCol,
        filter: "url(#fbGlow)",
      })
    );

    // Floating note / technique label pill
    if (badgeText) {
      const pillW = Math.max(18, badgeText.length * 6.5 + 8);
      const pillY = Math.max(8, cy - 17);
      g.appendChild(
        el("rect", {
          x: cx - pillW / 2,
          y: pillY - 7,
          width: pillW,
          height: 13,
          rx: 6.5,
          fill: isMute ? "rgba(185, 28, 28, 0.92)" : "rgba(28, 19, 12, 0.92)",
          stroke: strokeCol,
          "stroke-width": 0.9,
        })
      );
      g.appendChild(
        el(
          "text",
          {
            x: cx,
            y: pillY + 2.5,
            "font-size": 8.5,
            "font-weight": 800,
            "text-anchor": "middle",
            fill: isMute ? "#fecaca" : "#fef3c7",
            "font-family": "ui-monospace, Menlo, monospace",
          },
          badgeText
        )
      );
    }

    this.layerActive.appendChild(g);
  }

  _spawnStrumSweep(direction) {
    if (!this.layerActive) return;
    const x = this._layout.W - 22;
    const y1 = direction === "up" ? this._stringY(6) + 6 : this._stringY(1) - 6;
    const y2 = direction === "up" ? this._stringY(1) - 6 : this._stringY(6) + 6;
    this.layerActive.appendChild(
      el("line", {
        x1: x,
        y1,
        x2: x,
        y2,
        stroke: direction === "up" ? "#6ee7b7" : "#f6c478",
        "stroke-width": 3,
        "stroke-linecap": "round",
        class: "fb-strum-sweep",
        filter: "url(#fbGlow)",
      })
    );
  }

  /**
   * Highlight currently struck strings/frets, string vibrations, beat pulse & next-chord anticipation at 60fps.
   */
  updatePlayback(spec, measureIdx, beatOffset) {
    if (!spec || !this.layerActive) return;
    const m = spec.measures?.[measureIdx];
    if (!m) return;

    // 1. Rhythmic Beat LED Pulse
    this._updateBeatPulse(beatOffset, spec.meta?.beats_per_measure || 4);

    // 2. Active Chord Voicing + Next-Chord Anticipation
    let chordSym = m.play_chords?.[0]?.symbol || "N";
    for (const c of m.play_chords || []) {
      if (c.beat_offset <= beatOffset + 0.05) chordSym = c.symbol;
    }
    const barText = `第 ${m.index + 1} 小节 · ${m.section_label_zh || ""}${m.pattern_name ? ` · ${m.pattern_name}` : ""}`;
    if (chordSym !== this.currentSymbol || this.barInfoEl?.textContent !== barText) {
      this.showVoicing(chordSym, spec.chord_diagrams?.[chordSym] || null, barText);
    }

    const upcoming = this._findUpcomingChord(spec, measureIdx, beatOffset, chordSym);
    this._renderNextChordGhost(
      upcoming?.symbol || "",
      upcoming ? spec.chord_diagrams?.[upcoming.symbol] : null,
      Boolean(upcoming && upcoming.beatsUntil <= 1.25)
    );

    // 3. Find Active TabEvent
    let activeEv = null;
    for (const ev of m.events || []) {
      const start = ev.beat_offset;
      const end = start + Math.max(0.22, ev.duration_beats || 0.25);
      if (beatOffset >= start - 0.04 && beatOffset < end) {
        activeEv = ev;
        break;
      }
    }

    const evKey = activeEv ? `${measureIdx}:${activeEv.beat_offset}:${activeEv.event_type}` : `${measureIdx}:none`;
    if (evKey === this.lastEventKey) return;
    this.lastEventKey = evKey;

    this.layerActive.innerHTML = "";

    if (!activeEv || activeEv.event_type === "rest") {
      if (this.actionBadgeEl) {
        this.actionBadgeEl.className = "fb-action-pill";
        this.actionBadgeEl.textContent = "延音 / 休止";
      }
      return;
    }

    const isMute = activeEv.event_type === "mute";
    const meta =
      isMute && activeEv.technique === "slap"
        ? { icon: "✕", text: "拍弦", cls: "act-mute" }
        : ACTION_LABELS[activeEv.event_type] || ACTION_LABELS.pluck;
    if (this.actionBadgeEl) {
      this.actionBadgeEl.className = `fb-action-pill ${meta.cls}`;
      this.actionBadgeEl.textContent = `${meta.icon} ${meta.text}`;
    }

    const notes = [...(activeEv.notes || [])];
    const isDownStrum = activeEv.event_type === "strum_down";
    const isUpStrum = activeEv.event_type === "strum_up";
    if (isDownStrum) {
      notes.sort((a, b) => b.string - a.string); // 6 -> 1
      this._spawnStrumSweep("down");
    } else if (isUpStrum) {
      notes.sort((a, b) => a.string - b.string); // 1 -> 6
      this._spawnStrumSweep("up");
    }

    const showNoteLabels = notes.length <= 3; // Avoid overlapping labels on 6-string full strums
    notes.forEach((n, idx) => {
      const s = n.string;
      const absFret = n.fret === 0 ? this.capo : this.capo + n.fret;
      const delayMs = isDownStrum || isUpStrum ? idx * 14 : 0;
      this._triggerStringVibe(s, absFret, isMute, delayMs);

      let badge = "";
      if (isMute && activeEv.technique === "slap" && idx === 0) {
        badge = "✕";
      } else if (n.technique && TECH_SHORT[n.technique]) {
        badge = TECH_SHORT[n.technique];
      } else if (showNoteLabels && !isMute) {
        badge = this._noteName(s, absFret);
      }
      this._spawnHitRipple(s, absFret, isMute, badge, delayMs);
    });
  }

  clearActive() {
    this.lastEventKey = "";
    this.lastBeatIdx = -1;
    this.lastGhostKey = "";
    this._vibeTimers.forEach((t) => clearTimeout(t));
    this._vibeTimers.clear();
    if (this.layerActive) this.layerActive.innerHTML = "";
    if (this.layerVibe) this.layerVibe.innerHTML = "";
    if (this.layerGhost) this.layerGhost.innerHTML = "";
    if (this.nextChordEl) this.nextChordEl.classList.add("hidden");
    this.beatDotsWrap?.querySelectorAll(".fb-beat-dot").forEach((d) => d.classList.remove("active"));
    this.stringLines.forEach((line, i) => {
      line.setAttribute("stroke", i + 1 >= 4 ? "#d9a66c" : "#dcd8d0");
      line.setAttribute("opacity", "0.76");
    });
    if (this.actionBadgeEl) {
      this.actionBadgeEl.className = "fb-action-pill";
      this.actionBadgeEl.textContent = "就绪 · 点指板可试音";
    }
  }
}
