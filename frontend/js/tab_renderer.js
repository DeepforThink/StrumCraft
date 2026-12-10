/**
 * Traditional Chinese Acoustic Guitar Sing-Along Sheet Renderer (对照《爱在》传统弹唱谱排版):
 *   - Inline mini 6-string chord diagrams directly above each chord change
 *   - Continuous 6-string TAB staff with traditional '×' pluck marks / fret numbers,
 *     vertical strum arrows, rhythmic stems & 8th-note beams (连音横梁)
 *   - Beat-aligned Vocal Jianpu (简谱: 1-7, octave dots, 8th underlines, rests)
 *   - Beat-aligned Chinese lyrics underneath
 *   - 60fps glowing red playhead dot + active note/jianpu/lyric highlighting
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = String(text);
  return node;
}

/**
 * Render a 6-string guitar chord box SVG.
 * compact=true produces the classic compact inline chord box sitting above each measure.
 */
export function renderChordDiagramSVG(voicing, compact = false) {
  const W = compact ? 52 : 76;
  const H = compact ? 52 : 84;
  const left = compact ? 11 : 16;
  const top = compact ? 11 : 16;
  const gridW = compact ? 34 : 50;
  const gridH = compact ? 34 : 54;
  const numFrets = 4;
  const strGap = gridW / 5;
  const fretGap = gridH / numFrets;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
  const baseFret = voicing.base_fret || 1;

  if (baseFret === 1) {
    svg.appendChild(
      el("rect", {
        x: left - 0.5,
        y: top - 1.5,
        width: gridW + 1,
        height: compact ? 2.6 : 3.5,
        fill: "#111827",
      })
    );
  } else {
    svg.appendChild(
      el(
        "text",
        {
          x: left - 3,
          y: top + fretGap * 0.72,
          "font-size": compact ? 7.5 : 9,
          "font-weight": 700,
          "text-anchor": "end",
          fill: "#475569",
        },
        `${baseFret}`
      )
    );
  }

  for (let f = 0; f <= numFrets; f++) {
    const y = top + f * fretGap;
    svg.appendChild(
      el("line", {
        x1: left,
        y1: y,
        x2: left + gridW,
        y2: y,
        stroke: "#64748b",
        "stroke-width": f === 0 ? 1.0 : 0.75,
      })
    );
  }

  for (let s = 0; s < 6; s++) {
    const x = left + s * strGap;
    svg.appendChild(
      el("line", {
        x1: x,
        y1: top,
        x2: x,
        y2: top + gridH,
        stroke: "#334155",
        "stroke-width": compact ? 0.95 - s * 0.06 : 1.3 - s * 0.1,
      })
    );
  }

  if (voicing.barre) {
    const relFret = voicing.barre.fret - baseFret + 1;
    if (relFret >= 1 && relFret <= numFrets) {
      const fromIdx = 6 - voicing.barre.from_string;
      const toIdx = 6 - voicing.barre.to_string;
      const x1 = left + Math.min(fromIdx, toIdx) * strGap;
      const x2 = left + Math.max(fromIdx, toIdx) * strGap;
      const cy = top + (relFret - 0.5) * fretGap;
      const bh = compact ? 6.2 : 9;
      svg.appendChild(
        el("rect", {
          x: x1 - bh / 2,
          y: cy - bh / 2,
          width: x2 - x1 + bh,
          height: bh,
          rx: bh / 2,
          fill: "#111827",
        })
      );
    }
  }

  const frets = voicing.frets || [-1, -1, -1, -1, -1, -1];
  const fingers = voicing.fingers || [0, 0, 0, 0, 0, 0];

  for (let idx = 0; idx < 6; idx++) {
    const f = frets[idx];
    const x = left + idx * strGap;
    if (f < 0) {
      svg.appendChild(
        el(
          "text",
          {
            x,
            y: top - 3.2,
            "font-size": compact ? 7.2 : 9,
            "text-anchor": "middle",
            fill: "#64748b",
            "font-weight": 700,
          },
          "×"
        )
      );
    } else if (f === 0) {
      svg.appendChild(
        el("circle", {
          cx: x,
          cy: top - (compact ? 5.2 : 7.5),
          r: compact ? 2.1 : 3.1,
          fill: "none",
          stroke: "#111827",
          "stroke-width": compact ? 1.0 : 1.3,
        })
      );
    } else {
      const rel = f - baseFret + 1;
      if (rel >= 1 && rel <= numFrets) {
        const cy = top + (rel - 0.5) * fretGap;
        svg.appendChild(
          el("circle", {
            cx: x,
            cy,
            r: compact ? 3.2 : 4.7,
            fill: "#111827",
          })
        );
        if (!compact && fingers[idx] > 0) {
          svg.appendChild(
            el(
              "text",
              {
                x,
                y: cy + 3,
                "font-size": 7.5,
                "font-weight": 700,
                "text-anchor": "middle",
                fill: "#ffffff",
              },
              fingers[idx]
            )
          );
        }
      }
    }
  }

  if (!compact) {
    const bassIdx = 6 - (voicing.bass_string || 6);
    svg.appendChild(
      el("circle", {
        cx: left + bassIdx * strGap,
        cy: top + gridH + 7,
        r: 2.3,
        fill: "#d97706",
      })
    );
  }

  return svg;
}

/**
 * Render one measure's continuous 6-string Guitar TAB SVG with:
 *   - Traditional '×' pluck marks (or exact fret numbers in 'frets' mode / solo bars)
 *   - Vertical strum arrows spanning the strings
 *   - Rhythmic stems + horizontal 8th-note beams (连音横梁)
 *   - Embedded 60fps glowing red playhead dot
 */
export function renderMeasureTabSVG(
  measure,
  beatsPerMeasure = 4,
  showClef = false,
  notationStyle = "traditional",
  diagrams = {}
) {
  const W = 280;
  const H = 98;
  const leftPad = showClef ? 38 : 14;
  const rightPad = 10;
  const topY = 14;
  const strSpacing = 11.2; // 6 strings: y = 14 .. 70
  const bottomStrY = topY + 5 * strSpacing; // 70
  const stemTopY = bottomStrY + 5; // 75
  const stemBottomY = 91;
  const usableW = W - leftPad - rightPad;

  const isSoloBar = measure.pattern_id === "intro_melody_dp";
  const useCrossPluck = notationStyle === "traditional" && !isSoloBar;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "measure-tab-svg",
    "data-left-pad": leftPad + 8,
    "data-usable-w": usableW,
    "data-beats": beatsPerMeasure,
  });

  // 6 continuous horizontal TAB lines spanning edge-to-edge (0..W)
  for (let s = 1; s <= 6; s++) {
    const y = topY + (s - 1) * strSpacing;
    svg.appendChild(
      el("line", {
        x1: 0,
        y1: y,
        x2: W,
        y2: y,
        stroke: "#475569",
        "stroke-width": s >= 4 ? 1.05 : 0.85,
      })
    );
  }

  // Row-start classic TAB clef + stacked time signature (4/4 or 3/4)
  if (showClef) {
    ["T", "A", "B"].forEach((ch, idx) => {
      svg.appendChild(
        el(
          "text",
          {
            x: 10,
            y: topY + 13 + idx * 17,
            "font-size": 12.5,
            "font-weight": 800,
            "text-anchor": "middle",
            fill: "#111827",
          },
          ch
        )
      );
    });
    svg.appendChild(
      el(
        "text",
        {
          x: 26,
          y: topY + 25,
          "font-size": 13,
          "font-weight": 800,
          "text-anchor": "middle",
          fill: "#111827",
        },
        String(beatsPerMeasure)
      )
    );
    svg.appendChild(
      el(
        "text",
        {
          x: 26,
          y: topY + 46,
          "font-size": 13,
          "font-weight": 800,
          "text-anchor": "middle",
          fill: "#111827",
        },
        "4"
      )
    );
  }

  const events = measure.events || [];
  const xForBeat = (b) => leftPad + (b / beatsPerMeasure) * usableW + 8;

  // Draw horizontal 8th-note (single) and 16th-note (double!) rhythmic beams within each beat!
  for (let i = 0; i < events.length - 1; i++) {
    const e1 = events[i];
    const e2 = events[i + 1];
    if (
      e1.event_type !== "rest" &&
      e2.event_type !== "rest" &&
      e1.duration_beats <= 0.55 &&
      e2.duration_beats <= 0.55 &&
      Math.floor(e1.beat_offset + 0.01) === Math.floor(e2.beat_offset + 0.01)
    ) {
      const x1 = xForBeat(e1.beat_offset);
      const x2 = xForBeat(e2.beat_offset);
      // Primary 8th-note beam
      svg.appendChild(
        el("line", {
          x1,
          y1: stemBottomY,
          x2,
          y2: stemBottomY,
          stroke: "#1e293b",
          "stroke-width": 2.2,
        })
      );
      // Secondary 16th-note double beam!
      if (e1.duration_beats <= 0.28 && e2.duration_beats <= 0.28) {
        svg.appendChild(
          el("line", {
            x1,
            y1: stemBottomY - 4,
            x2,
            y2: stemBottomY - 4,
            stroke: "#1e293b",
            "stroke-width": 1.9,
          })
        );
      }
    }
  }

  // Render each TabEvent
  for (let idx = 0; idx < events.length; idx++) {
    const ev = events[idx];
    const x = xForBeat(ev.beat_offset);
    const evGroup = el("g", {
      class: "tab-event-group",
      "data-beat": ev.beat_offset,
      "data-end-beat": ev.beat_offset + (ev.duration_beats || 0.5),
    });

    if (ev.event_type === "rest") {
      evGroup.appendChild(
        el("rect", {
          x: x - 5,
          y: topY + 2.3 * strSpacing,
          width: 10,
          height: 4,
          fill: "#475569",
        })
      );
      svg.appendChild(evGroup);
      continue;
    }

    const notes = ev.notes || [];
    if (notes.length === 0) continue;

    // Rhythmic vertical stem under the 6th string
    const isLongSustain = ev.event_type !== "mute" && ev.technique !== "slap" && (ev.duration_beats || 0) >= 1.65;
    evGroup.appendChild(
      el("line", {
        x1: x,
        y1: isLongSustain ? stemTopY + 5 : stemTopY,
        x2: x,
        y2: stemBottomY,
        stroke: isLongSustain ? "#9a4b14" : "#1e293b",
        "stroke-width": isLongSustain ? 1.3 : 1.15,
      })
    );
    // Visual sustain (延音 / let ring ┄┄┄) for half/dotted-half/whole-bar held chords & notes!
    if (isLongSustain) {
      const endBeat = Math.min(beatsPerMeasure, ev.beat_offset + (ev.duration_beats || 2.0));
      const xEnd = Math.min(W - rightPad - 2, xForBeat(endBeat) - 3);
      if (xEnd - x >= 18) {
        const ringY = topY - 7.5;
        evGroup.appendChild(
          el(
            "text",
            {
              x: x + 2,
              y: ringY + 2.5,
              "font-size": 7.4,
              "font-style": "italic",
              "font-weight": 700,
              fill: "#b45309",
            },
            xEnd - x >= 44 ? "let ring" : "延"
          )
        );
        const lineStart = x + (xEnd - x >= 44 ? 32 : 12);
        if (xEnd > lineStart + 4) {
          evGroup.appendChild(
            el("line", {
              x1: lineStart,
              y1: ringY,
              x2: xEnd,
              y2: ringY,
              stroke: "#b45309",
              "stroke-width": 1.05,
              "stroke-dasharray": "3 2.5",
              "stroke-opacity": 0.85,
            })
          );
          evGroup.appendChild(
            el("line", {
              x1: xEnd,
              y1: ringY,
              x2: xEnd,
              y2: ringY + 4.5,
              stroke: "#b45309",
              "stroke-width": 1.05,
              "stroke-opacity": 0.85,
            })
          );
        }
      }
      // Hollow sustain ring marker on the bottom of the stem (half/whole note feel)
      evGroup.appendChild(
        el("circle", {
          cx: x,
          cy: stemBottomY - 2,
          r: 2.5,
          fill: "#fcfaf5",
          stroke: "#9a4b14",
          "stroke-width": 1.25,
        })
      );
    }
    // Standalone 8th-note flag if not beamed with neighbor
    const beamedPrev =
      idx > 0 &&
      events[idx - 1].duration_beats <= 0.55 &&
      Math.floor(events[idx - 1].beat_offset + 0.01) === Math.floor(ev.beat_offset + 0.01);
    const beamedNext =
      idx + 1 < events.length &&
      events[idx + 1].duration_beats <= 0.55 &&
      Math.floor(events[idx + 1].beat_offset + 0.01) === Math.floor(ev.beat_offset + 0.01);
    if (ev.duration_beats <= 0.55 && !beamedPrev && !beamedNext) {
      evGroup.appendChild(
        el("line", {
          x1: x,
          y1: stemBottomY,
          x2: x + 7,
          y2: stemBottomY - 3.5,
          stroke: "#1e293b",
          "stroke-width": 1.5,
        })
      );
    }

    // === Percussive Guitar Slap (拍弦 / AM) — Distinct from Strum Mute ===
    if (ev.event_type === "mute" && ev.technique === "slap") {
      const slapTopY = topY + 2 * strSpacing; // 3rd string
      const slapBotY = topY + 4 * strSpacing; // 5th string
      const midY = 0.5 * (slapTopY + slapBotY);
      // Highlight halo pill
      evGroup.appendChild(
        el("rect", {
          class: "note-bg",
          x: x - 8,
          y: slapTopY - 6,
          width: 16,
          height: slapBotY - slapTopY + 12,
          rx: 4,
          fill: "#fef2f2",
          stroke: "#dc2626",
          "stroke-width": 1.1,
        })
      );
      // Small crisp '拍' label right above 1st string
      evGroup.appendChild(
        el(
          "text",
          {
            class: "note-text",
            x,
            y: topY - 4,
            "font-size": 8.5,
            "font-weight": 800,
            "text-anchor": "middle",
            fill: "#b91c1c",
          },
          "拍"
        )
      );
      // Classic percussion boxed '✕' across middle strings
      evGroup.appendChild(
        el(
          "text",
          {
            class: "note-text",
            x,
            y: midY + 5.2,
            "font-size": 14,
            "font-weight": 900,
            "text-anchor": "middle",
            fill: "#b91c1c",
          },
          "✕"
        )
      );
      svg.appendChild(evGroup);
      continue;
    }

    // === Traditional Strum / Mute / Arpeggio Rendering ===
    if (
      ev.event_type === "strum_down" ||
      ev.event_type === "strum_up" ||
      ev.event_type === "mute" ||
      ev.event_type === "arpeggio"
    ) {
      const ys = notes.map((n) => topY + (n.string - 1) * strSpacing);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);

      if (useCrossPluck) {
        // Traditional Chinese TAB strumming: bold vertical arrow right through the strings!
        const arrowColor =
          ev.event_type === "mute"
            ? "#dc2626"
            : ev.event_type === "strum_up"
            ? "#0f766e"
            : "#111827";

        // Highlight halo pill behind arrow for active-note state
        evGroup.appendChild(
          el("rect", {
            class: "note-bg",
            x: x - 6.5,
            y: minY - 3,
            width: 13,
            height: Math.max(12, maxY - minY + 6),
            rx: 4,
            fill: "transparent",
          })
        );

        // Vertical shaft
        evGroup.appendChild(
          el("line", {
            class: "note-stroke",
            x1: x,
            y1: minY,
            x2: x,
            y2: maxY,
            stroke: arrowColor,
            "stroke-width": 1.8,
            "stroke-dasharray": ev.event_type === "arpeggio" ? "2.5,2" : "none",
          })
        );

        // Arrowhead: guitar downstroke (6->1, bottom->top on TAB) points UP on TAB staff;
        // upstroke (1->6, top->bottom on TAB) points DOWN on TAB staff (traditional Guitar Pro/Chinese TAB convention)
        if (ev.event_type === "strum_down" || ev.event_type === "arpeggio") {
          evGroup.appendChild(
            el("path", {
              class: "note-stroke",
              d: `M ${x - 4} ${minY + 5} L ${x} ${minY - 1} L ${x + 4} ${minY + 5}`,
              fill: "none",
              stroke: arrowColor,
              "stroke-width": 1.8,
              "stroke-linecap": "round",
              "stroke-linejoin": "round",
            })
          );
        } else if (ev.event_type === "strum_up") {
          evGroup.appendChild(
            el("path", {
              class: "note-stroke",
              d: `M ${x - 4} ${maxY - 5} L ${x} ${maxY + 1} L ${x + 4} ${maxY - 5}`,
              fill: "none",
              stroke: arrowColor,
              "stroke-width": 1.8,
              "stroke-linecap": "round",
              "stroke-linejoin": "round",
            })
          );
        } else if (ev.event_type === "mute") {
          // Percussive palm-mute chuck: red '×' on treble strings + small dot above
          for (const n of notes.slice(-3)) {
            const ny = topY + (n.string - 1) * strSpacing;
            evGroup.appendChild(
              el(
                "text",
                {
                  class: "note-text",
                  x,
                  y: ny + 3.6,
                  "font-size": 11,
                  "font-weight": 800,
                  "text-anchor": "middle",
                  fill: "#dc2626",
                },
                "×"
              )
            );
          }
        }
      } else {
        // Explicit fret-number mode
        const arrowColor =
          ev.event_type === "strum_down"
            ? "#d97706"
            : ev.event_type === "strum_up"
            ? "#0f766e"
            : ev.event_type === "mute"
            ? "#dc2626"
            : "#6366f1";
        evGroup.appendChild(
          el("line", {
            x1: x - 8,
            y1: minY,
            x2: x - 8,
            y2: maxY,
            stroke: arrowColor,
            "stroke-width": 1.5,
          })
        );
        for (const n of notes) {
          const y = topY + (n.string - 1) * strSpacing;
          const label = ev.event_type === "mute" ? "×" : String(n.fret);
          const pillW = label.length > 1 ? 15 : 11;
          evGroup.appendChild(
            el("rect", {
              class: "note-bg",
              x: x - pillW / 2,
              y: y - 5.2,
              width: pillW,
              height: 10.4,
              rx: 2.5,
              fill: "#fffef9",
            })
          );
          evGroup.appendChild(
            el(
              "text",
              {
                class: "note-text",
                x,
                y: y + 3.6,
                "font-size": 10.2,
                "font-weight": 700,
                "text-anchor": "middle",
                fill: ev.event_type === "mute" ? "#dc2626" : "#111827",
              },
              label
            )
          );
        }
      }
      svg.appendChild(evGroup);
      continue;
    }

    // === Pluck / Arpeggio Single or Pinch Notes ===
    // In Traditional '×' mode (matching《爱在》), held chord tones render cleanly as '×',
    // while intentional melodic ornament notes outside the held chord diagram show explicit fret numbers!
    let activeChordVoicing = null;
    if (useCrossPluck && measure.play_chords && measure.play_chords.length > 0) {
      let activeSym = measure.play_chords[0].symbol;
      for (const c of measure.play_chords) {
        if (c.beat_offset <= ev.beat_offset + 0.05) activeSym = c.symbol;
      }
      activeChordVoicing = diagrams[activeSym] || null;
    }

    for (const n of notes) {
      const y = topY + (n.string - 1) * strSpacing;
      const isHeldChordNote =
        !activeChordVoicing ||
        !activeChordVoicing.frets ||
        activeChordVoicing.frets[6 - n.string] === n.fret;
      const showCross = useCrossPluck && isHeldChordNote;
      const label = showCross ? "×" : String(n.fret);
      const pillW = label.length > 1 ? 15 : 11;
      evGroup.appendChild(
        el("rect", {
          class: "note-bg",
          x: x - pillW / 2,
          y: y - 5.2,
          width: pillW,
          height: 10.4,
          rx: 2.5,
          fill: "#fffef9",
        })
      );
      evGroup.appendChild(
        el(
          "text",
          {
            class: "note-text",
            x,
            y: y + 3.8,
            "font-size": showCross ? 12 : 10.5,
            "font-weight": 700,
            "text-anchor": "middle",
            fill: showCross ? "#111827" : "#b85d19",
          },
          label
        )
      );
    }

    svg.appendChild(evGroup);
  }

  // Moving 60fps glowing red playhead dot + cursor line
  const playhead = el("g", {
    class: "playhead-group",
    transform: `translate(${leftPad + 8}, 0)`,
  });
  playhead.appendChild(
    el("line", {
      x1: 0,
      y1: 8,
      x2: 0,
      y2: H - 4,
      stroke: "#ef4444",
      "stroke-width": 1.8,
      "stroke-opacity": 0.72,
    })
  );
  playhead.appendChild(
    el("circle", {
      cx: 0,
      cy: 8,
      r: 7,
      fill: "#ef4444",
      "fill-opacity": 0.22,
    })
  );
  playhead.appendChild(
    el("circle", {
      cx: 0,
      cy: 8,
      r: 4.1,
      fill: "#ef4444",
      stroke: "#ffffff",
      "stroke-width": 1.4,
    })
  );
  playhead.appendChild(
    el("circle", {
      cx: 0,
      cy: H - 5,
      r: 2.6,
      fill: "#ef4444",
    })
  );
  svg.appendChild(playhead);

  return svg;
}

/**
 * Render the beat-aligned Vocal Jianpu (简谱) SVG strip right beneath the 6-string TAB.
 */
function renderMeasureJianpuSVG(measure, beatsPerMeasure = 4, showClef = false) {
  const notes = measure.jianpu || [];
  if (!notes.length) return null;

  const W = 280;
  const H = 26;
  const leftPad = showClef ? 38 : 14;
  const rightPad = 10;
  const usableW = W - leftPad - rightPad;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "measure-jianpu-svg",
  });

  // Left measure divider tick like traditional Jianpu notation (| 5 7 1 1 |)
  svg.appendChild(
    el("line", {
      x1: 1,
      y1: 5,
      x2: 1,
      y2: 20,
      stroke: "#94a3b8",
      "stroke-width": 1,
    })
  );

  for (const n of notes) {
    const x = leftPad + (n.beat_offset / beatsPerMeasure) * usableW + 8;
    const g = el("g", {
      class: "jianpu-tok",
      "data-beat": n.beat_offset,
      "data-end-beat": n.beat_offset + (n.duration_beats || 0.5),
    });

    // Main degree digit
    const degTxt = n.dotted ? `${n.degree}·` : n.degree;
    g.appendChild(
      el(
        "text",
        {
          x,
          y: 17,
          "font-size": 12,
          "font-weight": n.degree === "0" ? 500 : 700,
          "text-anchor": "middle",
          fill: n.degree === "0" ? "#94a3b8" : "#1e293b",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        degTxt
      )
    );

    // High octave dot above digit
    if (n.octave_shift > 0 && n.degree !== "0") {
      g.appendChild(el("circle", { cx: x, cy: 5.2, r: 1.4, fill: "#1e293b" }));
    }
    // Low octave dot below digit
    if (n.octave_shift < 0 && n.degree !== "0") {
      g.appendChild(el("circle", { cx: x, cy: 23.2, r: 1.4, fill: "#1e293b" }));
    }
    // Eighth-note underline
    if (n.duration_beats <= 0.55) {
      g.appendChild(
        el("line", {
          x1: x - 4.5,
          y1: 20,
          x2: x + 4.5,
          y2: 20,
          stroke: "#334155",
          "stroke-width": 1.1,
        })
      );
    }
    // Sustain dashes for half/dotted-half/whole notes (1 dash per extra sustained beat)
    if (n.degree !== "0" && n.duration_beats >= 1.9) {
      const extraBeats = Math.min(3, Math.floor(n.duration_beats + 0.1) - 1);
      const beatPx = usableW / beatsPerMeasure;
      for (let b = 1; b <= extraBeats; b++) {
        const dashX = x + b * beatPx * 0.88;
        if (dashX < W - rightPad) {
          g.appendChild(
            el(
              "text",
              {
                x: dashX,
                y: 16.5,
                "font-size": 11,
                fill: "#685e53",
                "text-anchor": "middle",
              },
              "—"
            )
          );
        }
      }
    }

    svg.appendChild(g);
  }

  return svg;
}

/**
 * Render the exact beat-column-aligned Lyrics SVG strip directly beneath TAB & Jianpu.
 * Every word/syllable anchors to the exact `xForBeat(tok.beat_offset)` coordinate so the singer
 * sees precisely which strum/pluck aligns with each lyric!
 */
function renderMeasureLyricsSVG(measure, beatsPerMeasure = 4, showClef = false) {
  const lyrics = measure.lyrics || [];
  if (!lyrics.length) return null;

  const W = 280;
  const H = 28;
  const leftPad = showClef ? 38 : 14;
  const rightPad = 8;
  const usableW = W - leftPad - rightPad;

  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "measure-lyrics-svg",
  });

  // Estimate pixel width of each token and adapt font size gently for dense English lines
  const isCJK = (ch) => /[\u4e00-\u9fff]/.test(ch);
  const estWidth = (txt, fs) => {
    let w = 0;
    for (const ch of String(txt || "")) w += isCJK(ch) ? fs * 1.05 : fs * 0.65;
    return Math.max(fs * 0.95, w);
  };

  let fontSize = 11.0;
  const totalEst = lyrics.reduce((acc, tk) => acc + estWidth(tk.text, fontSize) + 7, 0);
  if (totalEst > usableW * 1.02) fontSize = 9.5;
  if (totalEst > usableW * 1.24) fontSize = 8.4;
  if (totalEst > usableW * 1.48) fontSize = 7.6;

  // Compute collision-free x centers anchored tightly to exact TAB beat columns
  const placed = [];
  for (const tok of lyrics) {
    const rawX = leftPad + (Math.min(beatsPerMeasure, Math.max(0, tok.beat_offset)) / beatsPerMeasure) * usableW + 8;
    const w = estWidth(tok.text, fontSize);
    let cx = Math.max(leftPad + w * 0.5, Math.min(W - rightPad - w * 0.5, rawX));
    if (placed.length > 0) {
      const prev = placed[placed.length - 1];
      const minGap = prev.w * 0.5 + w * 0.5 + 6.5;
      if (cx - prev.cx < minGap) {
        cx = prev.cx + minGap;
      }
    }
    placed.push({ tok, rawX, cx, w });
  }
  // If right-most token overflowed right edge, gently pull the block left within [leftPad, W-rightPad]
  if (placed.length > 0) {
    const last = placed[placed.length - 1];
    const overflow = last.cx + last.w * 0.5 - (W - rightPad);
    if (overflow > 0) {
      for (const p of placed) p.cx = Math.max(leftPad + p.w * 0.45, p.cx - overflow);
    }
  }

  for (const { tok, rawX, cx, w } of placed) {
    const g = el("g", {
      class: "lyric-tok lyric-svg-tok",
      "data-beat": String(tok.beat_offset),
      "data-end-beat": String(tok.beat_offset + (tok.duration_beats || 0.45)),
    });
    // Subtle vertical alignment tick connecting directly to the TAB/Jianpu beat column above
    g.appendChild(
      el("line", {
        x1: Math.min(W - rightPad, Math.max(leftPad, rawX)),
        y1: 1,
        x2: cx,
        y2: 6,
        stroke: "#cbd5e1",
        "stroke-width": 0.9,
      })
    );
    // Highlight pill background (revealed when .active-lyric is toggled at 60fps!)
    g.appendChild(
      el("rect", {
        class: "lyric-pill-bg",
        x: cx - w * 0.5 - 3,
        y: 8,
        width: w + 6,
        height: 17,
        rx: 4,
        fill: "transparent",
      })
    );
    g.appendChild(
      el(
        "text",
        {
          class: "lyric-svg-text",
          x: cx,
          y: 20.5,
          "font-size": fontSize,
          "font-weight": 600,
          "text-anchor": "middle",
          fill: "#1e293b",
        },
        tok.text
      )
    );
    svg.appendChild(g);
  }

  return svg;
}

/**
 * Render the complete Sheet Music view (Traditional Chinese TAB Sheet or Simple Chord Flow).
 */
export function renderSheetMeasures(
  container,
  spec,
  viewMode,
  onMeasureClick,
  onPlayFromMeasure,
  onPreviewChord = null,
  notationStyle = "traditional"
) {
  container.innerHTML = "";
  const measures = spec.measures || [];
  const bpmBeats = spec.meta.beats_per_measure || 4;
  const diagrams = spec.chord_diagrams || {};

  const groups = [];
  for (const m of measures) {
    if (groups.length === 0 || groups[groups.length - 1].section !== m.section) {
      groups.push({
        section: m.section,
        label: m.section_label_zh,
        measures: [m],
      });
    } else {
      groups[groups.length - 1].measures.push(m);
    }
  }

  for (const grp of groups) {
    const banner = document.createElement("div");
    banner.className = "section-banner";
    const dominantPattern = grp.measures[0]?.pattern_name || "";
    banner.innerHTML = `
      <span class="section-pill sec-${grp.section}">${grp.label}</span>
      <span class="section-pattern-note">${dominantPattern} · 共 ${grp.measures.length} 小节</span>
    `;
    container.appendChild(banner);

    if (viewMode === "chords") {
      const grid = document.createElement("div");
      grid.className = "chord-flow-grid";
      for (const m of grp.measures) {
        const card = document.createElement("div");
        card.className = "chord-flow-card";
        card.dataset.measureIndex = String(m.index);
        const chordTxt = (m.play_chords || []).map((c) => c.symbol).join("  →  ") || "—";

        const header = document.createElement("div");
        header.className = "flow-chords";
        const leftSpan = document.createElement("span");
        leftSpan.style.display = "inline-flex";
        leftSpan.style.alignItems = "center";
        leftSpan.style.gap = "6px";

        const playBtn = document.createElement("button");
        playBtn.className = "btn-play-bar no-print";
        playBtn.textContent = "▶";
        playBtn.title = `从第 ${m.index + 1} 小节开始试听`;
        playBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          if (onPlayFromMeasure) onPlayFromMeasure(m.index);
        });
        leftSpan.appendChild(playBtn);
        leftSpan.appendChild(document.createTextNode(`#${m.index + 1} ${chordTxt}`));

        const patBadge = document.createElement("span");
        patBadge.className = "flow-pattern";
        patBadge.textContent = m.pattern_name;

        header.appendChild(leftSpan);
        header.appendChild(patBadge);
        card.appendChild(header);

        const lyrDiv = document.createElement("div");
        lyrDiv.className = "flow-lyric";
        if (m.lyrics && m.lyrics.length > 0) {
          for (const tok of m.lyrics) {
            const sp = document.createElement("span");
            sp.className = "lyric-tok";
            sp.dataset.beat = String(tok.beat_offset);
            sp.dataset.endBeat = String(tok.beat_offset + (tok.duration_beats || 0.4));
            sp.textContent = tok.text;
            lyrDiv.appendChild(sp);
          }
        } else {
          lyrDiv.textContent = "（器乐伴奏）";
          lyrDiv.style.color = "#9ca3af";
        }
        card.appendChild(lyrDiv);

        const track = document.createElement("div");
        track.className = "flow-beat-track no-print";
        track.innerHTML = `<div class="flow-beat-line"></div>`;
        for (let b = 0; b < bpmBeats; b++) {
          const pip = document.createElement("div");
          pip.className = "flow-beat-pip";
          track.appendChild(pip);
        }
        const dot = document.createElement("div");
        dot.className = "flow-playhead-dot";
        track.appendChild(dot);
        card.appendChild(track);

        card.addEventListener("click", () => onMeasureClick(m));
        grid.appendChild(card);
      }
      container.appendChild(grid);
    } else {
      // Traditional Chinese Guitar Sing-Along TAB Layout: 4 continuous measures per staff row
      let lastShownChord = null;
      for (let i = 0; i < grp.measures.length; i += 4) {
        const row = document.createElement("div");
        row.className = "measure-row traditional-row";
        const chunk = grp.measures.slice(i, i + 4);
        lastShownChord = null; // Always show chord box at the start of each new staff row!

        chunk.forEach((m, colIdx) => {
          const cell = document.createElement("div");
          cell.className = "measure-cell traditional-cell";
          cell.dataset.measureIndex = String(m.index);

          // Tiny subtle bar number + play-from-here button + optional repeating motif badge
          const topMeta = document.createElement("div");
          topMeta.className = "measure-top-meta";
          const topLeft = document.createElement("span");
          topLeft.className = "measure-top-left no-print";
          const playBtn = document.createElement("button");
          playBtn.className = "btn-play-bar";
          playBtn.textContent = "▶";
          playBtn.title = `从第 ${m.index + 1} 小节试听`;
          playBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (onPlayFromMeasure) onPlayFromMeasure(m.index);
          });
          topLeft.appendChild(playBtn);
          const idxText = document.createElement("span");
          idxText.textContent = `${m.index + 1}`;
          topLeft.appendChild(idxText);
          topMeta.appendChild(topLeft);

          const motifMatch = String(m.pattern_name || "").match(/^【([^】]+)】/);
          if (motifMatch) {
            const motifTag = motifMatch[1];
            const badge = document.createElement("span");
            const isRepeat = motifTag.startsWith("同 ");
            const isFill = motifTag.includes("加花");
            badge.className = `motif-badge${isRepeat ? " is-repeat" : ""}${isFill ? " is-fill" : ""}`;
            badge.textContent = motifTag;
            badge.title = isRepeat
              ? "与前面同一乐句指法完全一致，可直接复用手感"
              : isFill
              ? "基于同一乐句骨架，保留本段原曲加花变化"
              : "重复乐句母版，后文出现相同标号时可直接复用";
            topMeta.appendChild(badge);
          }
          cell.appendChild(topMeta);

          // Inline Mini Chord Box(es) directly above the measure (like《爱在》!)
          const chordStrip = document.createElement("div");
          chordStrip.className = "measure-inline-chords";
          const chords = m.play_chords || [];
          chords.forEach((c, cIdx) => {
            const showBox = colIdx === 0 || cIdx > 0 || c.symbol !== lastShownChord;
            const slot = document.createElement("div");
            slot.className = "inline-chord-slot";
            if (showBox && c.symbol && c.symbol !== "N") {
              const nameEl = document.createElement("div");
              nameEl.className = "inline-chord-name";
              nameEl.textContent = c.symbol;
              slot.appendChild(nameEl);

              const voicing = diagrams[c.symbol];
              if (voicing) {
                const miniSvg = renderChordDiagramSVG(voicing, true);
                miniSvg.classList.add("inline-chord-svg");
                miniSvg.addEventListener("click", (e) => {
                  e.stopPropagation();
                  if (onPreviewChord) onPreviewChord(voicing);
                });
                slot.appendChild(miniSvg);
              }
              lastShownChord = c.symbol;
            } else {
              // Keep consistent vertical alignment when holding previous chord
              slot.innerHTML = `<div class="inline-chord-placeholder"></div>`;
            }
            chordStrip.appendChild(slot);
          });
          cell.appendChild(chordStrip);

          // Continuous 6-string TAB staff SVG
          cell.appendChild(
            renderMeasureTabSVG(m, bpmBeats, colIdx === 0, notationStyle, diagrams)
          );

          // Vocal Jianpu (简谱) row underneath TAB
          const jianpuSvg = renderMeasureJianpuSVG(m, bpmBeats, colIdx === 0);
          if (jianpuSvg) {
            cell.appendChild(jianpuSvg);
          }

          // Beat-column-aligned lyrics strip directly beneath TAB & Jianpu!
          const lyrBar = document.createElement("div");
          lyrBar.className = "measure-lyrics-bar traditional-lyrics";
          const lyrSvg = renderMeasureLyricsSVG(m, bpmBeats, colIdx === 0);
          if (lyrSvg) {
            lyrBar.appendChild(lyrSvg);
          }
          cell.appendChild(lyrBar);

          cell.addEventListener("click", () => onMeasureClick(m));
          row.appendChild(cell);
        });
        container.appendChild(row);
      }
    }
  }
}

/**
 * 60fps in-place visual update for the moving playhead dot, active TAB note, Jianpu note, and lyric.
 */
export function updateMeasurePlayhead(measureEl, beatInMeasure, progress01) {
  if (!measureEl) return;

  const svg = measureEl.querySelector("svg.measure-tab-svg");
  if (svg) {
    const leftPad = Number(svg.dataset.leftPad || 22);
    const usableW = Number(svg.dataset.usableW || 240);
    const beats = Number(svg.dataset.beats || 4);
    const x = leftPad + (Math.min(beats, Math.max(0, beatInMeasure)) / beats) * usableW;

    const ph = svg.querySelector(".playhead-group");
    if (ph) {
      ph.setAttribute("transform", `translate(${x.toFixed(1)}, 0)`);
    }

    svg.querySelectorAll(".tab-event-group").forEach((g) => {
      const b0 = Number(g.dataset.beat || 0);
      const b1 = Number(g.dataset.endBeat || b0 + 0.5);
      const isActive = beatInMeasure >= b0 - 0.04 && beatInMeasure < b1 - 0.01;
      g.classList.toggle("active-note", isActive);
    });
  }

  // Highlight active Jianpu note
  measureEl.querySelectorAll(".jianpu-tok").forEach((g) => {
    const b0 = Number(g.dataset.beat || 0);
    const b1 = Number(g.dataset.endBeat || b0 + 0.5);
    g.classList.toggle("active-jianpu", beatInMeasure >= b0 - 0.04 && beatInMeasure < b1 - 0.01);
  });

  // Simple Chord Flow sliding dot
  const flowDot = measureEl.querySelector(".flow-playhead-dot");
  if (flowDot) {
    const pct = Math.max(0, Math.min(100, progress01 * 100));
    flowDot.style.left = `${pct.toFixed(1)}%`;
  }

  // Highlight current lyric syllable
  measureEl.querySelectorAll(".lyric-tok[data-beat]").forEach((t) => {
    const b0 = Number(t.dataset.beat || 0);
    const b1 = Number(t.dataset.endBeat || b0 + 0.4);
    t.classList.toggle("active-lyric", beatInMeasure >= b0 - 0.05 && beatInMeasure < b1 + 0.15);
  });
}

export function clearMeasureHighlights(measureEl) {
  if (!measureEl) return;
  measureEl.classList.remove("active-playing");
  measureEl.querySelectorAll(".active-note").forEach((n) => n.classList.remove("active-note"));
  measureEl.querySelectorAll(".active-jianpu").forEach((n) => n.classList.remove("active-jianpu"));
  measureEl.querySelectorAll(".active-lyric").forEach((n) => n.classList.remove("active-lyric"));
}
