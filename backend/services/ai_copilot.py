from __future__ import annotations

import json
import logging
import re
import ssl
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.arranger.engine import patch_measure_in_spec
from backend.arranger.patterns import PATTERNS
from backend.arranger.theory import NOTE_TO_PC, STANDARD_TUNING_MIDI, parse_chord
from backend.arranger.voicings import get_voicing, get_voicing_options
from backend.schema import (
    ChordSpan,
    ChordVoicing,
    MeasurePatchRequest,
    MeasureSpec,
    SectionType,
    SongSpec,
    StringFret,
    TabEvent,
)
from backend.services.llm_provider import chat_complete

logger = logging.getLogger(__name__)

SECTION_ALIASES: Dict[str, SectionType] = {
    "前奏": "intro",
    "intro": "intro",
    "主歌": "verse",
    "verse": "verse",
    "预副歌": "pre_chorus",
    "pre-chorus": "pre_chorus",
    "pre_chorus": "pre_chorus",
    "副歌": "chorus",
    "高潮": "chorus",
    "chorus": "chorus",
    "间奏": "interlude",
    "interlude": "interlude",
    "桥段": "bridge",
    "bridge": "bridge",
    "尾奏": "outro",
    "结尾": "outro",
    "outro": "outro",
}

_EVENT_TYPE_ZH = {
    "pluck": "拨弦",
    "arpeggio": "分解",
    "strum_down": "下扫↓",
    "strum_up": "上扫↑",
    "mute": "闷/拍弦",
    "rest": "休止",
}


def _collect_section_spans(spec: SongSpec) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for m in spec.measures:
        if spans and spans[-1]["section"] == m.section:
            spans[-1]["end_idx"] = m.index
        else:
            lbl = m.section_label_zh or m.section
            counts[lbl] = counts.get(lbl, 0) + 1
            spans.append(
                {
                    "section": m.section,
                    "label": lbl,
                    "occ": counts[lbl],
                    "start_idx": m.index,
                    "end_idx": m.index,
                }
            )
    for sp in spans:
        sp["display"] = f"{sp['label']} {sp['occ']}" if counts[sp["label"]] > 1 else sp["label"]
    return spans


def build_compact_progression_map(spec: SongSpec) -> str:
    """Run-length compressed bar-by-bar chord chart of the entire song for LLM context."""
    if not spec.measures:
        return ""
    runs: List[Tuple[int, int, str]] = []
    for m in spec.measures:
        sym = "+".join(c.symbol for c in m.play_chords) if m.play_chords else "N"
        bar_no = m.index + 1
        if runs and runs[-1][2] == sym:
            runs[-1] = (runs[-1][0], bar_no, sym)
        else:
            runs.append((bar_no, bar_no, sym))
    parts = [f"{a}-{b}:{s}" if a != b else f"{a}:{s}" for a, b, s in runs[:42]]
    if len(runs) > 42:
        parts.append("...")
    return " | ".join(parts)


def format_measure_tab_detail(m: MeasureSpec) -> str:
    """Format a single measure's exact TAB events (beats, strings, frets, techniques) for LLM vision."""
    chords = "+".join(c.symbol for c in m.play_chords) if m.play_chords else "N"
    sec = m.section_label_zh or m.section
    pat = m.pattern_name or ""
    if not m.events:
        return f"第{m.index + 1}小节 [{sec} | {chords} | {pat}]: (空小节/无吉他音符)"

    ev_strs: List[str] = []
    for ev in sorted(m.events, key=lambda e: e.beat_offset):
        if ev.technique == "slap":
            ev_strs.append(f"拍{ev.beat_offset:.2f}:拍✕")
            continue
        kind = _EVENT_TYPE_ZH.get(ev.event_type, ev.event_type)
        sf_txt = ",".join(f"{n.string}弦{n.fret}品" for n in ev.notes[:6])
        tech_tag = ""
        if ev.technique in {"hammer", "pull", "slide"}:
            tech_tag = f"<{ev.technique}>"
        ev_strs.append(f"拍{ev.beat_offset:.2f}:{kind}{tech_tag}[{sf_txt}]")
    return f"第{m.index + 1}小节 [{sec} | {chords} | {pat}]: " + " | ".join(ev_strs)


def _extract_focus_measures(
    spec: SongSpec,
    message: str,
    selected_measure: Optional[int],
    max_bars: int = 8,
) -> List[int]:
    """Identify which measures the user is talking about (explicit bar numbers, selected bar, or section)."""
    n_bars = len(spec.measures)
    if n_bars == 0:
        return []

    chosen: List[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < n_bars and idx not in seen and len(chosen) < max_bars:
            seen.add(idx)
            chosen.append(idx)

    # 1. Explicit ranges like "5-8小节", "第13到16小节"
    for m_rng in re.finditer(r"第?\s*(\d+)\s*[-–—到至~]\s*(\d+)\s*小节?", message):
        s_b, e_b = int(m_rng.group(1)), int(m_rng.group(2))
        if s_b <= e_b and e_b - s_b <= 12:
            for b in range(s_b, e_b + 1):
                _add(b - 1)

    # 2. Explicit single bars like "第25小节"
    for m_one in re.finditer(r"第\s*(\d+)\s*小节", message):
        _add(int(m_one.group(1)) - 1)

    # 3. Currently focused measure in the UI (+1 neighbor for phrase context)
    if selected_measure is not None and 0 <= selected_measure < n_bars:
        _add(selected_measure)
        _add(selected_measure + 1)
        if selected_measure > 0:
            _add(selected_measure - 1)

    # 4. Named section in message (e.g. "主歌" / "副歌")
    low = message.lower()
    for alias, sec_key in SECTION_ALIASES.items():
        if alias in low:
            for m in spec.measures:
                if m.section == sec_key and m.events:
                    _add(m.index)
            break

    # 5. Default: first 6 active bars with events
    if not chosen:
        for m in spec.measures:
            if m.events:
                _add(m.index)
            if len(chosen) >= 6:
                break

    chosen.sort()
    return chosen


def summarize_score_for_ai(spec: SongSpec) -> Dict[str, Any]:
    """Build a compact structured musical summary + playability diagnostics of the active score."""
    diagrams = spec.chord_diagrams or {}
    barre_chords = [sym for sym, v in diagrams.items() if v.is_barre]
    open_chords = [sym for sym, v in diagrams.items() if not v.is_barre]

    high_fret_bars: List[int] = []
    dense_bars: List[int] = []
    slap_bars: List[int] = []
    tech_bars: List[int] = []

    for m in spec.measures:
        max_f = 0
        note_cnt = 0
        has_slap = False
        has_tech = False
        for ev in m.events:
            if ev.technique == "slap":
                has_slap = True
            if ev.technique in {"hammer", "pull", "slide"}:
                has_tech = True
            for n in ev.notes:
                note_cnt += 1
                if n.fret > max_f:
                    max_f = n.fret
        if max_f >= 8:
            high_fret_bars.append(m.index + 1)
        if note_cnt >= 16:
            dense_bars.append(m.index + 1)
        if has_slap:
            slap_bars.append(m.index + 1)
        if has_tech:
            tech_bars.append(m.index + 1)

    best_capo = spec.capo_candidates[0] if spec.capo_candidates else None
    spans = _collect_section_spans(spec)

    return {
        "title": spec.meta.title,
        "artist": spec.meta.artist,
        "original_key": spec.meta.original_key,
        "play_key": spec.meta.play_key,
        "capo": spec.meta.capo,
        "recommended_capo": best_capo.capo if best_capo else spec.meta.capo,
        "recommended_capo_reason": best_capo.reason if best_capo else "",
        "bpm": round(spec.meta.bpm, 1),
        "time_signature": spec.meta.time_signature,
        "difficulty": spec.meta.difficulty,
        "arrangement_style": spec.meta.arrangement_style,
        "total_measures": len(spec.measures),
        "genre": spec.music_profile.genre_zh if spec.music_profile else "",
        "progression_roman": spec.music_profile.progression_roman if spec.music_profile else "",
        "progression_map": build_compact_progression_map(spec),
        "chords": list(diagrams.keys()),
        "barre_chords": barre_chords,
        "open_chords": open_chords,
        "high_fret_bars": high_fret_bars[:12],
        "dense_bars": dense_bars[:12],
        "slap_bar_count": len(slap_bars),
        "tech_bar_count": len(tech_bars),
        "sections": [
            f"{sp['display']}({sp['start_idx'] + 1}-{sp['end_idx'] + 1})"
            for sp in spans[:12]
        ],
        "section_spans": spans,
    }


# ============================================================================
# Surgical Measure-Level Guitar Score Editing Primitives
# ============================================================================

def _voicing_for_measure(spec: SongSpec, m: MeasureSpec, beat: float = 0.0) -> ChordVoicing:
    sym = "C"
    for c in m.play_chords:
        if c.symbol and c.symbol != "N":
            if c.beat_offset <= beat + 0.05 < c.beat_offset + c.duration_beats + 0.05:
                sym = c.symbol
                break
            sym = c.symbol
    if spec.chord_diagrams and sym in spec.chord_diagrams:
        return spec.chord_diagrams[sym]
    return get_voicing(sym)


def _slap_event_for_voicing(voicing: ChordVoicing, beat_offset: float) -> TabEvent:
    active_strings = [6 - i for i, f in enumerate(voicing.frets) if f >= 0]
    slap_strings = [s for s in active_strings if s in {6, 5, 4, 3}][:3]
    if not slap_strings:
        slap_strings = [5, 4, 3]
    notes = [
        StringFret(string=s, fret=max(0, voicing.frets[6 - s]))
        for s in sorted(slap_strings, reverse=True)
    ]
    return TabEvent(
        beat_offset=round(beat_offset, 3),
        duration_beats=0.5,
        event_type="mute",
        notes=notes,
        accent=0.82,
        technique="slap",
    )


def _simplify_measures_surgical(
    spec: SongSpec,
    start_bar: int,
    end_bar: int,
    max_subdivision: str = "8th",
    keep_slaps: bool = True,
) -> Tuple[SongSpec, str]:
    """Prune overly cluttered 16th-note micro-fragments while preserving Beat-1 bass, melody & slaps."""
    updated = spec.model_copy(deep=True)
    s_i = max(0, start_bar - 1)
    e_i = min(len(updated.measures) - 1, end_bar - 1)
    step = 1.0 if max_subdivision == "quarter" else 0.5
    removed_total = 0

    for idx in range(s_i, e_i + 1):
        m = updated.measures[idx]
        if not m.events:
            continue
        kept: List[TabEvent] = []
        used_beats: set[float] = set()
        # Sort so strong beats & slaps take priority
        ordered = sorted(
            m.events,
            key=lambda e: (
                0 if e.technique == "slap" else 1,
                0 if abs(e.beat_offset - round(e.beat_offset / step) * step) < 0.05 else 1,
                -e.accent,
                e.beat_offset,
            ),
        )
        for ev in ordered:
            if ev.technique == "slap":
                if keep_slaps:
                    kept.append(ev)
                    used_beats.add(round(ev.beat_offset, 2))
                else:
                    removed_total += 1
                continue
            on_grid = abs(ev.beat_offset - round(ev.beat_offset / step) * step) < 0.06
            if on_grid:
                b_key = round(ev.beat_offset, 2)
                if b_key not in used_beats:
                    # Trim excessive >4-note clutter on non-strum plucks
                    if ev.event_type == "pluck" and len(ev.notes) > 3:
                        ev.notes = ev.notes[:3]
                    ev.duration_beats = max(step, ev.duration_beats)
                    kept.append(ev)
                    used_beats.add(b_key)
                else:
                    removed_total += 1
            else:
                removed_total += 1

        kept.sort(key=lambda e: e.beat_offset)
        m.events = kept
        m.pattern_name = f"精简{'四分' if step >= 1.0 else '八分'}织体 ({len(kept)}音)"

    bar_lbl = f"第 {s_i + 1} 小节" if s_i == e_i else f"第 {s_i + 1}–{e_i + 1} 小节"
    return updated, f"精简{bar_lbl}（清理 {removed_total} 处碎音，保留核心律动）"


def _edit_slaps_surgical(
    spec: SongSpec,
    start_bar: int,
    end_bar: int,
    beats: Optional[Sequence[float]] = None,
    mode: str = "add",
) -> Tuple[SongSpec, str]:
    """Add, remove, or replace percussive slaps (`拍✕`) on exact beats of target measures."""
    updated = spec.model_copy(deep=True)
    s_i = max(0, start_bar - 1)
    e_i = min(len(updated.measures) - 1, end_bar - 1)
    bpm_beats = updated.meta.beats_per_measure
    target_beats = [
        round(float(b), 3)
        for b in (beats if beats is not None else ([1.0, 3.0] if bpm_beats == 4 else [1.0]))
        if 0.0 <= float(b) < bpm_beats
    ]

    for idx in range(s_i, e_i + 1):
        m = updated.measures[idx]
        evs = list(m.events)
        if mode == "remove":
            if beats:
                evs = [
                    e for e in evs
                    if not (e.technique == "slap" and any(abs(e.beat_offset - tb) <= 0.18 for tb in target_beats))
                ]
            else:
                evs = [e for e in evs if e.technique != "slap"]
        else:
            if mode == "replace":
                evs = [e for e in evs if e.technique != "slap"]
            for tb in target_beats:
                # Replace any conflicting event at the exact same beat with clean slap
                evs = [e for e in evs if abs(e.beat_offset - tb) > 0.14]
                voicing = _voicing_for_measure(updated, m, tb)
                evs.append(_slap_event_for_voicing(voicing, tb))
        evs.sort(key=lambda e: e.beat_offset)
        m.events = evs

    bar_lbl = f"第 {s_i + 1} 小节" if s_i == e_i else f"第 {s_i + 1}–{e_i + 1} 小节"
    if mode == "remove":
        return updated, f"移除{bar_lbl}的拍弦（拍✕）"
    beats_zh = "、".join(f"第{int(b) + 1}拍" if abs(b - round(b)) < 0.05 else f"{b + 1:.2f}拍" for b in target_beats)
    return updated, f"{bar_lbl}在 {beats_zh} {'替换为' if mode == 'replace' else '加入'}拍弦（拍✕）"


def _remap_events_to_voicing(
    src_events: Sequence[TabEvent],
    src_voicing: ChordVoicing,
    dst_voicing: ChordVoicing,
    same_chord: bool,
) -> List[TabEvent]:
    """Transfer rhythmic phrasing & articulation from src_events onto dst_voicing cleanly."""
    if same_chord:
        return [ev.model_copy(deep=True) for ev in src_events]

    dst_active = [
        (6 - i, f) for i, f in enumerate(dst_voicing.frets) if f >= 0
    ]  # sorted low string (6) -> high string (1)
    if not dst_active:
        dst_active = [(6, 0), (5, 0), (4, 0), (3, 0), (2, 0), (1, 0)]
    dst_by_str = {s: f for s, f in dst_active}
    dst_bass = dst_active[0]
    dst_upper = dst_active[1:] if len(dst_active) > 1 else dst_active

    src_active = [6 - i for i, f in enumerate(src_voicing.frets) if f >= 0]
    src_bass_s = src_active[0] if src_active else 6

    out: List[TabEvent] = []
    for ev in src_events:
        if ev.technique == "slap":
            out.append(_slap_event_for_voicing(dst_voicing, ev.beat_offset))
            continue
        new_notes: List[StringFret] = []
        used_s: set[int] = set()
        for idx_n, sf in enumerate(ev.notes):
            if sf.string == src_bass_s or (idx_n == 0 and sf.string >= 5):
                s_pick, f_pick = dst_bass
            elif sf.string in dst_by_str:
                s_pick, f_pick = sf.string, dst_by_str[sf.string]
            else:
                # Nearest available upper string in destination voicing
                cand = min(dst_upper, key=lambda pair: abs(pair[0] - sf.string))
                s_pick, f_pick = cand
            if s_pick not in used_s:
                used_s.add(s_pick)
                new_notes.append(StringFret(string=s_pick, fret=f_pick))
        new_notes.sort(key=lambda n: -n.string)
        if new_notes:
            out.append(
                TabEvent(
                    beat_offset=ev.beat_offset,
                    duration_beats=ev.duration_beats,
                    event_type=ev.event_type,
                    notes=new_notes,
                    accent=ev.accent,
                    technique=ev.technique,
                )
            )
    return out


def _clone_phrase_surgical(
    spec: SongSpec,
    src_start_bar: int,
    src_end_bar: int,
    target_starts: Sequence[int],
    keep_target_chords: bool = True,
) -> Tuple[SongSpec, str]:
    """Copy exact playing phrasing from src bars onto one or more target bar ranges."""
    updated = spec.model_copy(deep=True)
    n_bars = len(updated.measures)
    s0 = max(0, src_start_bar - 1)
    s1 = min(n_bars - 1, max(s0, src_end_bar - 1))
    span_len = s1 - s0 + 1
    applied_ranges: List[str] = []

    for t_start_1based in target_starts:
        t0 = max(0, int(t_start_1based) - 1)
        if t0 >= n_bars or t0 == s0:
            continue
        copied = 0
        for offset in range(span_len):
            if t0 + offset >= n_bars:
                break
            src_m = updated.measures[s0 + offset]
            dst_m = updated.measures[t0 + offset]
            src_sym = src_m.play_chords[0].symbol if src_m.play_chords else "N"
            dst_sym = dst_m.play_chords[0].symbol if dst_m.play_chords else "N"
            if not keep_target_chords:
                dst_m.play_chords = [c.model_copy(deep=True) for c in src_m.play_chords]
                dst_sym = src_sym
            src_v = _voicing_for_measure(updated, src_m, 0.0)
            dst_v = _voicing_for_measure(updated, dst_m, 0.0)
            dst_m.events = _remap_events_to_voicing(
                src_m.events, src_v, dst_v, same_chord=(src_sym == dst_sym)
            )
            dst_m.pattern_name = f"同步自第{s0 + 1}–{s1 + 1}小节"
            copied += 1
        if copied:
            applied_ranges.append(f"第{t0 + 1}–{t0 + copied}小节")

    if not applied_ranges:
        return updated, "未找到可同步的目标小节范围"
    return updated, f"已将第 {s0 + 1}–{s1 + 1} 小节指法同步到 {'、'.join(applied_ranges)}"


def _revoice_measures_surgical(
    spec: SongSpec,
    start_bar: int,
    end_bar: int,
    max_fret: int = 5,
) -> Tuple[SongSpec, str]:
    """Shift high-fret notes (> max_fret) down to lower ergonomic frets preserving sounding pitch."""
    updated = spec.model_copy(deep=True)
    s_i = max(0, start_bar - 1)
    e_i = min(len(updated.measures) - 1, end_bar - 1)
    capo = updated.meta.capo
    moved_notes = 0

    for idx in range(s_i, e_i + 1):
        m = updated.measures[idx]
        # Prefer lower-fret chord diagram if available
        for c in m.play_chords:
            if c.symbol and c.symbol != "N":
                opts = get_voicing_options(c.symbol)
                low_opts = [o for o in opts if max([f for f in o.frets if f > 0] or [0]) <= max_fret]
                if low_opts and updated.chord_diagrams is not None:
                    updated.chord_diagrams[c.symbol] = low_opts[0]

        for ev in m.events:
            if ev.technique == "slap":
                continue
            used_strings: set[int] = set()
            new_sf: List[StringFret] = []
            for sf in ev.notes:
                if sf.fret <= max_fret:
                    used_strings.add(sf.string)
                    new_sf.append(sf)
                    continue
                target_midi = STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret
                # Find equivalent pitch on another string within 0..max_fret (or octave down if needed)
                best_cand: Optional[Tuple[int, int]] = None
                for cand_midi in (target_midi, target_midi - 12):
                    for s_idx in range(6):
                        s_num = 6 - s_idx
                        if s_num in used_strings:
                            continue
                        f_cand = cand_midi - (STANDARD_TUNING_MIDI[s_idx] + capo)
                        if 0 <= f_cand <= max_fret:
                            best_cand = (s_num, f_cand)
                            break
                    if best_cand is not None:
                        break
                if best_cand is not None:
                    used_strings.add(best_cand[0])
                    new_sf.append(StringFret(string=best_cand[0], fret=best_cand[1]))
                    moved_notes += 1
                else:
                    used_strings.add(sf.string)
                    new_sf.append(sf)
            new_sf.sort(key=lambda n: -n.string)
            ev.notes = new_sf

    bar_lbl = f"第 {s_i + 1} 小节" if s_i == e_i else f"第 {s_i + 1}–{e_i + 1} 小节"
    return updated, f"{bar_lbl}降把位至 ≤{max_fret} 品（优化 {moved_notes} 处高把位音符）"


def _delete_or_edit_beat_surgical(
    spec: SongSpec,
    measure_1based: int,
    beats: Sequence[float],
    action: str = "delete",
) -> Tuple[SongSpec, str]:
    """Delete or change articulation of events on exact beat offset(s) of a specific measure."""
    updated = spec.model_copy(deep=True)
    m_idx = max(0, min(len(updated.measures) - 1, int(measure_1based) - 1))
    m = updated.measures[m_idx]
    target_beats = [float(b) for b in beats]
    touched = 0

    if action == "delete":
        kept: List[TabEvent] = []
        for ev in m.events:
            if any(abs(ev.beat_offset - tb) <= 0.14 for tb in target_beats):
                touched += 1
            else:
                kept.append(ev)
        m.events = kept
        return updated, f"已删除第 {m_idx + 1} 小节 {touched} 处指定拍点音符"

    for ev in m.events:
        if any(abs(ev.beat_offset - tb) <= 0.14 for tb in target_beats):
            if action == "slap":
                voicing = _voicing_for_measure(updated, m, ev.beat_offset)
                slap_ev = _slap_event_for_voicing(voicing, ev.beat_offset)
                ev.event_type = slap_ev.event_type
                ev.notes = slap_ev.notes
                ev.technique = "slap"
            elif action in {"strum_down", "strum_up", "pluck"}:
                ev.event_type = action  # type: ignore[assignment]
                if ev.technique == "slap":
                    ev.technique = "let_ring"
            touched += 1

    return updated, f"已调整第 {m_idx + 1} 小节 {touched} 处拍点奏法 → {_EVENT_TYPE_ZH.get(action, action)}"


def _reharmonize_spec_rich(
    spec: SongSpec, target_section: Optional[SectionType] = None
) -> Tuple[SongSpec, List[str]]:
    """Enrich plain diatonic triads musically into maj7 / m7 / add9 voicings."""
    updated = spec.model_copy(deep=True)
    key_raw = (updated.meta.play_key or "C").strip()
    is_minor_key = key_raw.endswith("m")
    tonic_str = key_raw[:-1] if is_minor_key else key_raw
    tonic_pc = NOTE_TO_PC.get(tonic_str, 0)

    if is_minor_key:
        maj7_roots = {(tonic_pc + 3) % 12, (tonic_pc + 8) % 12}
        m7_roots = {tonic_pc, (tonic_pc + 5) % 12, (tonic_pc + 7) % 12}
    else:
        maj7_roots = {tonic_pc, (tonic_pc + 5) % 12}
        m7_roots = {(tonic_pc + 2) % 12, (tonic_pc + 4) % 12, (tonic_pc + 9) % 12}

    upgraded_pairs: Dict[str, str] = {}
    for m in updated.measures:
        if target_section and m.section != target_section:
            continue
        changed_bar = False
        new_play: List[ChordSpan] = []
        for c in m.play_chords:
            sym = c.symbol
            parsed = parse_chord(sym)
            new_sym = sym
            if parsed is not None and not parsed.bass:
                if parsed.quality == "" and parsed.root_pc in maj7_roots:
                    new_sym = f"{parsed.root}maj7"
                elif parsed.quality == "m" and parsed.root_pc in m7_roots:
                    new_sym = f"{parsed.root}m7"
                elif parsed.quality == "" and (parsed.root_pc - tonic_pc) % 12 == 7:
                    new_sym = f"{parsed.root}add9"
            if new_sym != sym:
                upgraded_pairs[sym] = new_sym
                changed_bar = True
            new_play.append(
                ChordSpan(
                    symbol=new_sym,
                    beat_offset=c.beat_offset,
                    duration_beats=c.duration_beats,
                    confidence=c.confidence,
                )
            )
        if changed_bar:
            m.play_chords = new_play
            for c in new_play:
                if c.symbol and c.symbol != "N" and c.symbol not in updated.chord_diagrams:
                    updated.chord_diagrams[c.symbol] = get_voicing(c.symbol)

    if upgraded_pairs:
        for m in updated.measures:
            if target_section and m.section != target_section:
                continue
            if m.pattern_id in PATTERNS:
                updated = patch_measure_in_spec(
                    updated,
                    m.index,
                    MeasurePatchRequest(
                        play_chords=m.play_chords,
                        pattern_id=m.pattern_id,
                        apply_scope="measure",
                    ),
                )

    changes = [f"{a} → {b}" for a, b in upgraded_pairs.items()]
    return updated, changes


def _pick_pattern_id(intent: str, beats_per_measure: int) -> str:
    if beats_per_measure == 3:
        return "arp_34_waltz" if "分解" in intent or "arp" in intent else "strum_34_folk"
    low = intent.lower()
    if any(k in low for k in ["16分", "十六分", "r&b", "切分", "funk"]):
        return "strum_44_16th_rnb_mute" if any(k in low for k in ["切音", "拍弦", "闷音", "mute"]) else "strum_44_16th_pop"
    if any(k in low for k in ["切音", "拍弦", "闷音", "mute"]):
        return "strum_44_pop_mute"
    if any(k in low for k in ["柔和", "抒情", "慢分解", "ballad", "gentle"]):
        return "arp_44_ballad_gentle"
    if any(k in low for k in ["分解", "指弹", "抓弦", "arp", "pluck"]):
        return "arp_44_folk_1"
    if any(k in low for k in ["扫弦", "律动", "强劲", "strum"]):
        return "strum_44_pop_mute" if any(k in low for k in ["律动", "动感", "流行"]) else "strum_44_folk"
    return "strum_44_folk"


def _apply_structured_actions(
    spec: SongSpec,
    actions: Sequence[Dict[str, Any]],
    rearrange_cb: Callable[..., SongSpec],
) -> Tuple[SongSpec, List[str], List[Dict[str, Any]]]:
    """Safely execute structured AI tool actions against the active SongSpec."""
    cur = spec
    applied: List[str] = []
    player_actions: List[Dict[str, Any]] = []

    for act in actions:
        if not isinstance(act, dict):
            continue
        kind = str(act.get("type", "")).strip().lower()
        try:
            if kind == "rearrange":
                capo = act.get("capo")
                if capo is not None:
                    capo = max(0, min(7, int(capo)))
                diff = act.get("difficulty")
                if diff not in {None, "beginner", "standard", "advanced"}:
                    diff = None
                style = act.get("arrangement_style")
                if style not in {None, "auto", "transcribe", "faithful", "simple_strum", "pop_arrange"}:
                    style = None
                cur = rearrange_cb(cur, capo=capo, difficulty=diff, arrangement_style=style)
                parts = []
                if capo is not None:
                    parts.append(f"Capo {capo}品")
                if diff:
                    parts.append(f"难度={diff}")
                if style:
                    parts.append(f"模式={style}")
                if parts:
                    applied.append("重新编配：" + " / ".join(parts))

            elif kind == "reharmonize":
                sec = act.get("section")
                if sec not in {"intro", "verse", "pre_chorus", "chorus", "interlude", "bridge", "outro"}:
                    sec = None
                cur, pairs = _reharmonize_spec_rich(cur, target_section=sec)
                if pairs:
                    applied.append("和声七和弦润色：" + "、".join(pairs[:6]))

            elif kind == "set_pattern":
                pat_id = str(act.get("pattern_id", ""))
                if pat_id not in PATTERNS:
                    pat_id = _pick_pattern_id(pat_id, cur.meta.beats_per_measure)
                section = act.get("section")
                start_bar = act.get("start_bar")
                end_bar = act.get("end_bar")
                if start_bar is not None and end_bar is not None:
                    s_i = max(0, int(start_bar) - 1)
                    e_i = min(len(cur.measures) - 1, int(end_bar) - 1)
                    for i in range(s_i, e_i + 1):
                        cur = patch_measure_in_spec(
                            cur, i, MeasurePatchRequest(pattern_id=pat_id, apply_scope="measure")
                        )
                    applied.append(f"第 {s_i + 1}–{e_i + 1} 小节节奏型 → {PATTERNS[pat_id].name_zh}")
                elif section == "all":
                    if cur.measures:
                        cur = patch_measure_in_spec(
                            cur, 0, MeasurePatchRequest(pattern_id=pat_id, apply_scope="all")
                        )
                        applied.append(f"全曲节奏型 → {PATTERNS[pat_id].name_zh}")
                elif section:
                    target_indices = [m.index for m in cur.measures if m.section == section]
                    for i in target_indices:
                        cur = patch_measure_in_spec(
                            cur, i, MeasurePatchRequest(pattern_id=pat_id, apply_scope="measure")
                        )
                    if target_indices:
                        applied.append(f"所有「{section}」段落（{len(target_indices)} 小节）→ {PATTERNS[pat_id].name_zh}")

            elif kind == "set_chord":
                m_start = max(1, int(act.get("measure", 1)))
                m_end = max(m_start, int(act.get("end_measure") or m_start))
                c1 = str(act.get("chord1", "")).strip()
                c2 = str(act.get("chord2", "")).strip()
                if c1:
                    beats = cur.meta.beats_per_measure
                    spans = (
                        [
                            ChordSpan(symbol=c1, beat_offset=0.0, duration_beats=beats / 2, confidence=1.0),
                            ChordSpan(symbol=c2, beat_offset=beats / 2, duration_beats=beats / 2, confidence=1.0),
                        ]
                        if c2
                        else [ChordSpan(symbol=c1, beat_offset=0.0, duration_beats=float(beats), confidence=1.0)]
                    )
                    for bar_n in range(m_start, min(len(cur.measures), m_end) + 1):
                        cur = patch_measure_in_spec(
                            cur, bar_n - 1, MeasurePatchRequest(play_chords=spans, apply_scope="measure")
                        )
                    lbl = f"第 {m_start} 小节" if m_start == m_end else f"第 {m_start}–{m_end} 小节"
                    applied.append(f"{lbl}和弦 → {c1}" + (f" / {c2}" if c2 else ""))

            elif kind == "simplify_measure":
                sb = int(act.get("start_bar") or act.get("measure") or 1)
                eb = int(act.get("end_bar") or sb)
                sub = str(act.get("max_subdivision") or "8th").lower()
                keep_sl = bool(act.get("keep_slaps", True))
                cur, msg = _simplify_measures_surgical(cur, sb, eb, max_subdivision=sub, keep_slaps=keep_sl)
                applied.append(msg)

            elif kind == "edit_slap":
                sb = int(act.get("start_bar") or act.get("measure") or 1)
                eb = int(act.get("end_bar") or sb)
                beats_arg = act.get("beats")
                mode = str(act.get("mode") or "add").lower()
                cur, msg = _edit_slaps_surgical(cur, sb, eb, beats=beats_arg, mode=mode)
                applied.append(msg)

            elif kind == "clone_phrase":
                sb = int(act.get("src_start_bar", 1))
                eb = int(act.get("src_end_bar", sb))
                targets = act.get("target_starts") or []
                if isinstance(targets, (int, float)):
                    targets = [int(targets)]
                keep_ch = bool(act.get("keep_target_chords", True))
                cur, msg = _clone_phrase_surgical(cur, sb, eb, target_starts=targets, keep_target_chords=keep_ch)
                applied.append(msg)

            elif kind == "revoice_measure":
                sb = int(act.get("start_bar") or act.get("measure") or 1)
                eb = int(act.get("end_bar") or len(cur.measures))
                mf = max(3, min(12, int(act.get("max_fret") or 5)))
                cur, msg = _revoice_measures_surgical(cur, sb, eb, max_fret=mf)
                applied.append(msg)

            elif kind == "delete_or_edit_beat":
                m_num = int(act.get("measure", 1))
                b_list = act.get("beats") or []
                if isinstance(b_list, (int, float)):
                    b_list = [float(b_list)]
                b_act = str(act.get("action") or "delete").lower()
                cur, msg = _delete_or_edit_beat_surgical(cur, m_num, beats=b_list, action=b_act)
                applied.append(msg)

            elif kind == "player_control":
                player_actions.append(act)
                desc = []
                if "speed" in act:
                    desc.append(f"速度 {act['speed']}×")
                if "loop_start_bar" in act and "loop_end_bar" in act:
                    desc.append(f"循环第 {int(act['loop_start_bar']) + 1}–{int(act['loop_end_bar']) + 1} 小节")
                if act.get("count_in") is True:
                    desc.append("开启预备拍")
                if desc:
                    applied.append("练琴设置：" + "，".join(desc))
        except Exception as exc:
            logger.warning("Skipped malformed AI action %s: %s", act, exc)

    return cur, applied, player_actions


def _build_llm_messages(
    message: str,
    spec: SongSpec,
    summary: Dict[str, Any],
    history: Sequence[Dict[str, str]],
    selected_measure: Optional[int],
) -> List[Dict[str, str]]:
    """Build rich, score-grounded chat messages with exact TAB vision for focused measures."""
    compact_summary = {
        k: v for k, v in summary.items() if k not in {"section_spans", "open_chords"}
    }
    focus_indices = _extract_focus_measures(spec, message, selected_measure, max_bars=8)
    tab_lines = [format_measure_tab_detail(spec.measures[i]) for i in focus_indices]
    focus_hint = (
        f"用户当前界面选中的小节：第 {selected_measure + 1} 小节（如果用户说「这一小节/当前小节」，就指第 {selected_measure + 1} 小节）。\n"
        if selected_measure is not None and 0 <= selected_measure < len(spec.measures)
        else ""
    )
    pattern_list = [f"{p.pattern_id}({p.name_zh})" for p in PATTERNS.values()]

    sys_prompt = (
        "你是 StrumCraft 专业原声吉他编配与改谱助手。你真正能看懂当前六线谱的每一拍、弦、品、拍弦和和弦走向，并能精准修改谱面。\n"
        f"【全曲摘要】\n{json.dumps(compact_summary, ensure_ascii=False)}\n"
        f"{focus_hint}"
        "【重点小节真实六线谱（beat 0.00=第1拍, 1.00=第2拍, 2.00=第3拍, 3.00=第4拍）】\n"
        + "\n".join(tab_lines)
        + f"\n【可用节奏型 pattern_id】：{', '.join(pattern_list)}\n\n"
        "【回答规范】\n"
        "1. 每次回复必须先用 2–4 句自然、准确、简洁的中文直接回答用户（结合真实弦/品/拍点分析，或说明具体改动，严禁只输出代码块、不要复读全部拍点列表）。\n"
        "2. 仅当用户明确要求修改曲谱或控制播放器时，在中文回复末尾另起一行附加严格合法的 JSON 代码块（必须用双引号、无注释、无尾逗号，参数严格按用户实际提到的小节号填写，禁止照抄示例数字）：\n"
        "```json\n{\"actions\": [...]}\n```\n"
        "【工具列表】（小节号 1 起始；player_control 的 loop_start_bar/loop_end_bar 为 0 起始）：\n"
        "- 精准简化碎音：{\"type\":\"simplify_measure\",\"start_bar\":1,\"end_bar\":1,\"max_subdivision\":\"8th\",\"keep_slaps\":true}\n"
        "- 增删/替换拍弦：{\"type\":\"edit_slap\",\"start_bar\":1,\"end_bar\":1,\"beats\":[1.0,3.0],\"mode\":\"add\"}\n"
        "  (mode 可选 \"add\" | \"remove\" | \"replace\"；第2拍=1.0，第4拍=3.0)\n"
        "- 同步/复制乐句指法：{\"type\":\"clone_phrase\",\"src_start_bar\":1,\"src_end_bar\":4,\"target_starts\":[9],\"keep_target_chords\":true}\n"
        "- 降把位限制品格：{\"type\":\"revoice_measure\",\"start_bar\":1,\"end_bar\":8,\"max_fret\":5}\n"
        "- 删改某小节拍点：{\"type\":\"delete_or_edit_beat\",\"measure\":1,\"beats\":[0.25],\"action\":\"delete\"}\n"
        "- 修改和弦：{\"type\":\"set_chord\",\"measure\":1,\"end_measure\":1,\"chord1\":\"G\",\"chord2\":\"\"}\n"
        "- 替换节奏型：{\"type\":\"set_pattern\",\"section\":\"chorus\",\"pattern_id\":\"strum_44_pop_mute\",\"start_bar\":null,\"end_bar\":null}\n"
        "- 七和弦润色：{\"type\":\"reharmonize\",\"section\":null}\n"
        "- 全局换品/难度/模式：{\"type\":\"rearrange\",\"capo\":1,\"difficulty\":\"beginner\",\"arrangement_style\":\"transcribe\"}\n"
        "- 控制播放器：{\"type\":\"player_control\",\"speed\":0.75,\"loop_start_bar\":0,\"loop_end_bar\":3,\"loop_enabled\":true,\"count_in\":true,\"seek_bar\":0}\n"
        "3. 如果用户只是提问、分析、诊断或聊乐理，不要输出 ```json 代码块。"
    )

    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for h in list(history)[-6:]:
        role = h.get("role", "user")
        if role in {"user", "assistant"} and h.get("content"):
            msgs.append({"role": role, "content": str(h["content"])[:700]})
    msgs.append({"role": "user", "content": message})
    return msgs


def _extract_actions_from_json_blob(blob: str) -> List[Dict[str, Any]]:
    cleaned = re.sub(r"//[^\n]*", "", blob)
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return []
    if isinstance(parsed, dict):
        if isinstance(parsed.get("actions"), list):
            return [a for a in parsed["actions"] if isinstance(a, dict)]
        if "type" in parsed:
            return [parsed]
    elif isinstance(parsed, list):
        return [a for a in parsed if isinstance(a, dict) and "type" in a]
    return []


def _parse_llm_reply_and_actions(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    actions: List[Dict[str, Any]] = []
    clean_reply = (content or "").strip()

    m = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", clean_reply, flags=re.S)
    if m:
        actions = _extract_actions_from_json_blob(m.group(1))
        clean_reply = (clean_reply[: m.start()] + clean_reply[m.end() :]).strip()
    else:
        m2 = re.search(r'(\{\s*"actions"\s*:\s*\[.*?\]\s*\})\s*$', clean_reply, flags=re.S)
        if m2:
            actions = _extract_actions_from_json_blob(m2.group(1))
            clean_reply = clean_reply[: m2.start()].strip()

    # Strip stray prompt-echo lines referencing JSON blocks so the user sees clean natural prose
    clean_reply = re.sub(
        r"(?:以下是[^。\n]*JSON[^。\n]*[:：]?|JSON\s*代码(?:块)?(?:如下)?[:：]?)\s*",
        "",
        clean_reply,
        flags=re.I,
    ).strip()

    if not clean_reply and actions:
        clean_reply = "已按你的要求完成曲谱调整，请查看谱面与下方生效改动。"
    return clean_reply, actions


def _is_pure_question_not_edit(message: str) -> bool:
    """True if the user is asking for explanation/diagnosis/advice rather than an immediate edit."""
    low = message.strip().lower()
    edit_verbs = (
        "帮我改", "改成", "换成", "改为", "设为", "简化", "精简", "补上", "加上", "添加",
        "删掉", "删除", "去掉", "移除", "复制", "同步", "套用", "降到", "降把位", "润色",
        "切回", "切换", "换到", "循环", "慢练", "倍速", "放慢", "把第", "把主歌", "把副歌", "把全曲",
    )
    if any(v in low for v in edit_verbs):
        return False
    question_cues = ("为什么", "怎么", "建议", "诊断", "检查", "分析", "什么调", "解释", "意思", "区别", "？", "?")
    return any(q in low for q in question_cues)


def _call_external_llm(
    msgs: Sequence[Dict[str, str]],
    llm_config: Dict[str, str],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Call an OpenAI-compatible Chat Completions endpoint (OpenAI / DeepSeek / Gemini / Ollama)."""
    base_url = (llm_config.get("base_url") or "").strip().rstrip("/")
    api_key = (llm_config.get("api_key") or "").strip()
    model = (llm_config.get("model") or "").strip()
    if not base_url or not model:
        return None
    if not base_url.endswith("/chat/completions"):
        endpoint = f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions"
    else:
        endpoint = base_url

    payload = json.dumps(
        {"model": model, "messages": list(msgs), "temperature": 0.32},
        ensure_ascii=False,
    ).encode("utf-8")

    headers = {"Content-Type": "application/json", "User-Agent": "StrumCraft/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = raw["choices"][0]["message"]["content"]
    except Exception as exc:
        logger.warning("External LLM call failed (%s), falling back", exc)
        return None

    return _parse_llm_reply_and_actions(content)


def _run_builtin_copilot(
    message: str,
    spec: SongSpec,
    summary: Dict[str, Any],
    selected_measure: Optional[int] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministic fallback engine (used in unit tests or if local MLX LLM is unavailable)."""
    text = message.strip()
    low = text.lower()
    actions: List[Dict[str, Any]] = []
    cur_bar = (selected_measure + 1) if (selected_measure is not None and 0 <= selected_measure < len(spec.measures)) else None

    def _target_bar_range() -> Tuple[int, int]:
        m_rng = re.search(r"第?\s*(\d+)\s*[-–—到至~]\s*(\d+)\s*小节", text)
        if m_rng:
            return int(m_rng.group(1)), int(m_rng.group(2))
        m_one = re.search(r"第\s*(\d+)\s*小节", text)
        if m_one:
            b = int(m_one.group(1))
            return b, b
        if cur_bar is not None:
            return cur_bar, cur_bar
        return 1, len(spec.measures)

    # 1. Surgical Simplify Measure
    if any(k in low for k in ["简化", "碎音", "太挤", "精简", "清爽"]):
        sb, eb = _target_bar_range()
        sub = "quarter" if "四分" in low else "8th"
        actions.append({"type": "simplify_measure", "start_bar": sb, "end_bar": eb, "max_subdivision": sub, "keep_slaps": True})
        return f"已精简第 **{sb}–{eb} 小节** 的过密碎音，保留了第 1 拍低音与核心拍弦律动。", actions

    # 2. Surgical Edit Slap
    if "拍弦" in low and any(k in low for k in ["加", "补", "删", "去", "移除", "替换", "放"]):
        sb, eb = _target_bar_range()
        mode = "remove" if any(k in low for k in ["删", "去", "移除", "取消"]) else "add"
        beats: List[float] = []
        for bm in re.finditer(r"([1-4])\s*拍", text):
            beats.append(float(int(bm.group(1)) - 1))
        if not beats and ("2、4" in text or "2,4" in text or "二四" in text):
            beats = [1.0, 3.0]
        actions.append({"type": "edit_slap", "start_bar": sb, "end_bar": eb, "beats": beats or [1.0, 3.0], "mode": mode})
        return f"已更新第 **{sb}–{eb} 小节** 的拍弦（拍✕）标记。", actions

    # 3. Surgical Clone Phrase
    m_clone = re.search(r"第?\s*(\d+)\s*[-–到至~]\s*(\d+)\s*小节.*?(?:复制|同步|套用).*?第?\s*(\d+)", text)
    if m_clone:
        sb, eb = int(m_clone.group(1)), int(m_clone.group(2))
        targets = [int(x) for x in re.findall(r"(\d+)", text[m_clone.start(3) :])]
        # Keep only plausible start bars (e.g., from "13-16、21-24" take start of each range)
        clean_targets: List[int] = []
        for rng in re.finditer(r"(\d+)(?:\s*[-–到至~]\s*\d+)?", text[m_clone.start(3) :]):
            clean_targets.append(int(rng.group(1)))
        actions.append({"type": "clone_phrase", "src_start_bar": sb, "src_end_bar": eb, "target_starts": clean_targets or targets[:1], "keep_target_chords": True})
        return f"已将第 **{sb}–{eb} 小节** 的演奏指法同步至目标重复乐句。", actions

    # 4. Surgical Revoice / Lower Frets
    if any(k in low for k in ["降把位", "品以内", "品内", "高把位降", "低把位"]):
        sb, eb = _target_bar_range()
        m_f = re.search(r"(\d+)\s*品", text)
        mf = int(m_f.group(1)) if m_f else 5
        actions.append({"type": "revoice_measure", "start_bar": sb, "end_bar": eb, "max_fret": mf})
        return f"已将第 **{sb}–{eb} 小节** 的高把位音符整体重排至 **{mf} 品以内**。", actions

    # 5. Explicit chord edit on a specific measure
    m_chord = re.search(
        r"第\s*(\d+)\s*小节.*?(?:改成|换成|改为|设为)\s*([A-G][#b]?(?:maj7|m7|dim7|dim|aug|sus2|sus4|add9|m|7|6|9)?(?:/[A-G][#b]?)?)",
        text,
    )
    if m_chord:
        bar_n = int(m_chord.group(1))
        chord_sym = m_chord.group(2)
        actions.append({"type": "set_chord", "measure": bar_n, "chord1": chord_sym})
        return f"已将第 {bar_n} 小节的和弦更新为 **{chord_sym}**，并同步刷新了六线谱指法与和弦图。", actions

    # 6. Explicit Capo / Transpose / Beginner Zero-Barre
    m_capo = re.search(r"(?:capo|变调夹|夹)\s*(\d)\s*品?", low)
    if m_capo or any(k in low for k in ["降难度", "新手", "零横按", "太难", "简单一点", "最好按", "推荐变调夹"]):
        best_c = summary["recommended_capo"]
        target_capo = max(0, min(7, int(m_capo.group(1)) if m_capo else best_c))
        want_beginner = any(k in low for k in ["降难度", "新手", "零横按", "太难", "简单"])
        act: Dict[str, Any] = {"type": "rearrange", "capo": target_capo}
        if want_beginner:
            act["difficulty"] = "beginner"
        actions.append(act)
        reason = summary["recommended_capo_reason"]
        reply = f"已为你切换至 **Capo {target_capo} 品**"
        if want_beginner:
            reply += " 并开启 **新手零横按** 难度"
        reply += f"。\n\n{f'💡 {reason}' if reason else '和弦图、六线谱把位与实时指板已全部同步重算。'}"
        return reply, actions

    # 7. Reharmonize
    if any(k in low for k in ["润色", "七和弦", "丰富", "高级和弦", "爵士", "reharmonize", "maj7", "m7"]):
        target_sec = next((sec_key for alias, sec_key in SECTION_ALIASES.items() if alias in low), None)
        actions.append({"type": "reharmonize", "section": target_sec})
        scope_zh = f"「{target_sec}」段落" if target_sec else "全曲"
        return f"已按 **{summary['play_key']} 调顺阶和声** 对{scope_zh}进行了七和弦润色。", actions

    # 8. Pattern edit
    if any(k in low for k in ["改成", "换成", "改为", "加扫弦", "加分解", "加切音", "扫弦", "分解", "节奏型"]) and not any(
        k in low for k in ["怎么练", "计划", "什么调", "诊断", "检查"]
    ):
        pat_id = _pick_pattern_id(text, spec.meta.beats_per_measure)
        m_range = re.search(r"第?\s*(\d+)\s*[-–到至~]\s*(\d+)\s*小节", text)
        if m_range:
            s_b, e_b = int(m_range.group(1)), int(m_range.group(2))
            actions.append({"type": "set_pattern", "start_bar": s_b, "end_bar": e_b, "pattern_id": pat_id})
            return f"已将第 **{s_b}–{e_b} 小节** 调整为「**{PATTERNS[pat_id].name_zh}**」。", actions
        target_sec: Optional[str] = next((sec_key for alias, sec_key in SECTION_ALIASES.items() if alias in low), None)
        if target_sec is None and ("全曲" in low or "整首" in low):
            target_sec = "all"
        if target_sec is None:
            target_sec = "chorus" if any(k in low for k in ["扫弦", "强劲", "律动"]) else "verse"
        actions.append({"type": "set_pattern", "section": target_sec, "pattern_id": pat_id})
        return f"已将目标段落调整为「**{PATTERNS[pat_id].name_zh}**」。", actions

    # 9. Practice speed + loop
    if any(k in low for k in ["慢练", "放慢", "倍速", "循环", "loop", "0.5", "0.75"]):
        p_act: Dict[str, Any] = {"type": "player_control", "count_in": True}
        if "0.5" in low:
            p_act["speed"] = 0.5
        elif "0.75" in low or "慢" in low:
            p_act["speed"] = 0.75
        elif "1.25" in low:
            p_act["speed"] = 1.25

        chosen_span = None
        for alias, sec_key in SECTION_ALIASES.items():
            if alias in low:
                chosen_span = next((sp for sp in summary["section_spans"] if sp["section"] == sec_key), None)
                if chosen_span:
                    break
        if chosen_span is None and summary["section_spans"]:
            chosen_span = next(
                (sp for sp in summary["section_spans"] if sp["section"] in {"verse", "chorus"}),
                summary["section_spans"][0],
            )
        if chosen_span:
            p_act["loop_start_bar"] = chosen_span["start_idx"]
            p_act["loop_end_bar"] = chosen_span["end_idx"]
            p_act["loop_enabled"] = True
            p_act["seek_bar"] = chosen_span["start_idx"]
        actions.append(p_act)
        return "已为你配置好专攻慢练与 A–B 段落循环，按 `Space` 即可跟弹。", actions

    # 10. Playability Diagnosis (with real focused bar inspection!)
    if any(k in low for k in ["检查", "诊断", "错音", "不顺手", "难", "问题", "横按", "把位", "mistakes"]):
        barre_str = "、".join(summary["barre_chords"][:6]) if summary["barre_chords"] else "无（全开放和弦）"
        hi_str = "第 " + "、".join(str(b) for b in summary["high_fret_bars"][:6]) + " 小节" if summary["high_fret_bars"] else "无明显高把位跨度"
        dense_str = "第 " + "、".join(str(b) for b in summary["dense_bars"][:6]) + " 小节" if summary["dense_bars"] else "全曲密度适中"
        focus_detail = ""
        if cur_bar is not None:
            focus_detail = f"\n- **当前聚焦小节**：`{format_measure_tab_detail(spec.measures[cur_bar - 1])}`"
        return (
            f"已扫描《**{summary['title']}**》全部 {summary['total_measures']} 小节：\n\n"
            f"- **横按和弦（{len(summary['barre_chords'])} 个）**：{barre_str}\n"
            f"- **高把位段落（≥8 品）**：{hi_str}\n"
            f"- **音符最密集小节**：{dense_str}\n"
            f"- **技巧分布**：{summary['slap_bar_count']} 处拍弦、{summary['tech_bar_count']} 处击/勾/滑音{focus_detail}",
            [],
        )

    prog = summary["progression_roman"] or "多段和声进行"
    return (
        f"《**{summary['title']}**》原调 **{summary['original_key']}**，当前 **{summary['play_key']}（Capo {summary['capo']} 品）**，{summary['bpm']} BPM，核心进行 `{prog}`。\n\n"
        "你可以直接告诉我需要精修的具体小节，例如「简化第 25 小节碎音」「第 2、4 拍补上拍弦」「把第 5–8 小节指法同步到 13–16 小节」或「把高把位降到 5 品内」。",
        [],
    )


def handle_score_assistant(
    spec: SongSpec,
    message: str,
    rearrange_cb: Callable[..., SongSpec],
    history: Sequence[Dict[str, str]] = (),
    selected_measure: Optional[int] = None,
    llm_config: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Main entry point for the AI Score Assistant:
      1. External OpenAI-compatible LLM (if user explicitly configured API URL + model)
      2. Local Free Apple-Silicon MLX LLM (`Qwen2.5-7B-Instruct-4bit`) with full TAB vision & surgical tools
      3. Deterministic fallback engine (tests / non-MLX environments)
    """
    summary = summarize_score_for_ai(spec)
    msgs = _build_llm_messages(message, spec, summary, history, selected_measure)

    mode = "builtin"
    model_label = "快速规则回退"
    llm_res: Optional[Tuple[str, List[Dict[str, Any]]]] = None

    raw_text, used_label = chat_complete(
        messages=msgs,
        llm_config=llm_config,
        max_tokens=820,
        temperature=0.28,
        allow_local_fallback=True,
    )
    if raw_text:
        parsed_reply, parsed_actions = _parse_llm_reply_and_actions(raw_text)
        if parsed_reply or parsed_actions:
            llm_res = (parsed_reply, parsed_actions)
            model_label = used_label
            mode = "local_llm" if used_label.startswith("本地") else "llm"

    if llm_res is not None:
        reply, actions = llm_res
        # Guard 1: Pure Q&A / diagnosis questions must never mutate the score behind the user's back
        if actions and _is_pure_question_not_edit(message):
            actions = []
        # Guard 2: Hybrid tool-call reliability for compact local models (e.g. 3B):
        # If the user gave an explicit edit/control command and the local LLM agreed in prose
        # without emitting a JSON action block, recover the exact deterministic tool action!
        if mode == "local_llm" and not actions and not _is_pure_question_not_edit(message):
            _, fallback_actions = _run_builtin_copilot(
                message, spec, summary, selected_measure=selected_measure
            )
            if fallback_actions:
                actions = fallback_actions
    else:
        reply, actions = _run_builtin_copilot(message, spec, summary, selected_measure=selected_measure)

    updated_spec = spec
    applied_changes: List[str] = []
    player_actions: List[Dict[str, Any]] = []
    if actions:
        updated_spec, applied_changes, player_actions = _apply_structured_actions(
            spec, actions, rearrange_cb=rearrange_cb
        )

    spec_mutated = bool(
        applied_changes and any(a.get("type") != "player_control" for a in actions)
    )
    return {
        "reply": reply,
        "mode": mode,
        "model_label": model_label,
        "applied_changes": applied_changes,
        "player_actions": player_actions,
        "spec_updated": spec_mutated,
        "spec": updated_spec.model_dump() if spec_mutated else None,
    }
