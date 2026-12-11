"""Acoustic Guitar Polyphonic Sustain (`let ring`) & Fingerstyle Ergonomics Engine.

Extracted from `arrangement_critic.py` to keep physical playability & sustain rules modular:
  - Exact single-string cutoff (zero muddy same-string overlap)
  - Multi-string bass-anchor sustain (`let ring` in arpeggio/bridge/outro sections)
  - Percussive slap muting
  - Strict simultaneous <= 4-fret hand-span enforcement (never folding high-register single melody notes!)
  - Duplicate same-beat event deduplication & stray strum removal
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from backend.arranger.theory import STANDARD_TUNING_MIDI
from backend.schema import MeasureSpec, SongSpec, StringFret, TabEvent


@dataclass(frozen=True)
class StyleBoundaryPolicy:
    """Hard per-archetype musical guardrails enforced after song-style classification.

    Once a song is classified as pure strumming (`strum`), fingerstyle (`fingerstyle`),
    or mixed (`hybrid`), every downstream auditor, motif unifier, sustain optimizer, and
    LLM critic MUST obey these boundaries so techniques never leak across genres.
    """

    mode: str  # "strum" | "fingerstyle" | "hybrid"
    label_zh: str
    allow_single_note_high_injection: bool
    allow_strum_events: bool
    allow_off16_flatten: bool
    allow_polyphonic_let_ring: bool
    allow_fingerstyle_slap: bool


def resolve_style_boundary(spec: SongSpec) -> StyleBoundaryPolicy:
    """Resolve strict style boundaries from `spec.meta.guitar_play_style`, `arrangement_style`,
    and the actual ratio of strumming bars in the song."""
    active = [m for m in spec.measures if m.events]
    strum_ratio = (
        sum(1 for m in active if _bar_is_strum(m)) / max(1, len(active))
        if active
        else 0.0
    )
    play_style = (spec.meta.guitar_play_style or "").lower()
    arr_style = (spec.meta.arrangement_style or "").lower()

    if arr_style == "simple_strum" or (play_style == "strum" and strum_ratio >= 0.55) or strum_ratio >= 0.72:
        return StyleBoundaryPolicy(
            mode="strum",
            label_zh="纯扫弦律动边界（禁止插入单音抓弦/指弹拍弦，保留16分扫弦切分）",
            allow_single_note_high_injection=False,
            allow_strum_events=True,
            allow_off16_flatten=False,
            allow_polyphonic_let_ring=False,
            allow_fingerstyle_slap=False,
        )
    if strum_ratio < 0.30 and play_style != "strum":
        return StyleBoundaryPolicy(
            mode="fingerstyle",
            label_zh="指弹/分解律动边界（禁止孤立扫弦箭头，保留高把位旋律与自然延音）",
            allow_single_note_high_injection=True,
            allow_strum_events=False,
            allow_off16_flatten=True,
            allow_polyphonic_let_ring=True,
            allow_fingerstyle_slap=True,
        )
    return StyleBoundaryPolicy(
        mode="hybrid",
        label_zh="混合编配边界（扫弦小节禁插单音抓弦，分解小节禁混孤立扫弦）",
        allow_single_note_high_injection=False,
        allow_strum_events=True,
        allow_off16_flatten=False,
        allow_polyphonic_let_ring=True,
        allow_fingerstyle_slap=True,
    )


def _sf_midi(sf: StringFret, capo: int) -> int:
    return STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret


def _bar_is_strum(m: MeasureSpec) -> bool:
    pitched = [e for e in m.events if e.technique != "slap"]
    if not pitched:
        return False
    strums = [e for e in pitched if e.event_type in {"strum_down", "strum_up"}]
    return (len(strums) / len(pitched)) >= 0.55


def _refresh_pattern_name(m: MeasureSpec) -> str:
    prefix = ""
    if "】" in m.pattern_name:
        prefix = m.pattern_name.split("】", 1)[0] + "】"
    evs = m.events
    if not evs:
        return "休止留白 (纯人声/无吉他)"
    pitched = [e for e in evs if e.technique != "slap"]
    strums = [e for e in pitched if e.event_type in {"strum_down", "strum_up"}]
    is_strum = bool(pitched) and (len(strums) / len(pitched)) >= 0.55
    has_slap = any(e.technique == "slap" for e in evs)
    has_tech = any(e.technique in {"hammer", "pull", "slide"} for e in evs)
    if is_strum:
        # Preserve original unified strumming label if already descriptive (e.g. "16分统一扫弦 (↓ ↓ ↑ ...)")
        if "统一扫弦" in m.pattern_name:
            return m.pattern_name
        has_16th = any((int(round(e.beat_offset * 4.0)) % 2) == 1 for e in pitched)
        sub_lbl = "16分扫弦律动" if has_16th else "8分扫弦律动"
        body = f"{sub_lbl} ({len(evs)}下)"
    elif has_slap and has_tech:
        body = f"拍弦+击滑加花 ({len(evs)}音)"
    elif has_slap:
        body = f"拍弦指弹 ({len(evs)}音)"
    elif has_tech:
        body = f"击勾滑音 ({len(evs)}音)"
    else:
        body = f"分解抓弦 ({len(evs)}音)"
    return f"{prefix}{body}"


def _fix_impossible_stretch(m: MeasureSpec, capo: int) -> bool:
    """Enforce strictly playable simultaneous fret span (`max(frets) - min(frets) <= 4`)
    while preserving the highest melody voice on every pinch/chord."""
    changed = False
    for ev in m.events:
        if ev.technique == "slap":
            continue
        frets = [sf.fret for sf in ev.notes if sf.fret > 0]
        if len(frets) >= 2 and (max(frets) - min(frets)) > 4:
            sorted_ns = sorted(ev.notes, key=lambda sf: _sf_midi(sf, capo))
            hi = sorted_ns[-1]
            kept = [hi]
            for sf in reversed(sorted_ns[:-1]):
                cand_frets = [x.fret for x in kept if x.fret > 0]
                if sf.fret > 0:
                    cand_frets.append(sf.fret)
                if len(cand_frets) < 2 or (max(cand_frets) - min(cand_frets)) <= 4:
                    kept.append(sf)
            kept.sort(key=lambda sf: -sf.string)
            if len(kept) != len(ev.notes):
                ev.notes = kept
                if len(kept) <= 2 and ev.event_type in {"strum_down", "strum_up"}:
                    ev.event_type = "pluck"
                changed = True
    return changed


def optimize_polyphonic_sustain_and_let_ring(
    m: MeasureSpec,
    beats_per_measure: int = 4,
    is_arpeggio_section: bool = False,
) -> bool:
    """Enforce true acoustic guitar polyphonic sustain physics inside a measure:
      1. Zero impossible same-string overlap: plucking string `s` at beat `t2` ALWAYS terminates
         any prior ringing note on that exact string `s`.
      2. Percussive slap (`✕`) mutes all currently ringing strings cleanly at the slap beat.
      3. Natural `let ring` bass & chord sustain: in fingerstyle / arpeggio passages, Beat-1
         bass roots (`0.00`) and distinct-string arpeggio notes ring smoothly until re-plucked,
         slapped, chord-changed, or bar-end.
    """
    evs = m.events
    if not evs:
        return False

    evs.sort(key=lambda e: e.beat_offset)
    changed = False
    chord_change_beats = sorted(
        c.beat_offset for c in m.play_chords if c.beat_offset > 0.05
    )
    slap_beats = [e.beat_offset for e in evs if e.technique == "slap"]
    has_slap = bool(slap_beats)
    is_strum_bar = _bar_is_strum(m)

    for i, ev in enumerate(evs):
        if ev.technique == "slap" or ev.event_type == "rest":
            continue
        b0 = ev.beat_offset
        ev_strings = {sf.string for sf in ev.notes}

        cutoff = float(beats_per_measure)
        for cb in chord_change_beats:
            if cb > b0 + 0.05:
                cutoff = min(cutoff, cb)
                break
        for sb in slap_beats:
            if sb > b0 + 0.05:
                cutoff = min(cutoff, sb)
                break

        anchor_string = max(ev_strings) if ev_strings else None
        for j in range(i + 1, len(evs)):
            nxt = evs[j]
            if nxt.technique == "slap":
                continue
            nxt_b = nxt.beat_offset
            if nxt_b <= b0 + 0.02:
                continue
            nxt_strings = {sf.string for sf in nxt.notes}
            if len(ev_strings) == 1:
                if anchor_string in nxt_strings:
                    cutoff = min(cutoff, nxt_b)
                    break
            else:
                if (anchor_string in nxt_strings) or ev_strings.issubset(nxt_strings):
                    cutoff = min(cutoff, nxt_b)
                    break

        max_phys_dur = round(max(0.25, cutoff - b0), 3)
        old_dur = ev.duration_beats
        new_dur = min(old_dur, max_phys_dur)

        if not is_strum_bar:
            is_b1_bass = b0 <= 0.05 and any(sf.string >= 4 for sf in ev.notes)
            if is_arpeggio_section and not has_slap:
                target_cap = 3.5 if is_b1_bass else 1.75
                if len(evs) <= 3:
                    target_cap = float(beats_per_measure) - b0
                desired = min(max_phys_dur, target_cap)
                if desired > new_dur + 0.12:
                    new_dur = round(desired, 3)
                    if ev.technique not in {"hammer", "pull", "slide", "palm_mute"}:
                        ev.technique = "let_ring"
            elif is_b1_bass and max_phys_dur >= 0.95 and new_dur < 0.95:
                new_dur = round(min(max_phys_dur, 1.5), 3)

        new_dur = round(max(0.25, min(float(beats_per_measure) - b0, new_dur)), 3)
        if abs(new_dur - old_dur) >= 0.04:
            ev.duration_beats = new_dur
            changed = True

    return changed


def clean_fingerstyle_ergonomics(
    m: MeasureSpec,
    capo: int,
    remove_stray_strums: bool = True,
) -> bool:
    """Clean up unplayable ergonomics inside a fingerstyle/arpeggio measure:
      - Removes isolated stray `↓`/`↑` strum markings inside non-strumming bars.
      - Deduplicates exact simultaneous duplicate-beat events without losing high melody notes.
      - NEVER folds genuine expressive single high-register melody notes (fret 13..19) down an
        octave — only enforces physical <=4-fret span within each SIMULTANEOUS chord pinch.
    """
    evs = m.events
    if not evs:
        return False
    changed = False

    if remove_stray_strums and not _bar_is_strum(m):
        for ev in evs:
            if ev.event_type in {"strum_down", "strum_up"}:
                ev.event_type = "arpeggio" if len(ev.notes) >= 4 else "pluck"
                changed = True

    evs.sort(key=lambda e: e.beat_offset)
    merged: List[TabEvent] = []
    for ev in evs:
        if merged and abs(ev.beat_offset - merged[-1].beat_offset) < 0.02:
            prev = merged[-1]
            if prev.technique == "slap" and ev.technique != "slap":
                if any(_sf_midi(n, capo) >= 64 for n in ev.notes):
                    merged[-1] = ev
            elif ev.technique != "slap":
                used_s = {n.string for n in prev.notes}
                for n in ev.notes:
                    if n.string not in used_s:
                        prev.notes.append(n)
                        used_s.add(n.string)
                    elif _sf_midi(n, capo) >= 64:
                        prev.notes = [x for x in prev.notes if x.string != n.string] + [n]
                prev.notes.sort(key=lambda x: -x.string)
                prev.accent = max(prev.accent, ev.accent)
            changed = True
        else:
            merged.append(ev)
    if len(merged) != len(evs):
        m.events = merged

    if _fix_impossible_stretch(m, capo):
        changed = True
    return changed


def clean_strumming_boundaries(
    m: MeasureSpec,
    capo: int,
) -> bool:
    """Enforce pure strumming boundaries inside a strumming song measure:
      - Removes stray single-note `pluck` events (`p1`/`p2`) mistakenly injected on top of or
        between strumming strokes (e.g. `1.75↑ + 1.75p1`, `1.50p1`).
      - Converts any fingerstyle `technique="slap"` into a clean strumming `mute` stroke.
      - Deduplicates exact same-beat collisions (preferring `strum_down`/`strum_up`/`mute`).
      - Enforces playable simultaneous <= 4-fret chord shapes.
    """
    evs = m.events
    if not evs:
        return False
    changed = False

    has_strums = any(e.event_type in {"strum_down", "strum_up"} for e in evs)
    if has_strums:
        # 1. Strip stray fingerstyle single/double-string plucks embedded in a strumming bar
        filtered: List[TabEvent] = []
        for ev in evs:
            if ev.event_type == "pluck" and ev.technique != "slap" and len(ev.notes) <= 2:
                changed = True
                continue
            if ev.technique == "slap":
                ev.event_type = "mute"
                ev.technique = "palm_mute"
                changed = True
            filtered.append(ev)
        evs = filtered

    # 2. Deduplicate exact same-beat events (preferring strum_down/strum_up/mute)
    evs.sort(key=lambda e: (e.beat_offset, 0 if e.event_type in {"strum_down", "strum_up", "mute"} else 1))
    deduped: List[TabEvent] = []
    for ev in evs:
        if deduped and abs(ev.beat_offset - deduped[-1].beat_offset) < 0.02:
            changed = True
            continue
        deduped.append(ev)

    if len(deduped) != len(m.events) or changed:
        m.events = deduped
        changed = True

    if _fix_impossible_stretch(m, capo):
        changed = True
    if changed:
        m.pattern_name = _refresh_pattern_name(m)
    return changed
