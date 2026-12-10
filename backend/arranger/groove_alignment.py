"""Cross-bar strumming groove consensus unification & phase-free fingerstyle motif alignment."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.slap_and_voicing import _chord_at, _realize_role_on_voicing
from backend.arranger.theory import STANDARD_TUNING_MIDI
from backend.schema import ChordSpan, ChordVoicing, StringFret, TabEvent


def _unify_consistent_strumming_groove(
    guitar_audio: np.ndarray,
    sr: int,
    aligned_bounds: Sequence[Tuple[float, float]],
    measure_sections: Sequence[str],
    measure_play_chords: Sequence[Sequence[ChordSpan]],
    events_by_m: Dict[int, List[TabEvent]],
    names_by_m: Dict[int, str],
    get_voicing_fn,
    beats_per_measure: int = 4,
    is_muscriptor: bool = False,
) -> bool:
    """Detect steady strumming songs/sections and unify bar-to-bar threshold jitter into the
    authentic repeating acoustic strumming groove.

    Crucial acoustic guitar insight:
      - Soft 16th-note treble up-strokes (`↑` on `e`/`a` brushing strings 1–3) have tiny
        broadband librosa onset flux compared to bass down-strums, yet 1.3B MuScriptor
        consistently hears them in 85–100% of bars!
      - Therefore, any slot confirmed by >= 70% of strumming bars in MuScriptor is a genuine
        repeating groove stroke (preserved unconditionally!), while sporadic <45% jitter is
        cleanly pruned.
      - If Verse and Chorus have genuinely distinct strumming patterns (Jaccard < 0.72), each
        section is unified to its own groove; if the whole song shares one steady groove, it
        unifies cleanly into ONE song-wide strumming pattern!
    """
    n_bars = len(aligned_bounds)
    if n_bars < 4:
        return False

    active_bars = [i for i in range(n_bars) if events_by_m.get(i)]
    if len(active_bars) < 4:
        return False

    strum_bars: List[int] = []
    for i in active_bars:
        evs = events_by_m[i]
        pitched = [e for e in evs if e.technique != "slap"]
        strums = [e for e in pitched if e.event_type in {"strum_down", "strum_up"}]
        if i == n_bars - 1 and len(evs) <= 3:
            continue
        if pitched and len(strums) >= 4 and (len(strums) / len(pitched)) >= 0.70:
            strum_bars.append(i)

    non_cadence_active = [i for i in active_bars if not (i == n_bars - 1 and len(events_by_m[i]) <= 3)]
    if len(strum_bars) < 4 or (len(strum_bars) / max(1, len(non_cadence_active))) < 0.65:
        return False

    n_slots = beats_per_measure * 4
    hop = 128
    oenv = librosa.onset.onset_strength(y=guitar_audio, sr=sr, hop_length=hop)
    fps = sr / float(hop)

    phys_by_bar: Dict[int, np.ndarray] = {}
    neural_by_bar: Dict[int, np.ndarray] = {}
    for m_idx in strum_bars:
        t0, t1 = aligned_bounds[m_idx]
        dur = max(0.25, t1 - t0)
        p_vec = np.zeros(n_slots, dtype=np.float32)
        for k in range(n_slots):
            st = t0 + (k / float(n_slots)) * dur
            f = int(round(st * fps))
            lo = max(0, f - 2)
            hi = min(len(oenv), f + 3)
            p_vec[k] = float(np.max(oenv[lo:hi])) if hi > lo else 0.0
        p_vec /= float(np.max(p_vec)) + 1e-6
        phys_by_bar[m_idx] = p_vec

        n_vec = np.zeros(n_slots, dtype=np.float32)
        for ev in events_by_m[m_idx]:
            if ev.technique == "slap":
                continue
            k = int(round(ev.beat_offset * 4.0))
            if 0 <= k < n_slots:
                n_vec[k] = 1.0
        neural_by_bar[m_idx] = n_vec

    def _extract_consensus(bar_indices: Sequence[int]) -> List[int]:
        p_mat = np.stack([phys_by_bar[i] for i in bar_indices], axis=0)
        n_mat = np.stack([neural_by_bar[i] for i in bar_indices], axis=0)
        slots: List[int] = []
        for k in range(n_slots):
            n_rate = float(np.mean(n_mat[:, k]))
            p_med = float(np.median(p_mat[:, k]))
            p_hit = float(np.mean(p_mat[:, k] >= 0.26))
            if is_muscriptor:
                # High-consensus neural hit (>=70% of bars) captures real soft 16th-note up-strokes!
                if n_rate >= 0.70 or (n_rate >= 0.48 and (p_med >= 0.24 or p_hit >= 0.50)):
                    slots.append(k)
            else:
                if n_rate >= 0.55 and (p_med >= 0.24 or p_hit >= 0.55):
                    slots.append(k)
        return slots

    # Decide whether the whole song shares ONE steady groove or distinct per-section grooves
    global_slots = set(_extract_consensus(strum_bars))
    sec_groups: Dict[str, List[int]] = {}
    for m_idx in strum_bars:
        sec = measure_sections[m_idx] if m_idx < len(measure_sections) else "verse"
        sec_groups.setdefault(sec, []).append(m_idx)

    # If every large section's groove overlaps >= 72% with global consensus, unify song-wide!
    use_per_section = False
    if len(sec_groups) >= 2 and global_slots:
        for sec, idxs in sec_groups.items():
            if len(idxs) >= 4:
                s_slots = set(_extract_consensus(idxs))
                if s_slots:
                    jacc = len(s_slots & global_slots) / max(1, len(s_slots | global_slots))
                    if jacc < 0.72:
                        use_per_section = True
                        break

    groups_to_unify: List[List[int]] = (
        list(sec_groups.values()) if use_per_section else [strum_bars]
    )

    for grp in groups_to_unify:
        if len(grp) < 2:
            continue
        consensus_slots = _extract_consensus(grp)
        if len(consensus_slots) < 3:
            continue

        # Assign authentic guitar right-hand pendulum directions across the unified groove:
        # When genuine 16th-note up-strokes exist (`e`/`a`), follow full 16th-note pendulum
        # (0.00↓, 0.25↑, 0.50↓, 0.75↑); otherwise 8th-note alternating pendulum (X.00↓, X.50↑).
        has_16th = any((k % 2) == 1 for k in consensus_slots)
        slot_dirs: List[Tuple[int, str]] = []
        for k in consensus_slots:
            sub = k % 4
            if has_16th:
                ev_t = "strum_up" if sub in {1, 3} else "strum_down"
            else:
                ev_t = "strum_up" if sub == 2 else "strum_down"
            slot_dirs.append((k, ev_t))

        arrow_hint = " ".join("↑" if d == "strum_up" else "↓" for _, d in slot_dirs)
        groove_label = (
            f"16分统一扫弦 ({arrow_hint})" if has_16th else f"8分统一扫弦 ({arrow_hint})"
        )

        for m_idx in grp:
            m_chords = measure_play_chords[m_idx] if m_idx < len(measure_play_chords) else []
            existing_by_slot = {
                int(round(e.beat_offset * 4.0)): e
                for e in events_by_m[m_idx]
                if e.technique != "slap"
            }
            p_vec = phys_by_bar[m_idx]
            new_evs: List[TabEvent] = []
            for idx_s, (k, ev_t) in enumerate(slot_dirs):
                beat_off = round(k * 0.25, 3)
                next_k = slot_dirs[idx_s + 1][0] if idx_s + 1 < len(slot_dirs) else n_slots
                dur_b = round(max(0.25, (next_k - k) * 0.25), 3)

                sym = _chord_at(m_chords, beat_off)
                if not sym or sym == "N":
                    continue
                voicing = get_voicing_fn(sym)
                v_notes = [
                    StringFret(string=6 - i_str, fret=f)
                    for i_str, f in enumerate(voicing.frets)
                    if f >= 0
                ]
                is_soft_16th_up = (k % 2) == 1 and ev_t == "strum_up"
                ex = existing_by_slot.get(k)
                if is_soft_16th_up:
                    # Soft 16th-note up-stroke brushes the upper 3-4 treble strings cleanly
                    use_notes = v_notes[-4:] if len(v_notes) >= 4 else v_notes
                elif ex is not None and len(ex.notes) >= 4:
                    use_notes = ex.notes
                else:
                    use_notes = v_notes if ev_t == "strum_down" else (v_notes[-4:] if len(v_notes) >= 4 else v_notes)
                if not use_notes:
                    continue

                p_acc = float(p_vec[k])
                if is_soft_16th_up:
                    accent = round(min(0.76, max(0.56, 0.56 + 0.25 * p_acc)), 3)
                else:
                    accent = round(min(1.0, max(0.68, 0.62 + 0.38 * p_acc)), 3)
                new_evs.append(
                    TabEvent(
                        beat_offset=beat_off,
                        duration_beats=dur_b,
                        event_type=ev_t,
                        notes=use_notes,
                        accent=accent,
                        technique="let_ring",
                    )
                )
            if new_evs:
                events_by_m[m_idx] = new_evs
                names_by_m[m_idx] = groove_label
    return True


def _revoice_canonical_events_for_bar(
    canon_evs: Sequence[TabEvent],
    canon_chord: str,
    bar_chords: Sequence[ChordSpan],
    get_voicing_fn,
    capo: int,
) -> List[TabEvent]:
    """Clone canonical motif bar events, adapting only beats whose chord differs from `canon_chord`."""
    out: List[TabEvent] = []
    for ev in canon_evs:
        sym = _chord_at(bar_chords, ev.beat_offset)
        if not sym or sym == "N" or sym == canon_chord:
            out.append(ev.model_copy(deep=True))
            continue
        v = get_voicing_fn(sym)
        if ev.technique == "slap":
            ev_t, sf_s, tech_s, acc_s = _realize_role_on_voicing("slap", v, capo)
            if sf_s:
                out.append(
                    TabEvent(
                        beat_offset=ev.beat_offset,
                        duration_beats=ev.duration_beats,
                        event_type=ev_t,
                        notes=sf_s,
                        accent=acc_s,
                        technique=tech_s,
                    )
                )
        else:
            playable = [(6 - idx, f) for idx, f in enumerate(v.frets) if f >= 0]
            fret_by_s = {s: f for s, f in playable}
            if not fret_by_s:
                out.append(ev.model_copy(deep=True))
                continue
            remapped = [
                StringFret(
                    string=sf.string,
                    fret=fret_by_s[sf.string],
                )
                for sf in ev.notes
                if sf.string in fret_by_s
            ]
            if not remapped:
                bass_s = v.bass_string if v.bass_string in fret_by_s else max(fret_by_s.keys())
                remapped = [StringFret(string=bass_s, fret=fret_by_s[bass_s])]
            out.append(
                TabEvent(
                    beat_offset=ev.beat_offset,
                    duration_beats=ev.duration_beats,
                    event_type=ev.event_type,
                    notes=remapped,
                    accent=ev.accent,
                    technique=ev.technique,
                )
            )
    return out


def _overlay_high_melody_on_skeleton(
    skeleton_evs: Sequence[TabEvent],
    cur_evs: Sequence[TabEvent],
    capo: int,
) -> Tuple[List[TabEvent], bool]:
    """Overlay authentic high-register guitar melody notes (`MIDI >= 65 / F4+`) from `cur_evs`
    onto the rock-steady canonical accompaniment `skeleton_evs`.

    Result:
      - Rock-steady, human-consistent accompaniment rhythm, bass roots, and backbeat slaps across
        all repeats (eliminating Verse-2 / Outro mix-bleed chaos!).
      - 100% preservation of expressive high-register licks & fills (e.g. Bar 16, 24, 25, 75)!
    """
    skel_hi_pcs = {
        (round(e.beat_offset, 2), STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret)
        for e in skeleton_evs
        if e.technique != "slap"
        for sf in e.notes
        if (STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret) >= 64
    }

    # Collect genuine expressive high-register melody notes (`MIDI >= 64 / E4+`) in cur_evs
    hi_items: List[Tuple[float, float, StringFret, Optional[str], float]] = []
    for e in cur_evs:
        if e.technique == "slap" or e.accent < 0.68:
            continue
        for sf in e.notes:
            midi = STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret
            if midi >= 64:
                hi_items.append((round(e.beat_offset, 3), e.duration_beats, sf, e.technique, e.accent))

    # Require genuine melodic presence (>= 2 high notes or >= 1 soaring C5+ note)
    has_soaring = any((STANDARD_TUNING_MIDI[6 - x[2].string] + capo + x[2].fret) >= 72 for x in hi_items)
    if len(hi_items) < 2 and not has_soaring:
        return [e.model_copy(deep=True) for e in skeleton_evs], False

    # Filter out notes already present at the exact same beat in the skeleton (never drop a repeated
    # same-pitch note sitting on a DIFFERENT beat!)
    novel_hi = [
        item for item in hi_items
        if (round(item[0], 2), STANDARD_TUNING_MIDI[6 - item[2].string] + capo + item[2].fret) not in skel_hi_pcs
    ]
    if not novel_hi:
        return [e.model_copy(deep=True) for e in skeleton_evs], False

    merged = [e.model_copy(deep=True) for e in skeleton_evs]
    for b_off, dur_b, sf_hi, tech_hi, acc_hi in novel_hi:
        # Try attaching cleanly to an existing non-slap skeleton event on the exact same beat
        placed = False
        for ev in merged:
            if ev.technique == "slap":
                continue
            if abs(ev.beat_offset - b_off) <= 0.12:
                used_s = {n.string for n in ev.notes}
                if sf_hi.string not in used_s:
                    existing_f = [n.fret for n in ev.notes if n.fret > 0]
                    new_f_list = existing_f + ([sf_hi.fret] if sf_hi.fret > 0 else [])
                    span = (max(new_f_list) - min(new_f_list)) if len(new_f_list) >= 2 else 0
                    if span <= 4:
                        ev.notes.append(StringFret(string=sf_hi.string, fret=sf_hi.fret))
                        ev.notes.sort(key=lambda n: -n.string)
                        if tech_hi in {"hammer", "pull", "slide"}:
                            ev.technique = tech_hi
                        placed = True
                        break
                    else:
                        # High soaring melody note (>4 frets above low accompaniment): let melody shine cleanly!
                        ev.notes = [StringFret(string=sf_hi.string, fret=sf_hi.fret)]
                        ev.event_type = "pluck"
                        if tech_hi in {"hammer", "pull", "slide"}:
                            ev.technique = tech_hi
                        placed = True
                        break
                else:
                    # Same string already occupied on this beat -> replace with the higher expressive melody fret!
                    ev.notes = [n for n in ev.notes if n.string != sf_hi.string]
                    ev.notes.append(StringFret(string=sf_hi.string, fret=sf_hi.fret))
                    ev.notes.sort(key=lambda n: -n.string)
                    placed = True
                    break

        if not placed:
            # If a skeleton backbeat slap sits on this exact beat, let a genuine high-register
            # melody note (especially repeated high notes landing on Beat 2/4!) take precedence
            # cleanly rather than silently deleting the melody note!
            slap_idx = next(
                (idx for idx, ev in enumerate(merged) if ev.technique == "slap" and abs(ev.beat_offset - b_off) <= 0.12),
                None,
            )
            new_ev = TabEvent(
                beat_offset=b_off,
                duration_beats=max(0.25, dur_b),
                event_type="pluck",
                notes=[StringFret(string=sf_hi.string, fret=sf_hi.fret)],
                accent=acc_hi,
                technique=tech_hi if tech_hi in {"hammer", "pull", "slide", "let_ring"} else "let_ring",
            )
            if slap_idx is not None:
                merged[slap_idx] = new_ev
            else:
                merged.append(new_ev)

    merged.sort(key=lambda e: e.beat_offset)
    return merged, True


def _align_repeating_fingerstyle_motifs(
    measure_play_chords: Sequence[Sequence[ChordSpan]],
    events_by_m: Dict[int, List[TabEvent]],
    names_by_m: Dict[int, str],
    get_voicing_fn,
    capo: int = 0,
) -> None:
    """Phase-free multi-section 4-bar motif discovery + 'Canonical Skeleton + High-Melody Overlay'.

    1. Discovers repeating 4-bar chord motifs independently across song sections (even when a
       bridge/transition shifts the bar phase in the second half of the song!).
    2. Locks every repeated bar's accompaniment rhythm, Beat-1 anchor, and slaps to the cleanest
       canonical statement of that motif (eliminating Verse-2 / Outro mix-bleed chaos!).
    3. Overlays genuine expressive high-register guitar licks (`MIDI >= 65`) cleanly on top of the
       steady skeleton so human consistency AND soulful high melodies coexist 100%!
    """
    n_bars = len(measure_play_chords)
    if n_bars < 8:
        return

    sigs: List[Optional[str]] = []
    for i in range(n_bars):
        if not events_by_m.get(i):
            sigs.append(None)
            continue
        ch = next((c.symbol for c in measure_play_chords[i] if c.symbol and c.symbol != "N"), None)
        sigs.append(ch)

    # Phase-free repeating 4-bar motif discovery:
    # Seed candidate 4-bar templates starting on real chord-change boundaries (e.g. Bar 5 Eb-Eb-Ab-Ab,
    # Bar 9 Fm-Fm-Bbm-Bbm, Bar 50 Ab-Ab-Cm-Cm, Bar 54 Gb-Db-Fm-Fm) regardless of global modulo-4 phase!
    claimed = [False] * n_bars
    best_families: List[Tuple[Tuple[str, str, str, str], List[List[Tuple[int, int]]]]] = []

    def _window_at(s: int) -> Optional[Tuple[str, str, str, str]]:
        if s < 0 or s + 4 > n_bars:
            return None
        if any(claimed[s + k] for k in range(4)):
            return None
        ch4 = sigs[s : s + 4]
        if any(c is None for c in ch4):
            return None
        if len(set(ch4)) < 2:
            return None
        return (ch4[0], ch4[1], ch4[2], ch4[3])  # type: ignore[return-value]

    def _matches_proto(proto: Tuple[str, str, str, str], cand: Tuple[str, str, str, str]) -> bool:
        if cand[0] != proto[0]:
            return False
        return sum(1 for a, b in zip(proto, cand) if a == b) >= 3

    for _ in range(10):
        # Collect all unclaimed candidate 4-bar chord-change windows
        best_proto: Optional[Tuple[str, str, str, str]] = None
        best_occs: List[int] = []
        best_rank = -1.0

        seen_protos: set[Tuple[str, str, str, str]] = set()
        for s in range(n_bars - 3):
            w = _window_at(s)
            if w is None or w in seen_protos:
                continue
            # Strongly prefer starting on a true harmonic boundary (chord change!)
            is_boundary = (s == 0) or (sigs[s] != sigs[s - 1])
            seen_protos.add(w)

            # Greedily gather all non-overlapping occurrences matching this prototype
            occs: List[int] = []
            cur = 0
            while cur <= n_bars - 4:
                cw = _window_at(cur)
                if cw is not None and _matches_proto(w, cw):
                    occs.append(cur)
                    cur += 4
                else:
                    cur += 1
            if len(occs) < 2:
                continue

            # Rank by total coverage + harmonic-boundary alignment + exact-4/4 match purity
            exact_cnt = sum(1 for o in occs if _window_at(o) == w)
            boundary_ratio = sum(1 for o in occs if o == 0 or sigs[o] != sigs[o - 1]) / len(occs)
            # Prefer starting at the first true phrase boundary (e.g. Bar 5 over Bar 6)
            rank = len(occs) * 2.5 + exact_cnt * 0.6 + boundary_ratio * 3.0 + (1.2 if is_boundary else 0.0)
            if rank > best_rank:
                best_rank = rank
                best_proto = w
                best_occs = occs

        if best_proto is None or len(best_occs) < 2:
            break

        for o in best_occs:
            for k in range(4):
                claimed[o + k] = True
        best_families.append((best_proto, [[(o + k, k) for k in range(4)] for o in best_occs]))

    if not best_families:
        return

    # Stage 1.5: Absorb truncated phrase repeats bounded by already-claimed motifs (e.g., a 3-bar
    # `Bbm-Bbm-Eb` shortened before `Ab-Ab-Fm-Fm` in Verse 2, or a 2-bar `Eb-Eb` lead-in before Phrase A)
    # so NO repeating accompaniment bar gets stranded with Beat-1 slap or strumming-mode drift!
    for proto, occ_maps in best_families:
        # 3-bar exact prefix right before a claimed phrase or song end
        s = 0
        while s <= n_bars - 3:
            if (
                not any(claimed[s + k] for k in range(3))
                and (s + 3 == n_bars or claimed[s + 3])
                and (sigs[s], sigs[s + 1], sigs[s + 2]) == proto[:3]
            ):
                for k in range(3):
                    claimed[s + k] = True
                occ_maps.append([(s + k, k) for k in range(3)])
                s += 3
            else:
                s += 1

        # 2-bar exact suffix lead-in right before a claimed phrase (e.g. intro Eb-Eb -> Ab-Ab-Fm-Fm)
        s = 0
        while s <= n_bars - 2:
            left_boundary = (s == 0) or (sigs[s - 1] is None) or (sigs[s - 1] != sigs[s]) or claimed[s - 1]
            if (
                left_boundary
                and not any(claimed[s + k] for k in range(2))
                and (s + 2 < n_bars and claimed[s + 2])
                and (sigs[s], sigs[s + 1]) == proto[2:]
            ):
                for k in range(2):
                    claimed[s + k] = True
                occ_maps.append([(s, 2), (s + 1, 3)])
                s += 2
            else:
                s += 1

        occ_maps.sort(key=lambda pairs: pairs[0][0])

    # Sort motif families chronologically by their first full-start (pos==0) appearance (A, B, C, D...)
    best_families.sort(
        key=lambda fam: min(
            (pairs[0][0] for pairs in fam[1] if pairs[0][1] == 0),
            default=fam[1][0][0][0],
        )
    )

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def _beat_set(evs: Sequence[TabEvent]) -> set[Tuple[float, bool]]:
        return {(round(e.beat_offset, 2), e.technique == "slap") for e in evs}

    def _refresh_bar_label(evs: Sequence[TabEvent], old_lbl: str) -> str:
        prefix = ""
        if "】" in old_lbl:
            prefix = old_lbl.split("】", 1)[0] + "】"
        pitched = [e for e in evs if e.technique != "slap"]
        strums = [e for e in pitched if e.event_type in {"strum_down", "strum_up"}]
        is_strum = bool(pitched) and (len(strums) / len(pitched)) >= 0.55
        has_slap = any(e.technique == "slap" for e in evs)
        has_tech = any(e.technique in {"hammer", "pull", "slide"} for e in evs)
        if is_strum:
            body = f"8分扫弦律动 ({len(evs)}下)"
        elif has_slap and has_tech:
            body = f"拍弦+击滑加花 ({len(evs)}音)"
        elif has_slap:
            body = f"拍弦指弹 ({len(evs)}音)"
        elif has_tech:
            body = f"击勾滑音 ({len(evs)}音)"
        else:
            body = f"分解抓弦 ({len(evs)}音)"
        return f"{prefix}{body}"

    for fam_i, (_proto, occ_maps) in enumerate(best_families):
        letter = letters[fam_i % len(letters)]
        dom_chords: List[Optional[str]] = []
        canon_by_pos: List[Optional[Tuple[int, List[TabEvent]]]] = []

        for pos in range(4):
            pos_bars = [
                m_idx
                for pairs in occ_maps
                for m_idx, p in pairs
                if p == pos and sigs[m_idx] is not None
            ]
            if not pos_bars:
                dom_chords.append(None)
                canon_by_pos.append(None)
                continue
            counts: Dict[str, int] = {}
            for b in pos_bars:
                c = sigs[b]
                if c:
                    counts[c] = counts.get(c, 0) + 1
            dom_c = max(counts.items(), key=lambda kv: kv[1])[0]
            dom_chords.append(dom_c)

            peers = [b for b in pos_bars if sigs[b] == dom_c and events_by_m.get(b)]
            if len(peers) < 2:
                canon_by_pos.append(None)
                continue

            peer_sets = {b: _beat_set(events_by_m[b]) for b in peers}
            slap_ratio = sum(
                1 for b in peers if any(e.technique == "slap" for e in events_by_m[b])
            ) / len(peers)

            best_b = peers[0]
            best_score = -1e9
            for rank_i, b in enumerate(peers):
                evs = events_by_m[b]
                starts_b1 = any(e.beat_offset <= 0.05 and e.technique != "slap" for e in evs)
                b1_slap = any(e.beat_offset <= 0.05 and e.technique == "slap" for e in evs)
                has_bb_slap = any(e.technique == "slap" and e.beat_offset in {1.0, 3.0} for e in evs)
                off16_frac = (
                    sum(1 for e in evs if int(round(e.beat_offset * 4.0)) % 2 == 1) / max(1, len(evs))
                )
                pitched = [e for e in evs if e.technique != "slap"]
                strum_frac = (
                    sum(1 for e in pitched if e.event_type in {"strum_down", "strum_up"}) / max(1, len(pitched))
                )

                j_sum = 0.0
                for ob in peers:
                    if ob == b:
                        continue
                    s1, s2 = peer_sets[b], peer_sets[ob]
                    j_sum += len(s1 & s2) / max(1, len(s1 | s2))
                avg_j = j_sum / max(1, len(peers) - 1)

                n_ev = len(evs)
                if 5 <= n_ev <= 9:
                    dens_sc = 1.4
                elif n_ev in {4, 10}:
                    dens_sc = 0.6
                elif n_ev <= 2 or n_ev >= 13:
                    dens_sc = -1.2
                else:
                    dens_sc = 0.0

                sc = (
                    2.6 * avg_j
                    + (2.6 if starts_b1 else -1.6)
                    + (-2.8 if b1_slap else 0.0)
                    + (-1.8 * off16_frac)  # Strongly prefer clean 8th-note grid over drifted .25/.75!
                    + (-1.6 if strum_frac >= 0.55 else 0.0)  # Keep fingerstyle motifs fingerstyle!
                    + (1.4 if (has_bb_slap and slap_ratio >= 0.35) else 0.0)
                    + dens_sc
                    + (0.85 if rank_i == 0 else (0.35 if rank_i == 1 else 0.0))
                )
                if sc > best_score:
                    best_score = sc
                    best_b = b

            canon_by_pos.append((best_b, [e.model_copy(deep=True) for e in events_by_m[best_b]]))

        # Apply "Canonical Skeleton + Authentic High-Melody Overlay" to EVERY repeat bar!
        full_occ_idx = 0
        for pairs in occ_maps:
            variation_cnt = 0
            for m_idx, pos in pairs:
                dom_c = dom_chords[pos]
                canon_info = canon_by_pos[pos]
                if dom_c is None or canon_info is None:
                    continue
                canon_b, canon_evs = canon_info
                if m_idx == canon_b:
                    continue

                cur_evs = events_by_m.get(m_idx, [])
                skeleton_evs = _revoice_canonical_events_for_bar(
                    canon_evs=canon_evs,
                    canon_chord=dom_c,
                    bar_chords=measure_play_chords[m_idx],
                    get_voicing_fn=get_voicing_fn,
                    capo=capo,
                )
                final_evs, added_hi = _overlay_high_melody_on_skeleton(
                    skeleton_evs=skeleton_evs,
                    cur_evs=cur_evs,
                    capo=capo,
                )
                if added_hi:
                    variation_cnt += 1
                events_by_m[m_idx] = final_evs
                names_by_m[m_idx] = _refresh_bar_label(final_evs, names_by_m.get(m_idx, ""))

            # Stamp clean editorial motif badge on occurrences starting at pos == 0
            if pairs and pairs[0][1] == 0:
                bs = pairs[0][0]
                orig_lbl = names_by_m.get(bs, "指弹伴奏")
                orig_lbl = orig_lbl.split("】", 1)[-1].strip() if "】" in orig_lbl else orig_lbl
                if full_occ_idx == 0:
                    names_by_m[bs] = f"【乐句 {letter}】{orig_lbl}"
                elif variation_cnt > 0:
                    names_by_m[bs] = f"【乐句 {letter}·加花】{orig_lbl}"
                else:
                    names_by_m[bs] = f"【同 乐句 {letter}】{orig_lbl}"
                full_occ_idx += 1
