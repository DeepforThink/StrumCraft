"""Holistic Song-Level Repeating-Cycle Discovery & Audio-Verified Motif Consensus Engine.

Extracted from `arrangement_critic.py` so whole-song repetition discovery, `guitar.wav` CQT
similarity clustering, multi-occurrence consensus voting, and cross-cycle rhythm/slap drift
alignment live in one dedicated, testable module.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.arranger.sustain_physics import (
    _bar_is_strum,
    _fix_impossible_stretch,
    _refresh_pattern_name,
    _sf_midi,
    resolve_style_boundary,
)
from backend.schema import MeasureSpec, SongSpec, StringFret, TabEvent

logger = logging.getLogger(__name__)


def discover_holistic_song_cycles(spec: SongSpec) -> List[Dict[str, Any]]:
    """Discover repeating 4-bar / 8-bar harmonic cycles across the ENTIRE song so the critic
    can evaluate rhythm, slaps, and chord consistency HOLISTICALLY across repeating sections
    (just like a human arranger, rather than judging each bar in isolation!).
    """
    ms = spec.measures
    n = len(ms)
    if n < 8:
        return []

    def _root_of(m: MeasureSpec) -> Optional[str]:
        if not m.events or not m.play_chords:
            return None
        sym = next((c.symbol for c in m.play_chords if c.symbol and c.symbol != "N"), None)
        if not sym:
            return None
        # Normalize harmonic root family (Abmaj7 / Ab -> Ab; Fm7 / Fm -> Fm; never confuse maj with minor!)
        m_root = re.match(r"^([A-G][b#]?(?:m(?!aj))?)", sym)
        return m_root.group(1) if m_root else sym

    roots = [_root_of(m) for m in ms]
    claimed = [False] * n
    cycles: List[Dict[str, Any]] = []

    for period in (8, 4):
        for _ in range(4):
            best_proto: Optional[Tuple[str, ...]] = None
            best_starts: List[int] = []
            best_score = -1.0

            seen: set[Tuple[str, ...]] = set()
            for s in range(0, n - period + 1):
                if any(claimed[s + k] for k in range(period)):
                    continue
                win = tuple(roots[s : s + period])
                if any(r is None for r in win) or len(set(win)) < 2:
                    continue
                if win in seen:
                    continue
                seen.add(win)  # type: ignore[arg-type]

                min_match = period - (2 if period == 8 else 1)
                occs: List[int] = []
                total_matches = 0
                cur = 0
                while cur <= n - period:
                    if any(claimed[cur + k] for k in range(period)):
                        cur += 1
                        continue
                    cwin = tuple(roots[cur : cur + period])
                    if any(r is None for r in cwin):
                        cur += 1
                        continue
                    matches = sum(1 for a, b in zip(win, cwin) if a == b)
                    if matches >= min_match:
                        occs.append(cur)
                        total_matches += matches
                        cur += period
                    else:
                        cur += 1
                if len(occs) < 2:
                    continue
                is_boundary = (s == 0) or (roots[s] != roots[s - 1])
                sec_boundary = (s == 0) or (ms[s].section != ms[s - 1].section)
                sc = (
                    total_matches * 1.35
                    + len(occs) * period * 0.5
                    + (2.5 if is_boundary else 0.0)
                    + (4.5 if sec_boundary else 0.0)
                )
                if sc > best_score:
                    best_score = sc
                    best_proto = win  # type: ignore[assignment]
                    best_starts = occs

            if best_proto is None or len(best_starts) < 2:
                break
            partial_len = 0
            last_end = best_starts[-1] + period
            if period == 8 and last_end + 4 <= n:
                rem = min(period - 1, n - last_end)
                if not any(claimed[last_end + k] for k in range(rem)):
                    p_matches = sum(
                        1
                        for k in range(rem)
                        if roots[last_end + k] is not None and roots[last_end + k] == best_proto[k]
                    )
                    if p_matches >= max(4, rem - 1):
                        partial_len = rem
            for st in best_starts:
                for k in range(period):
                    claimed[st + k] = True
            occ_entries = [(st, period) for st in best_starts]
            if partial_len > 0:
                for k in range(partial_len):
                    claimed[last_end + k] = True
                occ_entries.append((last_end, partial_len))
            cycles.append(
                {
                    "period": period,
                    "starts": [st for st, _ in occ_entries],
                    "lengths": [ln for _, ln in occ_entries],
                    "proto_roots": list(best_proto),
                }
            )

    cycles.sort(key=lambda c: c["starts"][0])
    return cycles


def compute_bar_audio_similarity(
    spec: SongSpec,
    guitar_wav_path: Optional[str] = None,
) -> Dict[int, Any]:
    """Compute normalized 16-frame log-CQT descriptors per measure from `guitar.wav` so the
    holistic arranger can verify whether two repeating-cycle bars are AUDIBLY the same guitar riff.
    """
    if not guitar_wav_path or not Path(guitar_wav_path).exists():
        return {}
    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(guitar_wav_path), sr=22050, mono=True)
        descs: Dict[int, Any] = {}
        fmin = float(librosa.note_to_hz("E2"))
        for m in spec.measures:
            s0 = max(0, int(round(m.start_time * sr)))
            s1 = min(len(y), int(round(m.end_time * sr)))
            if s1 <= s0 + 512:
                continue
            seg = y[s0:s1]
            C = np.abs(librosa.cqt(seg, sr=sr, hop_length=256, n_bins=60, bins_per_octave=12, fmin=fmin))
            if C.shape[1] < 2:
                continue
            idx = np.linspace(0, C.shape[1] - 1, 16).astype(int)
            v = np.log1p(C[:, idx] * 5.0).flatten().astype(np.float32)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                descs[m.index] = v / nrm
        return descs
    except Exception as exc:
        logger.warning("Bar audio similarity computation skipped: %s", exc)
        return {}


def unify_audio_verified_repeating_motifs(
    spec: SongSpec,
    cycles: Sequence[Dict[str, Any]],
    guitar_wav_path: Optional[str] = None,
    sim_threshold: float = 0.65,
) -> List[Dict[str, Any]]:
    """Audio-Verified Repeating-Motif Consensus Unification (音频自相似重复乐段共识融合)."""
    if not cycles:
        return []
    policy = resolve_style_boundary(spec)
    # Pure strumming songs already follow a unified chord-strumming pattern; never inject
    # single-note fingerstyle plucks or flatten 16th-note strumming grooves!
    if policy.mode == "strum":
        return []
    import numpy as np

    capo = spec.meta.capo
    descs = compute_bar_audio_similarity(spec, guitar_wav_path)
    has_audio = len(descs) >= 8
    actions: List[Dict[str, Any]] = []

    def _pair_sim(idx_a: int, idx_b: int) -> float:
        if has_audio and idx_a in descs and idx_b in descs:
            return float(np.dot(descs[idx_a], descs[idx_b]))
        ma, mb = spec.measures[idx_a], spec.measures[idx_b]
        pa = {_sf_midi(n, capo) % 12 for e in ma.events if e.technique != "slap" for n in e.notes}
        pb = {_sf_midi(n, capo) % 12 for e in mb.events if e.technique != "slap" for n in e.notes}
        if not pa or not pb:
            return 0.0
        jacc = len(pa & pb) / max(1, len(pa | pb))
        ca = next((c.symbol for c in ma.play_chords if c.symbol and c.symbol != "N"), "")
        cb = next((c.symbol for c in mb.play_chords if c.symbol and c.symbol != "N"), "")
        ra = re.match(r"^([A-G][b#]?(?:m(?!aj))?)", ca)
        rb = re.match(r"^([A-G][b#]?(?:m(?!aj))?)", cb)
        same_root = bool(ra and rb and ra.group(1) == rb.group(1))
        return (0.55 if same_root else 0.0) + 0.45 * jacc

    for cyc in cycles:
        period = int(cyc["period"])
        starts: List[int] = list(cyc["starts"])
        lengths: List[int] = list(cyc.get("lengths") or [period] * len(starts))

        for pos in range(period):
            peer_idxs = [
                st + pos
                for st, ln in zip(starts, lengths)
                if pos < ln and (st + pos) < len(spec.measures) and spec.measures[st + pos].events
            ]
            if len(peer_idxs) < 2:
                continue

            visited: set[int] = set()
            clusters: List[List[int]] = []
            for p in peer_idxs:
                if p in visited:
                    continue
                comp = [p]
                visited.add(p)
                q = [p]
                while q:
                    cur = q.pop(0)
                    for nxt in peer_idxs:
                        if nxt not in visited and _pair_sim(cur, nxt) >= sim_threshold:
                            visited.add(nxt)
                            comp.append(nxt)
                            q.append(nxt)
                clusters.append(sorted(comp))

            for comp in clusters:
                if len(comp) < 2:
                    continue

                hi_votes: Dict[Tuple[float, int], List[StringFret]] = {}
                slap_votes: Dict[float, int] = {}
                ev_counts: List[int] = []

                for idx in comp:
                    m = spec.measures[idx]
                    ev_counts.append(len(m.events))
                    seen_hi_bar: set[Tuple[float, int]] = set()
                    seen_slap_bar: set[float] = set()
                    for ev in m.events:
                        qb = round(round(ev.beat_offset * 4.0) / 4.0, 2)
                        if ev.technique == "slap":
                            sb = round(round(ev.beat_offset * 2.0) / 2.0, 1)
                            if sb not in seen_slap_bar:
                                slap_votes[sb] = slap_votes.get(sb, 0) + 1
                                seen_slap_bar.add(sb)
                            continue
                        for n in ev.notes:
                            midi = _sf_midi(n, capo)
                            if 64 <= midi <= 84 and n.fret <= 13:
                                key = (qb, midi)
                                if key not in seen_hi_bar:
                                    hi_votes.setdefault(key, []).append(n)
                                    seen_hi_bar.add(key)

                min_hi_votes = max(2, math.ceil(len(comp) * 0.45))
                consensus_hi: Dict[Tuple[float, int], StringFret] = {}
                for key, sf_list in hi_votes.items():
                    if len(sf_list) >= min_hi_votes:
                        best_sf = min(sf_list, key=lambda x: (x.fret, x.string))
                        consensus_hi[key] = copy.deepcopy(best_sf)

                consensus_slaps = {
                    sb for sb, cnt in slap_votes.items() if cnt >= max(2, math.ceil(len(comp) * 0.5))
                }
                sorted_cnts = sorted(ev_counts)
                med_cnt = sorted_cnts[len(sorted_cnts) // 2]

                best_idx = comp[0]
                best_sc = -1e9
                for idx in comp:
                    m = spec.measures[idx]
                    evs = m.events
                    avg_sim = (
                        sum(_pair_sim(idx, o) for o in comp if o != idx) / max(1, len(comp) - 1)
                    )
                    b1_ev = next((e for e in evs if e.beat_offset <= 0.05 and e.technique != "slap"), None)
                    has_b1_bass = b1_ev is not None and any(n.string >= 4 for n in b1_ev.notes)
                    non_slap = [e for e in evs if e.technique != "slap"]
                    off16_r = (
                        sum(1 for e in non_slap if (int(round(e.beat_offset * 4.0)) % 2) == 1)
                        / max(1, len(non_slap))
                    )
                    hi_bleed = sum(
                        1
                        for e in non_slap
                        for n in e.notes
                        if n.fret >= 14
                        and (round(round(e.beat_offset * 4.0) / 4.0, 2), _sf_midi(n, capo)) not in consensus_hi
                    )
                    bar_slaps = {
                        round(round(e.beat_offset * 2.0) / 2.0, 1)
                        for e in evs
                        if e.technique == "slap"
                    }
                    slap_match = 1.5 if bar_slaps == consensus_slaps else -1.0
                    bar_hi_keys = {
                        (round(round(e.beat_offset * 4.0) / 4.0, 2), _sf_midi(n, capo))
                        for e in non_slap
                        for n in e.notes
                        if _sf_midi(n, capo) >= 64
                    }
                    hi_hits = len(bar_hi_keys & set(consensus_hi.keys()))
                    stretch_cnt = sum(
                        1
                        for e in non_slap
                        if len([n.fret for n in e.notes if n.fret > 0]) >= 2
                        and (
                            max(n.fret for n in e.notes if n.fret > 0)
                            - min(n.fret for n in e.notes if n.fret > 0)
                        )
                        > 4
                    )

                    sc = (
                        3.5 * avg_sim
                        + (2.2 if has_b1_bass else -2.5)
                        - 4.5 * off16_r
                        - 1.4 * hi_bleed
                        + slap_match
                        + 0.75 * hi_hits
                        - 0.30 * abs(len(evs) - med_cnt)
                        - 0.35 * max(0, len(evs) - 9)
                        - 1.2 * stretch_cnt
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = idx

                proto_m = spec.measures[best_idx]
                canon_evs = copy.deepcopy(proto_m.events)

                for (qb, midi), sf_hi in sorted(consensus_hi.items()):
                    already = any(
                        e.technique != "slap"
                        and abs(e.beat_offset - qb) <= 0.12
                        and any(_sf_midi(n, capo) == midi for n in e.notes)
                        for e in canon_evs
                    )
                    if already:
                        continue
                    slot_ev = next((e for e in canon_evs if abs(e.beat_offset - qb) <= 0.08), None)
                    if slot_ev is not None:
                        if slot_ev.technique == "slap":
                            continue
                        cur_frets = [n.fret for n in slot_ev.notes if n.fret > 0]
                        cand_frets = cur_frets + ([sf_hi.fret] if sf_hi.fret > 0 else [])
                        if len(cand_frets) < 2 or (max(cand_frets) - min(cand_frets)) <= 4:
                            if all(n.string != sf_hi.string for n in slot_ev.notes):
                                slot_ev.notes.append(copy.deepcopy(sf_hi))
                                slot_ev.notes.sort(key=lambda x: -x.string)
                    else:
                        canon_evs.append(
                            TabEvent(
                                beat_offset=qb,
                                duration_beats=0.5,
                                event_type="pluck",
                                notes=[copy.deepcopy(sf_hi)],
                                accent=0.82,
                                technique="let_ring",
                            )
                        )
                canon_evs.sort(key=lambda e: e.beat_offset)

                is_arp_cluster = (
                    not consensus_slaps
                    and proto_m.section in {"outro", "bridge", "interlude"}
                    and len(canon_evs) >= 6
                )
                if is_arp_cluster:
                    tmp_m = proto_m.model_copy(deep=True)
                    tmp_m.events = canon_evs
                    ns_c = [e for e in tmp_m.events if e.technique != "slap"]
                    off16_c = sum(1 for e in ns_c if (int(round(e.beat_offset * 4.0)) % 2) == 1)
                    if off16_c > 0 and off16_c / max(1, len(ns_c)) <= 0.45:
                        by_8th: Dict[float, TabEvent] = {}
                        for ev in sorted(tmp_m.events, key=lambda e: e.beat_offset):
                            slot = round(round(ev.beat_offset * 2.0) / 2.0, 3)
                            slot = max(0.0, min(float(spec.meta.beats_per_measure) - 0.5, slot))
                            if slot not in by_8th:
                                by_8th[slot] = ev.model_copy(deep=True, update={"beat_offset": slot})
                            else:
                                dst_e = by_8th[slot]
                                used_s = {n.string for n in dst_e.notes}
                                for n in ev.notes:
                                    if n.string not in used_s:
                                        dst_e.notes.append(n)
                                        used_s.add(n.string)
                                    elif _sf_midi(n, capo) >= 64:
                                        dst_e.notes = [x for x in dst_e.notes if x.string != n.string] + [n]
                                dst_e.notes.sort(key=lambda x: -x.string)
                        tmp_m.events = sorted(by_8th.values(), key=lambda e: e.beat_offset)
                        _fix_impossible_stretch(tmp_m, capo)
                        canon_evs = tmp_m.events

                for idx in comp:
                    tm = spec.measures[idx]
                    old_sig = [
                        (round(e.beat_offset, 2), e.technique, [(n.string, n.fret) for n in e.notes])
                        for e in tm.events
                    ]
                    new_sig = [
                        (round(e.beat_offset, 2), e.technique, [(n.string, n.fret) for n in e.notes])
                        for e in canon_evs
                    ]
                    if old_sig != new_sig:
                        tm.events = copy.deepcopy(canon_evs)
                        tm.pattern_name = _refresh_pattern_name(tm)
                        actions.append(
                            {
                                "bar": tm.index + 1,
                                "action": "unify_repeating_motif",
                                "prototype_bar": best_idx + 1,
                            }
                        )

    return actions


def snap_drifted_off16_to_8th_grid(
    m: MeasureSpec,
    capo: int,
    beats_per_measure: int = 4,
) -> bool:
    """Fix `.25 / .75` off-16th rhythm drift inside an 8th-note arpeggio/fingerstyle bar
    while 100% preserving EVERY high-register melody pitch (`MIDI >= 64`)!
    """
    evs = m.events
    if len(evs) < 4:
        return False

    non_slap = [e for e in evs if e.technique != "slap"]
    off16_cnt = sum(1 for e in non_slap if (int(round(e.beat_offset * 4.0)) % 2) == 1)
    if off16_cnt / max(1, len(non_slap)) < 0.35:
        return False

    by_slot: Dict[float, TabEvent] = {}
    for ev in sorted(evs, key=lambda e: e.beat_offset):
        if ev.technique == "slap":
            slot = round(round(ev.beat_offset * 2.0) / 2.0, 3)
            slot = max(0.5, min(float(beats_per_measure) - 0.5, slot))
            by_slot[slot] = ev.model_copy(deep=True, update={"beat_offset": slot})
            continue

        is_off16 = (int(round(ev.beat_offset * 4.0)) % 2) == 1
        if is_off16:
            b_lo = round(max(0.0, (int(round(ev.beat_offset * 4.0)) - 1) / 4.0), 3)
            b_hi = round(min(float(beats_per_measure) - 0.5, (int(round(ev.beat_offset * 4.0)) + 1) / 4.0), 3)
            if b_lo not in by_slot:
                slot = b_lo
            elif b_hi not in by_slot:
                slot = b_hi
            else:
                has_soaring = any(_sf_midi(n, capo) >= 68 for n in ev.notes)
                slot = ev.beat_offset if has_soaring else b_lo
        else:
            slot = round(ev.beat_offset, 3)

        if slot not in by_slot:
            by_slot[slot] = ev.model_copy(deep=True, update={"beat_offset": slot})
        else:
            existing = by_slot[slot]
            if existing.technique == "slap":
                if any(_sf_midi(n, capo) >= 64 for n in ev.notes):
                    by_slot[slot] = ev.model_copy(deep=True, update={"beat_offset": slot})
                continue
            used_s = {n.string for n in existing.notes}
            for n in ev.notes:
                if n.string not in used_s:
                    existing.notes.append(n)
                    used_s.add(n.string)
                elif _sf_midi(n, capo) >= 64:
                    existing.notes = [x for x in existing.notes if x.string != n.string] + [n]
            existing.notes.sort(key=lambda x: -x.string)
            existing.accent = max(existing.accent, ev.accent)

    new_evs = sorted(by_slot.values(), key=lambda e: e.beat_offset)
    if len(new_evs) != len(evs) or any(
        abs(a.beat_offset - b.beat_offset) > 0.02 for a, b in zip(new_evs, evs)
    ):
        m.events = new_evs
        _fix_impossible_stretch(m, capo)
        m.pattern_name = _refresh_pattern_name(m)
        return True
    return False


def audit_and_refine_holistic_cycles(
    spec: SongSpec,
    cycles: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Holistic cross-cycle rhythm & slap-beat coherence check across repeating song sections."""
    actions: List[Dict[str, Any]] = []
    policy = resolve_style_boundary(spec)
    if not policy.allow_off16_flatten and not policy.allow_fingerstyle_slap:
        return actions
    capo = spec.meta.capo
    bpm_beats = spec.meta.beats_per_measure

    for cyc in cycles:
        period = int(cyc["period"])
        starts: List[int] = list(cyc["starts"])
        for pos in range(period):
            peer_idxs = [st + pos for st in starts if st + pos < len(spec.measures)]
            peer_ms = [spec.measures[i] for i in peer_idxs if spec.measures[i].events]
            if len(peer_ms) < 2:
                continue

            off16_ratios = []
            for pm in peer_ms:
                ns = [e for e in pm.events if e.technique != "slap"]
                r = sum(1 for e in ns if (int(round(e.beat_offset * 4.0)) % 2) == 1) / max(1, len(ns))
                off16_ratios.append(r)

            sorted_r = sorted(off16_ratios)
            med_off16 = sorted_r[len(sorted_r) // 2]

            if policy.allow_off16_flatten and med_off16 <= 0.22:
                for pm, r in zip(peer_ms, off16_ratios):
                    if _bar_is_strum(pm):
                        continue
                    if r >= 0.35:
                        if snap_drifted_off16_to_8th_grid(pm, capo=capo, beats_per_measure=bpm_beats):
                            actions.append({"bar": pm.index + 1, "action": "fix_cycle_rhythm_drift"})

            b2_slap_peers = sum(
                1
                for pm in peer_ms
                if any(e.technique == "slap" and abs(e.beat_offset - 1.0) <= 0.15 for e in pm.events)
                and not any(e.technique == "slap" and abs(e.beat_offset - 3.0) <= 0.15 for e in pm.events)
            )
            if len(peer_ms) >= 3 and b2_slap_peers / len(peer_ms) >= 0.6:
                for pm in peer_ms:
                    slap_b4 = next(
                        (e for e in pm.events if e.technique == "slap" and abs(e.beat_offset - 3.0) <= 0.15),
                        None,
                    )
                    has_slap_b2 = any(
                        e.technique == "slap" and abs(e.beat_offset - 1.0) <= 0.15 for e in pm.events
                    )
                    if slap_b4 is not None and not has_slap_b2:
                        slap_b4.technique = "normal"
                        slap_b4.event_type = "pluck"
                        b2_ev = next((e for e in pm.events if abs(e.beat_offset - 1.0) <= 0.15), None)
                        b2_has_soaring = b2_ev is not None and any(_sf_midi(n, capo) >= 68 for n in b2_ev.notes)
                        if not b2_has_soaring:
                            if b2_ev is not None:
                                b2_ev.technique = "slap"
                                b2_ev.event_type = "pluck"
                            else:
                                pm.events.append(
                                    TabEvent(
                                        beat_offset=1.0,
                                        duration_beats=0.5,
                                        event_type="pluck",
                                        notes=slap_b4.notes[:3],
                                        accent=0.72,
                                        technique="slap",
                                    )
                                )
                                pm.events.sort(key=lambda e: e.beat_offset)
                        pm.pattern_name = _refresh_pattern_name(pm)
                        actions.append({"bar": pm.index + 1, "action": "fix_cycle_slap_drift"})
    return actions
