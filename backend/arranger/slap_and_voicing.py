"""Per-bar physical groove/slap observation, chord-box fretboard mapping, and phase alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.theory import STANDARD_TUNING_MIDI, chord_pitch_classes
from backend.audio.polyphonic_guitar import PolyGuitarNote, note_onset_latency_sec
from backend.schema import ChordSpan, ChordVoicing, StringFret, TabEvent

SlotRole = str

@dataclass
class BarGrooveObservation:
    measure_index: int
    is_silent: bool
    # Per-bar normalized [0..1] features on crisp 8th-note grid (8 slots in 4/4, 6 in 3/4)
    phys_onsets: np.ndarray
    slap_scores: np.ndarray


def _chord_at(chords: Sequence[ChordSpan], beat: float) -> str:
    if not chords:
        return "N"
    active = chords[0].symbol
    for c in chords:
        if c.beat_offset <= beat + 1e-4:
            active = c.symbol
    return active


def _analyze_bar_observations(
    guitar_audio: np.ndarray,
    sr: int,
    poly_notes: Sequence[PolyGuitarNote],
    measure_bounds: Sequence[Tuple[float, float]],
    measure_play_chords: Sequence[Sequence[ChordSpan]],
    beats_per_measure: int = 4,
) -> List[BarGrooveObservation]:
    """Per-bar normalized physical onset & percussive slap (拍弦) analysis."""
    n_slots = beats_per_measure * 2  # Crisp 8th-note musical grid
    hop = 128  # ~5.8ms precision

    oenv = librosa.onset.onset_strength(y=guitar_audio, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=guitar_audio, frame_length=1024, hop_length=hop)[0]

    S = np.abs(librosa.stft(guitar_audio, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hi_band = np.mean(S[(freqs >= 1400) & (freqs <= 7500)], axis=0)

    bp_latency_comp_sec = note_onset_latency_sec(poly_notes)

    observations: List[BarGrooveObservation] = []
    for m_idx, (t0, t1) in enumerate(measure_bounds):
        m_dur = max(0.25, t1 - t0)
        m_chords = measure_play_chords[m_idx] if m_idx < len(measure_play_chords) else []
        is_no_chord = bool(m_chords) and all(c.symbol == "N" for c in m_chords)

        s0 = max(0, int(t0 * sr))
        s1 = min(len(guitar_audio), int(t1 * sr))
        bar_rms_scalar = float(np.sqrt(np.mean(guitar_audio[s0:s1] ** 2))) if s1 > s0 else 0.0

        phys_arr = np.zeros(n_slots, dtype=np.float32)
        slap_arr = np.zeros(n_slots, dtype=np.float32)

        poly_in_bar_cnt = sum(
            1
            for n in poly_notes
            if not getattr(n, "is_slap", False)
            and (t0 - 0.04) <= (n.start_sec - bp_latency_comp_sec) < (t1 - 0.02)
        )
        has_poly_in_bar = poly_in_bar_cnt > 0
        rms_floor = 0.0005 if poly_in_bar_cnt >= 2 else (0.0028 if has_poly_in_bar else 0.008)
        if (bar_rms_scalar < rms_floor and poly_in_bar_cnt < 2) or is_no_chord:
            observations.append(
                BarGrooveObservation(
                    measure_index=m_idx,
                    is_silent=True,
                    phys_onsets=phys_arr,
                    slap_scores=slap_arr,
                )
            )
            continue

        mf0 = max(0, int(t0 * sr / hop))
        mf1 = max(mf0 + 1, min(len(oenv), int(t1 * sr / hop)))
        bar_o_max = float(np.max(oenv[mf0:mf1])) + 1e-6
        bar_r_max = float(np.percentile(rms[mf0:mf1], 95)) + 1e-6
        bar_h_max = float(np.max(hi_band[mf0:mf1])) + 1e-6

        slot_dur = m_dur / n_slots
        for k in range(n_slots):
            st = t0 + k * slot_dur
            f0 = max(0, int((st - 0.065) * sr / hop))
            f1 = min(len(oenv), int((st + 0.065) * sr / hop) + 1)
            p_on = float(np.max(oenv[f0:f1]) / bar_o_max) if f1 > f0 else 0.0
            p_hi = float(np.max(hi_band[f0:f1]) / bar_h_max) if f1 > f0 else 0.0
            phys_arr[k] = min(1.0, p_on)

            r0 = min(len(rms) - 1, max(0, int((st + 0.075) * sr / hop)))
            r1 = min(len(rms), max(r0 + 1, int((st + min(0.21, slot_dur * 0.65)) * sr / hop)))
            post_e = float(np.mean(rms[r0:r1]) / bar_r_max) if r1 > r0 else 0.0

            is_backbeat = beats_per_measure == 4 and k in {2, 6}
            max_post = 0.44 if is_backbeat else 0.36
            min_on = 0.36 if is_backbeat else 0.44
            if p_on >= min_on and post_e <= max_post:
                mute_strength = max(0.0, 1.0 - post_e / (max_post + 0.04))
                slap_s = (
                    0.55 * p_on * mute_strength
                    + 0.25 * p_hi * mute_strength
                    + (0.32 * mute_strength if is_backbeat else 0.0)
                )
                slap_arr[k] = min(1.0, slap_s)

        observations.append(
            BarGrooveObservation(
                measure_index=m_idx,
                is_silent=False,
                phys_onsets=phys_arr,
                slap_scores=slap_arr,
            )
        )

    return observations


def _realize_role_on_voicing(
    role: SlotRole,
    voicing: ChordVoicing,
    capo: int,
) -> Tuple[str, List[StringFret], Optional[str], float]:
    """Map a percussive slap or fallback bass-pinch cleanly onto the active chord diagram box."""
    playable = [(6 - idx, f) for idx, f in enumerate(voicing.frets) if f >= 0]
    if not playable:
        return "rest", [], None, 0.0

    fret_by_str = {s: f for s, f in playable}
    bass_s = voicing.bass_string if voicing.bass_string in fret_by_str else max(fret_by_str.keys())

    if role == "slap":
        slap_strs = [s for s in (4, 3, 2) if s in fret_by_str] or [s for s, _ in playable[:3]]
        notes = [StringFret(string=s, fret=fret_by_str[s]) for s in slap_strs]
        return "mute", notes, "slap", 0.94

    if role == "bass_pinch":
        pick = [bass_s] + [s for s in (3, 2) if s in fret_by_str and s != bass_s]
        notes = [StringFret(string=s, fret=fret_by_str[s]) for s in pick]
        return "pluck", notes, "let_ring", 0.92

    return "rest", [], None, 0.0


def _clean_slot_poly_notes(
    notes: Sequence[PolyGuitarNote], is_muscriptor: bool = False
) -> List[PolyGuitarNote]:
    """Deduplicate identical MIDI pitches within one cluster.

    For Basic Pitch, suppresses weak octave-harmonic ghosts. For MuScriptor (which accurately
    transcribes full 5-6 string chords with genuine octaves like Eb3+Eb4 and G3+G4), preserves
    every distinct octave chord tone intact!
    """
    best_by_pitch: Dict[int, PolyGuitarNote] = {}
    for n in notes:
        prev = best_by_pitch.get(n.midi_pitch)
        if prev is None or n.velocity > prev.velocity:
            best_by_pitch[n.midi_pitch] = n

    if is_muscriptor:
        return [best_by_pitch[p] for p in sorted(best_by_pitch)]

    cleaned: List[PolyGuitarNote] = []
    for p, n in sorted(best_by_pitch.items()):
        lower = best_by_pitch.get(p - 12)
        if lower is not None and n.velocity <= lower.velocity + 0.03 and not n.has_slide:
            continue
        cleaned.append(n)
    return cleaned


def align_drumless_guitar_downbeats(
    measure_bounds: Sequence[Tuple[float, float]],
    poly_notes: Sequence[PolyGuitarNote],
    drums_ratio: float = 0.0,
) -> List[Tuple[float, float]]:
    """On drumless / sparse-drum guitar tracks (e.g., solo R&B / fingerstyle), beat trackers
    often drift by 0.15–0.45s over time. Anchor each bar's Beat-1 boundary smoothly onto the
    real guitarist's low bass downbeat so BOTH visual TAB beats and synced audio playback lock tight!
    """
    bounds = [(float(a), float(b)) for a, b in measure_bounds]
    if len(bounds) < 2 or not poly_notes or drums_ratio > 0.10:
        return bounds

    bp_lat = note_onset_latency_sec(poly_notes)
    raw_shifts: List[Optional[float]] = []
    for t0, t1 in bounds:
        m_dur = max(0.5, t1 - t0)
        max_fwd = min(0.28, m_dur * 0.14)
        max_bwd = min(0.12, m_dur * 0.08)
        cands = [
            n
            for n in poly_notes
            if not getattr(n, "is_slap", False)
            and (t0 - max_bwd) <= (n.start_sec - bp_lat) <= (t0 + max_fwd)
            and n.midi_pitch <= 52
            and n.velocity >= 0.62
        ]
        if cands:
            first = min(cands, key=lambda n: n.start_sec)
            dt = (first.start_sec - bp_lat) - t0
            raw_shifts.append(float(np.clip(dt, -max_bwd, max_fwd)))
        else:
            raw_shifts.append(None)

    anchored = [s for s in raw_shifts if s is not None]
    if len(anchored) < 3:
        return bounds
    # Idempotency guard: if bounds are already tightly locked (<35ms median offset), don't drift them again!
    if float(np.median(np.abs(anchored))) < 0.035:
        return bounds

    # Fill gaps by linear interpolation from nearest anchored neighbors, then 3-bar median smooth
    filled: List[float] = [0.0] * len(bounds)
    last_idx = -1
    for i, s in enumerate(raw_shifts):
        if s is not None:
            if last_idx < 0:
                for j in range(0, i + 1):
                    filled[j] = s
            else:
                s0 = raw_shifts[last_idx] or 0.0
                span = i - last_idx
                for j in range(last_idx + 1, i + 1):
                    alpha = (j - last_idx) / span
                    filled[j] = s0 * (1.0 - alpha) + s * alpha
            last_idx = i
    if 0 <= last_idx < len(bounds) - 1:
        tail_s = raw_shifts[last_idx] or 0.0
        for j in range(last_idx + 1, len(bounds)):
            filled[j] = tail_s

    smoothed = list(filled)
    for i in range(1, len(filled) - 1):
        smoothed[i] = float(np.median([filled[i - 1], filled[i], filled[i + 1]]))

    new_starts = [max(0.0, bounds[i][0] + smoothed[i]) for i in range(len(bounds))]
    # Guarantee every bar keeps >= 82% of its original duration (never collapse a bar!)
    for i in range(1, len(new_starts)):
        orig_prev_dur = max(0.8, bounds[i][0] - bounds[i - 1][0])
        min_gap = orig_prev_dur * 0.82
        if new_starts[i] < new_starts[i - 1] + min_gap:
            new_starts[i] = new_starts[i - 1] + min_gap

    out: List[Tuple[float, float]] = []
    for i in range(len(bounds)):
        s_t = new_starts[i]
        orig_dur = max(0.8, bounds[i][1] - bounds[i][0])
        e_t = new_starts[i + 1] if i + 1 < len(bounds) else max(s_t + orig_dur * 0.9, bounds[i][1])
        out.append((round(s_t, 4), round(e_t, 4)))
    return out


def _map_poly_notes_to_chord_box(
    slot_notes: Sequence[PolyGuitarNote],
    voicing: ChordVoicing,
    capo: int,
    max_notes: int = 4,
    require_bass_string: Optional[int] = None,
    prev_notes: Optional[Sequence[StringFret]] = None,
) -> Tuple[List[StringFret], bool]:
    """Exact joint multi-string fingering solver for a simultaneous guitar cluster.

    Unlike greedy note-by-note assignment (which can drop valid chord tones due to earlier
    string collisions), this performs exact backtracking across all playable (string, fret)
    combinations within a biomechanical <=4-fret hand span:
      1. Maximizes preserved transcribed notes (zero unnecessary drops!)
      2. Minimizes hand-box distance, fret stretch, string crossing, and preserves same-string
         continuity with `prev_notes` for authentic hammer-ons, pull-offs, and slides.
    """
    playable = [(6 - idx, f) for idx, f in enumerate(voicing.frets) if f >= 0]
    fret_by_str = {s: f for s, f in playable}
    fretted = [f for _, f in playable if f > 0]
    box_min = min(fretted) if fretted else 1
    box_max = max(fretted) if fretted else 3
    box_center = (box_min + box_max) * 0.5
    prev_by_str = {pn.string: pn.fret for pn in (prev_notes or [])}
    prev_fretted = [pn.fret for pn in (prev_notes or []) if pn.fret > 0]
    prev_center = (sum(prev_fretted) / len(prev_fretted)) if prev_fretted else box_center

    # Deduplicate by MIDI pitch (keep highest velocity), cap at max_notes preserving bass+treble
    by_midi: Dict[int, PolyGuitarNote] = {}
    for n in slot_notes:
        old = by_midi.get(n.midi_pitch)
        if old is None or n.velocity > old.velocity:
            by_midi[n.midi_pitch] = n
    ranked = sorted(by_midi.values(), key=lambda n: (-n.velocity, n.midi_pitch))[:max_notes]

    fixed_mapped: List[StringFret] = []
    fixed_strings: set[int] = set()
    fixed_midis: set[int] = set()
    if require_bass_string is not None and require_bass_string in fret_by_str:
        bf = fret_by_str[require_bass_string]
        fixed_strings.add(require_bass_string)
        fixed_midis.add(STANDARD_TUNING_MIDI[6 - require_bass_string] + capo + bf)
        fixed_mapped.append(StringFret(string=require_bass_string, fret=bf))

    target_notes = [n for n in ranked if n.midi_pitch not in fixed_midis]
    target_notes.sort(key=lambda n: n.midi_pitch)  # low -> high for natural string ordering

    # Precompute scored candidate (string, fret, local_cost) per note
    note_cands: List[Tuple[PolyGuitarNote, List[Tuple[int, int, float]]]] = []
    for n in target_notes:
        cands: List[Tuple[int, int, float]] = []
        for s in range(1, 7):
            if s in fixed_strings:
                continue
            rel_f = n.midi_pitch - (STANDARD_TUNING_MIDI[6 - s] + capo)
            if rel_f < 0 or rel_f > 14:
                continue

            if fret_by_str.get(s) == rel_f:
                cost = 0.0
            else:
                if rel_f == 0 and box_min <= 3:
                    cost = 0.72
                elif (box_min - 2) <= rel_f <= (box_max + 3):
                    cost = 0.85 + 0.28 * abs(rel_f - box_center)
                elif rel_f <= 12:
                    cost = 2.35 + 0.34 * abs(rel_f - box_center)
                else:
                    cost = 4.2 + 0.40 * abs(rel_f - box_center)

                if n.midi_pitch >= 62 and s >= 4:
                    cost += 2.1
                elif n.midi_pitch <= 51 and s <= 3:
                    cost += 2.4

            # Smooth hand continuity with previous beat
            if rel_f > 0:
                cost += 0.10 * abs(rel_f - prev_center)

            # Legato continuity bonus: favor same string within 1-3 frets of the previous note!
            if s in prev_by_str and 1 <= abs(rel_f - prev_by_str[s]) <= 3:
                cost -= 0.75

            cands.append((s, rel_f, cost))
        if cands:
            cands.sort(key=lambda x: x[2])
            note_cands.append((n, cands[:4]))

    if not note_cands:
        fixed_mapped.sort(key=lambda sf: -sf.string)
        return fixed_mapped, False

    def _solve_subset(
        subset: Sequence[Tuple[PolyGuitarNote, List[Tuple[int, int, float]]]]
    ) -> Optional[Tuple[List[StringFret], bool]]:
        best_score = 1e9
        best_assign: Optional[List[Tuple[int, int, bool]]] = None

        init_frets = [sf.fret for sf in fixed_mapped if sf.fret > 0]
        init_min = min(init_frets) if init_frets else 99
        init_max = max(init_frets) if init_frets else -1

        def _bt(
            idx: int,
            used_s: set[int],
            chosen: List[Tuple[int, int, bool]],
            acc_cost: float,
            f_min: int,
            f_max: int,
        ) -> None:
            nonlocal best_score, best_assign
            if acc_cost >= best_score:
                return
            if idx == len(subset):
                span = (f_max - f_min) if f_min <= f_max else 0
                order_pen = 0.0
                for k in range(len(chosen) - 1):
                    # subset is sorted low->high pitch, so string numbers should descend (6->1)
                    if chosen[k][0] < chosen[k + 1][0]:
                        order_pen += 0.85
                total = acc_cost + 0.35 * max(0, span - 2) + order_pen
                if total < best_score:
                    best_score = total
                    best_assign = list(chosen)
                return

            n_obj, cands = subset[idx]
            for s, f_val, c_cost in cands:
                if s in used_s:
                    continue
                n_min = f_min if f_val == 0 else min(f_min, f_val)
                n_max = f_max if f_val == 0 else max(f_max, f_val)
                if n_min <= n_max and (n_max - n_min) > 4:
                    continue
                used_s.add(s)
                chosen.append((s, f_val, n_obj.has_slide))
                _bt(idx + 1, used_s, chosen, acc_cost + c_cost, n_min, n_max)
                chosen.pop()
                used_s.remove(s)

        _bt(0, set(fixed_strings), [], 0.0, init_min, init_max)
        if best_assign is None:
            return None
        out = list(fixed_mapped) + [StringFret(string=s, fret=f) for s, f, _ in best_assign]
        any_sl = any(sl for _, _, sl in best_assign)
        out.sort(key=lambda sf: -sf.string)
        return out, any_sl

    # First try fitting ALL notes in the cluster simultaneously (zero drops!)
    solved = _solve_subset(note_cands)
    if solved is not None:
        return solved

    # If >4-fret stretch makes all N notes physically impossible simultaneously, drop lowest-velocity
    # inner notes one at a time until the largest physically playable chord subset fits cleanly.
    ordered_by_priority = sorted(note_cands, key=lambda pair: (-pair[0].velocity, pair[0].midi_pitch))
    for keep_k in range(len(ordered_by_priority) - 1, 0, -1):
        sub = sorted(ordered_by_priority[:keep_k], key=lambda pair: pair[0].midi_pitch)
        solved = _solve_subset(sub)
        if solved is not None:
            return solved

    fixed_mapped.sort(key=lambda sf: -sf.string)
    return fixed_mapped, False


def _auto_lock_bar_phase(
    bar_notes: Sequence[PolyGuitarNote],
    t0: float,
    sec_per_beat: float,
    beats_per_measure: int,
    bp_lat: float,
) -> float:
    """Detect uniform +/-16th-note rubato/beat-grid drift inside a single bar and return the optimal
    beat-phase correction `delta_beat` in {0.0, -0.25, +0.25}.

    Only activates when a bar has ZERO Beat-1 attacks, <=1 quarter-beat attacks, AND >=65% of
    unique attack slots fall strictly on off-16ths (.25 / .75), so genuinely syncopated bars
    (like steady 16th-note strumming anchored on Beat 1) are NEVER disturbed!
    """
    if len(bar_notes) < 2 or sec_per_beat <= 0.05:
        return 0.0

    raw_items: List[Tuple[float, int]] = []
    for n in bar_notes:
        rb = max(0.0, ((n.start_sec - bp_lat) - t0) / sec_per_beat)
        raw_items.append((rb, int(n.midi_pitch)))

    def _slot_metrics(delta: float) -> Tuple[float, bool, int, float, bool]:
        slot_midis: Dict[int, List[int]] = {}
        out_of_bounds = False
        for rb, midi in raw_items:
            sb = rb + delta
            if sb < -0.14 or sb > beats_per_measure - 0.08:
                out_of_bounds = True
            s16 = int(round(sb * 4.0))
            s16 = max(0, min(beats_per_measure * 4 - 1, s16))
            slot_midis.setdefault(s16, []).append(midi)

        slots = sorted(slot_midis.keys())
        n_uniq = len(slots)
        if n_uniq == 0:
            return -99.0, False, 0, 0.0, True

        has_beat1 = 0 in slot_midis
        has_bass_beat1 = has_beat1 and any(m <= 54 for m in slot_midis[0])
        quarter_cnt = sum(1 for s in slots if (s % 4) == 0)
        eighth_cnt = sum(1 for s in slots if (s % 4) == 2)
        off16_cnt = sum(1 for s in slots if (s % 2) == 1)
        off16_ratio = off16_cnt / float(n_uniq)

        sc = (
            (2.1 if has_bass_beat1 else 0.0)
            + (1.4 if has_beat1 else 0.0)
            + 1.05 * quarter_cnt
            + 0.45 * eighth_cnt
            - 0.55 * off16_cnt
        )
        if delta < 0.0 and any(s == 0 for s in slots):
            sc += 0.15  # Slight preference for pulling late rubato back onto Beat 1
        if out_of_bounds:
            sc -= 0.80
        return sc, has_beat1, quarter_cnt, off16_ratio, out_of_bounds

    base_sc, base_beat1, base_q_cnt, base_off16_ratio, _ = _slot_metrics(0.0)
    if base_beat1 or base_q_cnt > 1 or base_off16_ratio < 0.65:
        return 0.0

    best_delta = 0.0
    best_sc = base_sc
    for cand in (-0.25, 0.25):
        c_sc, c_beat1, _, _, _ = _slot_metrics(cand)
        if c_sc > best_sc and c_sc >= base_sc + 1.50 and (c_beat1 or c_sc >= base_sc + 2.40):
            best_sc = c_sc
            best_delta = cand

    return best_delta


def quantize_bar_notes_adaptive(
    bar_notes: Sequence[PolyGuitarNote],
    t0: float,
    sec_per_beat: float,
    beats_per_measure: int,
    bp_lat: float,
    bar_phase_delta: float = 0.0,
    prefer_triplet: bool = False,
) -> Tuple[Dict[float, List[PolyGuitarNote]], bool]:
    """Adaptive Duple-16th vs Triplet/Swing-12th bar quantizer.

    Automatically detects whether a measure is played with straight duple subdivisions
    (8th/16th grid: `0.00, 0.25, 0.50, 0.75`) OR triplet / swing shuffle feel
    (`0.00, 0.333, 0.667`), choosing whichever grid yields markedly lower timing error
    (or triplet directly when `prefer_triplet=True`), while NEVER collapsing two
    consecutive same-pitch plucks (`>= 100ms` apart) into the same slot.
    """
    if not bar_notes:
        return {}, False

    raw_beats: List[Tuple[PolyGuitarNote, float]] = []
    for n in bar_notes:
        rb = max(0.0, ((n.start_sec - bp_lat) - t0) / max(1e-4, sec_per_beat) + bar_phase_delta)
        raw_beats.append((n, rb))

    use_triplet = bool(prefer_triplet)
    if not use_triplet and len(raw_beats) >= 4:
        w_sum = 0.0
        duple_err = 0.0
        trip_err = 0.0
        trip_sub_cnt = 0
        for n, rb in raw_beats:
            w = max(0.35, float(n.velocity))
            w_sum += w
            duple_err += w * abs(rb - round(rb * 4.0) / 4.0)
            q3 = round(rb * 3.0)
            trip_err += w * abs(rb - q3 / 3.0)
            if (int(q3) % 3) in {1, 2} and abs(rb - q3 / 3.0) <= 0.11:
                trip_sub_cnt += 1
        duple_mean = duple_err / max(1e-6, w_sum)
        trip_mean = trip_err / max(1e-6, w_sum)
        # Only switch a bar to triplet/swing when the triplet fit is clearly superior (< 0.72x duple err)
        if trip_sub_cnt >= 2 and trip_mean < 0.72 * duple_mean and trip_mean <= 0.095:
            use_triplet = True

    grid_div = 3.0 if use_triplet else 4.0
    step = 1.0 / grid_div
    max_beat = float(beats_per_measure) - step

    slot_groups: Dict[float, List[PolyGuitarNote]] = {}
    for n, rb in raw_beats:
        qb = round(rb * grid_div) / grid_div
        qb = round(max(0.0, min(max_beat, qb)), 3)
        if qb in slot_groups and any(
            prev_n.midi_pitch == n.midi_pitch and (n.start_sec - prev_n.start_sec) >= 0.10
            for prev_n in slot_groups[qb]
        ):
            next_qb = round(qb + step, 3)
            if next_qb < beats_per_measure:
                qb = next_qb
        slot_groups.setdefault(qb, []).append(n)

    return slot_groups, use_triplet


