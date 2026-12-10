from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.patterns import PatternStep
from backend.schema import EventType

PlayStyle = Literal["strum", "arpeggio", "mixed"]


@dataclass
class MeasureGuitarProfile:
    measure_index: int
    strum_score: float
    has_mute_backbeat: bool
    onsets_in_bar: int
    slot_strengths: List[float]
    slot_types: List[str]
    bar_steps: Tuple[PatternStep, ...] = field(default_factory=tuple)


@dataclass
class GuitarTrackAnalysis:
    dominant_style: PlayStyle
    avg_strum_score: float
    has_mute_groove: bool
    subdivision: int = 2  # 2 = 8th-note grid, 4 = 16th-note grid
    avg_onsets_per_bar: float = 0.0
    extracted_strum_steps: Tuple[PatternStep, ...] = field(default_factory=tuple)
    extracted_strum_hint: str = ""
    per_measure: List[MeasureGuitarProfile] = field(default_factory=list)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) > 0 else 0.0


def analyze_guitar_playing_style(
    guitar_audio: np.ndarray,
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
    beats_per_measure: int = 4,
    bpm: float = 100.0,
    measure_sections: Sequence[str] | None = None,
) -> GuitarTrackAnalysis:
    """Analyze an isolated guitar stem at 16th-note resolution (hop=128, ~5.8ms) to:
      1. Classify strumming vs fingerpicking accurately.
      2. Auto-detect 8th-note vs 16th-note strumming density (critical for 65-95 BPM R&B/pop!).
      3. Extract the song's real strumming & palm-mute groove obeying the physical
         Right-Hand Alternating Pendulum Rule (even 16ths = ↓, odd 16ths = ↑).
    """
    if not measure_bounds or len(guitar_audio) < sr // 4:
        return GuitarTrackAnalysis(
            dominant_style="mixed",
            avg_strum_score=0.5,
            has_mute_groove=False,
        )

    hop = 128  # ~5.8ms resolution at 22050Hz so 16th-note strums are razor sharp
    S = np.abs(librosa.stft(guitar_audio, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)

    low_mask = (freqs >= 80) & (freqs <= 550)
    mid_mask = (freqs > 550) & (freqs <= 2200)
    high_mask = (freqs > 2200) & (freqs <= 9000)

    low_e = np.mean(S[low_mask, :], axis=0)
    mid_e = np.mean(S[mid_mask, :], axis=0)
    high_e = np.mean(S[high_mask, :], axis=0)

    def _flux(env: np.ndarray) -> np.ndarray:
        d = np.diff(env, prepend=env[0])
        return np.maximum(0.0, d)

    flux_high = _flux(high_e)
    # Standard librosa onset strength (super clean peak localization for guitar strums)
    oenv = librosa.onset.onset_strength(y=guitar_audio, sr=sr, hop_length=hop)
    oenv_norm = oenv / (float(np.percentile(oenv, 98)) + 1e-6)
    flux_high_norm = flux_high / (float(np.percentile(flux_high, 98)) + 1e-6)

    # Global onset count to measure true rhythmic density (onsets per bar)
    detected_onsets = librosa.onset.onset_detect(
        onset_envelope=oenv_norm, sr=sr, hop_length=hop, units="time", backtrack=False
    )

    flatness = librosa.feature.spectral_flatness(S=S + 1e-7)[0]
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)

    # Always analyze on a 16th-note grid (4 subdivisions/beat -> 16 slots in 4/4, 12 in 3/4)
    n_slots = beats_per_measure * 4
    per_measure: List[MeasureGuitarProfile] = []
    agg_oenv = np.zeros(n_slots, dtype=np.float64)
    agg_peak_hits = np.zeros(n_slots, dtype=np.float64)
    agg_mute_votes = np.zeros(n_slots, dtype=np.float64)
    valid_bars = 0
    total_bar_onsets = 0

    for m_idx, (t0, t1) in enumerate(measure_bounds):
        m_dur = max(0.2, t1 - t0)
        s0 = max(0, int(t0 * sr))
        s1 = min(len(guitar_audio), int(t1 * sr))
        if _rms(guitar_audio[s0:s1]) < 0.01:
            per_measure.append(
                MeasureGuitarProfile(
                    measure_index=m_idx,
                    strum_score=0.0,
                    has_mute_backbeat=False,
                    onsets_in_bar=0,
                    slot_strengths=[0.0] * n_slots,
                    slot_types=["none"] * n_slots,
                )
            )
            continue

        valid_bars += 1
        bar_onsets = detected_onsets[(detected_onsets >= t0) & (detected_onsets < t1)]
        total_bar_onsets += len(bar_onsets)

        slot_dur = m_dur / n_slots
        slot_strengths: List[float] = []
        slot_types: List[str] = []
        high_burst_scores: List[float] = []
        chord_polyphony_scores: List[float] = []
        mute_on_backbeat = 0

        # Map detected discrete onset peaks into their nearest 16th-note slot
        bar_slot_has_peak = [False] * n_slots
        for ot in bar_onsets:
            rel_slot = int(round(((ot - t0) / m_dur) * n_slots))
            if 0 <= rel_slot < n_slots:
                bar_slot_has_peak[rel_slot] = True
                agg_peak_hits[rel_slot] += 1.0

        for k in range(n_slots):
            st = t0 + k * slot_dur
            et = t0 + (k + 1) * slot_dur
            f0 = max(0, int(librosa.time_to_frames(st, sr=sr, hop_length=hop)))
            f1 = max(f0 + 1, min(S.shape[1], int(librosa.time_to_frames(et, sr=sr, hop_length=hop))))
            f_atk_end = max(f0 + 1, min(f1, f0 + max(2, int((f1 - f0) * 0.45))))
            f_tail_start = max(f_atk_end, f0 + int((f1 - f0) * 0.6))

            atk_oenv = float(np.max(oenv_norm[f0:f_atk_end])) if f_atk_end > f0 else 0.0
            atk_high = float(np.max(flux_high_norm[f0:f_atk_end])) if f_atk_end > f0 else 0.0
            slot_strengths.append(round(atk_oenv, 3))
            agg_oenv[k] += atk_oenv

            atk_flat = float(np.mean(flatness[f0:f_atk_end])) if f_atk_end > f0 else 0.0
            c_slice = np.mean(chroma[:, f0:f1], axis=1)
            c_max = float(np.max(c_slice)) + 1e-6
            active_pcs = int(np.sum((c_slice / c_max) >= 0.35))

            if bar_slot_has_peak[k] or atk_oenv >= 0.30:
                high_burst_scores.append(min(1.0, atk_high * 0.8 + atk_flat * 4.5))
                chord_polyphony_scores.append(min(1.0, active_pcs / 4.0))

            # Fast decay check for palm-mute chuck (especially on beats 2 & 4 -> slots 4 and 12)
            e_atk = float(np.mean(low_e[f0:f_atk_end] + mid_e[f0:f_atk_end] + high_e[f0:f_atk_end])) + 1e-6
            e_tail = float(np.mean(low_e[f_tail_start:f1] + mid_e[f_tail_start:f1] + high_e[f_tail_start:f1])) if f1 > f_tail_start else e_atk
            decay_ratio = e_tail / e_atk
            is_backbeat = (beats_per_measure == 4 and k in {4, 12})

            if not bar_slot_has_peak[k] and atk_oenv < 0.28:
                stype = "none"
            elif is_backbeat and decay_ratio < 0.46 and atk_high > 0.32:
                stype = "mute"
                agg_mute_votes[k] += 1.0
                mute_on_backbeat += 1
            else:
                # Right-Hand Alternating Pendulum Rule on 16th-note grid:
                # Even 16th slots (0,2,4,6,8,10,12,14) = Downstroke, Odd (1,3,5,7,9,11,13,15) = Upstroke
                stype = "strum_down" if (k % 2 == 0) else "strum_up"

            slot_types.append(stype)

        hb = float(np.mean(high_burst_scores)) if high_burst_scores else 0.0
        poly = float(np.mean(chord_polyphony_scores)) if chord_polyphony_scores else 0.0
        hit_ratio = min(1.0, len(bar_onsets) / 6.0)
        strum_score = float(np.clip(0.50 * hb + 0.30 * poly + 0.20 * hit_ratio, 0.0, 1.0))

        per_measure.append(
            MeasureGuitarProfile(
                measure_index=m_idx,
                strum_score=round(strum_score, 3),
                has_mute_backbeat=mute_on_backbeat >= 1,
                onsets_in_bar=len(bar_onsets),
                slot_strengths=slot_strengths,
                slot_types=slot_types,
            )
        )

    if valid_bars == 0:
        return GuitarTrackAnalysis("mixed", 0.5, False, per_measure=per_measure)

    strum_scores = [m.strum_score for m in per_measure if m.strum_score > 0]
    avg_strum = float(np.mean(strum_scores)) if strum_scores else 0.0
    avg_onsets = total_bar_onsets / valid_bars
    mute_bar_ratio = sum(1 for m in per_measure if m.has_mute_backbeat) / valid_bars
    has_mute_groove = mute_bar_ratio >= 0.25

    if avg_strum >= 0.44:
        dominant: PlayStyle = "strum"
    elif avg_strum <= 0.28:
        dominant = "arpeggio"
    else:
        dominant = "mixed"

    # Decide 16th-note vs 8th-note strumming grid!
    mean_oenv = agg_oenv / valid_bars
    peak_rate = agg_peak_hits / valid_bars  # fraction of bars with a detected onset peak at slot k
    # Combined slot salience score (0..1)
    combined = 0.55 * (mean_oenv / (float(np.max(mean_oenv)) + 1e-6)) + 0.45 * (
        peak_rate / (float(np.max(peak_rate)) + 1e-6)
    )

    odd_16th_mean = float(np.mean(combined[1::2]))
    even_8th_mean = float(np.mean(combined[0::2])) + 1e-6
    use_16th = (
        avg_onsets >= 7.2
        or (bpm <= 92.0 and avg_onsets >= 5.8)
        or (odd_16th_mean / even_8th_mean >= 0.68 and avg_onsets >= 5.5)
    )

    if use_16th:
        subdivision = 4
        # Target real song density: keep top-N salient 16th slots matching avg_onsets (clamped 8..13)
        target_hits = int(round(np.clip(avg_onsets, 8.0, 13.0)))
        # Always anchor beat 1 (slot 0); pick remaining highest-salience slots
        ranked = sorted(range(1, n_slots), key=lambda k: combined[k], reverse=True)
        chosen_slots = sorted([0] + ranked[: max(7, target_hits - 1)])
        step_unit = 0.25
    else:
        subdivision = 2
        # Fold 16 slots into 8th-note grid (0, 2, 4, 6, 8, 10, 12, 14)
        n_8 = beats_per_measure * 2
        comb_8 = np.array([max(combined[2 * j], 0.7 * combined[2 * j + 1]) for j in range(n_8)])
        target_hits = int(round(np.clip(avg_onsets, 5.0, 7.0)))
        ranked = sorted(range(1, n_8), key=lambda j: comb_8[j], reverse=True)
        chosen_slots = sorted([0] + ranked[: max(4, target_hits - 1)])
        step_unit = 0.5

    # Build physically playable PatternSteps obeying the Right-Hand Alternating Pendulum Rule!
    steps: List[PatternStep] = []
    hint_tokens: List[str] = []
    total_grid = beats_per_measure * subdivision

    for idx, k in enumerate(chosen_slots):
        next_k = chosen_slots[idx + 1] if idx + 1 < len(chosen_slots) else total_grid
        dur = round(max(step_unit, (next_k - k) * step_unit), 3)
        slot_16 = k if use_16th else k * 2

        is_backbeat = beats_per_measure == 4 and slot_16 in {4, 12}
        if is_backbeat and (agg_mute_votes[slot_16] / valid_bars >= 0.25 or (has_mute_groove and not use_16th)):
            ev_t: EventType = "mute"
        else:
            # Strict right-hand alternating rule: even grid = ↓, odd grid = ↑
            ev_t = "strum_down" if (k % 2 == 0) else "strum_up"

        sal = float(combined[slot_16])
        is_strong = slot_16 in {0, 8}
        accent = float(np.clip((0.86 if is_strong else 0.66) + 0.14 * sal, 0.62, 0.96))
        targets = ("ALL",) if (ev_t == "strum_down" and slot_16 % 4 == 0) else ("HIGH",)

        steps.append(
            PatternStep(
                beat_offset=round(k * step_unit, 3),
                duration_beats=dur,
                event_type=ev_t,
                targets=targets,
                accent=round(accent, 2),
            )
        )
        sym = "↓" if ev_t == "strum_down" else ("↑" if ev_t == "strum_up" else "×")
        hint_tokens.append(sym)

    # Lock ONE consistent strumming pattern per section (never jitter bar-to-bar!).
    # If a section's onset profile closely matches the global groove (cos_sim >= 0.85),
    # lock it directly to the song's canonical pattern so the whole groove stays rock-solid.
    canonical_steps = tuple(steps)
    sec_labels = list(measure_sections) if measure_sections and len(measure_sections) == len(per_measure) else ["main"] * len(per_measure)

    # Group contiguous bars belonging to the same section
    sec_groups: List[List[int]] = []
    for i, lbl in enumerate(sec_labels):
        if not sec_groups or sec_labels[sec_groups[-1][0]] != lbl:
            sec_groups.append([i])
        else:
            sec_groups[-1].append(i)

    comb_norm_vec = combined / (float(np.linalg.norm(combined)) + 1e-6)

    for grp in sec_groups:
        valid_in_grp = [per_measure[i] for i in grp if per_measure[i].onsets_in_bar > 0 and per_measure[i].slot_strengths]
        if not valid_in_grp:
            for i in grp:
                per_measure[i].bar_steps = canonical_steps
            continue

        sec_profile = np.mean([np.array(m.slot_strengths, dtype=np.float64) for m in valid_in_grp], axis=0)
        sec_profile_norm = sec_profile / (float(np.linalg.norm(sec_profile)) + 1e-6)
        cos_sim = float(np.dot(sec_profile_norm, comb_norm_vec))

        if cos_sim >= 0.85:
            # Same core groove as the song -> lock to canonical pattern (zero unnecessary changes!)
            locked_steps = canonical_steps
        else:
            # Distinct section groove -> derive ONE clean locked pattern for EVERY bar in this section
            sec_sal = sec_profile / (float(np.max(sec_profile)) + 1e-6)
            blended = 0.70 * sec_sal + 0.30 * combined
            sec_avg_onsets = float(np.mean([m.onsets_in_bar for m in valid_in_grp]))
            if use_16th:
                sec_hits = int(round(np.clip(sec_avg_onsets, 6, 13)))
                r_slots = sorted(range(1, n_slots), key=lambda k: blended[k], reverse=True)
                s_chosen = sorted([0] + r_slots[: max(5, sec_hits - 1)])
            else:
                n_8 = beats_per_measure * 2
                b8 = np.array([max(blended[2 * j], 0.7 * blended[2 * j + 1]) for j in range(n_8)])
                sec_hits = int(round(np.clip(sec_avg_onsets, 4, 7)))
                r_slots = sorted(range(1, n_8), key=lambda j: b8[j], reverse=True)
                s_chosen = sorted([0] + r_slots[: max(3, sec_hits - 1)])

            s_steps: List[PatternStep] = []
            for idx, k in enumerate(s_chosen):
                next_k = s_chosen[idx + 1] if idx + 1 < len(s_chosen) else total_grid
                dur = round(max(step_unit, (next_k - k) * step_unit), 3)
                slot_16 = k if use_16th else k * 2
                is_backbeat = beats_per_measure == 4 and slot_16 in {4, 12}
                mute_ratio = sum(1 for m in valid_in_grp if m.slot_types[slot_16] == "mute") / len(valid_in_grp)
                if is_backbeat and mute_ratio >= 0.30:
                    ev_t = "mute"
                else:
                    ev_t = "strum_down" if (k % 2 == 0) else "strum_up"
                sal = float(blended[slot_16])
                is_strong = slot_16 in {0, 8}
                accent = float(np.clip((0.86 if is_strong else 0.66) + 0.14 * sal, 0.62, 0.96))
                targets = ("ALL",) if (ev_t == "strum_down" and slot_16 % 4 == 0) else ("HIGH",)
                s_steps.append(
                    PatternStep(
                        beat_offset=round(k * step_unit, 3),
                        duration_beats=dur,
                        event_type=ev_t,
                        targets=targets,
                        accent=round(accent, 2),
                    )
                )
            locked_steps = tuple(s_steps)

        for i in grp:
            per_measure[i].bar_steps = locked_steps

    return GuitarTrackAnalysis(
        dominant_style=dominant,
        avg_strum_score=round(avg_strum, 3),
        has_mute_groove=has_mute_groove,
        subdivision=subdivision,
        avg_onsets_per_bar=round(avg_onsets, 2),
        extracted_strum_steps=tuple(steps),
        extracted_strum_hint=" ".join(hint_tokens),
        per_measure=per_measure,
    )
