from __future__ import annotations

from typing import List, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.fretboard_dp import MelodyNote
from backend.schema import SectionType


def extract_intro_melody(
    melody_audio: np.ndarray,
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
    measure_sections: Sequence[SectionType],
    beats_per_measure: int = 4,
) -> List[MelodyNote]:
    """Extract clean, quantized 8th-note melody notes on intro/interlude measures for DP tabbing."""
    target_indices = [
        i for i, sec in enumerate(measure_sections) if sec in {"intro", "interlude"}
    ]
    if not target_indices:
        return []

    notes: List[MelodyNote] = []
    subdivisions = beats_per_measure * 2  # 8th-note grid (0.5 beat steps)
    step_beats = 0.5

    for m_idx in target_indices:
        t0, t1 = measure_bounds[m_idx]
        s0 = max(0, int(t0 * sr))
        s1 = min(len(melody_audio), int(t1 * sr))
        seg = melody_audio[s0:s1]
        if len(seg) < int(0.3 * sr):
            continue
        if float(np.sqrt(np.mean(seg ** 2))) < 0.015:
            continue

        # Fast & accurate probabilistic YIN primary voice + CQT polyphonic companion-voice detection
        f0, voiced_flag, voiced_prob = librosa.pyin(
            seg,
            fmin=float(librosa.note_to_hz("E3")),
            fmax=float(librosa.note_to_hz("E6")),
            sr=sr,
            hop_length=512,
        )
        if f0 is None or len(f0) == 0:
            continue

        # Semitone CQT (E3=52 .. E6=88 -> 37 bins) for polyphonic dyad/arpeggio voice detection
        cqt_fmin_midi = 52
        cqt_bins = 37
        try:
            cqt_mag = np.abs(
                librosa.cqt(
                    seg,
                    sr=sr,
                    hop_length=512,
                    fmin=float(librosa.midi_to_hz(cqt_fmin_midi)),
                    n_bins=cqt_bins,
                    bins_per_octave=12,
                )
            )
        except Exception:
            cqt_mag = None

        # Quantize pitch per 8th-note slot
        n_frames = len(f0)
        prev_midi = None
        for slot in range(subdivisions):
            fr0 = int((slot / subdivisions) * n_frames)
            fr1 = max(fr0 + 1, int(((slot + 1) / subdivisions) * n_frames))
            sl_f0 = f0[fr0:fr1]
            sl_v = voiced_flag[fr0:fr1]
            sl_p = voiced_prob[fr0:fr1]

            valid = sl_f0[(sl_v) & (~np.isnan(sl_f0)) & (sl_p >= 0.45)]
            if len(valid) == 0:
                prev_midi = None
                continue

            median_hz = float(np.median(valid))
            midi_val = int(round(float(librosa.hz_to_midi(median_hz))))
            conf = float(np.mean(sl_p[sl_v])) if np.any(sl_v) else 0.5

            # Check onset energy at start of slot to distinguish repeated note vs sustain
            slot_s0 = int((slot / subdivisions) * len(seg))
            slot_s1 = min(len(seg), int(((slot + 1) / subdivisions) * len(seg)))
            slot_rms = float(np.sqrt(np.mean(seg[slot_s0:slot_s1] ** 2))) if slot_s1 > slot_s0 else 0.0

            if prev_midi == midi_val and notes and notes[-1].measure_index == m_idx:
                # Sustain previous note unless there is a clear re-attack on a beat boundary
                if slot % 2 == 1 or slot_rms < 0.04:
                    notes[-1].duration_beats = round(notes[-1].duration_beats + step_beats, 3)
                    continue

            beat_off = round(slot * step_beats, 3)
            notes.append(
                MelodyNote(
                    measure_index=m_idx,
                    beat_offset=beat_off,
                    duration_beats=step_beats,
                    midi_pitch=midi_val,
                    confidence=round(conf, 3),
                )
            )
            prev_midi = midi_val

            # Polyphonic companion voice detection (guitar double-stops / piano dyads)
            if cqt_mag is not None and cqt_mag.shape[1] > 0:
                c0 = min(cqt_mag.shape[1] - 1, fr0)
                c1 = max(c0 + 1, min(cqt_mag.shape[1], fr1))
                spec_vec = np.mean(cqt_mag[:, c0:c1], axis=1)
                p_bin = midi_val - cqt_fmin_midi
                p_energy = float(spec_vec[p_bin]) if 0 <= p_bin < cqt_bins else float(np.max(spec_vec))
                if p_energy > 1e-4:
                    # Find strongest local spectral peak that is NOT a 2nd/3rd/4th harmonic overtone
                    best_comp_midi = None
                    best_comp_val = 0.0
                    for b in range(1, cqt_bins - 1):
                        val = float(spec_vec[b])
                        if val < 0.48 * p_energy or val <= spec_vec[b - 1] or val < spec_vec[b + 1]:
                            continue
                        cand_midi = cqt_fmin_midi + b
                        diff = abs(cand_midi - midi_val)
                        # Reject same note, adjacent semitone bleed, and pure harmonic overtones
                        if diff < 3 or (cand_midi - midi_val) in {12, 19, 24}:
                            continue
                        if val > best_comp_val:
                            best_comp_val = val
                            best_comp_midi = cand_midi
                    if best_comp_midi is not None:
                        notes.append(
                            MelodyNote(
                                measure_index=m_idx,
                                beat_offset=beat_off,
                                duration_beats=step_beats,
                                midi_pitch=best_comp_midi,
                                confidence=round(min(0.95, conf * (best_comp_val / p_energy)), 3),
                            )
                        )

    return notes
