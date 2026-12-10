from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.theory import NOTE_TO_PC
from backend.schema import JianpuNote

# Semitone offset from major tonic -> (degree_str, accidental)
_SEMITONE_TO_JIANPU: Dict[int, str] = {
    0: "1",
    1: "#1",
    2: "2",
    3: "#2",
    4: "3",
    5: "4",
    6: "#4",
    7: "5",
    8: "#5",
    9: "6",
    10: "b7",
    11: "7",
}


def _major_tonic_pc(key_name: str) -> int:
    """Return the major-scale tonic pitch class (1=X) for Jianpu notation.
    In Chinese Jianpu (首调唱名法), relative minor Am is written in 1=C (la=6).
    """
    is_minor = key_name.endswith("m")
    root = key_name[:-1] if is_minor else key_name
    pc = NOTE_TO_PC.get(root, 0)
    return (pc + 3) % 12 if is_minor else pc


def midi_to_jianpu_token(
    midi_pitch: int,
    original_key: str,
    center_midi: int = 60,
) -> Tuple[str, int]:
    """Convert absolute MIDI pitch to (degree_str, octave_shift) in movable-do Jianpu."""
    tonic_pc = _major_tonic_pc(original_key)
    # Pick tonic reference octave nearest to the singer's vocal center
    base_tonic_midi = 60 + tonic_pc
    while base_tonic_midi - center_midi > 6:
        base_tonic_midi -= 12
    while center_midi - base_tonic_midi > 6:
        base_tonic_midi += 12

    rel = midi_pitch - base_tonic_midi
    octave_shift = rel // 12
    semi = rel % 12
    degree = _SEMITONE_TO_JIANPU.get(semi, "1")
    octave_shift = max(-2, min(2, octave_shift))
    return degree, octave_shift


_DIATONIC_DEGREES = {"1", "2", "3", "4", "5", "6", "7"}


def _smooth_jianpu_slots(
    raw_slots: List[Optional[Tuple[str, int]]]
) -> List[Optional[Tuple[str, int]]]:
    """Despike 8th-note vocal contours: remove 1-slot vibrato/breath blips and vocal pitch scoops."""
    n = len(raw_slots)
    if n < 3:
        return raw_slots

    smoothed = list(raw_slots)
    # Pass 1: 3-point despike (A -> B -> A or A -> None -> A collapses into clean held A)
    for i in range(1, n - 1):
        prev_s = smoothed[i - 1]
        next_s = smoothed[i + 1]
        if prev_s is not None and prev_s == next_s and smoothed[i] != prev_s:
            smoothed[i] = prev_s

    # Pass 2: Snap isolated 1-slot chromatic scoops (#1, #2, #4, #5, b7) into following diatonic note
    for i in range(n - 1):
        cur = smoothed[i]
        nxt = smoothed[i + 1]
        if cur is None or nxt is None:
            continue
        if cur[0] not in _DIATONIC_DEGREES and nxt[0] in _DIATONIC_DEGREES:
            prev_same = i > 0 and smoothed[i - 1] == cur
            if not prev_same:
                smoothed[i] = nxt

    return smoothed


def _level_vocal_dynamics(y: np.ndarray, sr: int) -> np.ndarray:
    """Gentle 2.5s window AGC so intimate verses & breathy falsetto outros don't drop out in pYIN."""
    arr = np.asarray(y, dtype=np.float32)
    win = max(1, int(2.5 * sr))
    hop = max(1, sr // 4)
    rms = librosa.feature.rms(y=arr, frame_length=win, hop_length=hop, center=True)[0]
    if len(rms) == 0:
        return arr
    target = float(np.percentile(rms[rms > 0.008], 75)) if np.any(rms > 0.008) else 0.08
    target = max(0.05, min(0.18, target))
    gain = np.where(rms > 0.006, np.clip(target / (rms + 1e-6), 0.7, 5.5), 1.0).astype(np.float32)
    t_frames = np.linspace(0, len(arr) - 1, len(gain), dtype=np.float32)
    sample_gain = np.interp(np.arange(len(arr), dtype=np.float32), t_frames, gain).astype(np.float32)
    leveled = arr * sample_gain
    peak = float(np.max(np.abs(leveled))) + 1e-6
    if peak > 0.98:
        leveled = leveled * (0.95 / peak)
    return leveled


def extract_vocal_jianpu(
    vocals_audio: Optional[np.ndarray],
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
    original_key: str,
    beats_per_measure: int = 4,
) -> Dict[int, List[JianpuNote]]:
    """Extract quantized 8th-note Jianpu (简谱) vocal main melody per measure from the vocals stem.

    Uses dynamics-leveled pYIN + Harmonic-Sum CQT pitch rescue on breathy/falsetto/layered vocal
    passages so main melody lines are never lost into empty `0` rests!
    """
    result: Dict[int, List[JianpuNote]] = {i: [] for i in range(len(measure_bounds))}
    if vocals_audio is None or len(vocals_audio) < sr // 2 or not measure_bounds:
        return result

    raw_v = np.asarray(vocals_audio, dtype=np.float32)
    if float(np.sqrt(np.mean(raw_v ** 2))) < 0.006:
        return result

    y_lvl = _level_vocal_dynamics(raw_v, sr)
    hop = 512
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y_lvl,
        fmin=float(librosa.note_to_hz("G2")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sr,
        hop_length=hop,
    )
    if f0 is None or len(f0) == 0:
        return result

    valid_all = f0[(voiced_flag) & (~np.isnan(f0)) & (voiced_prob >= 0.30)]
    if len(valid_all) < 5:
        valid_all = f0[(~np.isnan(f0)) & (voiced_prob >= 0.18)]
    if len(valid_all) < 3:
        return result
    center_midi = int(round(float(np.median(librosa.hz_to_midi(valid_all)))))

    # Precompute vocal frame RMS & harmonic CQT salience for rescuing breathy/falsetto dropouts
    v_rms = librosa.feature.rms(y=raw_v, frame_length=1024, hop_length=hop, center=True)[0]
    active_rms_vals = v_rms[v_rms > 0.005]
    rms_floor = max(0.010, float(np.percentile(active_rms_vals, 22)) if len(active_rms_vals) > 10 else 0.015)

    cqt_fmin_midi = 43  # G2
    cqt_n_bins = 48  # G2..F#6
    work_sr = 22050
    y_cqt = librosa.resample(y_lvl, orig_sr=sr, target_sr=work_sr) if sr != work_sr else y_lvl
    cqt_hop = 256
    C = np.abs(
        librosa.cqt(
            y=y_cqt,
            sr=work_sr,
            hop_length=cqt_hop,
            fmin=float(librosa.midi_to_hz(cqt_fmin_midi)),
            n_bins=cqt_n_bins,
            bins_per_octave=12,
        )
    )
    cqt_fps = work_sr / float(cqt_hop)

    def _cqt_rescue_midi(st_sec: float, et_sec: float) -> Optional[int]:
        c0 = max(0, min(C.shape[1] - 1, int(st_sec * cqt_fps)))
        c1 = max(c0 + 1, min(C.shape[1], int(et_sec * cqt_fps)))
        if c1 <= c0:
            return None
        spec = np.mean(C[:, c0:c1], axis=1)
        lo_m = max(cqt_fmin_midi, center_midi - 12)
        hi_m = min(cqt_fmin_midi + cqt_n_bins - 1, center_midi + 14)
        best_m = None
        best_sc = 0.0
        mean_spec = float(np.mean(spec)) + 1e-6
        for m in range(lo_m, hi_m + 1):
            b = m - cqt_fmin_midi
            sc = float(spec[b])
            if b + 12 < cqt_n_bins:
                sc += 0.45 * float(spec[b + 12])
            if b + 19 < cqt_n_bins:
                sc += 0.20 * float(spec[b + 19])
            if sc > best_sc:
                best_sc = sc
                best_m = m
        if best_m is not None and best_sc >= 2.2 * mean_spec:
            return best_m
        return None

    subdivisions = beats_per_measure * 2  # 8th-note grid
    step_beats = 0.5
    n_frames = len(f0)

    for m_idx, (t0, t1) in enumerate(measure_bounds):
        m_dur = max(0.2, t1 - t0)
        slot_dur = m_dur / subdivisions
        raw_midis: List[Optional[int]] = []

        for slot in range(subdivisions):
            st = t0 + slot * slot_dur
            et = t0 + (slot + 1) * slot_dur
            fr0 = max(0, int(librosa.time_to_frames(st, sr=sr, hop_length=hop)))
            fr1 = max(fr0 + 1, min(n_frames, int(librosa.time_to_frames(et, sr=sr, hop_length=hop))))
            if fr0 >= n_frames:
                raw_midis.append(None)
                continue

            slot_rms = float(np.mean(v_rms[fr0 : min(len(v_rms), fr1)])) if fr0 < len(v_rms) else 0.0
            if slot_rms < rms_floor * 0.72:
                raw_midis.append(None)
                continue

            sl_f0 = f0[fr0:fr1]
            sl_v = voiced_flag[fr0:fr1]
            sl_p = voiced_prob[fr0:fr1]
            valid = sl_f0[(sl_v) & (~np.isnan(sl_f0)) & (sl_p >= 0.24)]
            if len(valid) >= max(1, (fr1 - fr0) // 5):
                med_midi = int(round(float(librosa.hz_to_midi(float(np.median(valid))))))
                raw_midis.append(med_midi)
            elif slot_rms >= rms_floor * 1.15:
                # Active vocal energy where pYIN dropped (breathy/falsetto/reverb): rescue via harmonic CQT!
                rescued = _cqt_rescue_midi(st, et)
                raw_midis.append(rescued)
            else:
                raw_midis.append(None)

        # Eliminate isolated 1-slot octave-flip glitches while keeping true vocal contour
        for i in range(1, len(raw_midis) - 1):
            cur_m = raw_midis[i]
            prev_m, next_m = raw_midis[i - 1], raw_midis[i + 1]
            if cur_m is not None and prev_m is not None and next_m is not None:
                if abs(cur_m - prev_m) >= 10 and abs(cur_m - next_m) >= 10 and abs(prev_m - next_m) <= 5:
                    raw_midis[i] = int(round(0.5 * (prev_m + next_m)))

        raw_slots: List[Optional[Tuple[str, int]]] = [
            midi_to_jianpu_token(m, original_key, center_midi) if m is not None else None
            for m in raw_midis
        ]

        # Despike R&B vibrato blips and vocal scoops before rhythmic compression
        raw_slots = _smooth_jianpu_slots(raw_slots)

        # Compress consecutive identical notes/rests into clean rhythmic durations
        notes: List[JianpuNote] = []
        idx = 0
        while idx < subdivisions:
            curr = raw_slots[idx]
            run = 1
            while idx + run < subdivisions and raw_slots[idx + run] == curr:
                # Don't merge across beat 2 midpoint unless it's a rest or long sustain
                if curr is not None and (idx + run) == subdivisions // 2 and run >= 2:
                    break
                run += 1
            dur = run * step_beats
            beat_off = idx * step_beats
            dotted = abs(dur - 1.5) < 0.05 or abs(dur - 3.0) < 0.05
            if curr is None:
                # Merge full-bar silence cleanly into a single rest
                if run == subdivisions:
                    notes.append(
                        JianpuNote(
                            beat_offset=0.0,
                            duration_beats=float(beats_per_measure),
                            degree="0",
                            octave_shift=0,
                            dotted=False,
                        )
                    )
                else:
                    notes.append(
                        JianpuNote(
                            beat_offset=beat_off,
                            duration_beats=dur,
                            degree="0",
                            octave_shift=0,
                            dotted=dotted,
                        )
                    )
            else:
                deg, oct_s = curr
                notes.append(
                    JianpuNote(
                        beat_offset=beat_off,
                        duration_beats=dur,
                        degree=deg,
                        octave_shift=oct_s,
                        dotted=dotted,
                    )
                )
            idx += run

        result[m_idx] = notes

    return result
