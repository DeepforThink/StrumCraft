from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import librosa
import numpy as np

from backend.schema import SectionType

try:
    import certifi as _certifi  # type: ignore

    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
except Exception:
    pass

logger = logging.getLogger(__name__)
_BEAT_THIS_LOCK = threading.Lock()
_BEAT_THIS_MODEL: object = None


def _run_beat_this(
    audio_mono: np.ndarray, sr: int
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run ISMIR 2024 SOTA neural beat & downbeat tracker (beat-this) if available."""
    global _BEAT_THIS_MODEL
    try:
        from beat_this.inference import Audio2Beats  # type: ignore

        with _BEAT_THIS_LOCK:
            if _BEAT_THIS_MODEL is None:
                _BEAT_THIS_MODEL = Audio2Beats(
                    checkpoint_path="final0", device="cpu", dbn=False
                )
            beats, downbeats = _BEAT_THIS_MODEL(audio_mono.astype(np.float32), sr)  # type: ignore[misc]
        beats = np.asarray(beats, dtype=np.float64)
        downbeats = np.asarray(downbeats, dtype=np.float64)
        if len(beats) >= 8 and len(downbeats) >= 2:
            return beats, downbeats
    except Exception as exc:
        logger.warning("beat-this unavailable or failed (%s); falling back to librosa", exc)
    return None


@dataclass
class RhythmStructureResult:
    bpm: float
    beats_per_measure: int
    beat_times: List[float]
    measure_bounds: List[Tuple[float, float]]
    measure_energies: List[float]
    measure_grooves: List[float]
    measure_sections: List[SectionType]
    downbeat_shift_applied: int


def _normalize_bpm(raw_bpm: float) -> float:
    bpm = float(raw_bpm)
    if bpm <= 0 or np.isnan(bpm):
        return 96.0
    while bpm > 165.0:
        bpm *= 0.5
    while bpm < 58.0:
        bpm *= 2.0
    return round(bpm, 1)


def _smooth_neural_downbeats(
    downbeats: np.ndarray,
    beat_period: float,
    beats_per_measure: int,
    beats: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pure-NumPy Elastic Phase-Locked Downbeat Tracker for drumless / dbn=False neural tracking.

    Solves the classic `beat-this(dbn=False)` failure mode where raw peak-picking occasionally
    emits a 5-beat bar (`1.25x`) followed by a 3-beat bar (`0.75x`) or double-time glitches,
    shifting entire song sections off by 1+ beats:
      1. Estimates high-precision bar period from inlier 1-bar AND multi-bar (lag 2..12) intervals.
      2. Selects the highest-consensus global downbeat anchor on the regular bar lattice.
      3. Walks forward/backward with an elastic phase-locked lattice:
         - Tracks real human micro-timing & gradual rubato (`±8%` per bar) when a raw downbeat
           agrees within `±14%` of the expected bar line.
         - Strictly rejects 5-beat (`1.24x`), 3-beat (`0.76x`), or 6-beat (`1.51x`) downbeat
           glitches and bridges cleanly on the exact beat-locked 4/4 grid until phase re-locks!
    """
    if len(downbeats) < 2:
        return downbeats

    raw = np.sort(np.asarray(downbeats, dtype=np.float64))
    beats_arr = np.sort(np.asarray(beats, dtype=np.float64)) if (beats is not None and len(beats) >= 4) else None
    nom_bar = float(beats_per_measure) * float(beat_period)

    # 1. High-precision bar_period estimation (adjacent + multi-bar lag-k intervals)
    diffs = np.diff(raw)
    adj_valid = diffs[(diffs >= 0.82 * nom_bar) & (diffs <= 1.18 * nom_bar)]
    base_bar = float(np.median(adj_valid)) if len(adj_valid) >= 2 else nom_bar

    multi_ests: List[float] = list(adj_valid)
    n_raw = len(raw)
    for i in range(n_raw):
        for j in range(i + 2, min(n_raw, i + 13)):
            gap = float(raw[j] - raw[i])
            k_bars = int(round(gap / base_bar))
            if k_bars >= 2 and abs(gap / base_bar - k_bars) <= 0.10:
                multi_ests.append(gap / k_bars)
    bar_period = float(np.median(multi_ests)) if len(multi_ests) >= 3 else base_bar
    # Keep bar_period sanity-bounded around nominal BPM
    if not (0.75 * nom_bar <= bar_period <= 1.28 * nom_bar):
        bar_period = nom_bar

    # 2. Pick highest-consensus global downbeat anchor on the regular lattice.
    #    Strong reliability weighting for clean consecutive steady-bar runs (especially in the
    #    opening half of the song before dense mix/reverb bleed causes 1-beat phase slips!).
    is_steady_bar = np.zeros(n_raw, dtype=np.float64)
    for k in range(n_raw):
        ok_prev = k > 0 and abs((raw[k] - raw[k - 1]) - bar_period) <= 0.08 * bar_period
        ok_next = k + 1 < n_raw and abs((raw[k + 1] - raw[k]) - bar_period) <= 0.08 * bar_period
        is_steady_bar[k] = 1.6 if (ok_prev and ok_next) else (1.1 if (ok_prev or ok_next) else 0.5)
    # Earlier clean bars (clean intro/verse 1) carry higher phase authority than drifted outro guesses
    pos_weight = 1.0 + 1.4 * np.exp(-np.arange(n_raw, dtype=np.float64) / max(12.0, n_raw * 0.30))
    raw_weights = is_steady_bar * pos_weight

    tol = 0.14 * bar_period
    best_anchor = float(raw[0])
    best_score = -1.0
    for idx_a, cand in enumerate(raw):
        c_t = float(cand)
        rel = (raw - c_t) / bar_period
        err = np.abs(rel - np.round(rel)) * bar_period
        inliers = err <= tol
        score = float(np.sum(np.where(inliers, raw_weights * (1.0 - (err / (tol + 1e-6)) * 0.4), 0.0)))
        if score > best_score + 1e-6:
            best_score = score
            best_anchor = c_t

    def _nearest_raw(t_pred: float) -> Optional[float]:
        pos = int(np.searchsorted(raw, t_pred))
        cands = []
        if pos < n_raw:
            cands.append(float(raw[pos]))
        if pos > 0:
            cands.append(float(raw[pos - 1]))
        if not cands:
            return None
        best_c = min(cands, key=lambda x: abs(x - t_pred))
        return best_c if abs(best_c - t_pred) <= tol else None

    def _snap_to_beat(t_pred: float) -> float:
        if beats_arr is None or len(beats_arr) == 0:
            return t_pred
        pos = int(np.searchsorted(beats_arr, t_pred))
        cands = []
        if pos < len(beats_arr):
            cands.append(float(beats_arr[pos]))
        if pos > 0:
            cands.append(float(beats_arr[pos - 1]))
        if not cands:
            return t_pred
        nb = min(cands, key=lambda x: abs(x - t_pred))
        if abs(nb - t_pred) <= 0.14 * beat_period:
            return 0.55 * t_pred + 0.45 * nb
        return t_pred

    def _detect_sustained_tempo_shift(t_cur: float, cur_period: float) -> Optional[Tuple[float, float]]:
        """Detect a GENUINE sustained mid-song tempo change / rubato regime (e.g. 80 -> 100 BPM)
        versus a one-off 5-beat/3-beat downbeat glitch:
        Requires >= 4 consecutive raw downbeats whose 3 inter-bar intervals are internally steady
        (spread <= 8% of median) and meaningfully different from `cur_period` (>= 9%).
        """
        pos = int(np.searchsorted(raw, t_cur + 0.50 * cur_period))
        if pos + 3 >= n_raw:
            return None
        d0 = float(raw[pos] - t_cur)
        ds = [float(raw[pos + k + 1] - raw[pos + k]) for k in range(3)]
        med_d = float(np.median(ds))
        if not (0.55 * bar_period <= med_d <= 1.65 * bar_period):
            return None
        # Internal steadiness check across 3 consecutive intervals (rejects 5-beat/3-beat glitches!)
        if (max(ds) - min(ds)) / max(1e-6, med_d) > 0.085:
            return None
        # First step into the new regime should also roughly agree with the new period
        if not (0.78 * med_d <= d0 <= 1.25 * med_d):
            return None
        if abs(med_d - cur_period) / max(1e-6, cur_period) >= 0.09:
            return float(raw[pos]), med_d
        return None

    t_min = float(raw[0]) - 0.15 * bar_period
    t_max = float(raw[-1]) + 0.15 * bar_period

    # 3a. Walk forward from best_anchor (tracks gradual rubato AND sustained tempo-regime changes,
    #     while strictly rejecting single-bar 5-beat/3-beat downbeat glitches!)
    fwd: List[float] = [best_anchor]
    cur_p = bar_period
    active_ref_p = bar_period
    while fwd[-1] + 0.85 * cur_p <= t_max:
        t_pred = fwd[-1] + cur_p
        local_tol = 0.14 * cur_p
        hit = _nearest_raw(t_pred)
        if hit is not None and abs(hit - t_pred) <= local_tol:
            t_next = 0.45 * t_pred + 0.55 * hit
            step = float(np.clip(t_next - fwd[-1], 0.92 * active_ref_p, 1.08 * active_ref_p))
            t_next = fwd[-1] + step
            cur_p = float(np.clip(0.82 * cur_p + 0.18 * step, 0.93 * active_ref_p, 1.07 * active_ref_p))
        else:
            shift_hit = _detect_sustained_tempo_shift(fwd[-1], cur_p)
            if shift_hit is not None:
                t_next, new_p = shift_hit
                cur_p = new_p
                active_ref_p = new_p
            else:
                t_next = _snap_to_beat(t_pred)
                step = float(np.clip(t_next - fwd[-1], 0.95 * active_ref_p, 1.05 * active_ref_p))
                t_next = fwd[-1] + step
                cur_p = 0.80 * cur_p + 0.20 * active_ref_p
        fwd.append(t_next)

    # 3b. Walk backward from best_anchor to cover opening bars
    bwd: List[float] = []
    cur_t = best_anchor
    cur_p = bar_period
    while cur_t - 0.85 * cur_p >= max(0.0, t_min):
        t_pred = cur_t - cur_p
        if t_pred < -0.05:
            break
        hit = _nearest_raw(t_pred)
        if hit is not None:
            t_prev = 0.45 * t_pred + 0.55 * hit
            step = float(np.clip(cur_t - t_prev, 0.92 * bar_period, 1.08 * bar_period))
            t_prev = cur_t - step
            cur_p = float(np.clip(0.82 * cur_p + 0.18 * step, 0.93 * bar_period, 1.07 * bar_period))
        else:
            t_prev = _snap_to_beat(t_pred)
            step = float(np.clip(cur_t - t_prev, 0.95 * bar_period, 1.05 * bar_period))
            t_prev = cur_t - step
            cur_p = 0.80 * cur_p + 0.20 * bar_period
        if t_prev >= 0.0:
            bwd.append(t_prev)
            cur_t = t_prev
        else:
            break

    bwd.reverse()
    cleaned = bwd + fwd
    return np.asarray(cleaned, dtype=np.float64)


def _build_regular_beat_grid(
    detected_beats: np.ndarray, bpm: float, duration: float
) -> np.ndarray:
    """Create a clean, gap-free beat grid anchored to the detected beats' phase."""
    beat_period = 60.0 / bpm
    if len(detected_beats) < 2:
        return np.arange(0.0, duration, beat_period, dtype=np.float64)

    # Estimate optimal phase offset modulo beat_period via circular mean
    phases = (detected_beats % beat_period) / beat_period * (2.0 * np.pi)
    mean_angle = float(np.arctan2(np.mean(np.sin(phases)), np.mean(np.cos(phases))))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    phase_offset = (mean_angle / (2.0 * np.pi)) * beat_period

    # Anchor near 0.0 if first beat is very close to start
    if phase_offset > 0.85 * beat_period:
        phase_offset = 0.0

    grid = np.arange(phase_offset, duration - 0.15 * beat_period, beat_period, dtype=np.float64)
    if len(grid) < 4:
        grid = np.arange(0.0, duration, beat_period, dtype=np.float64)
    return grid


def _calibrate_downbeat_shift(
    beat_times: np.ndarray,
    harmonic: np.ndarray,
    percussive: np.ndarray,
    sr: int,
    beats_per_measure: int,
) -> int:
    """Multi-cue downbeat alignment using harmonic chord-change novelty + percussive kick."""
    if len(beat_times) < beats_per_measure * 2:
        return 0

    hop = 512
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=hop)
    perc_env = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop)

    # Compute beat-synchronous chroma & percussive energy
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    beat_frames = np.clip(beat_frames, 0, min(chroma.shape[1], len(perc_env)) - 1)

    beat_chroma = np.zeros((12, len(beat_frames)), dtype=np.float32)
    beat_kick = np.zeros(len(beat_frames), dtype=np.float32)

    for i in range(len(beat_frames)):
        f0 = int(beat_frames[i])
        f1 = int(beat_frames[i + 1]) if i + 1 < len(beat_frames) else min(chroma.shape[1], f0 + 8)
        f1 = max(f0 + 1, min(chroma.shape[1], f1))
        vec = np.mean(chroma[:, f0:f1], axis=1)
        beat_chroma[:, i] = vec / (np.linalg.norm(vec) + 1e-6)
        k_end = min(len(perc_env), f0 + 3)
        beat_kick[i] = float(np.max(perc_env[f0:k_end])) if k_end > f0 else 0.0

    # Harmonic novelty: cosine distance from previous beat
    novelty = np.zeros(len(beat_frames), dtype=np.float32)
    for i in range(1, len(beat_frames)):
        novelty[i] = 1.0 - float(np.dot(beat_chroma[:, i], beat_chroma[:, i - 1]))
    if np.max(novelty) > 1e-6:
        novelty /= float(np.max(novelty))
    if np.max(beat_kick) > 1e-6:
        beat_kick /= float(np.max(beat_kick))

    scores = []
    for shift in range(beats_per_measure):
        idxs = np.arange(shift, len(beat_frames), beats_per_measure)
        if len(idxs) == 0:
            scores.append(-1.0)
            continue
        # Slight prior for shift=0 when scores tie (cleanly trimmed studio tracks start on beat 1)
        prior = 0.03 if shift == 0 else 0.0
        sc = float(0.68 * np.mean(novelty[idxs]) + 0.32 * np.mean(beat_kick[idxs])) + prior
        scores.append(sc)

    return int(np.argmax(scores))


def _segment_sections(
    energies: List[float],
    grooves: List[float],
    measure_bounds: List[Tuple[float, float]],
    lyrics_start_time: Optional[float] = None,
    lyrics_end_time: Optional[float] = None,
) -> List[SectionType]:
    """Label each measure into intro / verse / pre_chorus / chorus / interlude / outro."""
    M = len(measure_bounds)
    if M == 0:
        return []
    if M <= 4:
        return ["verse"] * M

    e_arr = np.array(energies, dtype=np.float32)
    g_arr = np.array(grooves, dtype=np.float32)
    # Combined intensity curve smoothed over 2-measure window
    intensity = 0.62 * e_arr + 0.38 * g_arr
    if M >= 4:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        intensity_smooth = np.convolve(np.pad(intensity, 1, mode="edge"), kernel, mode="valid")
    else:
        intensity_smooth = intensity

    # Determine chorus threshold from upper percentile of intensity
    high_thresh = float(np.percentile(intensity_smooth, 62))
    # Require real contrast between verse and chorus
    has_contrast = (float(np.max(intensity_smooth)) - float(np.min(intensity_smooth))) >= 0.16

    sections: List[SectionType] = ["verse"] * M

    # 1. Mark chorus candidates
    if has_contrast:
        for i in range(M):
            if intensity_smooth[i] >= high_thresh and intensity_smooth[i] >= 0.50:
                sections[i] = "chorus"

    # 2. Mark intro (using lyrics_start_time if available, else leading lower-energy block)
    intro_end = 0
    if lyrics_start_time is not None and lyrics_start_time > 1.5:
        for i, (t0, t1) in enumerate(measure_bounds):
            if t1 <= lyrics_start_time + 0.35:
                intro_end = i + 1
            else:
                break
        intro_end = min(intro_end, max(1, M // 3))
    else:
        # Default 2-4 measure intro if the opening is distinct/softer than peak
        if M >= 8:
            intro_end = 4 if (M >= 16 and intensity_smooth[0] < high_thresh) else 2
    for i in range(intro_end):
        sections[i] = "intro"

    # 3. Mark outro
    outro_start = M
    if lyrics_end_time is not None and lyrics_end_time < measure_bounds[-1][1] - 1.5:
        for i in range(M - 1, intro_end, -1):
            if measure_bounds[i][0] >= lyrics_end_time - 0.25:
                outro_start = i
            else:
                break
    elif M >= 12 and intensity_smooth[-1] < high_thresh:
        outro_start = M - 2
    for i in range(outro_start, M):
        sections[i] = "outro"

    # 4. Smooth isolated 1-measure chorus glitches & add pre_chorus transition before chorus
    for i in range(1, M - 1):
        if sections[i] == "chorus" and sections[i - 1] != "chorus" and sections[i + 1] != "chorus":
            sections[i] = sections[i - 1]

    for i in range(intro_end + 1, outro_start):
        if sections[i] == "chorus" and sections[i - 1] == "verse":
            # Promote 2 measures right before chorus to pre_chorus if verse is long enough
            if i >= intro_end + 4 and sections[i - 2] == "verse":
                sections[i - 2] = "pre_chorus"
                sections[i - 1] = "pre_chorus"

    return sections


def analyze_rhythm_and_structure(
    harmonic: np.ndarray,
    percussive: np.ndarray,
    sr: int,
    duration: float,
    beats_per_measure: int = 4,
    lyrics_start_time: Optional[float] = None,
    lyrics_end_time: Optional[float] = None,
    raw_mix: Optional[np.ndarray] = None,
    use_neural_beats: bool = True,
) -> RhythmStructureResult:
    """Detect BPM, exact neural downbeat measure grid (beat-this), energy/groove, and sections."""
    hop = 512
    full_mix = raw_mix if raw_mix is not None else (harmonic + percussive)

    neural_res = (
        _run_beat_this(full_mix, sr)
        if (use_neural_beats and duration >= 6.0)
        else None
    )

    if neural_res is not None:
        aligned_beats, raw_downbeats = neural_res
        beat_diffs = np.diff(aligned_beats)
        raw_bpm = 60.0 / float(np.median(beat_diffs)) if len(beat_diffs) > 0 else 100.0
        bpm = _normalize_bpm(raw_bpm)
        beat_period = 60.0 / bpm
        downbeats = _smooth_neural_downbeats(
            raw_downbeats, beat_period, beats_per_measure, beats=aligned_beats
        )
        shift = 0

        # Build exact drift-free measure boundaries directly from neural downbeats!
        measure_bounds: List[Tuple[float, float]] = []
        # If there is a full bar before the first detected downbeat, prepend it cleanly
        if downbeats[0] >= 0.75 * beats_per_measure * beat_period:
            measure_bounds.append((max(0.0, float(downbeats[0]) - beats_per_measure * beat_period), float(downbeats[0])))
        for i in range(len(downbeats) - 1):
            t0 = float(downbeats[i])
            t1 = float(downbeats[i + 1])
            if t1 - t0 >= 0.5:
                measure_bounds.append((t0, t1))
        # Trailing measure after last downbeat
        last_db = float(downbeats[-1])
        expected_end = min(duration, last_db + beats_per_measure * beat_period)
        if expected_end - last_db >= 0.5 * beats_per_measure * beat_period:
            measure_bounds.append((last_db, expected_end))
    else:
        # Fallback: librosa beat tracking + multi-cue downbeat shift calibration
        onset_env = (
            0.65 * librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop)
            + 0.35 * librosa.onset.onset_strength(y=harmonic, sr=sr, hop_length=hop)
        )
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop,
            start_bpm=100.0,
            tightness=100.0,
        )
        raw_bpm = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        bpm = _normalize_bpm(raw_bpm)
        detected_beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)

        beat_grid = _build_regular_beat_grid(detected_beat_times, bpm=bpm, duration=duration)
        shift = _calibrate_downbeat_shift(
            beat_grid, harmonic=harmonic, percussive=percussive, sr=sr, beats_per_measure=beats_per_measure
        )
        aligned_beats = beat_grid[shift:]
        beat_period = 60.0 / bpm

        measure_bounds = []
        idx = 0
        while idx + beats_per_measure <= len(aligned_beats):
            t0 = float(aligned_beats[idx])
            t1 = (
                float(aligned_beats[idx + beats_per_measure])
                if idx + beats_per_measure < len(aligned_beats)
                else min(duration, t0 + beats_per_measure * beat_period)
            )
            if t1 - t0 >= 0.4:
                measure_bounds.append((t0, t1))
            idx += beats_per_measure

        if measure_bounds and duration - measure_bounds[-1][1] >= 0.55 * beats_per_measure * beat_period:
            t0 = measure_bounds[-1][1]
            measure_bounds.append((t0, duration))
        elif not measure_bounds:
            m_dur = beats_per_measure * beat_period
            t = 0.0
            while t < duration - 0.5:
                measure_bounds.append((t, min(duration, t + m_dur)))
                t += m_dur

    # Compute per-measure energy & drum/percussive groove density
    raw_e: List[float] = []
    raw_g: List[float] = []
    perc_env = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop)

    for t0, t1 in measure_bounds:
        s0 = max(0, int(t0 * sr))
        s1 = min(len(full_mix), max(s0 + 1, int(t1 * sr)))
        seg = full_mix[s0:s1]
        rms_val = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0
        raw_e.append(rms_val)

        f0 = max(0, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop)))
        f1 = min(len(perc_env), max(f0 + 1, int(librosa.time_to_frames(t1, sr=sr, hop_length=hop))))
        g_val = float(np.mean(perc_env[f0:f1])) if f1 > f0 else 0.0
        raw_g.append(g_val)

    def _norm_01(vals: List[float]) -> List[float]:
        arr = np.array(vals, dtype=np.float32)
        lo = float(np.percentile(arr, 5)) if len(arr) > 2 else 0.0
        hi = float(np.percentile(arr, 95)) if len(arr) > 2 else (float(np.max(arr)) + 1e-6)
        if hi - lo < 1e-4:
            return [0.5] * len(vals)
        normed = np.clip((arr - lo) / (hi - lo), 0.08, 0.98)
        return [round(float(x), 3) for x in normed]

    energies = _norm_01(raw_e)
    grooves = _norm_01(raw_g)
    sections = _segment_sections(
        energies=energies,
        grooves=grooves,
        measure_bounds=measure_bounds,
        lyrics_start_time=lyrics_start_time,
        lyrics_end_time=lyrics_end_time,
    )

    return RhythmStructureResult(
        bpm=bpm,
        beats_per_measure=beats_per_measure,
        beat_times=[round(float(b), 3) for b in aligned_beats],
        measure_bounds=measure_bounds,
        measure_energies=energies,
        measure_grooves=grooves,
        measure_sections=sections,
        downbeat_shift_applied=shift,
    )
