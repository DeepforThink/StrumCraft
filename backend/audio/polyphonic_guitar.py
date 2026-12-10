from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

logger = logging.getLogger(__name__)

# Guitar playable MIDI range: E2 (40) .. D6 (86)
GUITAR_MIN_MIDI = 40
GUITAR_MAX_MIDI = 86

_BASIC_PITCH_ONNX_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)
_CACHE_PATH = Path.home() / ".cache" / "strumcraft" / "basic_pitch" / "nmp.onnx"


@dataclass
class PolyGuitarNote:
    start_sec: float
    end_sec: float
    midi_pitch: int
    velocity: float
    has_slide: bool = False
    source: str = "muscriptor-large"
    instrument: str = "guitar"
    is_slap: bool = False


def note_onset_latency_sec(poly_notes: Sequence[PolyGuitarNote]) -> float:
    """Return systematic model onset lag to subtract from `start_sec`.

    - Spotify Basic Pitch (ONNX) emits onsets ~105ms after raw acoustic transients.
    - MuScriptor notes are auto-calibrated to 0ms against the waveform onset envelope.
    """
    if poly_notes and str(getattr(poly_notes[0], "source", "")).startswith("muscriptor"):
        return 0.0
    return 0.105



def select_guitar_transcription_audio(
    accompaniment: np.ndarray,
    guitar: Optional[np.ndarray],
    bass: Optional[np.ndarray],
    piano: Optional[np.ndarray],
    drums: Optional[np.ndarray],
    other: Optional[np.ndarray],
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Build the cleanest full-range 6-string guitar audio for polyphonic transcription.

    Crucial insight: on solo fingerstyle guitar sections (like Frank Ocean's 'Self Control'),
    HTDemucs 6-stem often splits the guitar's low 5th/6th bass strings into `bass.wav`!
    Whenever non-guitar instruments (drums + piano + other) are silent on a measure, we use
    the intact `accompaniment` stem so zero bass thumb notes are lost.
    """
    n = len(accompaniment)
    if guitar is None or len(guitar) == 0:
        return accompaniment.astype(np.float32)

    out = np.zeros(n, dtype=np.float32)
    g = guitar[:n].astype(np.float32)
    acc = accompaniment[:n].astype(np.float32)

    def _seg_rms(arr: Optional[np.ndarray], s0: int, s1: int) -> float:
        if arr is None or s1 <= s0 or s0 >= len(arr):
            return 0.0
        sl = arr[s0 : min(len(arr), s1)]
        return float(np.sqrt(np.mean(sl ** 2))) if len(sl) else 0.0

    # Blend per measure with true 20ms crossfade between adjacent sources
    fade = min(int(0.02 * sr), 512)
    prev_chosen_arr: Optional[np.ndarray] = None
    for t0, t1 in measure_bounds:
        s0 = max(0, int(t0 * sr))
        s1 = min(n, int(t1 * sr))
        if s1 <= s0:
            continue
        acc_rms = _seg_rms(acc, s0, s1)
        blocker_rms = _seg_rms(drums, s0, s1) + _seg_rms(piano, s0, s1)
        g_rms = _seg_rms(g, s0, s1)
        if acc_rms > 0.004 and blocker_rms < 0.25 * acc_rms:
            src_arr = acc
        elif g_rms < 0.18 * acc_rms and other is not None and s1 <= len(other):
            # Electric guitar leaked into `other`: rescue it instead of outputting silence!
            src_arr = None
            chosen = g[s0:s1] + 0.70 * other[s0:s1].astype(np.float32)
        else:
            src_arr = g
        if src_arr is not None:
            chosen = src_arr[s0:s1].copy()
        out[s0:s1] = chosen
        if (
            fade > 4
            and s0 > fade
            and s1 - s0 > fade * 2
            and prev_chosen_arr is not None
            and src_arr is not prev_chosen_arr
            and s0 + fade <= len(prev_chosen_arr)
        ):
            w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            out[s0 : s0 + fade] = chosen[:fade] * w + prev_chosen_arr[s0 : s0 + fade] * (1.0 - w)
        prev_chosen_arr = src_arr if src_arr is not None else g

    # Fill any tail beyond last measure
    if measure_bounds:
        last_s = min(n, int(measure_bounds[-1][1] * sr))
        if last_s < n:
            out[last_s:n] = g[last_s:n]
    else:
        out = g

    return out



_MUSCRIPTOR_CACHE: Dict[str, object] = {}
_MUSCRIPTOR_GUITAR_INSTRUMENTS = [
    "acoustic_guitar",
    "clean_electric_guitar",
    "distorted_electric_guitar",
]


def _muscriptor_weights_ready(model_size: str) -> bool:
    """Return True if MuScriptor weights are cached locally OR HF token is available."""
    try:
        from huggingface_hub import get_token, try_to_load_from_cache

        repo_id = f"MuScriptor/muscriptor-{model_size}"
        cached = try_to_load_from_cache(repo_id=repo_id, filename="model.safetensors")
        if isinstance(cached, str) and Path(cached).exists():
            return True
        return bool(get_token() or os.environ.get("HF_TOKEN"))
    except Exception:
        return False


def _get_muscriptor_model(model_size: str = "large"):
    """Load & cache Kyutai/Mirelo MuScriptor Transformer (FP16 on Apple Silicon MPS / CUDA)."""
    if model_size in _MUSCRIPTOR_CACHE:
        return _MUSCRIPTOR_CACHE[model_size]
    try:
        from muscriptor import TranscriptionModel

        logger.info("Loading MuScriptor (%s) transcription model...", model_size)
        model = TranscriptionModel.load_model(weights_path=model_size)
        _MUSCRIPTOR_CACHE[model_size] = model
        return model
    except Exception as exc:
        logger.warning("MuScriptor (%s) unavailable, will fall back to Basic Pitch: %s", model_size, exc)
        return None


def _calibrate_uniform_onset_lag(
    raw_starts: Sequence[float], audio: np.ndarray, sr: int, max_lag_sec: float = 0.095
) -> float:
    """Estimate small systematic model lag (0..95ms) by maximizing onset-envelope correlation."""
    if len(raw_starts) < 8 or len(audio) < sr:
        return 0.0
    hop = 128
    oenv = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop)
    if len(oenv) < 10:
        return 0.0
    fps = sr / hop
    starts_arr = np.asarray(raw_starts, dtype=np.float64)
    best_lag = 0.0
    best_score = -1.0
    for lag_ms in range(0, int(max_lag_sec * 1000) + 1, 3):
        lag = lag_ms / 1000.0
        frames = np.round((starts_arr - lag) * fps).astype(np.int64)
        valid = (frames >= 0) & (frames < len(oenv))
        if not np.any(valid):
            continue
        score = float(np.mean(oenv[frames[valid]]))
        if score > best_score:
            best_score = score
            best_lag = lag
    return best_lag


def _estimate_acoustic_velocities(
    starts: Sequence[float], audio: np.ndarray, sr: int
) -> List[float]:
    """Compute realistic [0.35..1.0] pluck dynamics from local acoustic onset & RMS energy."""
    if not starts or len(audio) < sr // 4:
        return [0.78] * len(starts)
    hop = 128
    fps = sr / hop
    oenv = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=hop)[0]
    o_scale = float(np.percentile(oenv, 98)) + 1e-6 if len(oenv) else 1.0
    r_scale = float(np.percentile(rms, 98)) + 1e-6 if len(rms) else 1.0

    vels: List[float] = []
    for t in starts:
        cf = int(round(t * fps))
        lo = max(0, cf - 3)
        hi = min(len(oenv), cf + 5)
        o_peak = float(np.max(oenv[lo:hi]) / o_scale) if hi > lo else 0.4
        r_lo = max(0, cf)
        r_hi = min(len(rms), cf + 8)
        r_peak = float(np.max(rms[r_lo:r_hi]) / r_scale) if r_hi > r_lo else 0.4
        # Smooth perceptual curve so genuine soft fingerpicked notes stay >= 0.45 and accents reach 1.0
        energy = min(1.0, 0.55 * min(1.0, o_peak) + 0.45 * min(1.0, r_peak))
        vel = 0.42 + 0.58 * (energy ** 0.55)
        vels.append(round(min(1.0, max(0.42, vel)), 3))
    return vels


def enhance_guitar_audio_for_transcription(audio: np.ndarray, sr: int) -> np.ndarray:
    """Enhance guitar audio BEFORE neural AMT (especially MuScriptor, which sets normalize_audio=False).

    1. 70Hz zero-phase high-pass removes sub-bass rumble below guitar E2 (82.4Hz).
    2. Smooth 1.0s RMS upward leveler lifts quiet fingerpicking/outro passages (-26..-44 dBFS)
       to a consistent -14.5 dBFS target while leaving true silence (<-51 dBFS) untouched.
    3. Gentle 1.4-4.2 kHz presence shelf (+2.2 dB) brings out soft pluck attacks & upper dyads.
    4. Soft-knee peak limiter & -0.9 dBFS normalization prevents clipping.
    """
    from scipy.signal import butter, sosfiltfilt

    y = np.asarray(audio, dtype=np.float32)
    if len(y) < max(512, sr // 4) or float(np.max(np.abs(y))) < 1e-6:
        return y

    nyq = 0.5 * sr
    # 1. Zero-phase 70Hz high-pass (below low E2 = 82.4Hz)
    if 70.0 < nyq * 0.9:
        sos_hp = butter(2, 70.0 / nyq, btype="highpass", output="sos")
        y = sosfiltfilt(sos_hp, y).astype(np.float32)

    # 2. Smooth slow RMS upward auto-gain (preserves pluck transients, rescues quiet bars!)
    hop = 512
    frame_len = 2048
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    win = max(3, int(round(1.0 * sr / hop)))
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_rms = np.convolve(rms, kernel, mode="same")

    target_rms = 0.19  # ~ -14.4 dBFS
    gate_low = 0.0022  # ~ -53 dBFS (true silence stays silent)
    gate_hi = 0.0065   # ~ -44 dBFS (full upward leveling active)
    raw_gain = np.clip(target_rms / (smooth_rms + 1e-6), 0.75, 10.0)
    gate_alpha = np.clip((smooth_rms - gate_low) / (gate_hi - gate_low), 0.0, 1.0)
    frame_gain = 1.0 + gate_alpha * (raw_gain - 1.0)

    sample_idx = np.linspace(0.0, len(frame_gain) - 1, num=len(y), dtype=np.float32)
    gain_env = np.interp(sample_idx, np.arange(len(frame_gain), dtype=np.float32), frame_gain).astype(np.float32)
    y = y * gain_env

    # 3. Gentle guitar presence boost (1.4 - 4.2 kHz) for soft pluck transients & upper harmony
    hi_cut = min(4200.0, nyq * 0.88)
    if 1400.0 < hi_cut:
        sos_bp = butter(2, [1400.0 / nyq, hi_cut / nyq], btype="bandpass", output="sos")
        presence = sosfiltfilt(sos_bp, y).astype(np.float32)
        y = y + 0.28 * presence

    # 4. Soft-knee safety limiting + consistent -0.9 dBFS peak normalization
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak
        y = (np.tanh(y * 1.15) / np.tanh(1.15)).astype(np.float32)
        y = y * (0.90 / (float(np.max(np.abs(y))) + 1e-6))

    return y.astype(np.float32)


def transcribe_muscriptor_guitar(
    audio: np.ndarray,
    sr: int,
    model_size: Optional[str] = None,
    force_guitar_instruments: bool = False,
    time_shift_sec: float = 0.0,
    strict_guitar_only: bool = False,
) -> List[PolyGuitarNote]:
    """Transcribe polyphonic guitar audio using Kyutai/Mirelo MuScriptor (2026 SOTA AMT Transformer).

    Pre-enhances quiet guitar passages (auto-gain + presence clarity) before feeding MuScriptor
    (whose MelSpectrogramConditioner sets `normalize_audio=False`), supports phase-shifted
    chunk alignment (`time_shift_sec=2.5`) to eliminate 5.0s chunk-boundary dropouts, runs
    natively in FP16 on Apple Silicon MPS (or CUDA/CPU), auto-calibrates uniform onset lag
    to 0ms, and attaches genuine acoustic pluck dynamics from the waveform.
    """
    import torch
    from muscriptor import NoteEndEvent, NoteStartEvent

    size = (model_size or os.environ.get("MUSCRIPTOR_MODEL_SIZE", "large")).strip().lower()
    if size not in {"small", "medium", "large"}:
        size = "large"

    if not _muscriptor_weights_ready(size):
        return []

    model = _get_muscriptor_model(size)
    if model is None:
        return []

    y_orig = audio.astype(np.float32)
    if len(y_orig) < sr // 2:
        return []

    # Enhance guitar signal level & pluck clarity for MuScriptor's non-normalized Mel encoder!
    y_enh = enhance_guitar_audio_for_transcription(y_orig, sr=sr)

    shift_sec = max(0.0, float(time_shift_sec))
    if shift_sec > 0.0:
        pad_n = int(round(shift_sec * sr))
        y_feed = np.concatenate([np.zeros(pad_n, dtype=np.float32), y_enh])
    else:
        y_feed = y_enh

    wav_tensor = torch.from_numpy(y_feed).unsqueeze(0)
    inst_filter = _MUSCRIPTOR_GUITAR_INSTRUMENTS if force_guitar_instruments else None

    open_starts: Dict[int, NoteStartEvent] = {}
    guitar_events: List[Tuple[float, float, int, str]] = []
    bass_candidates: List[Tuple[float, float, int, str]] = []
    other_chord_candidates: List[Tuple[float, float, int, str]] = []
    slap_times: List[float] = []

    guitar_inst_set = {
        "acoustic_guitar",
        "clean_electric_guitar",
        "distorted_electric_guitar",
    }
    bass_inst_set = {"electric_bass", "acoustic_bass"}
    slap_drum_pitches = {37, 38, 39, 40, 42, 44}  # Side-stick / snare-rim / hand-slap transients
    fallback_pitched_set = {
        "electric_piano",
        "acoustic_piano",
        "orchestral_harp",
        "organ",
        "synth_pad",
        "string_ensemble",
    }

    for ev in model.transcribe(
        (wav_tensor, int(sr)),
        instruments=inst_filter,
        prelude_forcing=True,
    ):
        if isinstance(ev, NoteStartEvent):
            open_starts[ev.index] = ev
        elif isinstance(ev, NoteEndEvent):
            st = open_starts.pop(ev.start_event_index, None)
            if st is None:
                continue
            inst = str(st.instrument)
            pitch = int(st.pitch)
            s_t = float(st.start_time) - shift_sec
            e_t = float(ev.end_time) - shift_sec
            if e_t <= 0.02:
                continue
            s_t = max(0.0, s_t)

            if inst == "drums":
                if not strict_guitar_only and pitch in slap_drum_pitches:
                    slap_times.append(s_t)
                continue

            dur = e_t - s_t
            if dur < 0.035 or not (GUITAR_MIN_MIDI <= pitch <= GUITAR_MAX_MIDI):
                continue

            if force_guitar_instruments or inst in guitar_inst_set:
                guitar_events.append((s_t, e_t, pitch, inst))
            elif not strict_guitar_only and inst in bass_inst_set and pitch <= 57:
                bass_candidates.append((s_t, e_t, pitch, inst))
            elif not strict_guitar_only and inst in fallback_pitched_set:
                other_chord_candidates.append((s_t, e_t, pitch, inst))

    # Rescue warm guitar bass-thumb notes that MuScriptor labeled as electric_bass when no guitar
    # bass note already occupies that exact onset window (e.g., solo Bb2 thumb pluck on Beat 1).
    merged_events: List[Tuple[float, float, int, str, bool]] = [
        (s, e, p, i, False) for (s, e, p, i) in guitar_events
    ]
    guitar_times = [g[0] for g in guitar_events]
    for s, e, p, i in bass_candidates:
        has_near_guitar_bass = any(
            abs(gs - s) <= 0.055 and gp <= 57 for (gs, _, gp, _) in guitar_events
        )
        if not has_near_guitar_bass:
            merged_events.append((s, e, p, i, False))

    # Rescue warm reverby clean-electric passages temporarily labeled as keys/pad/strings when
    # no guitar event is active within ±0.22s (prevents bridge/outro chord dropouts!).
    if other_chord_candidates:
        for s, e, p, i in other_chord_candidates:
            has_near_guitar = any(abs(gt - s) <= 0.22 for gt in guitar_times)
            if not has_near_guitar:
                merged_events.append((s, e, p, i, False))

    # Deduplicate same-pitch near-simultaneous notes (within 25ms)
    merged_events.sort(key=lambda x: (x[0], x[2]))
    deduped: List[Tuple[float, float, int, str, bool]] = []
    for item in merged_events:
        if deduped and deduped[-1][2] == item[2] and abs(deduped[-1][0] - item[0]) <= 0.025:
            continue
        deduped.append(item)

    # Add neural percussive slaps (deduped within 80ms)
    slap_times.sort()
    clean_slaps: List[float] = []
    for st_t in slap_times:
        if not clean_slaps or (st_t - clean_slaps[-1]) > 0.08:
            clean_slaps.append(st_t)
            deduped.append((st_t, st_t + 0.08, 45, "slap", True))

    if not deduped:
        return []

    deduped.sort(key=lambda x: (x[0], x[2]))
    pitched_starts = [e[0] for e in deduped if not e[4]]
    lag = _calibrate_uniform_onset_lag(pitched_starts, y_enh, sr)
    shifted_starts = [max(0.0, e[0] - lag) for e in deduped]
    # Estimate dynamics on enhanced waveform so quiet outro notes retain clean >= 0.45 velocity
    vels = _estimate_acoustic_velocities(shifted_starts, y_enh, sr)

    notes: List[PolyGuitarNote] = []
    for (s_raw, e_raw, pitch, inst, is_slap), s_adj, vel in zip(deduped, shifted_starts, vels):
        e_adj = max(s_adj + 0.04, e_raw - lag)
        notes.append(
            PolyGuitarNote(
                start_sec=round(s_adj, 4),
                end_sec=round(e_adj, 4),
                midi_pitch=pitch,
                velocity=vel,
                has_slide=False,
                source=f"muscriptor-{size}",
                instrument=inst,
                is_slap=is_slap,
            )
        )
    return notes


def suppress_same_pitch_echoes(
    notes: Sequence[PolyGuitarNote],
    min_gap_sec: float = 0.115,
) -> List[PolyGuitarNote]:
    """Remove artificial double-trigger echoes on the exact same MIDI pitch within `min_gap_sec`
    (e.g. dual-pass offset echoes or reverb sustain re-triggers that create impossible `3 3` / `6 6`).
    """
    slaps = [n for n in notes if n.is_slap]
    pitched = sorted([n for n in notes if not n.is_slap], key=lambda n: (n.start_sec, -n.velocity))
    kept: List[PolyGuitarNote] = []
    last_by_pitch: Dict[int, PolyGuitarNote] = {}

    for n in pitched:
        prev = last_by_pitch.get(n.midi_pitch)
        if prev is not None and (n.start_sec - prev.start_sec) < min_gap_sec:
            # Merge sustain tail into the primary attack instead of creating a stutter duplicate
            if n.end_sec > prev.end_sec:
                prev.end_sec = n.end_sec
            if n.velocity > prev.velocity + 0.08 and (n.start_sec - prev.start_sec) < 0.05:
                prev.velocity = n.velocity
            continue
        copy_n = PolyGuitarNote(
            start_sec=n.start_sec,
            end_sec=n.end_sec,
            midi_pitch=n.midi_pitch,
            velocity=n.velocity,
            has_slide=n.has_slide,
            source=n.source,
            instrument=n.instrument,
            is_slap=False,
        )
        kept.append(copy_n)
        last_by_pitch[n.midi_pitch] = copy_n

    out = kept + list(slaps)
    out.sort(key=lambda n: (n.start_sec, n.midi_pitch))
    return out


_OPEN_STRING_MIDIS = {40, 45, 50, 55, 59, 64}
_KEY_TONIC_PC: Dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11,
}


def _diatonic_scale_pcs(key_name: str) -> set[int]:
    k = (key_name or "C").strip()
    is_minor = k.endswith("m") and not k.endswith("dim")
    root_str = k[:-1] if is_minor else k
    tonic = _KEY_TONIC_PC.get(root_str, 0)
    intervals = (0, 2, 3, 5, 7, 8, 10) if is_minor else (0, 2, 4, 5, 7, 9, 11)
    return {(tonic + iv) % 12 for iv in intervals}


def verify_and_correct_guitar_pitches_cqt(
    poly_notes: Sequence[PolyGuitarNote],
    guitar_audio: np.ndarray,
    sr: int,
    original_key: str,
) -> Tuple[List[PolyGuitarNote], Dict[str, int]]:
    """High-resolution (3 bins/semitone) Constant-Q spectral verification & semitone hallucination fixer.

    For every neural transcribed note:
      1. Converts short simultaneous all-open-string muted thump clusters (`E2-A2-D3-B3`) with
         multiple out-of-key strings into a single clean `is_slap=True` percussive slap.
      2. Checks actual narrowband CQT fundamental (+ 2nd harmonic) energy in the guitar waveform:
         - If an out-of-key semitone note has an adjacent in-key semitone with >= 1.15x stronger
           CQT energy in the real waveform, snaps it cleanly to the true sounding pitch!
         - If an out-of-key note has near-zero CQT fundamental energy (pure neural hallucination),
           drops it; if it has a strong real CQT peak (genuine chromatic/passing note), keeps it!
    """
    stats = {"snapped": 0, "dropped": 0, "slaps_converted": 0}
    if not poly_notes or guitar_audio is None or len(guitar_audio) < sr // 2:
        return list(poly_notes), stats

    scale_pcs = _diatonic_scale_pcs(original_key)
    y = np.asarray(guitar_audio, dtype=np.float32)
    if float(np.max(np.abs(y))) < 1e-5:
        return list(poly_notes), stats

    # Resample to 22050Hz if needed for fast, consistent 36-bins/oct CQT
    work_sr = 22050
    if sr != work_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=work_sr).astype(np.float32)

    hop = 256
    fmin_midi = 36  # C2
    n_semitones = 54
    C = np.abs(
        librosa.cqt(
            y=y,
            sr=work_sr,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(fmin_midi)),
            n_bins=n_semitones * 3,
            bins_per_octave=36,
        )
    )
    fps = work_sr / float(hop)
    n_frames = C.shape[1]
    if n_frames < 4:
        return list(poly_notes), stats

    frame_max = np.max(C, axis=0) + 1e-6

    def _pitch_energy(midi: int, t0: float, t1: float) -> Tuple[float, float]:
        b = (midi - fmin_midi) * 3
        if b < 1 or b + 1 >= C.shape[0]:
            return 0.0, 1.0
        f0 = min(n_frames - 1, max(0, int(t0 * fps)))
        f1 = min(n_frames, max(f0 + 1, int(min(t1, t0 + 0.22) * fps)))
        if f1 <= f0:
            return 0.0, 1.0
        e = float(np.mean(np.max(C[b - 1 : b + 2, f0:f1], axis=0)))
        b2 = b + 36
        if b2 + 1 < C.shape[0]:
            e += 0.30 * float(np.mean(np.max(C[b2 - 1 : b2 + 2, f0:f1], axis=0)))
        win_slice = frame_max[max(0, f0 - 8) : min(n_frames, f1 + 8)]
        local_peak = float(np.max(win_slice)) if len(win_slice) > 0 else 1.0
        return e, local_peak

    slaps = [n for n in poly_notes if n.is_slap]
    pitched = sorted([n for n in poly_notes if not n.is_slap], key=lambda n: (n.start_sec, n.midi_pitch))

    # Step 1: Detect short simultaneous all-open-string dead-thump slap clusters (e.g. E2+A2+D3+B3)
    consumed: set[int] = set()
    i = 0
    while i < len(pitched):
        j = i + 1
        while j < len(pitched) and (pitched[j].start_sec - pitched[i].start_sec) <= 0.028:
            j += 1
        grp = pitched[i:j]
        if len(grp) >= 3:
            all_open = all(n.midi_pitch in _OPEN_STRING_MIDIS for n in grp)
            out_key_cnt = sum(1 for n in grp if (n.midi_pitch % 12) not in scale_pcs)
            med_dur = float(np.median([n.end_sec - n.start_sec for n in grp]))
            if all_open and out_key_cnt >= 2 and med_dur <= 0.24:
                for k_idx in range(i, j):
                    consumed.add(k_idx)
                slaps.append(
                    PolyGuitarNote(
                        start_sec=grp[0].start_sec,
                        end_sec=round(grp[0].start_sec + 0.08, 4),
                        midi_pitch=45,
                        velocity=max(n.velocity for n in grp),
                        has_slide=False,
                        source=grp[0].source,
                        instrument="slap",
                        is_slap=True,
                    )
                )
                stats["slaps_converted"] += 1
        i = j

    # Step 2: CQT narrowband verification & semitone hallucination correction
    verified: List[PolyGuitarNote] = []
    for idx, n in enumerate(pitched):
        if idx in consumed:
            continue
        p = n.midi_pitch
        e0, loc_peak = _pitch_energy(p, n.start_sec, n.end_sec)

        if (p % 12) not in scale_pcs:
            # Test adjacent in-key semitones (p - 1 and p + 1)
            best_adj = None
            best_adj_e = 0.0
            for adj in (p - 1, p + 1):
                if GUITAR_MIN_MIDI <= adj <= GUITAR_MAX_MIDI and (adj % 12) in scale_pcs:
                    ea, _ = _pitch_energy(adj, n.start_sec, n.end_sec)
                    if ea > best_adj_e:
                        best_adj_e = ea
                        best_adj = adj

            if best_adj is not None and best_adj_e >= 1.15 * e0 and best_adj_e >= 0.10:
                verified.append(
                    PolyGuitarNote(
                        start_sec=n.start_sec,
                        end_sec=n.end_sec,
                        midi_pitch=best_adj,
                        velocity=n.velocity,
                        has_slide=n.has_slide,
                        source=n.source,
                        instrument=n.instrument,
                        is_slap=False,
                    )
                )
                stats["snapped"] += 1
                continue

            # If out-of-key pitch has weak/absent CQT energy in the real audio, drop hallucination
            if e0 < max(0.085, 0.14 * loc_peak):
                stats["dropped"] += 1
                continue

        else:
            # Even in-key, drop truly silent phantom detections with near-zero CQT support
            if e0 < 0.032 and e0 < 0.04 * loc_peak and n.velocity < 0.65:
                stats["dropped"] += 1
                continue

        verified.append(n)

    out = suppress_same_pitch_echoes(verified + slaps, min_gap_sec=0.115)
    if any(stats.values()):
        logger.info("CQT pitch verification (%s): %s", original_key, stats)
    return out, stats


def fuse_dual_pass_guitar_notes(
    primary_notes: Sequence[PolyGuitarNote],
    secondary_notes: Sequence[PolyGuitarNote],
    chunk_sec: float = 5.0,
) -> List[PolyGuitarNote]:
    """Fuse Pass-1 (isolated/fused guitar, 0.0s) and Pass-2 (vocal-free accompaniment, +2.5s).

    Step 0: Estimate & remove any systematic cross-pass timing lag (`dt_offset = median(t2 - t1)`)
            so Pass-2 locks to Pass-1 within <5ms and NEVER creates +70ms echo doubles!
    Step 1: Consensus notes heard by BOTH passes receive averaged onset, max sustain, and +0.07 boost.
    Step 2: Pass-2 rescues notes cut across Pass-1's 5.0s chunk boundaries AND genuine missed guitar
            notes (strictly guarded by a >=95ms same-pitch exclusion window).
    """
    if not secondary_notes:
        return suppress_same_pitch_echoes(primary_notes)
    if not primary_notes:
        return suppress_same_pitch_echoes(secondary_notes)

    guitar_inst_set = {
        "acoustic_guitar",
        "clean_electric_guitar",
        "distorted_electric_guitar",
    }

    p_pitched = [n for n in primary_notes if not n.is_slap]
    p_slaps = [n for n in primary_notes if n.is_slap]
    s_raw = [n for n in secondary_notes if not n.is_slap]

    # Step 0: Global cross-pass lag alignment (eliminates +60..90ms shifted echo pairs!)
    pair_dts: List[float] = []
    for pn in p_pitched:
        best_dt = None
        for sn in s_raw:
            if sn.midi_pitch != pn.midi_pitch:
                continue
            dt = sn.start_sec - pn.start_sec
            if abs(dt) <= 0.14 and (best_dt is None or abs(dt) < abs(best_dt)):
                best_dt = dt
        if best_dt is not None:
            pair_dts.append(best_dt)

    cross_lag = float(np.median(pair_dts)) if len(pair_dts) >= 6 else 0.0
    if abs(cross_lag) > 0.012:
        logger.info("Cross-pass lag calibrated: shifting Pass-2 by %+.1f ms", -cross_lag * 1000.0)
        s_pitched = [
            PolyGuitarNote(
                start_sec=round(max(0.0, n.start_sec - cross_lag), 4),
                end_sec=round(max(max(0.0, n.start_sec - cross_lag) + 0.04, n.end_sec - cross_lag), 4),
                midi_pitch=n.midi_pitch,
                velocity=n.velocity,
                has_slide=n.has_slide,
                source=n.source,
                instrument=n.instrument,
                is_slap=False,
            )
            for n in s_raw
        ]
    else:
        s_pitched = list(s_raw)

    used_sec = [False] * len(s_pitched)
    fused: List[PolyGuitarNote] = []

    # Step 1: Match Pass-1 notes against aligned Pass-2 for consensus boost
    for pn in p_pitched:
        best_j = -1
        best_dt = 0.068
        for j, sn in enumerate(s_pitched):
            if used_sec[j] or sn.midi_pitch != pn.midi_pitch:
                continue
            dt = abs(sn.start_sec - pn.start_sec)
            if dt <= best_dt:
                best_dt = dt
                best_j = j

        if best_j >= 0:
            sn = s_pitched[best_j]
            used_sec[best_j] = True
            avg_s = round(0.5 * (pn.start_sec + sn.start_sec), 4)
            max_e = round(max(pn.end_sec, sn.end_sec, avg_s + 0.04), 4)
            boosted_vel = round(min(1.0, max(pn.velocity, sn.velocity) + 0.07), 3)
            best_inst = pn.instrument if pn.instrument in guitar_inst_set else sn.instrument
            fused.append(
                PolyGuitarNote(
                    start_sec=avg_s,
                    end_sec=max_e,
                    midi_pitch=pn.midi_pitch,
                    velocity=boosted_vel,
                    has_slide=pn.has_slide or sn.has_slide,
                    source=pn.source,
                    instrument=best_inst,
                    is_slap=False,
                )
            )
        else:
            fused.append(pn)

    # Step 2: Rescue genuine Pass-2-only guitar notes (5.0s chunk-boundary saves + strong missed attacks)
    rescued = 0
    for j, sn in enumerate(s_pitched):
        if used_sec[j]:
            continue
        if sn.instrument not in guitar_inst_set:
            continue
        mod_t = sn.start_sec % chunk_sec
        near_chunk_edge = mod_t <= 0.35 or mod_t >= (chunk_sec - 0.35)
        dur = sn.end_sec - sn.start_sec
        if near_chunk_edge or (sn.velocity >= 0.58 and dur >= 0.065):
            # Strict 105ms same-pitch exclusion prevents any dual-pass double-trigger echo!
            if not any(
                fn.midi_pitch == sn.midi_pitch and abs(fn.start_sec - sn.start_sec) <= 0.105
                for fn in fused
            ):
                fused.append(sn)
                rescued += 1

    fused.extend(p_slaps)
    fused = suppress_same_pitch_echoes(fused, min_gap_sec=0.115)
    logger.info(
        "Dual-pass MuScriptor fusion: pass1=%d, pass2=%d -> fused=%d (rescued=%d, cross_lag=%+.1fms)",
        len(p_pitched),
        len(s_pitched),
        len(fused),
        rescued,
        cross_lag * 1000.0,
    )
    return fused


def transcribe_polyphonic_guitar(
    accompaniment: np.ndarray,
    guitar: Optional[np.ndarray],
    bass: Optional[np.ndarray],
    piano: Optional[np.ndarray],
    drums: Optional[np.ndarray],
    other: Optional[np.ndarray],
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
    engine: Optional[str] = None,
) -> List[PolyGuitarNote]:
    """Full end-to-end polyphonic neural guitar transcription with Dual-Pass Ensemble Fusion.

    Pass 1 (0.0s): Isolated/fused guitar audio (BS-Roformer-SW guitar stem + clean solo sections)
                   catching crisp guitar voices, low bass-thumb, and percussive slaps.
    Pass 2 (+2.5s): Untouched vocal-free BS-RoFormer accompaniment shifted by half a 5.0s chunk
                    (strict_guitar_only=True) to eliminate 5.0s chunk-boundary dropouts and
                    rescue soft notes attenuated by 6-stem separation.
    """
    guitar_audio = select_guitar_transcription_audio(
        accompaniment=accompaniment,
        guitar=guitar,
        bass=bass,
        piano=piano,
        drums=drums,
        other=other,
        sr=sr,
        measure_bounds=measure_bounds,
    )

    chosen_engine = (engine or os.environ.get("GUITAR_AMT_ENGINE", "auto")).strip().lower()
    dual_pass_enabled = os.environ.get("MUSCRIPTOR_DUAL_PASS", "1").strip() != "0"
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    if chosen_engine == "muscriptor" or (chosen_engine == "auto" and not in_pytest):
        try:
            ms_notes = transcribe_muscriptor_guitar(guitar_audio, sr=sr, time_shift_sec=0.0)
            if ms_notes:
                if dual_pass_enabled and accompaniment is not None and len(accompaniment) >= sr * 3:
                    try:
                        acc_notes = transcribe_muscriptor_guitar(
                            accompaniment.astype(np.float32),
                            sr=sr,
                            time_shift_sec=2.5,
                            strict_guitar_only=True,
                        )
                        if acc_notes:
                            ms_notes = fuse_dual_pass_guitar_notes(ms_notes, acc_notes)
                    except Exception as exc_p2:
                        logger.warning("Dual-pass secondary transcription skipped: %s", exc_p2)
                logger.info(
                    "Transcribed %d guitar notes via %s",
                    len(ms_notes),
                    ms_notes[0].source,
                )
                return ms_notes
        except Exception as exc:
            logger.warning("MuScriptor transcription failed: %s", exc)

    return []
