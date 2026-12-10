"""Stereo Dual-Guitar Spatial Panning Analysis, Phase-Safe Downmix & Lead-Channel Rescue.

Why mono downmixing hurts commercial multi-guitar recordings:
  1. Producers routinely pan Rhythm Guitar (Left) and Lead / High-Lick Guitar (Right) — or
     use wide stereo chorus/double-tracking. Naive `0.5 * (L + R)` can phase-cancel treble
     harmonics and smear two independent guitars into one cluttered mono stream.
  2. By analyzing the stereo `guitar.wav` stem BEFORE downmixing, we can:
     - Measure stereo width (`side / (mid + side)`) and L/R Pearson correlation;
     - Detect distinct dual-guitar panning (`stereo_width >= 0.24` & `lr_corr <= 0.78`);
     - Apply soft STFT Wiener panning masks (`|S_L|^2 / (|S_L|^2 + |S_R|^2)`) to isolate the
       lead-panned guitar cleanly with >10 dB rhythm rejection;
     - Rescue any high-register lead notes (`MIDI >= 60`) masked or cancelled in mono!
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf

from backend.audio.polyphonic_guitar import PolyGuitarNote, suppress_same_pitch_echoes

logger = logging.getLogger(__name__)


@dataclass
class StereoGuitarAnalysis:
    is_stereo: bool
    stereo_width: float
    lr_correlation: float
    lr_energy_ratio_db: float
    is_dual_guitar: bool
    lead_channel: str  # "center" | "left" | "right" | "both"
    left_hi_ratio: float
    right_hi_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "is_stereo": self.is_stereo,
            "stereo_width": round(self.stereo_width, 3),
            "lr_correlation": round(self.lr_correlation, 3),
            "lr_energy_ratio_db": round(self.lr_energy_ratio_db, 2),
            "is_dual_guitar": self.is_dual_guitar,
            "lead_channel": self.lead_channel,
        }


def analyze_stereo_guitar(audio: np.ndarray, sr: int) -> StereoGuitarAnalysis:
    """Measure stereo panning geometry & detect dual-guitar L/R separation."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        return StereoGuitarAnalysis(
            is_stereo=False,
            stereo_width=0.0,
            lr_correlation=1.0,
            lr_energy_ratio_db=0.0,
            is_dual_guitar=False,
            lead_channel="center",
            left_hi_ratio=0.5,
            right_hi_ratio=0.5,
        )

    # Normalize shape to (N, 2)
    if arr.shape[0] == 2 and arr.shape[1] > 2:
        arr = arr.T
    L = arr[:, 0]
    R = arr[:, 1]
    if len(L) < max(512, sr // 4):
        return StereoGuitarAnalysis(True, 0.0, 1.0, 0.0, False, "center", 0.5, 0.5)

    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    rms_l = float(np.sqrt(np.mean(L ** 2))) + 1e-9
    rms_r = float(np.sqrt(np.mean(R ** 2))) + 1e-9
    rms_m = float(np.sqrt(np.mean(mid ** 2))) + 1e-9
    rms_s = float(np.sqrt(np.mean(side ** 2))) + 1e-9

    stereo_width = float(rms_s / (rms_m + rms_s))
    denom = float(np.linalg.norm(L) * np.linalg.norm(R)) + 1e-9
    lr_corr = float(np.clip(np.dot(L, R) / denom, -1.0, 1.0))
    lr_db = float(20.0 * np.log10(rms_l / rms_r))

    # Measure high-frequency (> 330Hz / E4+) brightness per channel to detect Lead vs Rhythm pan
    n_fft = 1024
    hop = 512
    SL = np.abs(librosa.stft(L, n_fft=n_fft, hop_length=hop))
    SR = np.abs(librosa.stft(R, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hi_mask = (freqs >= 330.0) & (freqs <= 4500.0)
    lo_mask = (freqs >= 80.0) & (freqs < 330.0)

    l_hi = float(np.mean(SL[hi_mask])) + 1e-9
    r_hi = float(np.mean(SR[hi_mask])) + 1e-9
    l_lo = float(np.mean(SL[lo_mask])) + 1e-9
    r_lo = float(np.mean(SR[lo_mask])) + 1e-9

    # Treble-to-bass brightness ratio distinguishes a Lead Guitar from a Rhythm Guitar
    l_bright = l_hi / (l_lo + l_hi)
    r_bright = r_hi / (r_lo + r_hi)
    left_hi_share = l_hi / (l_hi + r_hi)
    right_hi_share = r_hi / (l_hi + r_hi)

    is_dual = bool(stereo_width >= 0.24 and lr_corr <= 0.78)
    if not is_dual:
        lead_ch = "center"
    elif (right_hi_share >= 0.58) or (r_bright > l_bright + 0.05 and right_hi_share >= 0.48):
        lead_ch = "right"
    elif (left_hi_share >= 0.58) or (l_bright > r_bright + 0.05 and left_hi_share >= 0.48):
        lead_ch = "left"
    else:
        lead_ch = "both"

    return StereoGuitarAnalysis(
        is_stereo=True,
        stereo_width=stereo_width,
        lr_correlation=lr_corr,
        lr_energy_ratio_db=lr_db,
        is_dual_guitar=is_dual,
        lead_channel=lead_ch,
        left_hi_ratio=left_hi_share,
        right_hi_ratio=right_hi_share,
    )


def isolate_stereo_pan_channels(
    stereo_audio: np.ndarray,
    sr: int,
    mask_power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate Left-panned and Right-panned guitar sources via soft STFT Wiener panning masks.

    Any center-panned bleed is gently attenuated while hard-panned Left (e.g. Rhythm Guitar)
    and Right (e.g. Lead Melody Guitar) are cleanly isolated into `(left_iso, right_iso)`.
    """
    arr = np.asarray(stereo_audio, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        mono = arr.reshape(-1)
        return mono.copy(), mono.copy()
    if arr.shape[0] == 2 and arr.shape[1] > 2:
        arr = arr.T
    L, R = arr[:, 0], arr[:, 1]

    n_fft = 2048
    hop = 512
    SL = librosa.stft(L, n_fft=n_fft, hop_length=hop)
    SR = librosa.stft(R, n_fft=n_fft, hop_length=hop)

    pL = np.abs(SL) ** mask_power
    pR = np.abs(SR) ** mask_power
    denom = pL + pR + 1e-10

    # Emphasize side-exclusive spectral energy (subtract shared minimum energy smoothly)
    wL = np.clip((pL - 0.35 * np.minimum(pL, pR)) / denom, 0.0, 1.0)
    wR = np.clip((pR - 0.35 * np.minimum(pL, pR)) / denom, 0.0, 1.0)

    left_iso = librosa.istft(SL * wL, hop_length=hop, length=len(L)).astype(np.float32)
    right_iso = librosa.istft(SR * wR, hop_length=hop, length=len(R)).astype(np.float32)
    return left_iso, right_iso


def build_phase_safe_mono(stereo_audio: np.ndarray, analysis: StereoGuitarAnalysis) -> np.ndarray:
    """Downmix stereo guitar without destructive phase cancellation when L/R correlation is low."""
    arr = np.asarray(stereo_audio, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        return arr.reshape(-1).astype(np.float32)
    if arr.shape[0] == 2 and arr.shape[1] > 2:
        arr = arr.T
    L, R = arr[:, 0], arr[:, 1]

    if analysis.lr_correlation >= 0.25:
        return (0.5 * (L + R)).astype(np.float32)

    # Anti-phase / ultra-wide stereo: invert or pick higher-energy side to avoid treble cancellation
    if analysis.lr_correlation < -0.15:
        return (0.5 * (L - R)).astype(np.float32)
    return (0.65 * L + 0.35 * R if analysis.lr_energy_ratio_db >= 0 else 0.35 * L + 0.65 * R).astype(np.float32)


def merge_stereo_lead_notes(
    base_notes: Sequence[PolyGuitarNote],
    lead_notes: Sequence[PolyGuitarNote],
    min_lead_midi: int = 60,
    min_lead_vel: float = 0.55,
    onset_tol_sec: float = 0.085,
) -> Tuple[List[PolyGuitarNote], int]:
    """Merge uniquely heard high-register lead notes from an isolated stereo channel into `base_notes`."""
    merged = list(base_notes)
    rescued = 0
    for ln in lead_notes:
        if ln.is_slap or ln.midi_pitch < min_lead_midi or ln.velocity < min_lead_vel:
            continue
        exists = any(
            (not bn.is_slap)
            and bn.midi_pitch == ln.midi_pitch
            and abs(bn.start_sec - ln.start_sec) <= onset_tol_sec
            for bn in base_notes
        )
        if not exists:
            merged.append(
                PolyGuitarNote(
                    start_sec=ln.start_sec,
                    end_sec=ln.end_sec,
                    midi_pitch=ln.midi_pitch,
                    velocity=ln.velocity,
                    has_slide=ln.has_slide,
                    source=f"{ln.source}+stereo",
                    instrument=ln.instrument,
                    is_slap=False,
                )
            )
            rescued += 1

    if rescued > 0:
        merged = suppress_same_pitch_echoes(merged, min_gap_sec=0.10)
    return merged, rescued


def rescue_stereo_dual_guitar_notes(
    guitar_stem_path: Optional[Path],
    base_notes: Sequence[PolyGuitarNote],
    transcribe_fn,
) -> Tuple[List[PolyGuitarNote], Dict[str, object]]:
    """Inspect stereo `guitar.wav`, isolate panned lead guitar if dual-guitar stereo is detected,
    and rescue high-register lead melody notes masked during mono downmixing.
    """
    if guitar_stem_path is None or not guitar_stem_path.exists():
        return list(base_notes), {"is_stereo": False, "is_dual_guitar": False, "rescued_notes": 0}

    try:
        y_st, sr = sf.read(str(guitar_stem_path), dtype="float32", always_2d=True)
    except Exception as exc:
        logger.warning("Stereo guitar read skipped (%s)", exc)
        return list(base_notes), {"is_stereo": False, "is_dual_guitar": False, "rescued_notes": 0}

    if y_st.shape[1] < 2:
        return list(base_notes), {"is_stereo": False, "is_dual_guitar": False, "rescued_notes": 0}

    info = analyze_stereo_guitar(y_st, sr)
    report = info.to_dict()
    report["rescued_notes"] = 0

    if not info.is_dual_guitar:
        return list(base_notes), report

    left_iso, right_iso = isolate_stereo_pan_channels(y_st, sr)
    # Pick the single brighter/higher-treble stereo side to keep neural inference latency ~1x
    if info.lead_channel == "left":
        channels_to_scan = [left_iso]
    elif info.lead_channel == "right":
        channels_to_scan = [right_iso]
    else:
        channels_to_scan = [right_iso if info.right_hi_ratio >= info.left_hi_ratio else left_iso]

    cur_notes = list(base_notes)
    total_rescued = 0
    for ch_audio in channels_to_scan:
        if float(np.max(np.abs(ch_audio))) < 0.01:
            continue
        try:
            lead_notes = transcribe_fn(ch_audio, sr)
        except Exception as exc:
            logger.warning("Stereo lead transcription skipped: %s", exc)
            continue
        cur_notes, n_add = merge_stereo_lead_notes(cur_notes, lead_notes)
        total_rescued += n_add

    report["rescued_notes"] = total_rescued
    return cur_notes, report
