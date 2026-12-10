from __future__ import annotations

import importlib.util
import logging
import os
import platform
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

try:
    import certifi as _certifi  # type: ignore

    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
except Exception:
    pass

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from backend.audio.loader import LoadedAudio

logger = logging.getLogger(__name__)

# SOTA 2-stage cascade checkpoints for Apple Silicon MLX:
# Stage 1: BS-RoFormer-Viperx-1297 (vocal/instrumental removal, SDR 12.97 dB)
# Stage 2: BS-Roformer-SW (6-stem Band-Split RoFormer for ultra-clean guitar/piano/bass/drums/other)
ROFORMER_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
ROFORMER_6S_MODEL = "BS-Roformer-SW.ckpt"
DEMUCS_6S_MODEL = "htdemucs_6s.yaml"

_MLX_LOCK = threading.Lock()
_MLX_ROFORMER: object = None
_MLX_DEMUCS6S: object = None


@dataclass
class SeparatedStems:
    harmonic: np.ndarray        # Clean harmonic mix (best for chord recognition)
    percussive: np.ndarray      # Drums / transient groove
    bass: np.ndarray            # Low-frequency bass stem (for root & slash chords)
    melody: np.ndarray          # Mid/high harmonic stem (for intro/interlude melody)
    vocals: Optional[np.ndarray] = None
    guitar: Optional[np.ndarray] = None
    piano: Optional[np.ndarray] = None
    other: Optional[np.ndarray] = None
    instrumental: Optional[np.ndarray] = None
    guitar_presence: float = 0.0
    engine: str = "hpss_fast"
    device: str = "cpu"
    stem_files: Dict[str, Path] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.stem_files is None:
            self.stem_files = {}


def is_mlx_separator_available() -> bool:
    """Fast, safe check whether Apple Silicon MLX + mlx-audio-separator are installed."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    return (
        importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mlx_audio_separator") is not None
    )


def detect_compute_device() -> str:
    """Fast, side-effect-free accelerator detection (avoids heavy GPU init on /api/health)."""
    if is_mlx_separator_available():
        return "mlx-gpu"
    if importlib.util.find_spec("torch") is not None:
        return "mps" if (platform.system() == "Darwin" and platform.machine() == "arm64") else "cuda_or_cpu"
    return "cpu"


def _bandpass(y: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(1e-4, min(0.99, low_hz / nyq))
    hi = max(lo + 1e-4, min(0.99, high_hz / nyq))
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _read_mono_resampled(wav_path: Path, target_sr: int) -> np.ndarray:
    data, sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
    mono = np.mean(data, axis=1).astype(np.float32)
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return mono


def _match_stem_path(paths: list[Path], keyword: str) -> Optional[Path]:
    kw = f"({keyword.lower()})"
    for p in paths:
        if kw in p.name.lower():
            return p
    for p in paths:
        if keyword.lower() in p.name.lower():
            return p
    return None


def _separate_mlx_sota_cascade(
    audio: LoadedAudio,
    source_wav_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> SeparatedStems:
    """2-Stage Apple Silicon MLX SOTA Separation Cascade:
      Stage 1: BS-RoFormer-Viperx-1297 (SIR ~28dB) -> razor-clean Vocals & Instrumental
      Stage 2: HTDemucs 6-stem on the clean Instrumental -> Guitar, Piano, Bass, Drums, Other
    """
    global _MLX_ROFORMER, _MLX_DEMUCS6S
    from mlx_audio_separator.core import Separator  # type: ignore

    work_dir = Path(tempfile.mkdtemp(prefix="ga_mlx_sep_"))
    try:
        # Prepare full-bandwidth 44.1kHz stereo WAV input for maximum SOTA separation quality
        if source_wav_path and source_wav_path.exists():
            if source_wav_path.suffix.lower() == ".wav":
                in_wav = source_wav_path
            else:
                in_wav = work_dir / "input_44k.wav"
                afconv = shutil.which("afconvert")
                if afconv:
                    import subprocess

                    proc = subprocess.run(
                        [afconv, "-f", "WAVE", "-d", "LEI16@44100", str(source_wav_path), str(in_wav)],
                        capture_output=True,
                    )
                    if proc.returncode != 0 or not in_wav.exists():
                        in_wav = work_dir / "input.wav"
                if not in_wav.exists():
                    if audio.stereo is not None:
                        sf.write(str(in_wav), audio.stereo.T, audio.sr)
                    else:
                        sf.write(str(in_wav), np.stack([audio.mono, audio.mono], axis=1), audio.sr)
        else:
            in_wav = work_dir / "input.wav"
            if audio.stereo is not None:
                sf.write(str(in_wav), audio.stereo.T, audio.sr)
            else:
                sf.write(str(in_wav), np.stack([audio.mono, audio.mono], axis=1), audio.sr)

        stage1_dir = work_dir / "stage1"
        stage2_dir = work_dir / "stage2"
        stage1_dir.mkdir(parents=True, exist_ok=True)
        stage2_dir.mkdir(parents=True, exist_ok=True)

        with _MLX_LOCK:
            # Stage 1: BS-RoFormer Vocal / Instrumental Removal
            if _MLX_ROFORMER is None:
                sep1 = Separator(
                    output_dir=str(stage1_dir),
                    output_format="WAV",
                    save_converted_safetensors=True,
                )
                sep1.load_model(ROFORMER_VOCAL_MODEL)
                _MLX_ROFORMER = sep1
            else:
                _MLX_ROFORMER.output_dir = str(stage1_dir)  # type: ignore[attr-defined]

            stage1_out_names = _MLX_ROFORMER.separate(str(in_wav))  # type: ignore[attr-defined]
            stage1_paths = [
                (stage1_dir / name) if not Path(name).is_absolute() else Path(name)
                for name in stage1_out_names
            ]

            inst_wav = _match_stem_path(stage1_paths, "instrumental")
            vocals_wav = _match_stem_path(stage1_paths, "vocals")
            if inst_wav is None or not inst_wav.exists():
                raise RuntimeError("BS-RoFormer failed to emit instrumental stem")

            # Stage 2: 6-stem BS-Roformer-SW (fallback: HTDemucs-6s) on CLEAN vocal-free instrumental!
            stage2_paths: list[Path] = []
            stage2_engine = "mlx_roformer_sw6s"
            try:
                if _MLX_DEMUCS6S is None:
                    sep2 = Separator(
                        output_dir=str(stage2_dir),
                        output_format="WAV",
                        save_converted_safetensors=True,
                    )
                    try:
                        sep2.load_model(ROFORMER_6S_MODEL)
                    except Exception as exc_sw:
                        logger.warning(
                            "BS-Roformer-SW unavailable (%s); falling back to %s",
                            exc_sw,
                            DEMUCS_6S_MODEL,
                        )
                        sep2.load_model(DEMUCS_6S_MODEL)
                        stage2_engine = "mlx_roformer_demucs6s"
                    _MLX_DEMUCS6S = sep2
                else:
                    _MLX_DEMUCS6S.output_dir = str(stage2_dir)  # type: ignore[attr-defined]

                stage2_out_names = _MLX_DEMUCS6S.separate(str(inst_wav))  # type: ignore[attr-defined]
                stage2_paths = [
                    (stage2_dir / name) if not Path(name).is_absolute() else Path(name)
                    for name in stage2_out_names
                ]
            except Exception as exc:
                logger.warning("Stage 2 6-stem separator failed (%s); keeping Stage 1 BS-RoFormer stems!", exc)

        sr = audio.sr
        instrumental = _read_mono_resampled(inst_wav, sr)
        vocals = _read_mono_resampled(vocals_wav, sr) if vocals_wav and vocals_wav.exists() else np.zeros_like(instrumental)

        guitar_wav = _match_stem_path(stage2_paths, "guitar")
        piano_wav = _match_stem_path(stage2_paths, "piano")
        bass_wav = _match_stem_path(stage2_paths, "bass")
        drums_wav = _match_stem_path(stage2_paths, "drums")
        other_wav = _match_stem_path(stage2_paths, "other")

        if guitar_wav and guitar_wav.exists():
            guitar = _read_mono_resampled(guitar_wav, sr)
            piano = _read_mono_resampled(piano_wav, sr) if piano_wav and piano_wav.exists() else np.zeros_like(instrumental)
            bass = _read_mono_resampled(bass_wav, sr) if bass_wav and bass_wav.exists() else np.zeros_like(instrumental)
            drums = _read_mono_resampled(drums_wav, sr) if drums_wav and drums_wav.exists() else np.zeros_like(instrumental)
            other = _read_mono_resampled(other_wav, sr) if other_wav and other_wav.exists() else np.zeros_like(instrumental)

            min_n = min(len(instrumental), len(guitar), len(piano), len(bass), len(drums), len(other))
            instrumental = instrumental[:min_n]
            vocals = vocals[:min_n]
            guitar = guitar[:min_n]
            piano = piano[:min_n]
            bass = bass[:min_n]
            drums = drums[:min_n]
            other = other[:min_n]

            harmonic = (guitar + piano + other + 0.65 * bass).astype(np.float32)
            melody = (guitar + piano + 0.7 * other).astype(np.float32)
            inst_rms = float(np.sqrt(np.mean(instrumental ** 2))) + 1e-6
            guitar_rms = float(np.sqrt(np.mean(guitar ** 2)))
            guitar_presence = float(np.clip(guitar_rms / inst_rms, 0.0, 1.0))
            engine_name = stage2_engine
        else:
            # Stage 1 BS-RoFormer succeeded -> run fast HPSS/bandpass on the VOCAL-FREE instrumental!
            harmonic, drums = librosa.effects.hpss(instrumental, margin=1.6)
            harmonic = harmonic.astype(np.float32)
            drums = drums.astype(np.float32)
            bass = _bandpass(harmonic, sr, 32.0, 220.0, order=4)
            melody = _bandpass(harmonic, sr, 240.0, 2400.0, order=4)
            guitar = harmonic
            piano = np.zeros_like(harmonic)
            other = np.zeros_like(harmonic)
            guitar_presence = 0.35
            engine_name = "mlx_bs_roformer"

        # Copy high-quality 44.1kHz stereo stems directly into out_dir for studio audition!
        stem_files: Dict[str, Path] = {}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            mapping = {
                "accompaniment": inst_wav,
                "vocals": vocals_wav,
                "guitar": guitar_wav,
                "piano": piano_wav,
                "bass": bass_wav,
                "drums": drums_wav,
                "other": other_wav,
            }
            for key, src_p in mapping.items():
                if src_p and src_p.exists():
                    dst_p = out_dir / f"{key}.wav"
                    shutil.copy2(str(src_p), str(dst_p))
                    stem_files[key] = dst_p
            if "drums" not in stem_files:
                dp = out_dir / "drums.wav"
                sf.write(str(dp), drums, sr)
                stem_files["drums"] = dp
            if "bass" not in stem_files:
                bp = out_dir / "bass.wav"
                sf.write(str(bp), bass, sr)
                stem_files["bass"] = bp

        return SeparatedStems(
            harmonic=harmonic,
            percussive=drums,
            bass=bass,
            melody=melody,
            vocals=vocals,
            guitar=guitar,
            piano=piano,
            other=other,
            instrumental=instrumental,
            guitar_presence=guitar_presence,
            engine=engine_name,
            device="mlx-gpu",
            stem_files=stem_files,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _separate_hpss_fast(
    audio: LoadedAudio, out_dir: Optional[Path] = None
) -> SeparatedStems:
    """Zero-GPU fast separation fallback (HPSS + stereo mid/side + spectral bands)."""
    y = audio.mono
    sr = audio.sr

    harmonic, percussive = librosa.effects.hpss(y, margin=1.6)
    harmonic = harmonic.astype(np.float32)
    percussive = percussive.astype(np.float32)

    chord_harmonic = harmonic
    if audio.stereo is not None:
        side = 0.5 * (audio.stereo[0] - audio.stereo[1])
        side_energy = float(np.sqrt(np.mean(side ** 2)))
        mono_energy = float(np.sqrt(np.mean(y ** 2))) + 1e-6
        if side_energy / mono_energy > 0.15:
            side_h, _ = librosa.effects.hpss(side, margin=1.5)
            chord_harmonic = (0.72 * harmonic + 0.28 * side_h).astype(np.float32)

    bass = _bandpass(harmonic, sr, 32.0, 220.0, order=4)
    melody = _bandpass(harmonic, sr, 240.0, 2400.0, order=4)

    perc_rms = float(np.sqrt(np.mean(percussive ** 2)))
    harm_rms = float(np.sqrt(np.mean(harmonic ** 2))) + 1e-6
    guitar_presence = float(np.clip(0.35 * (1.0 - min(1.0, perc_rms / harm_rms)), 0.05, 0.42))

    stem_files: Dict[str, Path] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        accompaniment = np.clip(chord_harmonic + 0.85 * percussive, -1.0, 1.0)
        harm_path = out_dir / "harmonic.wav"
        perc_path = out_dir / "drums.wav"
        bass_path = out_dir / "bass.wav"
        sf.write(str(harm_path), accompaniment, sr)
        sf.write(str(perc_path), percussive, sr)
        sf.write(str(bass_path), bass, sr)
        stem_files = {
            "accompaniment": harm_path,
            "drums": perc_path,
            "bass": bass_path,
        }

    return SeparatedStems(
        harmonic=chord_harmonic,
        percussive=percussive,
        bass=bass,
        melody=melody,
        guitar_presence=guitar_presence,
        engine="hpss_fast",
        device="cpu",
        stem_files=stem_files,
    )


def separate_stems(
    audio: LoadedAudio,
    prefer_demucs: bool = False,
    out_dir: Optional[Path] = None,
    source_wav_path: Optional[Path] = None,
) -> SeparatedStems:
    """Run stem separation: uses Apple MLX BS-RoFormer + HTDemucs-6s cascade when requested & available."""
    if prefer_demucs:
        try:
            return _separate_mlx_sota_cascade(
                audio, source_wav_path=source_wav_path, out_dir=out_dir
            )
        except Exception as exc:
            logger.warning("MLX SOTA separation failed, falling back to HPSS fast: %s", exc)
    return _separate_hpss_fast(audio, out_dir=out_dir)
