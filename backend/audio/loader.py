from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf


@dataclass
class LoadedAudio:
    mono: np.ndarray        # float32, shape (N,)
    stereo: Optional[np.ndarray]  # float32, shape (2, N) if stereo source
    sr: int
    duration: float


def _convert_to_wav_temp(src_path: Path, target_sr: int) -> Path:
    """Convert mp3/m4a/aac/etc. to 16-bit PCM WAV using macOS afconvert or ffmpeg."""
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="ga_audio_")
    os.close(tmp_fd)
    dst_path = Path(tmp_name)

    afconvert = shutil.which("afconvert")
    if afconvert:
        cmd = [
            afconvert,
            "-f", "WAVE",
            "-d", f"LEI16@{target_sr}",
            str(src_path),
            str(dst_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 44:
            return dst_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-i", str(src_path),
            "-ar", str(target_sr),
            str(dst_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 44:
            return dst_path

    if dst_path.exists():
        dst_path.unlink(missing_ok=True)
    raise RuntimeError(
        f"无法解码音频文件 {src_path.name}。请确认格式为 WAV/MP3/M4A/FLAC，或在系统中安装 ffmpeg。"
    )


def load_audio(path: str | Path, target_sr: int = 22050) -> LoadedAudio:
    """Load any supported audio format robustly on macOS/Linux into normalized float32."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    tmp_wav: Optional[Path] = None
    try:
        try:
            data, sr = sf.read(str(p), always_2d=True, dtype="float32")
        except Exception:
            tmp_wav = _convert_to_wav_temp(p, target_sr)
            data, sr = sf.read(str(tmp_wav), always_2d=True, dtype="float32")
    finally:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)

    # data shape: (N, C)
    if data.shape[0] == 0:
        raise ValueError("音频文件为空")

    # Resample if needed
    if sr != target_sr:
        channels = [
            librosa.resample(data[:, c], orig_sr=sr, target_sr=target_sr)
            for c in range(data.shape[1])
        ]
        data = np.stack(channels, axis=1).astype(np.float32)
        sr = target_sr

    stereo: Optional[np.ndarray] = None
    if data.shape[1] >= 2:
        stereo = data[:, :2].T.astype(np.float32)
        mono = np.mean(stereo, axis=0).astype(np.float32)
    else:
        mono = data[:, 0].astype(np.float32)

    # Peak normalize safely & guard against completely silent captures
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        raise ValueError(
            "录到的音频完全无声（峰值接近 0）！请确认音乐软件正在正常出声，并选择「🔊 全部系统音频」重试。"
        )
    mono = mono / peak
    if stereo is not None:
        stereo = stereo / max(peak, float(np.max(np.abs(stereo))))

    duration = float(len(mono) / sr)
    return LoadedAudio(mono=mono, stereo=stereo, sr=sr, duration=duration)
