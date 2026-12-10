"""Synthesize a realistic multi-instrument Chinese pop demo song with known ground truth.

Ground truth:
  - Title: 星海晚风 (Demo Pop Ballad)
  - BPM: 92.0, Time Signature: 4/4
  - Original Key: Bb major (deliberately awkward on guitar without Capo!)
  - Ideal Acoustic Play Key: G major with Capo 3!
  - Structure (20 measures, ~52s):
      m0..m3  (Intro):  Piano melody + soft chords [Bb, F/A, Gm, F]
      m4..m11 (Verse):  Gentle piano + warm bass [Bb, F/A, Gm, Dm, Eb, Bb/D, Cm, F]
      m12..m19(Chorus): Full energetic arrangement + kick/snare/hi-hat drums [Bb, F/A, Gm, Dm, Eb, Bb/D, Cm, F]
  - Includes aligned LRC Chinese lyrics!
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

DEMO_BPM = 92.0
DEMO_SR = 22050

# Ground truth progression in Bb major (MIDI chord tones + explicit bass MIDI)
# Notice the iconic pop descending bass line: Bb -> A -> G -> F/D -> Eb -> D -> C -> F
PROGRESSION_8: List[Tuple[str, int, List[int]]] = [
    ("Bb",   46, [58, 62, 65]),  # Bb2 bass + Bb3 D4 F4
    ("F/A",  45, [57, 60, 65]),  # A2 bass  + A3 C4 F4
    ("Gm",   43, [55, 58, 62]),  # G2 bass  + G3 Bb3 D4
    ("Dm",   50, [57, 62, 65]),  # D3 bass  + A3 D4 F4
    ("Eb",   39, [55, 58, 63]),  # Eb2 bass + G3 Bb3 Eb4
    ("Bb/D", 50, [58, 62, 65]),  # D3 bass  + Bb3 D4 F4
    ("Cm",   48, [55, 60, 63]),  # C3 bass  + G3 C4 Eb4
    ("F",    41, [57, 60, 65]),  # F2 bass  + A3 C4 F4
]

INTRO_4: List[Tuple[str, int, List[int]]] = [
    ("Bb",  46, [58, 62, 65]),
    ("F/A", 45, [57, 60, 65]),
    ("Gm",  43, [55, 58, 62]),
    ("F",   41, [57, 60, 65]),
]

# Catchy piano intro melody (measure_idx, beat_offset, duration_beats, midi_pitch)
INTRO_MELODY: List[Tuple[int, float, float, int]] = [
    # m0 (Bb): F4 G4 Bb4 D5
    (0, 0.0, 0.5, 65), (0, 0.5, 0.5, 67), (0, 1.0, 1.0, 70), (0, 2.0, 1.5, 74), (0, 3.5, 0.5, 72),
    # m1 (F/A): C5 Bb4 A4 F4
    (1, 0.0, 1.0, 72), (1, 1.0, 1.0, 70), (1, 2.0, 1.0, 69), (1, 3.0, 1.0, 65),
    # m2 (Gm): G4 Bb4 D5 C5
    (2, 0.0, 0.5, 67), (2, 0.5, 0.5, 70), (2, 1.0, 1.0, 74), (2, 2.0, 1.0, 72), (2, 3.0, 1.0, 70),
    # m3 (F): A4 G4 F4
    (3, 0.0, 1.0, 69), (3, 1.0, 1.0, 67), (3, 2.0, 2.0, 65),
]

DEMO_LRC = """[00:10.43]晚风吹过旧街角灯火微亮
[00:13.04]你把星光装进白衬衫的行囊
[00:15.65]吉他六根弦轻轻晃过时光
[00:18.26]像那年夏夜未写完的诗行
[00:20.87]路灯拉长了两个人影的方向
[00:23.48]汽水冒着泡诉说年少轻狂
[00:26.09]哪怕人海匆忙各自去远方
[00:28.70]听见这旋律就能回到老地方
[00:31.30]就让晚风带着歌声飞向星海
[00:33.91]所有遗憾都被温柔和弦打开
[00:36.52]哪怕城市喧嚣节奏不停摇摆
[00:39.13]抱起木吉他把心事慢慢弹开
[00:41.74]当副歌响起像海浪涌上舞台
[00:44.35]每个转身都有你在灯下等待
[00:46.96]如果青春是一首难忘的节拍
[00:49.57]就用这六根弦把此刻留下来
"""


def _midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _piano_tone(midi: int, dur: float, sr: int, amp: float = 0.25) -> np.ndarray:
    n = int(dur * sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    f0 = _midi_to_hz(midi)
    # Warm electric/acoustic piano harmonic stack with natural exponential decay
    sig = (
        1.00 * np.sin(2 * np.pi * f0 * t) * np.exp(-2.2 * t)
        + 0.42 * np.sin(2 * np.pi * 2 * f0 * t) * np.exp(-3.6 * t)
        + 0.18 * np.sin(2 * np.pi * 3 * f0 * t) * np.exp(-5.0 * t)
        + 0.08 * np.sin(2 * np.pi * 4 * f0 * t) * np.exp(-6.5 * t)
    )
    attack = min(n, int(0.012 * sr))
    if attack > 0:
        sig[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    release = min(n, int(0.04 * sr))
    if release > 0:
        sig[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
    return (amp * sig).astype(np.float32)


def _bass_tone(midi: int, dur: float, sr: int, amp: float = 0.36) -> np.ndarray:
    n = int(dur * sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    f0 = _midi_to_hz(midi)
    sig = (
        1.0 * np.sin(2 * np.pi * f0 * t) * np.exp(-1.1 * t)
        + 0.35 * np.sin(2 * np.pi * 2 * f0 * t) * np.exp(-2.4 * t)
    )
    attack = min(n, int(0.015 * sr))
    if attack > 0:
        sig[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    return (amp * sig).astype(np.float32)


def _kick(sr: int, amp: float = 0.55) -> np.ndarray:
    dur = 0.18
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    freq = 140.0 * np.exp(-26.0 * t) + 46.0
    phase = 2 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-16.0 * t)
    return (amp * np.sin(phase) * env).astype(np.float32)


def _snare(sr: int, rng: np.random.Generator, amp: float = 0.32) -> np.ndarray:
    dur = 0.16
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32) * np.exp(-22.0 * t)
    body = np.sin(2 * np.pi * 190.0 * t) * np.exp(-28.0 * t)
    return (amp * (0.75 * noise + 0.35 * body)).astype(np.float32)


def _hihat(sr: int, rng: np.random.Generator, amp: float = 0.12) -> np.ndarray:
    dur = 0.06
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    # Simple high-pass via first difference
    hp = np.diff(noise, prepend=0.0)
    return (amp * hp * np.exp(-55.0 * t)).astype(np.float32)


def _mix_into(buf: np.ndarray, sig: np.ndarray, start_sample: int) -> None:
    if start_sample >= len(buf) or len(sig) == 0:
        return
    end = min(len(buf), start_sample + len(sig))
    buf[start_sample:end] += sig[: end - start_sample]


def generate_demo_pop_song(out_wav: Path, out_lrc: Path | None = None) -> Dict[str, object]:
    """Generate a deterministic stereo pop song WAV + LRC file and return ground-truth metadata."""
    rng = np.random.default_rng(42)
    sr = DEMO_SR
    beat_sec = 60.0 / DEMO_BPM
    measure_sec = 4.0 * beat_sec
    total_measures = 20
    total_sec = total_measures * measure_sec + 0.6
    n_samples = int(total_sec * sr)

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    all_measures = INTRO_4 + PROGRESSION_8 + PROGRESSION_8

    for m_idx, (sym, bass_midi, chord_midis) in enumerate(all_measures):
        m_start = m_idx * measure_sec
        is_intro = m_idx < 4
        is_verse = 4 <= m_idx < 12
        is_chorus = m_idx >= 12

        # 1. Bass line (strong root/inversion bass on beat 0 & beat 2)
        bass_amp = 0.30 if is_intro else 0.34 if is_verse else 0.44
        for b_off in (0.0, 2.0):
            bt = _bass_tone(bass_midi, 1.9 * beat_sec, sr, amp=bass_amp)
            pos = int((m_start + b_off * beat_sec) * sr)
            _mix_into(left, bt, pos)
            _mix_into(right, bt, pos)

        # 2. Piano accompaniment (gentle in intro/verse, full rhythmic chords in chorus)
        if is_intro:
            chord_beats = [0.0, 2.0]
            p_amp = 0.14
        elif is_verse:
            chord_beats = [0.0, 1.0, 2.0, 3.0]
            p_amp = 0.17
        else:
            chord_beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
            p_amp = 0.24

        for b_off in chord_beats:
            accent = 1.0 if b_off in {0.0, 2.0} else 0.72
            for k, midi in enumerate(chord_midis):
                tone = _piano_tone(midi, 1.2 * beat_sec, sr, amp=p_amp * accent)
                pos = int((m_start + b_off * beat_sec) * sr)
                # Gentle stereo spread
                pan_l = 0.65 if k % 2 == 0 else 0.42
                pan_r = 1.0 - pan_l
                _mix_into(left, tone * pan_l * 1.4, pos)
                _mix_into(right, tone * pan_r * 1.4, pos)

        # 3. Drums: subtle pulse in verse, full pop kit in chorus
        if is_verse:
            # Soft kick on beat 0, light hi-hat on beats 0,1,2,3
            k_sig = _kick(sr, amp=0.22)
            _mix_into(left, k_sig, int(m_start * sr))
            _mix_into(right, k_sig, int(m_start * sr))
        elif is_chorus:
            for b_off in (0.0, 1.5, 2.0):
                k_sig = _kick(sr, amp=0.58)
                pos = int((m_start + b_off * beat_sec) * sr)
                _mix_into(left, k_sig, pos)
                _mix_into(right, k_sig, pos)
            for b_off in (1.0, 3.0):
                s_sig = _snare(sr, rng, amp=0.38)
                pos = int((m_start + b_off * beat_sec) * sr)
                _mix_into(left, s_sig, pos)
                _mix_into(right, s_sig, pos)
            for b_off in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
                h_sig = _hihat(sr, rng, amp=0.14)
                pos = int((m_start + b_off * beat_sec) * sr)
                _mix_into(left, h_sig, pos)
                _mix_into(right, h_sig, pos)

    # 4. Piano Lead Melody during Intro (m0..m3)
    for m_idx, b_off, dur_b, midi in INTRO_MELODY:
        pos = int((m_idx * measure_sec + b_off * beat_sec) * sr)
        lead = _piano_tone(midi, dur_b * beat_sec * 1.05, sr, amp=0.36)
        _mix_into(left, lead, pos)
        _mix_into(right, lead, pos)

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = 0.90 * stereo / peak

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")
    if out_lrc is not None:
        out_lrc.write_text(DEMO_LRC, encoding="utf-8")

    return {
        "title": "星海晚风 (Pop Demo)",
        "artist": "Guitar Arranger Studio",
        "bpm": DEMO_BPM,
        "original_key": "Bb",
        "expected_play_key": "G",
        "expected_capo": 3,
        "chords": [x[0] for x in all_measures],
        "lrc": DEMO_LRC,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data" / "demo"
    info = generate_demo_pop_song(base / "starlight_demo.wav", base / "starlight_demo.lrc")
    print(f"Generated demo song: {base / 'starlight_demo.wav'} ({info['bpm']} BPM, key={info['original_key']})")
