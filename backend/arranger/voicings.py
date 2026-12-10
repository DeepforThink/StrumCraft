from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from backend.arranger.theory import (
    STANDARD_TUNING_MIDI,
    parse_chord,
)
from backend.schema import BarreSpec, ChordVoicing

# Curated real-world acoustic guitar voicings:
# frets order: [6th(E), 5th(A), 4th(D), 3rd(G), 2nd(B), 1st(e)]
# -1 = muted, 0 = open, >0 = relative fret above capo
_CURATED_VOICINGS: Dict[str, Tuple[List[int], List[int], Optional[Tuple[int, int, int]], int, float]] = {
    # symbol: (frets, fingers, barre(fret, from_str, to_str), bass_string, difficulty)
    # === Open & Standard Major ===
    "C":     ([-1, 3, 2, 0, 1, 0], [0, 3, 2, 0, 1, 0], None, 5, 1.0),
    "G":     ([3, 2, 0, 0, 0, 3],  [2, 1, 0, 0, 0, 3], None, 6, 1.2),
    "D":     ([-1, -1, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], None, 4, 1.1),
    "A":     ([-1, 0, 2, 2, 2, 0], [0, 0, 1, 2, 3, 0], None, 5, 1.2),
    "E":     ([0, 2, 2, 1, 0, 0],  [0, 2, 3, 1, 0, 0], None, 6, 1.0),
    "F":     ([1, 3, 3, 2, 1, 1],  [1, 3, 4, 2, 1, 1], (1, 6, 1), 6, 5.5),
    "B":     ([-1, 2, 4, 4, 4, 2], [0, 1, 2, 3, 4, 1], (2, 5, 1), 5, 6.2),
    "Bb":    ([-1, 1, 3, 3, 3, 1], [0, 1, 2, 3, 4, 1], (1, 5, 1), 5, 6.0),
    "Eb":    ([-1, -1, 1, 3, 4, 3], [0, 0, 1, 2, 4, 3], None, 4, 4.8),
    "Ab":    ([4, 6, 6, 5, 4, 4],  [1, 3, 4, 2, 1, 1], (4, 6, 1), 6, 6.0),
    "Db":    ([-1, 4, 6, 6, 6, 4], [0, 1, 2, 3, 4, 1], (4, 5, 1), 5, 6.3),
    "F#":    ([2, 4, 4, 3, 2, 2],  [1, 3, 4, 2, 1, 1], (2, 6, 1), 6, 5.8),
    "Gb":    ([2, 4, 4, 3, 2, 2],  [1, 3, 4, 2, 1, 1], (2, 6, 1), 6, 5.8),
    "C#":    ([-1, 4, 6, 6, 6, 4], [0, 1, 2, 3, 4, 1], (4, 5, 1), 5, 6.3),
    "G#":    ([4, 6, 6, 5, 4, 4],  [1, 3, 4, 2, 1, 1], (4, 6, 1), 6, 6.0),
    "D#":    ([-1, -1, 1, 3, 4, 3], [0, 0, 1, 2, 4, 3], None, 4, 4.8),
    "A#":    ([-1, 1, 3, 3, 3, 1], [0, 1, 2, 3, 4, 1], (1, 5, 1), 5, 6.0),

    # === Open & Standard Minor ===
    "Am":    ([-1, 0, 2, 2, 1, 0], [0, 0, 2, 3, 1, 0], None, 5, 0.9),
    "Em":    ([0, 2, 2, 0, 0, 0],  [0, 2, 3, 0, 0, 0], None, 6, 0.7),
    "Dm":    ([-1, -1, 0, 2, 3, 1], [0, 0, 0, 2, 3, 1], None, 4, 1.3),
    "Bm":    ([-1, 2, 4, 4, 3, 2], [0, 1, 3, 4, 2, 1], (2, 5, 1), 5, 5.2),
    "F#m":   ([2, 4, 4, 2, 2, 2],  [1, 3, 4, 1, 1, 1], (2, 6, 1), 6, 5.3),
    "C#m":   ([-1, 4, 6, 6, 5, 4], [0, 1, 3, 4, 2, 1], (4, 5, 1), 5, 5.5),
    "G#m":   ([4, 6, 6, 4, 4, 4],  [1, 3, 4, 1, 1, 1], (4, 6, 1), 6, 5.6),
    "Gm":    ([3, 5, 5, 3, 3, 3],  [1, 3, 4, 1, 1, 1], (3, 6, 1), 6, 5.4),
    "Cm":    ([-1, 3, 5, 5, 4, 3], [0, 1, 3, 4, 2, 1], (3, 5, 1), 5, 5.4),
    "Fm":    ([1, 3, 3, 1, 1, 1],  [1, 3, 4, 1, 1, 1], (1, 6, 1), 6, 5.6),
    "Bbm":   ([-1, 1, 3, 3, 2, 1], [0, 1, 3, 4, 2, 1], (1, 5, 1), 5, 5.8),
    "Ebm":   ([-1, -1, 1, 3, 4, 2], [0, 0, 1, 3, 4, 2], None, 4, 4.9),

    # === 7th / Maj7 / m7 / Sus / Add9 (Acoustic Pop Staples) ===
    "Cmaj7": ([-1, 3, 2, 0, 0, 0], [0, 3, 2, 0, 0, 0], None, 5, 0.9),
    "Cadd9": ([-1, 3, 2, 0, 3, 3], [0, 2, 1, 0, 3, 4], None, 5, 1.4),
    "C7":    ([-1, 3, 2, 3, 1, 0], [0, 3, 2, 4, 1, 0], None, 5, 2.0),
    "Gmaj7": ([3, 2, 0, 0, 0, 2],  [3, 2, 0, 0, 0, 1], None, 6, 1.5),
    "G7":    ([3, 2, 0, 0, 0, 1],  [3, 2, 0, 0, 0, 1], None, 6, 1.6),
    "Gsus4": ([3, 3, 0, 0, 1, 3],  [2, 3, 0, 0, 1, 4], None, 6, 2.2),
    "Gadd9": ([3, 2, 0, 2, 0, 3],  [2, 1, 0, 3, 0, 4], None, 6, 2.0),
    "Dmaj7": ([-1, -1, 0, 2, 2, 2], [0, 0, 0, 1, 2, 3], None, 4, 1.2),
    "D7":    ([-1, -1, 0, 2, 1, 2], [0, 0, 0, 2, 1, 3], None, 4, 1.4),
    "Dsus4": ([-1, -1, 0, 2, 3, 3], [0, 0, 0, 1, 3, 4], None, 4, 1.4),
    "Dsus2": ([-1, -1, 0, 2, 3, 0], [0, 0, 0, 1, 3, 0], None, 4, 1.0),
    "Dm7":   ([-1, -1, 0, 2, 1, 1], [0, 0, 0, 2, 1, 1], (1, 2, 1), 4, 1.8),
    "Em7":   ([0, 2, 2, 0, 3, 0],  [0, 1, 2, 0, 4, 0], None, 6, 1.0),
    "E7":    ([0, 2, 0, 1, 0, 0],  [0, 2, 0, 1, 0, 0], None, 6, 1.0),
    "Am7":   ([-1, 0, 2, 0, 1, 0], [0, 0, 2, 0, 1, 0], None, 5, 0.9),
    "Asus2": ([-1, 0, 2, 2, 0, 0], [0, 0, 2, 3, 0, 0], None, 5, 0.9),
    "Asus4": ([-1, 0, 2, 2, 3, 0], [0, 0, 1, 2, 3, 0], None, 5, 1.3),
    "A7":    ([-1, 0, 2, 0, 2, 0], [0, 0, 2, 0, 3, 0], None, 5, 1.1),
    "Amaj7": ([-1, 0, 2, 1, 2, 0], [0, 0, 2, 1, 3, 0], None, 5, 1.4),
    "Fmaj7": ([-1, -1, 3, 2, 1, 0], [0, 0, 3, 2, 1, 0], None, 4, 1.3),
    "Bm7":   ([-1, 2, 0, 2, 0, 2], [0, 1, 0, 2, 0, 3], None, 5, 2.2),
    "B7":    ([-1, 2, 1, 2, 0, 2], [0, 2, 1, 3, 0, 4], None, 5, 2.4),
    "F#m7":  ([2, 0, 2, 2, 2, 0],  [1, 0, 2, 3, 4, 0], None, 6, 2.8),

    # === R&B / Neo-Soul / Jazz Movable Shell Voicings (Ergonomic, No Full Barre!) ===
    "Bbm7":   ([6, -1, 6, 6, 6, -1],  [1, 0, 2, 3, 4, 0], None, 6, 3.0),
    "Abmaj7": ([4, -1, 5, 5, 4, -1],  [1, 0, 3, 4, 2, 0], None, 6, 2.8),
    "Fm7":    ([1, -1, 1, 1, 1, -1],  [1, 0, 2, 3, 4, 0], None, 6, 2.4),
    "Dbmaj7": ([-1, 4, 6, 5, 6, -1],  [0, 1, 3, 2, 4, 0], None, 5, 3.6),
    "Cm7":    ([8, -1, 8, 8, 8, -1],  [1, 0, 2, 3, 4, 0], None, 6, 3.2),
    "Gm7":    ([3, -1, 3, 3, 3, -1],  [1, 0, 2, 3, 4, 0], None, 6, 2.6),
    "Ebmaj7": ([-1, 6, 8, 7, 8, -1],  [0, 1, 3, 2, 4, 0], None, 5, 3.8),
    "Bbmaj7": ([6, -1, 7, 7, 6, -1],  [1, 0, 3, 4, 2, 0], None, 6, 3.2),
    "Eb7":    ([-1, 6, 5, 6, 4, -1],  [0, 3, 2, 4, 1, 0], None, 5, 3.5),

    # === Iconic Acoustic Guitar Slash Chords ===
    "G/B":   ([-1, 2, 0, 0, 3, 3], [0, 1, 0, 0, 3, 4], None, 5, 1.7),
    "C/G":   ([3, 3, 2, 0, 1, 0],  [3, 4, 2, 0, 1, 0], None, 6, 1.8),
    "C/B":   ([-1, 2, 0, 0, 1, 0], [0, 2, 0, 0, 1, 0], None, 5, 1.3),
    "C/E":   ([0, 3, 2, 0, 1, 0],  [0, 3, 2, 0, 1, 0], None, 6, 1.3),
    "D/F#":  ([2, 0, 0, 2, 3, 2],  [1, 0, 0, 2, 4, 3], None, 6, 2.3),
    "Am/G":  ([3, 0, 2, 2, 1, 0],  [3, 0, 2, 3, 1, 0], None, 6, 2.1),
    "Am/E":  ([0, 0, 2, 2, 1, 0],  [0, 0, 2, 3, 1, 0], None, 6, 1.0),
    "Dm/C":  ([-1, 3, 0, 2, 3, 1], [0, 3, 0, 2, 4, 1], None, 5, 2.5),
    "Dm/F":  ([1, -1, 0, 2, 3, 1], [1, 0, 0, 2, 4, 1], None, 6, 3.0),
    "F/C":   ([-1, 3, 3, 2, 1, 1], [0, 3, 4, 2, 1, 1], (1, 2, 1), 5, 3.0),
    "Em/G":  ([3, 2, 2, 0, 0, 0],  [3, 1, 2, 0, 0, 0], None, 6, 1.4),
    "Em/D":  ([-1, -1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], None, 4, 0.8),
    "A/C#":  ([-1, 4, 2, 2, 2, 0], [0, 4, 1, 1, 1, 0], (2, 4, 2), 5, 3.4),
    "E/G#":  ([4, 2, 2, 1, 0, 0],  [4, 2, 3, 1, 0, 0], None, 6, 3.6),
    "G/F#":  ([2, 2, 0, 0, 0, 3],  [1, 2, 0, 0, 0, 4], None, 6, 2.0),
}

# Curated alternate acoustic guitar voicings (same chord, different fret box / timbre / ease)
_ALTERNATE_VOICINGS: Dict[str, List[Tuple[List[int], List[int], Optional[Tuple[int, int, int]], int, float]]] = {
    "C": [
        ([-1, 3, 2, 0, 1, 3], [0, 3, 2, 0, 1, 4], None, 5, 1.5),       # Bright C (G on 1st)
        ([-1, 3, 5, 5, 5, 3], [0, 1, 2, 3, 4, 1], (3, 5, 1), 5, 5.2),  # 3rd-fret A-shape barre
    ],
    "G": [
        ([3, 2, 0, 0, 3, 3],  [2, 1, 0, 0, 3, 4], None, 6, 1.4),       # Modern 4-finger G
        ([3, 5, 5, 4, 3, 3],  [1, 3, 4, 2, 1, 1], (3, 6, 1), 6, 5.4),  # 3rd-fret E-shape barre
    ],
    "F": [
        ([-1, -1, 3, 2, 1, 1], [0, 0, 3, 2, 1, 1], (1, 2, 1), 4, 2.6), # Small F (4-string easy)
        ([-1, -1, 3, 2, 1, 0], [0, 0, 3, 2, 1, 0], None, 4, 1.3),      # Open Fmaj7-color F
    ],
    "D": [
        ([-1, 5, 7, 7, 7, 5], [0, 1, 2, 3, 4, 1], (5, 5, 1), 5, 5.5),  # 5th-fret A-shape
        ([-1, -1, 0, 2, 3, 0], [0, 0, 0, 1, 3, 0], None, 4, 1.0),      # Open airy Dsus2-color
    ],
    "A": [
        ([-1, 0, 2, 2, 2, 0], [0, 0, 1, 1, 1, 0], (2, 4, 2), 5, 1.5),  # Mini-barre A
        ([5, 7, 7, 6, 5, 5],  [1, 3, 4, 2, 1, 1], (5, 6, 1), 6, 5.4),  # 5th-fret E-shape
    ],
    "E": [
        ([-1, 7, 9, 9, 9, 7], [0, 1, 2, 3, 4, 1], (7, 5, 1), 5, 5.8),  # 7th-fret A-shape
    ],
    "Am": [
        ([5, 7, 7, 5, 5, 5],  [1, 3, 4, 1, 1, 1], (5, 6, 1), 6, 5.2),  # 5th-fret E-minor barre
        ([-1, 0, 2, 0, 1, 0], [0, 0, 2, 0, 1, 0], None, 5, 0.9),       # Airy Am7-color
    ],
    "Em": [
        ([0, 2, 2, 0, 3, 3],  [0, 1, 2, 0, 3, 4], None, 6, 1.2),       # Pop-folk lush Em7-color
        ([-1, 7, 9, 9, 8, 7], [0, 1, 3, 4, 2, 1], (7, 5, 1), 5, 5.6),  # 7th-fret A-minor barre
    ],
    "Dm": [
        ([-1, 5, 7, 7, 6, 5], [0, 1, 3, 4, 2, 1], (5, 5, 1), 5, 5.4),  # 5th-fret A-minor barre
    ],
    "Bm": [
        ([-1, 2, 0, 2, 3, 2], [0, 1, 0, 2, 4, 3], None, 5, 2.4),       # Open-D easy Bm
        ([-1, 2, 0, 2, 0, 2], [0, 1, 0, 2, 0, 3], None, 5, 2.2),       # Open Bm7 substitute
    ],
    "Em7": [
        ([0, 2, 0, 0, 0, 0],  [0, 2, 0, 0, 0, 0], None, 6, 0.6),       # Ultra-easy 1-finger Em7
        ([0, 2, 2, 0, 3, 3],  [0, 1, 2, 0, 3, 4], None, 6, 1.2),       # Full 4-finger Em7
    ],
    "Am7": [
        ([5, -1, 5, 5, 5, -1], [1, 0, 2, 3, 4, 0], None, 6, 3.2),      # Jazz/R&B 5th-fret shell Am7
    ],
    "Cmaj7": [
        ([-1, 3, 5, 4, 5, 3], [0, 1, 3, 2, 4, 1], (3, 5, 1), 5, 4.8),  # R&B 3rd-fret barre Cmaj7
    ],
    "Dm7": [
        ([-1, 5, 7, 5, 6, 5], [0, 1, 3, 1, 2, 1], (5, 5, 1), 5, 5.0),  # R&B 5th-fret barre Dm7
    ],
    "B7": [
        ([-1, 2, 4, 2, 4, 2], [0, 1, 3, 1, 4, 1], (2, 5, 1), 5, 5.2),  # 2nd-fret barre B7
    ],
    "A7": [
        ([-1, 0, 2, 2, 2, 3], [0, 0, 1, 1, 1, 2], (2, 4, 2), 5, 1.8),  # High-G A7
        ([5, 7, 5, 6, 5, 5],  [1, 3, 1, 2, 1, 1], (5, 6, 1), 6, 5.2),  # 5th-fret barre A7
    ],
    "F#m": [
        ([-1, -1, 4, 2, 2, 2], [0, 0, 3, 1, 1, 1], (2, 3, 1), 4, 2.8), # Easy 4-string F#m
    ],
    "Bb": [
        ([-1, -1, 3, 3, 3, 1], [0, 0, 2, 3, 4, 1], None, 4, 3.0),      # Easy 4-string Bb
    ],
    "Eb": [
        ([-1, 6, 5, 3, 4, 3],  [0, 4, 3, 1, 2, 1], None, 5, 3.4),      # Iconic C-shape R&B Eb (Self Control!)
        ([-1, 6, 8, 8, 8, -1], [0, 1, 3, 3, 3, 0], (8, 4, 2), 5, 3.8), # 6th-fret A-shape Eb
    ],
    "Gmaj7": [
        ([3, -1, 4, 4, 3, -1], [1, 0, 3, 4, 2, 0], None, 6, 2.5),      # Warm R&B 3rd-fret shell Gmaj7
    ],
    "Bbm7": [
        ([-1, 1, 3, 1, 2, 1],  [0, 1, 3, 1, 2, 1], (1, 5, 1), 5, 4.6), # 1st-fret A-minor7 barre
    ],
    "Fm7": [
        ([-1, 8, 10, 8, 9, 8], [0, 1, 3, 1, 2, 1], (8, 5, 1), 5, 4.8), # 8th-fret high Fm7
        ([1, 3, 1, 1, 1, 1],   [1, 3, 1, 1, 1, 1], (1, 6, 1), 6, 4.6), # Full 1st-fret Fm7 barre
    ],
    "Ab": [
        ([4, -1, 6, 5, 4, -1], [1, 0, 4, 3, 2, 0], None, 6, 3.0),      # R&B 4th-fret thumb Ab
    ],
}


def _make_voicing(
    symbol: str,
    frets: List[int],
    fingers: List[int],
    barre_tuple: Optional[Tuple[int, int, int]],
    bass_string: int,
    difficulty: float,
) -> ChordVoicing:
    positive = [f for f in frets if f > 0]
    min_f = min(positive) if positive else 1
    max_f = max(positive) if positive else 1
    base_fret = min_f if max_f > 4 else 1
    is_barre = barre_tuple is not None and (barre_tuple[1] - barre_tuple[2]) >= 3
    is_open = any(f == 0 for f in frets) and not is_barre
    barre = (
        BarreSpec(
            fret=barre_tuple[0],
            from_string=barre_tuple[1],
            to_string=barre_tuple[2],
        )
        if barre_tuple
        else None
    )
    return ChordVoicing(
        symbol=symbol,
        frets=frets,
        fingers=fingers,
        barre=barre,
        base_fret=base_fret,
        bass_string=bass_string,
        is_open=is_open,
        is_barre=is_barre,
        difficulty=difficulty,
    )


def _build_dynamic_barre(symbol: str) -> ChordVoicing:
    """Fallback CAGED E-shape / A-shape barre voicing generator for any chord."""
    parsed = parse_chord(symbol)
    if parsed.root == "N":
        return ChordVoicing(
            symbol="N",
            frets=[-1, -1, -1, -1, -1, -1],
            fingers=[0, 0, 0, 0, 0, 0],
            bass_string=6,
            is_open=True,
            is_barre=False,
            difficulty=0.0,
        )

    # Choose E-shape (root on 6th string E=4) or A-shape (root on 5th string A=9)
    # whichever lands closer to low frets (1..7)
    e_fret = (parsed.root_pc - 4) % 12
    a_fret = (parsed.root_pc - 9) % 12
    is_minor = parsed.quality in {"m", "m7", "m6", "madd9", "dim", "dim7"}
    is_7 = "7" in parsed.quality and "maj7" not in parsed.quality

    if e_fret == 0:
        e_fret = 12
    if a_fret == 0:
        a_fret = 12

    if e_fret <= a_fret:
        f = e_fret
        if is_minor:
            offsets = [0, 2, 2 if not is_7 else 0, 0, 0, 0]
        else:
            offsets = [0, 2, 2 if not is_7 else 0, 1, 0, 0]
        frets = [f + o for o in offsets]
        fingers = [1, 3, 4 if offsets[2] > 0 else 1, 2 if offsets[3] > 0 else 1, 1, 1]
        return _make_voicing(symbol, frets, fingers, (f, 6, 1), 6, 5.8 + 0.1 * f)
    else:
        f = a_fret
        if is_minor:
            offsets = [-1, 0, 2, 2 if not is_7 else 0, 1, 0]
        else:
            offsets = [-1, 0, 2, 2 if not is_7 else 0, 2, 0]
        frets = [-1 if o == -1 else f + o for o in offsets]
        fingers = [0, 1, 3, 4 if offsets[3] > 0 else 1, 2 if is_minor else 3, 1]
        return _make_voicing(symbol, frets, fingers, (f, 5, 1), 5, 6.0 + 0.1 * f)


def get_voicing(symbol: str) -> ChordVoicing:
    """Look up a curated voicing, falling back cleanly to base chord or dynamic barre."""
    if symbol in _CURATED_VOICINGS:
        return _make_voicing(symbol, *_CURATED_VOICINGS[symbol])

    parsed = parse_chord(symbol)
    if parsed.symbol in _CURATED_VOICINGS:
        return _make_voicing(symbol, *_CURATED_VOICINGS[parsed.symbol])

    # If slash chord not curated, try adjusting bass string on base chord or fallback
    base = f"{parsed.root}{parsed.quality}"
    if base in _CURATED_VOICINGS:
        v = _make_voicing(symbol, *_CURATED_VOICINGS[base])
        return v

    # Fallback to triad if extension not curated
    triad = f"{parsed.root}m" if parsed.quality.startswith("m") and parsed.quality != "maj7" else parsed.root
    if triad in _CURATED_VOICINGS:
        return _make_voicing(symbol, *_CURATED_VOICINGS[triad])

    return _build_dynamic_barre(symbol)


def get_voicing_options(symbol: str) -> List[ChordVoicing]:
    """Return primary + curated alternate voicings for interactive fingering switching."""
    primary = get_voicing(symbol)
    options: List[ChordVoicing] = [primary]
    seen_frets = {tuple(primary.frets)}

    for alt in _ALTERNATE_VOICINGS.get(symbol, []):
        v = _make_voicing(symbol, *alt)
        key = tuple(v.frets)
        if key not in seen_frets:
            seen_frets.add(key)
            options.append(v)

    # Also offer dynamic barre option for open chords if not already present
    if primary.is_open and symbol != "N" and "/" not in symbol:
        dyn = _build_dynamic_barre(symbol)
        if tuple(dyn.frets) not in seen_frets and dyn.base_fret <= 8:
            seen_frets.add(tuple(dyn.frets))
            options.append(dyn)

    return options


def voicing_transition_cost(v1: ChordVoicing, v2: ChordVoicing) -> float:
    """Biomechanical hand transition cost between consecutive chord voicings."""
    if v1.symbol == v2.symbol or v1.symbol == "N" or v2.symbol == "N":
        return 0.0

    pos1 = [f for f in v1.frets if f > 0]
    pos2 = [f for f in v2.frets if f > 0]
    c1 = sum(pos1) / len(pos1) if pos1 else 0.0
    c2 = sum(pos2) / len(pos2) if pos2 else 0.0
    centroid_shift = abs(c1 - c2)

    # Shared anchor notes (e.g., C -> Am shares 2 notes, G -> Em7 shares 2 notes)
    shared_fretted = sum(
        1 for f1, f2 in zip(v1.frets, v2.frets) if f1 > 0 and f1 == f2
    )
    anchor_bonus = 0.45 * shared_fretted

    barre_penalty = 0.0
    if v1.is_barre and v2.is_barre and centroid_shift > 0.5:
        barre_penalty = 1.4
    elif v2.is_barre and not v1.is_barre:
        barre_penalty = 1.1

    open_bonus = 0.4 if (v1.is_open and v2.is_open) else 0.0
    return max(0.2, 0.9 * centroid_shift + barre_penalty - anchor_bonus - open_bonus)


def voicing_note_midi(voicing: ChordVoicing, string_num: int, capo: int = 0) -> Optional[int]:
    """Return absolute MIDI pitch for a 1-indexed string (1=high E, 6=low E) in this voicing."""
    idx = 6 - string_num
    fret = voicing.frets[idx]
    if fret < 0:
        return None
    return STANDARD_TUNING_MIDI[idx] + capo + fret


def select_best_voicing_for_notes(
    symbol: str,
    target_midis: Sequence[int],
    capo: int = 0,
) -> ChordVoicing:
    """Choose the curated/alternate guitar voicing whose sounding MIDI pitches best match
    the actual Basic Pitch notes recorded on the guitar stem (e.g., mid-neck C-shape Eb
    or 4th-fret shell Abmaj7 in R&B/Neo-Soul!).
    """
    options = get_voicing_options(symbol)
    if not options or not target_midis:
        return options[0] if options else get_voicing(symbol)

    target_set = set(target_midis)
    min_t = min(target_midis)
    mean_t = sum(target_midis) / len(target_midis)

    best_v = options[0]
    best_score = -1e9
    for v in options:
        v_midis = [
            STANDARD_TUNING_MIDI[idx] + capo + f
            for idx, f in enumerate(v.frets)
            if f >= 0
        ]
        if not v_midis:
            continue
        v_set = set(v_midis)
        exact_hits = len(target_set & v_set)
        # Also reward notes reachable within ±2 frets of this voicing's box (e.g., hammer-on fills!)
        fretted = [f for f in v.frets if f > 0]
        lo_f = max(0, (min(fretted) - 1) if fretted else 0)
        hi_f = min(12, (max(fretted) + 2) if fretted else 4)
        reachable = 0
        for m in target_set:
            if any(
                lo_f <= (m - (STANDARD_TUNING_MIDI[i] + capo)) <= hi_f
                for i in range(6)
            ):
                reachable += 1

        # Exact bass pitch match is hugely informative for authentic fretboard position!
        bass_midi = voicing_note_midi(v, v.bass_string, capo)
        bass_bonus = 2.6 if (bass_midi is not None and bass_midi == min_t) else 0.0
        reg_dist = abs((sum(v_midis) / len(v_midis)) - mean_t)
        score = exact_hits * 2.2 + reachable * 0.9 + bass_bonus - 0.12 * reg_dist - 0.08 * v.difficulty
        if score > best_score:
            best_score = score
            best_v = v
    return best_v
