from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Set, Tuple

from backend.schema import DifficultyLevel

# Standard guitar tuning MIDI numbers: string 6 (low E) -> string 1 (high E)
STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64]

SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

NOTE_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

# Keys where flat spelling is standard (F, Bb, Eb, Ab, Db, Gb, Dm, Gm, Cm, Fm, Bbm)
FLAT_KEYS = {
    "F", "Bb", "Eb", "Ab", "Db", "Gb",
    "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm",
}

QUALITY_INTERVALS = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "sus4": (0, 5, 7),
    "sus2": (0, 2, 7),
    "add9": (0, 4, 7, 2),
    "madd9": (0, 3, 7, 2),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
    "aug": (0, 4, 8),
    "5": (0, 7),
}

# Idiomatic acoustic guitar slash chords kept in standard mode
IDIOMATIC_SLASH_CHORDS = {
    "C/G", "C/B", "C/E",
    "G/B", "G/F#", "G/D",
    "D/F#", "D/A", "D/C#",
    "Am/G", "Am/E", "Am/F#",
    "Em/G", "Em/B", "Em/D",
    "Dm/C", "Dm/F", "Dm/A",
    "F/C", "F/E", "F/A",
    "A/C#", "A/E", "E/G#",
}

_CHORD_RE = re.compile(
    r"^([A-G][#b]?)(maj7|madd9|add9|sus4|sus2|dim7|dim|aug|m7|m6|m|7|6|5)?(?:/([A-G][#b]?))?$"
)


@dataclass(frozen=True)
class ParsedChord:
    root: str
    root_pc: int
    quality: str
    bass: Optional[str] = None
    bass_pc: Optional[int] = None

    @property
    def symbol(self) -> str:
        base = f"{self.root}{self.quality}"
        if self.bass and self.bass_pc != self.root_pc:
            return f"{base}/{self.bass}"
        return base


def pc_to_note(pc: int, prefer_flats: bool = False) -> str:
    idx = pc % 12
    return FLAT_NAMES[idx] if prefer_flats else SHARP_NAMES[idx]


def key_prefers_flats(key_name: str) -> bool:
    return key_name in FLAT_KEYS


def parse_chord(symbol: str) -> ParsedChord:
    """Parse a chord symbol like 'D/F#', 'Am7', 'Bb', 'N' into structured form."""
    s = symbol.strip()
    if not s or s.upper() in {"N", "NC", "NONE", "-"}:
        return ParsedChord(root="N", root_pc=-1, quality="")

    # Normalize common aliases
    s = s.replace(":min", "m").replace(":maj", "").replace("min", "m")
    s = s.replace("Maj7", "maj7").replace("M7", "maj7")

    m = _CHORD_RE.match(s)
    if not m:
        # Fallback: extract root and minor indicator
        root_m = re.match(r"^([A-G][#b]?)", s)
        if not root_m:
            return ParsedChord(root="N", root_pc=-1, quality="")
        root = root_m.group(1)
        rest = s[len(root):]
        quality = "m" if rest.startswith("m") and not rest.startswith("maj") else ""
        return ParsedChord(root=root, root_pc=NOTE_TO_PC[root], quality=quality)

    root, quality, bass = m.group(1), m.group(2) or "", m.group(3)
    root_pc = NOTE_TO_PC[root]
    bass_pc = NOTE_TO_PC[bass] if bass else None
    if bass_pc == root_pc:
        bass = None
        bass_pc = None
    return ParsedChord(
        root=root,
        root_pc=root_pc,
        quality=quality,
        bass=bass,
        bass_pc=bass_pc,
    )


def transpose_key(key_name: str, semitones: int) -> str:
    """Transpose a key signature like 'Bb' or 'Gm' by `semitones`."""
    is_minor = key_name.endswith("m")
    root = key_name[:-1] if is_minor else key_name
    if root not in NOTE_TO_PC:
        return key_name
    new_pc = (NOTE_TO_PC[root] + semitones) % 12
    # Choose canonical guitar-friendly spelling
    if is_minor:
        # Prefer Em, Am, Dm, Bm, F#m, C#m, Gm, Cm, Fm, Bbm
        sharp_name = f"{SHARP_NAMES[new_pc]}m"
        flat_name = f"{FLAT_NAMES[new_pc]}m"
        if flat_name in {"Dm", "Gm", "Cm", "Fm", "Bbm"}:
            return flat_name
        return sharp_name
    else:
        # Prefer C, G, D, A, E, B, F, Bb, Eb, Ab, Db, F#
        flat_name = FLAT_NAMES[new_pc]
        sharp_name = SHARP_NAMES[new_pc]
        if flat_name in {"F", "Bb", "Eb", "Ab", "Db"}:
            return flat_name
        return sharp_name


def transpose_chord(
    symbol: str, semitones: int, target_key: Optional[str] = None
) -> str:
    parsed = parse_chord(symbol)
    if parsed.root == "N":
        return "N"
    prefer_flats = key_prefers_flats(target_key) if target_key else ("b" in symbol)
    new_root_pc = (parsed.root_pc + semitones) % 12
    new_root = pc_to_note(new_root_pc, prefer_flats=prefer_flats)
    # In sharp keys like G/D/A/E/C, use F#/C#/G# instead of Gb/Db/Ab;
    # keep Bb if target key is C/F/Dm/Gm
    if target_key in {"C", "Am"} and new_root_pc == 10:
        new_root = "Bb"
    new_bass = None
    if parsed.bass_pc is not None:
        new_bass_pc = (parsed.bass_pc + semitones) % 12
        new_bass = pc_to_note(new_bass_pc, prefer_flats=prefer_flats)
        if target_key in {"C", "Am"} and new_bass_pc == 10:
            new_bass = "Bb"
        if new_bass_pc == new_root_pc:
            new_bass = None
    out = f"{new_root}{parsed.quality}"
    if new_bass:
        out = f"{out}/{new_bass}"
    return out


def simplify_chord(symbol: str, difficulty: DifficultyLevel) -> str:
    """Adapt chord complexity for beginner / standard / advanced players."""
    parsed = parse_chord(symbol)
    if parsed.root == "N":
        return "N"

    if difficulty == "advanced":
        return parsed.symbol

    if difficulty == "beginner":
        # Strip extensions to core major/minor triad and remove slash bass
        if parsed.quality in {"m", "m7", "m6", "madd9", "dim", "dim7"}:
            base = f"{parsed.root}m"
        else:
            base = parsed.root
        # Replace F and Bm barre chords with beginner-friendly open voicings (Fmaj7, Bm7)
        if base == "F":
            return "Fmaj7"
        if base == "Bm":
            return "Bm7"
        return base

    # Standard difficulty: keep common guitar color chords and idiomatic slash chords
    q = parsed.quality
    if q in {"m6", "madd9"}:
        q = "m7"
    elif q == "6":
        q = ""
    elif q == "dim7":
        q = "dim"
    candidate = f"{parsed.root}{q}"
    if parsed.bass:
        with_slash = f"{candidate}/{parsed.bass}"
        if with_slash in IDIOMATIC_SLASH_CHORDS:
            return with_slash
    return candidate


def chord_pitch_classes(symbol: str) -> Tuple[int, int, Set[int]]:
    """Return (root_pc, bass_pc, pitch_class_set)."""
    parsed = parse_chord(symbol)
    if parsed.root == "N":
        return (-1, -1, set())
    intervals = QUALITY_INTERVALS.get(parsed.quality, (0, 4, 7))
    pcs = {(parsed.root_pc + iv) % 12 for iv in intervals}
    bass_pc = parsed.bass_pc if parsed.bass_pc is not None else parsed.root_pc
    pcs.add(bass_pc)
    return (parsed.root_pc, bass_pc, pcs)


def diatonic_chords_for_key(key_name: str) -> Set[str]:
    """Return the 7 primary diatonic triad symbols for a major or natural minor key."""
    is_minor = key_name.endswith("m")
    root = key_name[:-1] if is_minor else key_name
    if root not in NOTE_TO_PC:
        return set()
    root_pc = NOTE_TO_PC[root]
    prefer_flats = key_prefers_flats(key_name)
    if not is_minor:
        degrees = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (11, "dim")]
    else:
        degrees = [(0, "m"), (2, "dim"), (3, ""), (5, "m"), (7, "m"), (8, ""), (10, "")]
    return {
        f"{pc_to_note((root_pc + iv) % 12, prefer_flats)}{q}" for iv, q in degrees
    }
