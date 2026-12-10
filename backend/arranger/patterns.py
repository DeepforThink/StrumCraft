from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.arranger.voicings import get_voicing
from backend.schema import (
    ChordSpan,
    ChordVoicing,
    DifficultyLevel,
    EventType,
    SectionType,
    StringFret,
    TabEvent,
)


@dataclass(frozen=True)
class PatternStep:
    """One rhythmic hit inside a measure pattern.
    string_spec:
      - list of string selectors: 'T' (chord bass string), '1'..'6', or 'ALL'/'LOW'/'HIGH' for strums
    """

    beat_offset: float
    duration_beats: float
    event_type: EventType
    targets: Tuple[str, ...]
    accent: float = 0.75


@dataclass(frozen=True)
class AccompanimentPattern:
    pattern_id: str
    name_zh: str
    notation_hint: str
    beats_per_measure: int
    style: str  # "arpeggio" | "strum" | "hold" | "rest"
    energy_min: float
    energy_max: float
    difficulty: DifficultyLevel
    steps: Tuple[PatternStep, ...]


PATTERNS: Dict[str, AccompanimentPattern] = {
    # === 4/4 Arpeggio Patterns ===
    "arp_44_folk_1": AccompanimentPattern(
        pattern_id="arp_44_folk_1",
        name_zh="民谣分解 T-3-2-3-1-3-2-3",
        notation_hint="T 3 2 3 1 3 2 3",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.15,
        energy_max=0.62,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(1.0, 0.5, "pluck", ("2",), 0.72),
            PatternStep(1.5, 0.5, "pluck", ("3",), 0.62),
            PatternStep(2.0, 0.5, "pluck", ("1",), 0.80),
            PatternStep(2.5, 0.5, "pluck", ("3",), 0.62),
            PatternStep(3.0, 0.5, "pluck", ("2",), 0.70),
            PatternStep(3.5, 0.5, "pluck", ("3",), 0.60),
        ),
    ),
    "arp_44_ballad_gentle": AccompanimentPattern(
        pattern_id="arp_44_ballad_gentle",
        name_zh="抒情慢分解 T-3-2-1-2-3",
        notation_hint="T 3 2 (1) 2 3",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.05,
        energy_max=0.45,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.88),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.62),
            PatternStep(1.0, 1.0, "pluck", ("2",), 0.72),
            PatternStep(2.0, 1.0, "pluck", ("1",), 0.78),
            PatternStep(3.0, 0.5, "pluck", ("2",), 0.66),
            PatternStep(3.5, 0.5, "pluck", ("3",), 0.60),
        ),
    ),
    "arp_44_pop_pinch": AccompanimentPattern(
        pattern_id="arp_44_pop_pinch",
        name_zh="流行抓弦分解 T-3-(12)-3",
        notation_hint="T 3 (12) 3 T 3 (12) 3",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.30,
        energy_max=0.68,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.92),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(1.0, 0.5, "pluck", ("1", "2"), 0.82),
            PatternStep(1.5, 0.5, "pluck", ("3",), 0.62),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.85),
            PatternStep(2.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(3.0, 0.5, "pluck", ("1", "2"), 0.80),
            PatternStep(3.5, 0.5, "pluck", ("3",), 0.60),
        ),
    ),
    "arp_44_dual_chord": AccompanimentPattern(
        pattern_id="arp_44_dual_chord",
        name_zh="双和弦分解 T-3-2-1 | T-3-2-1",
        notation_hint="T 3 2 1 | T 3 2 1",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.10,
        energy_max=0.65,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(1.0, 0.5, "pluck", ("2",), 0.72),
            PatternStep(1.5, 0.5, "pluck", ("1",), 0.76),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(2.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(3.0, 0.5, "pluck", ("2",), 0.72),
            PatternStep(3.5, 0.5, "pluck", ("1",), 0.76),
        ),
    ),
    # === 4/4 Strum Patterns ===
    "strum_44_folk": AccompanimentPattern(
        pattern_id="strum_44_folk",
        name_zh="经典民谣扫弦 ↓ ↓↑ ↑↓↑",
        notation_hint="↓  ↓↑  ↑↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.52,
        energy_max=0.88,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.95),
            PatternStep(1.0, 0.5, "strum_down", ("HIGH",), 0.78),
            PatternStep(1.5, 1.0, "strum_up", ("HIGH",), 0.70),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.72),
            PatternStep(3.0, 0.5, "strum_down", ("ALL",), 0.85),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.68),
        ),
    ),
    "strum_44_pop_mute": AccompanimentPattern(
        pattern_id="strum_44_pop_mute",
        name_zh="流行切音扫弦 ↓ ×↑ ↑×↓↑",
        notation_hint="↓ ×↑ ↑×↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.58,
        energy_max=0.95,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.95),
            PatternStep(1.0, 0.5, "mute", ("HIGH",), 0.82),
            PatternStep(1.5, 1.0, "strum_up", ("HIGH",), 0.70),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.72),
            PatternStep(3.0, 0.5, "mute", ("HIGH",), 0.85),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.68),
        ),
    ),
    "strum_44_drive": AccompanimentPattern(
        pattern_id="strum_44_drive",
        name_zh="高潮推进扫弦 ↓↑↓↑↓↑↓↑",
        notation_hint="↓↑↓↑ ↓↑↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.78,
        energy_max=1.00,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "strum_down", ("ALL",), 0.95),
            PatternStep(0.5, 0.5, "strum_up", ("HIGH",), 0.65),
            PatternStep(1.0, 0.5, "strum_down", ("ALL",), 0.86),
            PatternStep(1.5, 0.5, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 0.5, "strum_down", ("ALL",), 0.92),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.65),
            PatternStep(3.0, 0.5, "strum_down", ("ALL",), 0.88),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.72),
        ),
    ),
    "strum_44_dual_chord": AccompanimentPattern(
        pattern_id="strum_44_dual_chord",
        name_zh="双和弦扫弦 ↓ ↓↑ | ↓ ↓↑",
        notation_hint="↓ ↓↑ | ↓ ↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.52,
        energy_max=0.95,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.92),
            PatternStep(1.0, 0.5, "strum_down", ("HIGH",), 0.78),
            PatternStep(1.5, 0.5, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 1.0, "strum_down", ("ALL",), 0.92),
            PatternStep(3.0, 0.5, "strum_down", ("HIGH",), 0.78),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.68),
        ),
    ),
    # === 4/4 16th-Note Pop & R&B Acoustic Strumming Patterns (for 65–100 BPM!) ===
    "strum_44_16th_pop": AccompanimentPattern(
        pattern_id="strum_44_16th_pop",
        name_zh="16分流行扫弦 ↓ · ↓↑ · ↓↑↓↑ ↓↑",
        notation_hint="↓ ↓↑ ↑↓↑ ↓↑↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.45,
        energy_max=0.92,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.75, "strum_down", ("ALL",), 0.94),
            PatternStep(0.75, 0.25, "strum_up", ("HIGH",), 0.66),
            PatternStep(1.0, 0.5, "strum_down", ("ALL",), 0.84),
            PatternStep(1.5, 0.25, "strum_down", ("HIGH",), 0.72),
            PatternStep(1.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 0.5, "strum_down", ("ALL",), 0.90),
            PatternStep(2.5, 0.25, "strum_down", ("HIGH",), 0.74),
            PatternStep(2.75, 0.25, "strum_up", ("HIGH",), 0.70),
            PatternStep(3.0, 0.25, "strum_down", ("ALL",), 0.86),
            PatternStep(3.25, 0.25, "strum_up", ("HIGH",), 0.66),
            PatternStep(3.5, 0.25, "strum_down", ("HIGH",), 0.78),
            PatternStep(3.75, 0.25, "strum_up", ("HIGH",), 0.72),
        ),
    ),
    # === Genre-Specific Classic Acoustic Patterns (Bossa / Swing / Travis / Offbeat) ===
    "strum_44_bossa": AccompanimentPattern(
        pattern_id="strum_44_bossa",
        name_zh="Bossa Nova 拉丁切分律动",
        notation_hint="T + 切分和弦 (拉丁爵士)",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.35,
        energy_max=0.75,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T", "3", "2", "1"), 0.92),
            PatternStep(0.5, 0.5, "pluck", ("3", "2", "1"), 0.72),
            PatternStep(1.0, 0.5, "pluck", ("T",), 0.80),
            PatternStep(1.5, 0.5, "pluck", ("3", "2", "1"), 0.84),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.85),
            PatternStep(2.5, 0.5, "pluck", ("3", "2", "1"), 0.76),
            PatternStep(3.0, 0.5, "pluck", ("T", "3", "2", "1"), 0.88),
            PatternStep(3.5, 0.5, "pluck", ("3", "2"), 0.68),
        ),
    ),
    "strum_44_swing": AccompanimentPattern(
        pattern_id="strum_44_swing",
        name_zh="爵士摇摆伴奏 (Swing Comping)",
        notation_hint="↓ · ↓↑ · ↓ · ×↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.40,
        energy_max=0.80,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.92),
            PatternStep(1.0, 0.66, "strum_down", ("HIGH",), 0.78),
            PatternStep(1.66, 0.34, "strum_up", ("HIGH",), 0.70),
            PatternStep(2.0, 1.0, "strum_down", ("ALL",), 0.86),
            PatternStep(3.0, 0.66, "mute", ("HIGH",), 0.82),
            PatternStep(3.66, 0.34, "strum_up", ("HIGH",), 0.72),
        ),
    ),
    "arp_44_travis": AccompanimentPattern(
        pattern_id="arp_44_travis",
        name_zh="Travis Picking 交替低音指弹",
        notation_hint="T+1 4 2 T 3 4 1",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.30,
        energy_max=0.72,
        difficulty="advanced",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T", "1"), 0.94),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.66),
            PatternStep(1.0, 0.5, "pluck", ("4",), 0.82),
            PatternStep(1.5, 0.5, "pluck", ("2",), 0.72),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.88),
            PatternStep(2.5, 0.5, "pluck", ("1",), 0.76),
            PatternStep(3.0, 0.5, "pluck", ("4",), 0.80),
            PatternStep(3.5, 0.5, "pluck", ("2",), 0.70),
        ),
    ),
    "strum_44_offbeat_skank": AccompanimentPattern(
        pattern_id="strum_44_offbeat_skank",
        name_zh="轻快反拍切音 (Offbeat Groove)",
        notation_hint="T × ↑ × T × ↑ ×",
        beats_per_measure=4,
        style="strum",
        energy_min=0.45,
        energy_max=0.88,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(0.5, 0.5, "strum_up", ("HIGH",), 0.84),
            PatternStep(1.0, 0.5, "mute", ("HIGH",), 0.86),
            PatternStep(1.5, 0.5, "strum_up", ("HIGH",), 0.82),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.88),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.84),
            PatternStep(3.0, 0.5, "mute", ("HIGH",), 0.86),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.80),
        ),
    ),
    "strum_44_16th_rnb_mute": AccompanimentPattern(
        pattern_id="strum_44_16th_rnb_mute",
        name_zh="16分R&B切音扫弦 ↓ · ×↑ · ↑↓↑ ×↑↓↑",
        notation_hint="↓ ↑ × ↑ ↓ ↑ × ↑↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.45,
        energy_max=0.95,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.75, "strum_down", ("ALL",), 0.95),
            PatternStep(0.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(1.0, 0.5, "mute", ("HIGH",), 0.86),
            PatternStep(1.5, 0.25, "strum_down", ("HIGH",), 0.72),
            PatternStep(1.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 0.5, "strum_down", ("ALL",), 0.90),
            PatternStep(2.5, 0.25, "strum_down", ("HIGH",), 0.74),
            PatternStep(2.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(3.0, 0.25, "mute", ("HIGH",), 0.86),
            PatternStep(3.25, 0.25, "strum_up", ("HIGH",), 0.66),
            PatternStep(3.5, 0.25, "strum_down", ("HIGH",), 0.78),
            PatternStep(3.75, 0.25, "strum_up", ("HIGH",), 0.70),
        ),
    ),
    "strum_44_16th_drive": AccompanimentPattern(
        pattern_id="strum_44_16th_drive",
        name_zh="16分密集扫弦 ↓↑↓↑ ↓↑↓↑",
        notation_hint="↓ ↓↑↓↑ ↓ ↓↑↓↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.60,
        energy_max=1.00,
        difficulty="advanced",
        steps=(
            PatternStep(0.0, 0.5, "strum_down", ("ALL",), 0.95),
            PatternStep(0.5, 0.25, "strum_down", ("HIGH",), 0.74),
            PatternStep(0.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(1.0, 0.25, "strum_down", ("ALL",), 0.86),
            PatternStep(1.25, 0.25, "strum_up", ("HIGH",), 0.66),
            PatternStep(1.5, 0.25, "strum_down", ("HIGH",), 0.76),
            PatternStep(1.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 0.5, "strum_down", ("ALL",), 0.92),
            PatternStep(2.5, 0.25, "strum_down", ("HIGH",), 0.74),
            PatternStep(2.75, 0.25, "strum_up", ("HIGH",), 0.68),
            PatternStep(3.0, 0.25, "strum_down", ("ALL",), 0.88),
            PatternStep(3.25, 0.25, "strum_up", ("HIGH",), 0.66),
            PatternStep(3.5, 0.25, "strum_down", ("HIGH",), 0.78),
            PatternStep(3.75, 0.25, "strum_up", ("HIGH",), 0.72),
        ),
    ),
    # === Genre-Specific Classic Acoustic Patterns (Bossa / Swing / Travis / Offbeat) ===
    "strum_44_bossa": AccompanimentPattern(
        pattern_id="strum_44_bossa",
        name_zh="Bossa Nova 拉丁切分律动",
        notation_hint="T + 切分和弦 (拉丁爵士)",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.35,
        energy_max=0.75,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T", "3", "2", "1"), 0.92),
            PatternStep(0.5, 0.5, "pluck", ("3", "2", "1"), 0.72),
            PatternStep(1.0, 0.5, "pluck", ("T",), 0.80),
            PatternStep(1.5, 0.5, "pluck", ("3", "2", "1"), 0.84),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.85),
            PatternStep(2.5, 0.5, "pluck", ("3", "2", "1"), 0.76),
            PatternStep(3.0, 0.5, "pluck", ("T", "3", "2", "1"), 0.88),
            PatternStep(3.5, 0.5, "pluck", ("3", "2"), 0.68),
        ),
    ),
    "strum_44_swing": AccompanimentPattern(
        pattern_id="strum_44_swing",
        name_zh="爵士摇摆伴奏 (Swing Comping)",
        notation_hint="↓ · ↓↑ · ↓ · ×↑",
        beats_per_measure=4,
        style="strum",
        energy_min=0.40,
        energy_max=0.80,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.92),
            PatternStep(1.0, 0.66, "strum_down", ("HIGH",), 0.78),
            PatternStep(1.66, 0.34, "strum_up", ("HIGH",), 0.70),
            PatternStep(2.0, 1.0, "strum_down", ("ALL",), 0.86),
            PatternStep(3.0, 0.66, "mute", ("HIGH",), 0.82),
            PatternStep(3.66, 0.34, "strum_up", ("HIGH",), 0.72),
        ),
    ),
    "arp_44_travis": AccompanimentPattern(
        pattern_id="arp_44_travis",
        name_zh="Travis Picking 交替低音指弹",
        notation_hint="T+1 4 2 T 3 4 1",
        beats_per_measure=4,
        style="arpeggio",
        energy_min=0.30,
        energy_max=0.72,
        difficulty="advanced",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T", "1"), 0.94),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.66),
            PatternStep(1.0, 0.5, "pluck", ("4",), 0.82),
            PatternStep(1.5, 0.5, "pluck", ("2",), 0.72),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.88),
            PatternStep(2.5, 0.5, "pluck", ("1",), 0.76),
            PatternStep(3.0, 0.5, "pluck", ("4",), 0.80),
            PatternStep(3.5, 0.5, "pluck", ("2",), 0.70),
        ),
    ),
    "strum_44_offbeat_skank": AccompanimentPattern(
        pattern_id="strum_44_offbeat_skank",
        name_zh="轻快反拍切音 (Offbeat Groove)",
        notation_hint="T × ↑ × T × ↑ ×",
        beats_per_measure=4,
        style="strum",
        energy_min=0.45,
        energy_max=0.88,
        difficulty="standard",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(0.5, 0.5, "strum_up", ("HIGH",), 0.84),
            PatternStep(1.0, 0.5, "mute", ("HIGH",), 0.86),
            PatternStep(1.5, 0.5, "strum_up", ("HIGH",), 0.82),
            PatternStep(2.0, 0.5, "pluck", ("T",), 0.88),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.84),
            PatternStep(3.0, 0.5, "mute", ("HIGH",), 0.86),
            PatternStep(3.5, 0.5, "strum_up", ("HIGH",), 0.80),
        ),
    ),
    # === Hold & Rest ===
    "hold_44_whole": AccompanimentPattern(
        pattern_id="hold_44_whole",
        name_zh="柱式琶音长音 (留白)",
        notation_hint="↕ (4拍延音)",
        beats_per_measure=4,
        style="hold",
        energy_min=0.0,
        energy_max=0.25,
        difficulty="beginner",
        steps=(PatternStep(0.0, 4.0, "arpeggio", ("ALL",), 0.85),),
    ),
    "rest_44": AccompanimentPattern(
        pattern_id="rest_44",
        name_zh="休止留白",
        notation_hint="—",
        beats_per_measure=4,
        style="rest",
        energy_min=0.0,
        energy_max=0.05,
        difficulty="beginner",
        steps=(PatternStep(0.0, 4.0, "rest", (), 0.0),),
    ),
    # === 3/4 Patterns ===
    "arp_34_waltz": AccompanimentPattern(
        pattern_id="arp_34_waltz",
        name_zh="三拍分解 T-3-2-1-2-3",
        notation_hint="T 3 2 1 2 3",
        beats_per_measure=3,
        style="arpeggio",
        energy_min=0.10,
        energy_max=0.60,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 0.5, "pluck", ("T",), 0.90),
            PatternStep(0.5, 0.5, "pluck", ("3",), 0.65),
            PatternStep(1.0, 0.5, "pluck", ("2",), 0.74),
            PatternStep(1.5, 0.5, "pluck", ("1",), 0.76),
            PatternStep(2.0, 0.5, "pluck", ("2",), 0.70),
            PatternStep(2.5, 0.5, "pluck", ("3",), 0.62),
        ),
    ),
    "strum_34_folk": AccompanimentPattern(
        pattern_id="strum_34_folk",
        name_zh="三拍民谣扫弦 ↓ ↓↑ ↓↑",
        notation_hint="↓  ↓↑  ↓↑",
        beats_per_measure=3,
        style="strum",
        energy_min=0.50,
        energy_max=1.00,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 1.0, "strum_down", ("ALL",), 0.92),
            PatternStep(1.0, 0.5, "strum_down", ("HIGH",), 0.78),
            PatternStep(1.5, 0.5, "strum_up", ("HIGH",), 0.68),
            PatternStep(2.0, 0.5, "strum_down", ("HIGH",), 0.76),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.65),
        ),
    ),
    "hold_34_whole": AccompanimentPattern(
        pattern_id="hold_34_whole",
        name_zh="三拍柱式长音",
        notation_hint="↕ (3拍延音)",
        beats_per_measure=3,
        style="hold",
        energy_min=0.0,
        energy_max=0.25,
        difficulty="beginner",
        steps=(PatternStep(0.0, 3.0, "arpeggio", ("ALL",), 0.85),),
    ),
    # === 6/8 Compound Meter Patterns (Folk Ballad / Blues Sway) ===
    "arp_68_ballad": AccompanimentPattern(
        pattern_id="arp_68_ballad",
        name_zh="6/8 复合拍抒情分解 T-3-2-1-2-3",
        notation_hint="T 3 2 · 1 2 3",
        beats_per_measure=6,
        style="arpeggio",
        energy_min=0.10,
        energy_max=0.65,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 1.0, "pluck", ("T",), 0.95),
            PatternStep(1.0, 1.0, "pluck", ("3",), 0.68),
            PatternStep(2.0, 1.0, "pluck", ("2",), 0.72),
            PatternStep(3.0, 1.0, "pluck", ("1",), 0.88),
            PatternStep(4.0, 1.0, "pluck", ("2",), 0.70),
            PatternStep(5.0, 1.0, "pluck", ("3",), 0.66),
        ),
    ),
    "strum_68_folk": AccompanimentPattern(
        pattern_id="strum_68_folk",
        name_zh="6/8 民谣摇摆扫弦 ↓ · ↓↑ ↓ · ↓↑",
        notation_hint="↓  ↓↑  ↓  ↓↑",
        beats_per_measure=6,
        style="strum",
        energy_min=0.50,
        energy_max=1.00,
        difficulty="beginner",
        steps=(
            PatternStep(0.0, 1.5, "strum_down", ("ALL",), 0.95),
            PatternStep(2.0, 0.5, "strum_down", ("HIGH",), 0.76),
            PatternStep(2.5, 0.5, "strum_up", ("HIGH",), 0.68),
            PatternStep(3.0, 1.5, "strum_down", ("ALL",), 0.88),
            PatternStep(5.0, 0.5, "strum_down", ("HIGH",), 0.74),
            PatternStep(5.5, 0.5, "strum_up", ("HIGH",), 0.66),
        ),
    ),
    "hold_68_whole": AccompanimentPattern(
        pattern_id="hold_68_whole",
        name_zh="6/8 拍长延音",
        notation_hint="↕ (6拍延音)",
        beats_per_measure=6,
        style="hold",
        energy_min=0.0,
        energy_max=0.25,
        difficulty="beginner",
        steps=(PatternStep(0.0, 6.0, "arpeggio", ("ALL",), 0.85),),
    ),
}


def list_patterns(beats_per_measure: Optional[int] = None) -> List[Dict[str, str]]:
    out = []
    for p in PATTERNS.values():
        if beats_per_measure is not None and p.beats_per_measure != beats_per_measure:
            continue
        out.append(
            {
                "pattern_id": p.pattern_id,
                "name_zh": p.name_zh,
                "notation_hint": p.notation_hint,
                "style": p.style,
                "beats_per_measure": str(p.beats_per_measure),
                "difficulty": p.difficulty,
            }
        )
    return out


def _resolve_active_chord(chords: Sequence[ChordSpan], beat: float) -> Optional[ChordSpan]:
    if not chords:
        return None
    active = chords[0]
    for c in chords:
        if c.beat_offset <= beat + 1e-4:
            active = c
        else:
            break
    return active


def _resolve_step_notes(voicing: ChordVoicing, targets: Tuple[str, ...]) -> List[StringFret]:
    """Map symbolic targets ('T', '1', '2', '3', 'ALL', 'HIGH') onto playable strings of `voicing`."""
    if voicing.symbol == "N":
        return []

    def fret_of(string_num: int) -> int:
        return voicing.frets[6 - string_num]

    playable_strings = [s for s in (6, 5, 4, 3, 2, 1) if fret_of(s) >= 0]
    if not playable_strings:
        return []

    notes: List[StringFret] = []
    seen = set()
    for t in targets:
        if t == "ALL":
            for s in playable_strings:
                if s not in seen:
                    notes.append(StringFret(string=s, fret=fret_of(s)))
                    seen.add(s)
        elif t == "HIGH":
            high_strs = [s for s in (4, 3, 2, 1) if fret_of(s) >= 0]
            if not high_strs:
                high_strs = playable_strings[-3:]
            for s in high_strs:
                if s not in seen:
                    notes.append(StringFret(string=s, fret=fret_of(s)))
                    seen.add(s)
        elif t == "T":
            # Use voicing's canonical bass string; fallback to lowest playable string
            s = voicing.bass_string if fret_of(voicing.bass_string) >= 0 else playable_strings[0]
            if s not in seen:
                notes.append(StringFret(string=s, fret=fret_of(s)))
                seen.add(s)
        elif t in {"1", "2", "3", "4", "5", "6"}:
            s = int(t)
            if fret_of(s) >= 0:
                chosen = s
            else:
                # Nearest playable string
                chosen = min(playable_strings, key=lambda ps: abs(ps - s))
            if chosen not in seen:
                notes.append(StringFret(string=chosen, fret=fret_of(chosen)))
                seen.add(chosen)
    return notes


def realize_steps_events(
    steps: Sequence[PatternStep],
    play_chords: Sequence[ChordSpan],
    let_ring: bool = False,
    voicing_overrides: Optional[Dict[str, ChordVoicing]] = None,
) -> List[TabEvent]:
    """Turn arbitrary PatternSteps + chord spans into concrete 6-string TabEvents."""
    events: List[TabEvent] = []
    for step in steps:
        if step.event_type == "rest":
            events.append(
                TabEvent(
                    beat_offset=step.beat_offset,
                    duration_beats=step.duration_beats,
                    event_type="rest",
                    notes=[],
                    accent=0.0,
                )
            )
            continue

        span = _resolve_active_chord(play_chords, step.beat_offset)
        if not span or span.symbol == "N":
            continue
        voicing = (
            voicing_overrides[span.symbol]
            if (voicing_overrides and span.symbol in voicing_overrides)
            else get_voicing(span.symbol)
        )
        notes = _resolve_step_notes(voicing, step.targets)
        if not notes:
            continue
        events.append(
            TabEvent(
                beat_offset=step.beat_offset,
                duration_beats=step.duration_beats,
                event_type=step.event_type,
                notes=notes,
                accent=step.accent,
                technique="let_ring" if let_ring else None,
            )
        )
    return events


def realize_pattern_events(
    pattern_id: str,
    play_chords: Sequence[ChordSpan],
    voicing_overrides: Optional[Dict[str, ChordVoicing]] = None,
) -> List[TabEvent]:
    """Turn a pattern + chord spans into concrete 6-string TabEvents."""
    pattern = PATTERNS.get(pattern_id, PATTERNS["arp_44_folk_1"])
    return realize_steps_events(
        pattern.steps,
        play_chords,
        let_ring=pattern.style in {"arpeggio", "hold"},
        voicing_overrides=voicing_overrides,
    )
