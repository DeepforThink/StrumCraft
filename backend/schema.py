from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


DifficultyLevel = Literal["beginner", "standard", "advanced"]
ArrangementStyle = Literal["auto", "faithful", "simple_strum", "pop_arrange", "transcribe", "llm_direct"]
EventType = Literal["pluck", "strum_down", "strum_up", "mute", "arpeggio", "rest"]
SectionType = Literal[
    "intro", "verse", "pre_chorus", "chorus", "interlude", "bridge", "outro"
]


class StringFret(BaseModel):
    """Single note on the guitar fretboard.
    string: 1 = high E (top line on TAB), 6 = low E (bottom line on TAB).
    fret: relative fret above Capo (0 = open string at Capo).
    """

    string: int = Field(..., ge=1, le=6)
    fret: int = Field(..., ge=0, le=24)


class BarreSpec(BaseModel):
    fret: int = Field(..., ge=1, le=20)
    from_string: int = Field(..., ge=1, le=6)
    to_string: int = Field(..., ge=1, le=6)


class ChordVoicing(BaseModel):
    symbol: str
    frets: List[int] = Field(
        ...,
        min_length=6,
        max_length=6,
        description="6th string (low E) to 1st string (high E); -1=muted, 0=open",
    )
    fingers: List[int] = Field(
        default_factory=lambda: [0, 0, 0, 0, 0, 0], min_length=6, max_length=6
    )
    barre: Optional[BarreSpec] = None
    base_fret: int = 1
    bass_string: int = Field(6, ge=4, le=6)
    is_open: bool = True
    is_barre: bool = False
    difficulty: float = Field(1.0, ge=0.0, le=10.0)


class ChordSpan(BaseModel):
    symbol: str
    beat_offset: float = Field(0.0, ge=0.0)
    duration_beats: float = Field(4.0, gt=0.0)
    confidence: float = Field(1.0, ge=0.0, le=1.0)


class TabEvent(BaseModel):
    beat_offset: float = Field(..., ge=0.0)
    duration_beats: float = Field(0.5, gt=0.0)
    event_type: EventType
    notes: List[StringFret] = Field(default_factory=list)
    accent: float = Field(0.75, ge=0.0, le=1.0)
    technique: Optional[str] = None


class LyricToken(BaseModel):
    text: str
    beat_offset: float = Field(..., ge=0.0)
    duration_beats: float = Field(0.5, ge=0.0)


class JianpuNote(BaseModel):
    """Numbered musical notation (简谱) token aligned to a measure beat."""

    beat_offset: float = Field(..., ge=0.0)
    duration_beats: float = Field(0.5, gt=0.0)
    degree: str = Field(..., description="'0'(rest), '1'..'7', or with sharp '#4'")
    octave_shift: int = Field(0, ge=-2, le=2, description="-1=low dot, 0=mid, +1=high dot")
    dotted: bool = False
    is_tie: bool = False


class MeasureSpec(BaseModel):
    index: int = Field(..., ge=0)
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    section: SectionType = "verse"
    section_label_zh: str = "主歌"
    original_chords: List[ChordSpan] = Field(default_factory=list)
    play_chords: List[ChordSpan] = Field(default_factory=list)
    pattern_id: str = "arp_44_folk_1"
    pattern_name: str = "分解 53231323"
    guitar_tone: Optional[str] = None
    energy: float = Field(0.5, ge=0.0, le=1.0)
    groove_density: float = Field(0.5, ge=0.0, le=1.0)
    events: List[TabEvent] = Field(default_factory=list)
    jianpu: List[JianpuNote] = Field(default_factory=list)
    lyrics: List[LyricToken] = Field(default_factory=list)


class CapoCandidate(BaseModel):
    capo: int = Field(..., ge=0, le=9)
    play_key: str
    score: float
    barre_count: int
    open_ratio: float
    avg_transition_cost: float
    unique_chords: List[str] = Field(default_factory=list)
    reason: str = ""


class SongMeta(BaseModel):
    song_id: str
    title: str = "Untitled Song"
    artist: str = "Unknown Artist"
    duration: float = Field(..., gt=0.0)
    bpm: float = Field(..., gt=20.0, lt=300.0)
    time_signature: str = "4/4"
    beats_per_measure: int = 4
    original_key: str = "C"
    play_key: str = "C"
    capo: int = Field(0, ge=0, le=9)
    difficulty: DifficultyLevel = "standard"
    arrangement_style: ArrangementStyle = "auto"
    arrangement_mode: Literal["arrange", "hybrid", "faithful", "transcribe"] = "arrange"
    guitar_presence: float = Field(0.0, ge=0.0, le=1.0)
    guitar_play_style: str = "mixed"
    guitar_tone: Optional[str] = None
    extracted_strum_hint: Optional[str] = None
    separation_engine: str = "hpss_fast"
    audio_url: Optional[str] = None
    stem_urls: Dict[str, str] = Field(default_factory=dict)


class AnalysisDiagnostics(BaseModel):
    total_measures: int
    beat_count: int
    downbeat_shift_applied: int = 0
    chord_change_on_strong_beat_ratio: float = 0.0
    slash_chord_count: int = 0
    intro_melody_notes: int = 0
    lyrics_aligned_tokens: int = 0
    processing_seconds: float = 0.0
    device: str = "cpu"
    arrangement_review: Optional[Dict[str, Any]] = None
    stereo_guitar_info: Optional[Dict[str, Any]] = None


class SongMusicProfile(BaseModel):
    genre_id: str = "mandopop_ballad"
    genre_en: str = "Pop Ballad"
    genre_zh: str = "流行抒情"
    tags: List[str] = Field(default_factory=list)
    progression_roman: str = ""
    progression_name: Optional[str] = None
    summary_zh: str = ""
    theory_prior_note: str = ""
    seventh_chord_ratio: float = 0.0
    stem_mix: Dict[str, float] = Field(default_factory=dict)


class SongSpec(BaseModel):
    meta: SongMeta
    music_profile: Optional[SongMusicProfile] = None
    capo_candidates: List[CapoCandidate] = Field(default_factory=list)
    chord_diagrams: Dict[str, ChordVoicing] = Field(default_factory=dict)
    measures: List[MeasureSpec] = Field(default_factory=list)
    diagnostics: AnalysisDiagnostics


class RearrangeRequest(BaseModel):
    capo: Optional[int] = Field(None, ge=0, le=9)
    difficulty: Optional[DifficultyLevel] = None
    arrangement_style: Optional[ArrangementStyle] = None


class MeasurePatchRequest(BaseModel):
    play_chords: Optional[List[ChordSpan]] = None
    pattern_id: Optional[str] = None
    lyrics_text: Optional[str] = None
    section: Optional[SectionType] = None
    apply_scope: Literal["measure", "section", "all"] = "measure"
