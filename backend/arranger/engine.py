from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from backend.arranger.capo import evaluate_capo_candidates
from backend.arranger.fretboard_dp import (
    MelodyNote,
    build_intro_tab_events,
    map_melody_to_fretboard_dp,
)
from backend.arranger.playable_guitar_tab import build_true_fidelity_transcribed_tab
from backend.audio.lyrics import snap_lyrics_to_playing_beats
from backend.audio.music_profile import infer_genre_and_profile
from backend.audio.polyphonic_guitar import PolyGuitarNote
from backend.arranger.patterns import (
    PATTERNS,
    PatternStep,
    realize_pattern_events,
    realize_steps_events,
)
from backend.arranger.theory import (
    simplify_chord,
    transpose_chord,
    transpose_key,
)
from backend.arranger.voicings import get_voicing, get_voicing_options
from backend.schema import (
    AnalysisDiagnostics,
    ArrangementStyle,
    ChordSpan,
    ChordVoicing,
    DifficultyLevel,
    JianpuNote,
    LyricToken,
    MeasurePatchRequest,
    MeasureSpec,
    SectionType,
    SongMeta,
    SongSpec,
)

SECTION_LABEL_ZH: Dict[SectionType, str] = {
    "intro": "前奏",
    "verse": "主歌",
    "pre_chorus": "预副歌",
    "chorus": "副歌",
    "interlude": "间奏",
    "bridge": "桥段",
    "outro": "尾奏",
}


@dataclass
class RawMeasureAnalysis:
    index: int
    start_time: float
    end_time: float
    section: SectionType
    original_chords: List[ChordSpan]
    energy: float
    groove_density: float
    lyrics: List[LyricToken] = field(default_factory=list)
    jianpu: List[JianpuNote] = field(default_factory=list)
    strum_score: float = 0.0
    bar_strum_steps: Tuple[PatternStep, ...] = field(default_factory=tuple)


@dataclass
class AudioAnalysisResult:
    song_id: str
    title: str
    artist: str
    duration: float
    bpm: float
    beats_per_measure: int
    original_key: str
    measures: List[RawMeasureAnalysis]
    intro_melody_notes: List[MelodyNote] = field(default_factory=list)
    poly_guitar_notes: List[PolyGuitarNote] = field(default_factory=list)
    guitar_audio: Optional[object] = None
    audio_sr: int = 22050
    guitar_presence: float = 0.0
    stem_mix: Dict[str, float] = field(default_factory=dict)
    guitar_play_style: str = "mixed"
    has_mute_groove: bool = False
    extracted_strum_steps: Tuple[PatternStep, ...] = field(default_factory=tuple)
    extracted_strum_hint: Optional[str] = None
    separation_engine: str = "hpss_fast"
    audio_url: Optional[str] = None
    stem_urls: Dict[str, str] = field(default_factory=dict)
    diagnostics: Optional[AnalysisDiagnostics] = None


def _merge_adjacent_chords(spans: Sequence[ChordSpan]) -> List[ChordSpan]:
    if not spans:
        return []
    merged: List[ChordSpan] = [spans[0].model_copy()]
    for s in spans[1:]:
        if s.symbol == merged[-1].symbol:
            merged[-1].duration_beats = round(
                merged[-1].duration_beats + s.duration_beats, 4
            )
            merged[-1].confidence = round(
                0.5 * (merged[-1].confidence + s.confidence), 3
            )
        else:
            merged.append(s.model_copy())
    return merged


def _build_chord_diagrams(measures: Sequence[MeasureSpec]) -> Dict[str, ChordVoicing]:
    counts: Counter[str] = Counter()
    for m in measures:
        for c in m.play_chords:
            if c.symbol and c.symbol != "N":
                counts[c.symbol] += 1
    diagrams: Dict[str, ChordVoicing] = {}
    for sym, _ in counts.most_common():
        diagrams[sym] = get_voicing(sym)
    return diagrams


def _pick_restrained_strum_id(
    has_split: bool,
    has_mute_groove: bool,
    difficulty: DifficultyLevel,
    beats_per_measure: int,
    bpm: float = 100.0,
) -> str:
    if beats_per_measure == 3:
        return "strum_34_folk"
    if beats_per_measure == 6:
        return "strum_68_folk"
    # Slow-to-mid tempo songs (60..88 BPM) feel sluggish with 8th-note folk strums;
    # use crisp 16th-note pop / R&B strumming!
    if bpm <= 88.0 and difficulty != "beginner":
        return "strum_44_16th_rnb_mute" if has_mute_groove else "strum_44_16th_pop"
    if has_split:
        return "strum_44_dual_chord"
    if has_mute_groove and difficulty != "beginner":
        return "strum_44_pop_mute"
    return "strum_44_folk"


def _pick_restrained_arp_id(
    has_split: bool,
    avg_energy: float,
    beats_per_measure: int,
) -> str:
    if beats_per_measure == 3:
        return "arp_34_waltz"
    if beats_per_measure == 6:
        return "arp_68_ballad"
    if has_split:
        return "arp_44_dual_chord"
    if avg_energy < 0.30:
        return "arp_44_ballad_gentle"
    return "arp_44_folk_1"


def arrange_song(
    analysis: AudioAnalysisResult,
    capo: Optional[int] = None,
    difficulty: DifficultyLevel = "standard",
    arrangement_style: ArrangementStyle = "auto",
    guitar_wav_path: Optional[str] = None,
) -> SongSpec:
    """Arrange analyzed audio into a clean, restrained, playable acoustic guitar sing-along SongSpec.

    Key design principle:
      - Never over-arrange! If the song is guitar-driven (e.g. Khalil Fong acoustic strumming),
        stay faithful to the real strumming/picking groove instead of randomly switching patterns.
      - Even for non-guitar pop songs, keep the song cohesive (at most 1 verse groove + 1 chorus groove).
    """
    all_orig_chords = [
        c.symbol
        for m in analysis.measures
        for c in m.original_chords
        if c.symbol and c.symbol != "N"
    ]
    capo_candidates = evaluate_capo_candidates(
        original_key=analysis.original_key,
        original_chords=all_orig_chords,
        difficulty=difficulty,
    )
    chosen_capo = capo if capo is not None else capo_candidates[0].capo
    play_key = transpose_key(analysis.original_key, -chosen_capo)

    # Resolve effective arrangement style
    is_guitar_driven = analysis.guitar_presence >= 0.25 or analysis.guitar_play_style == "strum"
    if arrangement_style == "auto":
        effective_style: ArrangementStyle = "faithful" if is_guitar_driven else "pop_arrange"
    else:
        effective_style = arrangement_style

    # Pre-group intro/interlude melody notes by measure
    melody_by_measure: Dict[int, List[MelodyNote]] = {}
    for note in analysis.intro_melody_notes:
        melody_by_measure.setdefault(note.measure_index, []).append(note)

    # Compute overall verse/chorus mean energy for cohesive, non-flickering pattern choices
    verse_energies = [m.energy for m in analysis.measures if m.section in {"verse", "pre_chorus"}]
    chorus_energies = [m.energy for m in analysis.measures if m.section == "chorus"]
    chorus_grooves = [m.groove_density for m in analysis.measures if m.section == "chorus"]
    avg_verse_e = sum(verse_energies) / len(verse_energies) if verse_energies else 0.4
    avg_chorus_g = sum(chorus_grooves) / len(chorus_grooves) if chorus_grooves else 0.5

    # Check if extracted audio-driven strumming pattern is clean and usable (3..14 hits per bar, supporting 16th-note grooves!)
    has_clean_extracted_strum = (
        3 <= len(analysis.extracted_strum_steps) <= 14
        and analysis.beats_per_measure == 4
    )

    arranged_measures: List[MeasureSpec] = []
    total_measures = len(analysis.measures)

    # Pre-transpose play_chords for all measures (needed upfront for global polyphonic DP)
    measure_play_chords_all: List[List[ChordSpan]] = []
    for raw in analysis.measures:
        transposed_spans = [
            ChordSpan(
                symbol=simplify_chord(
                    transpose_chord(c.symbol, -chosen_capo, target_key=play_key),
                    difficulty=difficulty,
                ),
                beat_offset=c.beat_offset,
                duration_beats=c.duration_beats,
                confidence=c.confidence,
            )
            for c in raw.original_chords
        ]
        measure_play_chords_all.append(_merge_adjacent_chords(transposed_spans))

    poly_tab_by_measure: Dict[int, List[TabEvent]] = {}
    poly_names_by_measure: Dict[int, str] = {}
    transcribed_voicings: Dict[str, ChordVoicing] = {}
    aligned_bounds_override: Optional[List[Tuple[float, float]]] = None
    if effective_style == "transcribe":
        if analysis.guitar_audio is not None:
            (
                poly_tab_by_measure,
                poly_names_by_measure,
                transcribed_voicings,
                aligned_bounds_override,
            ) = build_true_fidelity_transcribed_tab(
                guitar_audio=analysis.guitar_audio,  # type: ignore[arg-type]
                sr=analysis.audio_sr,
                poly_notes=analysis.poly_guitar_notes,
                measure_bounds=[(m.start_time, m.end_time) for m in analysis.measures],
                measure_sections=[m.section for m in analysis.measures],
                measure_play_chords=measure_play_chords_all,
                capo=chosen_capo,
                beats_per_measure=analysis.beats_per_measure,
                drums_ratio=float((analysis.stem_mix or {}).get("drums", 0.0)),
            )

    for idx_m, raw in enumerate(analysis.measures):
        play_chords = measure_play_chords_all[idx_m]
        has_split = len(play_chords) >= 2
        is_final = raw.index == total_measures - 1
        m_melody = melody_by_measure.get(raw.index, [])

        # Determine pattern cleanly according to effective_style
        if effective_style == "transcribe" and (analysis.guitar_audio is not None or analysis.poly_guitar_notes):
            p_events = poly_tab_by_measure.get(idx_m, [])
            if p_events:
                pattern_id = "poly_transcribed"
                pattern_name = poly_names_by_measure.get(idx_m, "原曲指弹还原")
                events = p_events
            else:
                pattern_id = "rest_44" if analysis.beats_per_measure == 4 else "hold_34_whole"
                pattern_name = poly_names_by_measure.get(idx_m, "休止留白 (原轨无吉他)")
                events = []

        elif effective_style == "simple_strum":
            if is_final and raw.energy < 0.45:
                pattern_id = "hold_34_whole" if analysis.beats_per_measure == 3 else "hold_44_whole"
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)
            else:
                pattern_id = _pick_restrained_strum_id(
                    has_split=has_split,
                    has_mute_groove=analysis.has_mute_groove,
                    difficulty=difficulty,
                    beats_per_measure=analysis.beats_per_measure,
                    bpm=analysis.bpm,
                )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)

        elif effective_style == "faithful":
            # Stay faithful to the actual guitar track! No fake DP intros over strumming!
            if is_final and raw.energy < 0.35:
                pattern_id = "hold_34_whole" if analysis.beats_per_measure == 3 else "hold_44_whole"
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)
            elif analysis.guitar_play_style == "strum":
                active_bar_steps = (
                    raw.bar_strum_steps
                    if (3 <= len(raw.bar_strum_steps) <= 14)
                    else analysis.extracted_strum_steps
                )
                if (3 <= len(active_bar_steps) <= 14) and difficulty != "beginner":
                    pattern_id = "strum_audio_extracted"
                    res_lbl = "16分" if len(active_bar_steps) >= 8 else "8分"
                    bar_hint = " ".join(
                        "↓" if s.event_type == "strum_down" else ("↑" if s.event_type == "strum_up" else "×")
                        for s in active_bar_steps
                    )
                    pattern_name = f"原曲{res_lbl}扫弦 ({len(active_bar_steps)}击) {bar_hint}"
                    events = realize_steps_events(
                        active_bar_steps, play_chords, let_ring=False
                    )
                else:
                    pattern_id = _pick_restrained_strum_id(
                        has_split=has_split,
                        has_mute_groove=analysis.has_mute_groove,
                        difficulty=difficulty,
                        beats_per_measure=analysis.beats_per_measure,
                        bpm=analysis.bpm,
                    )
                    pattern_name = PATTERNS[pattern_id].name_zh
                    events = realize_pattern_events(pattern_id, play_chords)
            elif analysis.guitar_play_style == "arpeggio":
                pattern_id = _pick_restrained_arp_id(
                    has_split=has_split,
                    avg_energy=avg_verse_e,
                    beats_per_measure=analysis.beats_per_measure,
                )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)
            else:
                # Mixed guitar track: follow per-measure strum score cleanly (only 2 modes: strum vs arp)
                if raw.strum_score >= 0.44 or raw.section == "chorus":
                    pattern_id = _pick_restrained_strum_id(
                        has_split=has_split,
                        has_mute_groove=analysis.has_mute_groove,
                        difficulty=difficulty,
                        beats_per_measure=analysis.beats_per_measure,
                        bpm=analysis.bpm,
                    )
                else:
                    pattern_id = _pick_restrained_arp_id(
                        has_split=has_split,
                        avg_energy=avg_verse_e,
                        beats_per_measure=analysis.beats_per_measure,
                    )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)

        else:
            # pop_arrange: restrained pop adaptation (1 clean verse groove + 1 clean chorus groove)
            # Only use DP intro tab when intro is genuinely non-strumming instrumental with clear lead notes
            use_dp_intro = (
                raw.section == "intro"
                and raw.strum_score < 0.42
                and len(raw.lyrics) == 0
                and len(m_melody) >= 3
                and difficulty != "beginner"
            )
            if use_dp_intro:
                note_chords: List[Optional[str]] = []
                for n in m_melody:
                    active_c = play_chords[0].symbol if play_chords else None
                    for c in play_chords:
                        if c.beat_offset <= n.beat_offset + 1e-4:
                            active_c = c.symbol
                    note_chords.append(active_c)
                mapped = map_melody_to_fretboard_dp(
                    m_melody, capo=chosen_capo, chord_symbols=note_chords
                )
                events = build_intro_tab_events(mapped, play_chords)
                pattern_id = "intro_melody_dp"
                pattern_name = "前奏指弹旋律 (DP把位优化)"
            elif is_final and raw.energy < 0.55:
                pattern_id = (
                    "hold_34_whole"
                    if analysis.beats_per_measure == 3
                    else ("hold_68_whole" if analysis.beats_per_measure == 6 else "hold_44_whole")
                )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)
            elif raw.section == "chorus" or (raw.section in {"bridge", "interlude"} and raw.energy >= 0.65):
                pattern_id = _pick_restrained_strum_id(
                    has_split=has_split,
                    has_mute_groove=(analysis.has_mute_groove or avg_chorus_g >= 0.62),
                    difficulty=difficulty,
                    beats_per_measure=analysis.beats_per_measure,
                    bpm=analysis.bpm,
                )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)
            else:
                pattern_id = _pick_restrained_arp_id(
                    has_split=has_split,
                    avg_energy=avg_verse_e,
                    beats_per_measure=analysis.beats_per_measure,
                )
                pattern_name = PATTERNS[pattern_id].name_zh
                events = realize_pattern_events(pattern_id, play_chords)

        bar_start = (
            aligned_bounds_override[idx_m][0]
            if aligned_bounds_override and idx_m < len(aligned_bounds_override)
            else raw.start_time
        )
        bar_end = (
            aligned_bounds_override[idx_m][1]
            if aligned_bounds_override and idx_m < len(aligned_bounds_override)
            else raw.end_time
        )

        arranged_measures.append(
            MeasureSpec(
                index=raw.index,
                start_time=round(bar_start, 3),
                end_time=round(bar_end, 3),
                section=raw.section,
                section_label_zh=SECTION_LABEL_ZH.get(raw.section, "主歌"),
                original_chords=raw.original_chords,
                play_chords=play_chords,
                pattern_id=pattern_id,
                pattern_name=pattern_name,
                energy=round(raw.energy, 3),
                groove_density=round(raw.groove_density, 3),
                events=events,
                jianpu=raw.jianpu,
                lyrics=raw.lyrics,
            )
        )

    snap_lyrics_to_playing_beats(arranged_measures, beats_per_measure=analysis.beats_per_measure)

    diagrams = _build_chord_diagrams(arranged_measures)
    if transcribed_voicings:
        for sym, v in transcribed_voicings.items():
            if sym in diagrams:
                diagrams[sym] = v
    time_sig = "6/8" if analysis.beats_per_measure == 6 else f"{analysis.beats_per_measure}/4"
    mode_label = (
        "transcribe" if effective_style == "transcribe"
        else "faithful" if effective_style in {"faithful", "simple_strum"}
        else ("hybrid" if analysis.guitar_presence >= 0.25 else "arrange")
    )
    amt_tag = ""
    if analysis.poly_guitar_notes:
        src = str(getattr(analysis.poly_guitar_notes[0], "source", ""))
        if src.startswith("muscriptor"):
            amt_tag = f" + {src}"
    sep_engine_label = analysis.separation_engine
    if amt_tag and "muscriptor" not in sep_engine_label.lower():
        sep_engine_label = f"{sep_engine_label}{amt_tag}"

    meta = SongMeta(
        song_id=analysis.song_id,
        title=analysis.title,
        artist=analysis.artist,
        duration=round(analysis.duration, 3),
        bpm=round(analysis.bpm, 1),
        time_signature=time_sig,
        beats_per_measure=analysis.beats_per_measure,
        original_key=analysis.original_key,
        play_key=play_key,
        capo=chosen_capo,
        difficulty=difficulty,
        arrangement_style=effective_style,
        arrangement_mode=mode_label,
        guitar_presence=round(analysis.guitar_presence, 3),
        guitar_play_style=analysis.guitar_play_style,
        extracted_strum_hint=analysis.extracted_strum_hint,
        separation_engine=sep_engine_label,
        audio_url=analysis.audio_url,
        stem_urls=analysis.stem_urls,
    )

    diagnostics = analysis.diagnostics or AnalysisDiagnostics(
        total_measures=total_measures,
        beat_count=total_measures * analysis.beats_per_measure,
    )

    has_slap = any(
        ev.technique == "slap"
        for m in arranged_measures
        for ev in m.events
    )
    music_profile = infer_genre_and_profile(
        original_key=analysis.original_key,
        play_key=play_key,
        capo=chosen_capo,
        bpm=analysis.bpm,
        measures_orig_chords=[m.original_chords for m in arranged_measures],
        guitar_presence=analysis.guitar_presence,
        guitar_play_style=analysis.guitar_play_style,
        has_mute_groove=analysis.has_mute_groove,
        has_slap_groove=has_slap,
        stem_mix=analysis.stem_mix or None,
    )

    spec = SongSpec(
        meta=meta,
        music_profile=music_profile,
        capo_candidates=capo_candidates,
        chord_diagrams=diagrams,
        measures=arranged_measures,
        diagnostics=diagnostics,
    )

    # Post-arrangement self-critic & safe auto-refinement pass (Symbolic Auditor + Local LLM Critic):
    # Catches & repairs isolated style whiplash, impossible stretches, Beat-1 slaps, and dropped
    # consecutive repeated high-register melody notes before delivering the final score!
    if effective_style in {"transcribe", "faithful", "auto"} and arranged_measures:
        from backend.arranger.arrangement_critic import review_and_refine_arrangement

        review_report = review_and_refine_arrangement(
            spec,
            raw_poly_notes=analysis.poly_guitar_notes or None,
            use_llm=True,
            guitar_wav_path=guitar_wav_path,
        )
        if review_report.get("fixed_bars", 0) > 0:
            snap_lyrics_to_playing_beats(spec.measures, beats_per_measure=analysis.beats_per_measure)

    return spec


def rearrange_song_spec(
    spec: SongSpec,
    capo: Optional[int] = None,
    difficulty: Optional[DifficultyLevel] = None,
    arrangement_style: Optional[ArrangementStyle] = None,
    intro_melody_notes: Optional[List[MelodyNote]] = None,
    extracted_strum_steps: Optional[Tuple[PatternStep, ...]] = None,
    poly_guitar_notes: Optional[List[PolyGuitarNote]] = None,
    guitar_audio: Optional[object] = None,
    audio_sr: int = 22050,
) -> SongSpec:
    """Fast in-memory re-arrangement when the user changes Capo, Difficulty, or Arrangement Style."""
    new_diff = difficulty or spec.meta.difficulty
    new_style = arrangement_style or spec.meta.arrangement_style
    raw_measures = [
        RawMeasureAnalysis(
            index=m.index,
            start_time=m.start_time,
            end_time=m.end_time,
            section=m.section,
            original_chords=m.original_chords,
            energy=m.energy,
            groove_density=m.groove_density,
            lyrics=m.lyrics,
            jianpu=m.jianpu,
            strum_score=0.6 if m.pattern_id.startswith("strum_") else 0.25,
        )
        for m in spec.measures
    ]
    analysis = AudioAnalysisResult(
        song_id=spec.meta.song_id,
        title=spec.meta.title,
        artist=spec.meta.artist,
        duration=spec.meta.duration,
        bpm=spec.meta.bpm,
        beats_per_measure=spec.meta.beats_per_measure,
        original_key=spec.meta.original_key,
        measures=raw_measures,
        intro_melody_notes=intro_melody_notes or [],
        poly_guitar_notes=poly_guitar_notes or [],
        guitar_audio=guitar_audio,
        audio_sr=audio_sr,
        guitar_presence=spec.meta.guitar_presence,
        stem_mix=dict(spec.music_profile.stem_mix) if spec.music_profile else {},
        guitar_play_style=spec.meta.guitar_play_style,
        has_mute_groove=any(m.pattern_id == "strum_44_pop_mute" for m in spec.measures),
        extracted_strum_steps=extracted_strum_steps or (),
        extracted_strum_hint=spec.meta.extracted_strum_hint,
        separation_engine=spec.meta.separation_engine,
        audio_url=spec.meta.audio_url,
        stem_urls=spec.meta.stem_urls,
        diagnostics=spec.diagnostics,
    )
    return arrange_song(
        analysis,
        capo=capo if capo is not None else spec.meta.capo,
        difficulty=new_diff,
        arrangement_style=new_style,
    )


def patch_measure_in_spec(
    spec: SongSpec,
    measure_index: int,
    patch: MeasurePatchRequest,
) -> SongSpec:
    """Apply interactive user edits to a measure (and optionally propagate pattern to section/all)."""
    if measure_index < 0 or measure_index >= len(spec.measures):
        raise IndexError(f"Measure index {measure_index} out of range")

    updated = spec.model_copy(deep=True)
    m = updated.measures[measure_index]
    capo = updated.meta.capo
    orig_key = updated.meta.original_key
    target_section = patch.section if patch.section is not None else m.section

    if patch.section is not None:
        m.section = patch.section
        m.section_label_zh = SECTION_LABEL_ZH.get(patch.section, "主歌")

    if patch.play_chords is not None:
        m.play_chords = _merge_adjacent_chords(patch.play_chords)
        m.original_chords = [
            ChordSpan(
                symbol=transpose_chord(c.symbol, capo, target_key=orig_key),
                beat_offset=c.beat_offset,
                duration_beats=c.duration_beats,
                confidence=1.0,
            )
            for c in m.play_chords
        ]

    if patch.pattern_id is not None and patch.pattern_id in PATTERNS:
        m.pattern_id = patch.pattern_id
        m.pattern_name = PATTERNS[patch.pattern_id].name_zh

    if patch.lyrics_text is not None:
        text = patch.lyrics_text.strip()
        if not text:
            m.lyrics = []
        else:
            beats = updated.meta.beats_per_measure
            chars = list(text)
            step = beats / max(1, len(chars))
            m.lyrics = [
                LyricToken(
                    text=ch,
                    beat_offset=round(i * step, 3),
                    duration_beats=round(step, 3),
                )
                for i, ch in enumerate(chars)
            ]

    # Re-realize TAB events on the edited measure
    if patch.play_chords is not None or patch.pattern_id is not None:
        pat_id = m.pattern_id if m.pattern_id in PATTERNS else "arp_44_folk_1"
        m.events = realize_pattern_events(pat_id, m.play_chords)

    # Optionally apply the chosen pattern across the whole section or whole song!
    if patch.pattern_id is not None and patch.pattern_id in PATTERNS and patch.apply_scope != "measure":
        pat_name = PATTERNS[patch.pattern_id].name_zh
        for other in updated.measures:
            if other.index == measure_index:
                continue
            if patch.apply_scope == "all" or (
                patch.apply_scope == "section" and other.section == target_section
            ):
                other.pattern_id = patch.pattern_id
                other.pattern_name = pat_name
                other.events = realize_pattern_events(patch.pattern_id, other.play_chords)

    updated.chord_diagrams = _build_chord_diagrams(updated.measures)
    return updated


def swap_chord_voicing(
    spec: SongSpec,
    symbol: str,
    voicing_index: Optional[int] = None,
    extracted_strum_steps: Sequence[PatternStep] = (),
) -> Tuple[SongSpec, int, int]:
    """Cycle or select an alternate acoustic voicing for `symbol` and re-realize affected TAB bars.
    Returns (updated_spec, selected_index, total_options).
    """
    options = get_voicing_options(symbol)
    if len(options) <= 1:
        return spec, 0, len(options)

    updated = spec.model_copy(deep=True)
    current = updated.chord_diagrams.get(symbol)
    curr_idx = 0
    if current is not None:
        for i, opt in enumerate(options):
            if opt.frets == current.frets:
                curr_idx = i
                break

    next_idx = (
        voicing_index % len(options)
        if voicing_index is not None
        else (curr_idx + 1) % len(options)
    )
    chosen = options[next_idx]
    updated.chord_diagrams[symbol] = chosen

    # Re-realize TAB events for every measure that uses this chord
    overrides = dict(updated.chord_diagrams)
    for m in updated.measures:
        if not any(c.symbol == symbol for c in m.play_chords):
            continue
        if m.pattern_id == "strum_extracted" and extracted_strum_steps:
            m.events = realize_steps_events(
                extracted_strum_steps,
                m.play_chords,
                let_ring=False,
                voicing_overrides=overrides,
            )
        elif m.pattern_id in PATTERNS:
            m.events = realize_pattern_events(
                m.pattern_id,
                m.play_chords,
                voicing_overrides=overrides,
            )

    return updated, next_idx, len(options)
