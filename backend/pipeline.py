from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.arranger.engine import (
    AudioAnalysisResult,
    RawMeasureAnalysis,
    arrange_song,
)
from backend.arranger.fretboard_dp import MelodyNote
from backend.arranger.patterns import PatternStep
from backend.audio.analyzer import analyze_rhythm_and_structure
from backend.audio.chords import decode_chords_with_bass
from backend.audio.guitar_tracker import analyze_guitar_playing_style
from backend.audio.loader import load_audio
from backend.audio.lyrics import align_lyrics_to_measures, parse_lrc
from backend.audio.melody import extract_intro_melody
from backend.audio.music_profile import (
    compute_stem_mix_ratios,
    decode_symbolic_chords_viterbi,
    refine_chords_with_guitar_bass_theory,
)
from backend.audio.polyphonic_guitar import (
    PolyGuitarNote,
    select_guitar_transcription_audio,
    transcribe_muscriptor_guitar,
    transcribe_polyphonic_guitar,
    verify_and_correct_guitar_pitches_cqt,
)
from backend.audio.separator import separate_stems
from backend.audio.stereo_guitar import rescue_stereo_dual_guitar_notes
from backend.audio.vocal_jianpu import extract_vocal_jianpu
from backend.schema import (
    AnalysisDiagnostics,
    ArrangementStyle,
    DifficultyLevel,
    SongSpec,
)


def analyze_and_arrange_audio(
    audio_path: str | Path,
    title: Optional[str] = None,
    artist: str = "Unknown Artist",
    lyrics_text: str = "",
    beats_per_measure: int = 4,
    capo: Optional[int] = None,
    difficulty: DifficultyLevel = "standard",
    arrangement_style: ArrangementStyle = "auto",
    prefer_demucs: bool = False,
    song_id: Optional[str] = None,
    stems_dir: Optional[Path] = None,
    audio_url: Optional[str] = None,
    stem_url_prefix: Optional[str] = None,
) -> Tuple[SongSpec, list[MelodyNote], Tuple[PatternStep, ...]]:
    """End-to-end audio -> playable acoustic guitar sing-along SongSpec pipeline."""
    t_start = time.perf_counter()
    p = Path(audio_path)
    sid = song_id or uuid.uuid4().hex[:10]
    song_title = title or p.stem

    # 1. Load & normalize audio (afconvert / soundfile)
    loaded = load_audio(p, target_sr=22050)

    # 2. Stem separation (Apple M5 MLX BS-RoFormer + HTDemucs 6s cascade when requested)
    stems = separate_stems(
        loaded,
        prefer_demucs=prefer_demucs,
        out_dir=stems_dir,
        source_wav_path=p,
    )

    # Peek LRC bounds if provided so intro/outro detection knows where vocals begin/end
    lrc_lines = parse_lrc(lyrics_text, loaded.duration) if lyrics_text else []
    lyrics_start = lrc_lines[0].start_time if lrc_lines else None
    lyrics_end = lrc_lines[-1].end_time if lrc_lines else None

    # 3. Rhythm, exact neural downbeat measure grid (beat-this on vocal-free accompaniment when available)
    rhythm = analyze_rhythm_and_structure(
        harmonic=stems.harmonic,
        percussive=stems.percussive,
        sr=loaded.sr,
        duration=loaded.duration,
        beats_per_measure=beats_per_measure,
        lyrics_start_time=lyrics_start,
        lyrics_end_time=lyrics_end,
        raw_mix=(stems.instrumental if stems.instrumental is not None else loaded.mono),
        use_neural_beats=prefer_demucs,
    )

    # 4. 170-class BTC Neural Transformer (or HMM fallback) + Bass-stem slash-chord decoding
    chord_res = decode_chords_with_bass(
        harmonic=stems.harmonic,
        bass=stems.bass,
        sr=loaded.sr,
        measure_bounds=rhythm.measure_bounds,
        beats_per_measure=beats_per_measure,
        use_neural=prefer_demucs,
    )

    # 5. Real guitar stem playing-style & strumming groove analysis (avoids over-arranging!)
    guitar_source = (
        stems.guitar
        if (stems.guitar is not None and stems.guitar_presence >= 0.22)
        else stems.harmonic
    )
    guitar_analysis = analyze_guitar_playing_style(
        guitar_audio=guitar_source,
        sr=loaded.sr,
        measure_bounds=rhythm.measure_bounds,
        beats_per_measure=beats_per_measure,
        bpm=rhythm.bpm,
        measure_sections=rhythm.measure_sections,
    )

    # 6. Vocal-onset-driven lyrics alignment onto measures & beats
    aligned_lyrics = align_lyrics_to_measures(
        lyrics_text=lyrics_text,
        measure_bounds=rhythm.measure_bounds,
        measure_sections=rhythm.measure_sections,
        beats_per_measure=beats_per_measure,
        song_duration=loaded.duration,
        vocals_audio=stems.vocals,
        sr=loaded.sr,
    )

    # 7. Intro / interlude melody extraction (only used when intro is genuinely non-strumming!)
    intro_notes = extract_intro_melody(
        melody_audio=stems.melody,
        sr=loaded.sr,
        measure_bounds=rhythm.measure_bounds,
        measure_sections=rhythm.measure_sections,
        beats_per_measure=beats_per_measure,
    )

    # 8. Vocal melody -> Jianpu (简谱) extraction from clean vocals stem
    jianpu_by_measure = extract_vocal_jianpu(
        vocals_audio=stems.vocals,
        sr=loaded.sr,
        measure_bounds=rhythm.measure_bounds,
        original_key=chord_res.original_key,
        beats_per_measure=beats_per_measure,
    )

    # 9. Polyphonic Neural Guitar Transcription (Dual-Pass Complementary + Stereo Dual-Guitar Lead Rescue)
    poly_guitar_notes: List[PolyGuitarNote] = []
    fused_guitar_audio = None
    stereo_guitar_info: Optional[Dict[str, object]] = None
    if prefer_demucs and (stems.guitar_presence >= 0.25 or arrangement_style == "transcribe"):
        acc_audio = stems.instrumental if stems.instrumental is not None else stems.harmonic
        fused_guitar_audio = select_guitar_transcription_audio(
            accompaniment=acc_audio,
            guitar=stems.guitar,
            bass=stems.bass,
            piano=stems.piano,
            drums=stems.percussive,
            other=stems.other,
            sr=loaded.sr,
            measure_bounds=rhythm.measure_bounds,
        )
        poly_guitar_notes = transcribe_polyphonic_guitar(
            accompaniment=acc_audio,
            guitar=stems.guitar,
            bass=stems.bass,
            piano=stems.piano,
            drums=stems.percussive,
            other=stems.other,
            sr=loaded.sr,
            measure_bounds=rhythm.measure_bounds,
        )
        # Utilize stereo L/R panning cues from separated stereo guitar.wav to rescue masked Lead Guitar lines
        guitar_wav_path = stems.stem_files.get("guitar") if stems.stem_files else None
        if poly_guitar_notes and guitar_wav_path is not None:
            poly_guitar_notes, stereo_guitar_info = rescue_stereo_dual_guitar_notes(
                guitar_stem_path=guitar_wav_path,
                base_notes=poly_guitar_notes,
                transcribe_fn=lambda y_ch, sr_ch: transcribe_muscriptor_guitar(
                    y_ch, sr_ch, force_guitar_instruments=True, strict_guitar_only=True
                ),
            )
        if poly_guitar_notes and fused_guitar_audio is not None:
            poly_guitar_notes, _ = verify_and_correct_guitar_pitches_cqt(
                poly_notes=poly_guitar_notes,
                guitar_audio=fused_guitar_audio,
                sr=loaded.sr,
                original_key=chord_res.original_key,
            )
        if stems_dir is not None and poly_guitar_notes:
            notes_path = stems_dir.parent / "guitar_notes.json"
            notes_path.write_text(
                json.dumps([n.__dict__ for n in poly_guitar_notes]),
                encoding="utf-8",
            )

    # 9b. Symbolic Polyphonic Viterbi Chord Decoding (or Bass-Root Theory Fusion fallback)
    final_measures_chords = chord_res.measures_chords
    if poly_guitar_notes and stems.guitar_presence >= 0.22:
        is_muscriptor_notes = any(
            getattr(n, "source", "").startswith("muscriptor") for n in poly_guitar_notes
        )
        if is_muscriptor_notes:
            final_measures_chords, _ = decode_symbolic_chords_viterbi(
                measures_chords=chord_res.measures_chords,
                measure_bounds=rhythm.measure_bounds,
                poly_guitar_notes=poly_guitar_notes,
                original_key=chord_res.original_key,
                beats_per_measure=beats_per_measure,
            )
        else:
            final_measures_chords, _ = refine_chords_with_guitar_bass_theory(
                measures_chords=chord_res.measures_chords,
                measure_bounds=rhythm.measure_bounds,
                poly_guitar_notes=poly_guitar_notes,
                original_key=chord_res.original_key,
                beats_per_measure=beats_per_measure,
            )

    # Assemble RawMeasureAnalysis list
    raw_measures = []
    total_lyric_tokens = 0
    for i, (t0, t1) in enumerate(rhythm.measure_bounds):
        m_lyrics = aligned_lyrics.get(i, [])
        total_lyric_tokens += len(m_lyrics)
        s_score = (
            guitar_analysis.per_measure[i].strum_score
            if i < len(guitar_analysis.per_measure)
            else 0.0
        )
        bar_steps = (
            guitar_analysis.per_measure[i].bar_steps
            if i < len(guitar_analysis.per_measure)
            else ()
        )
        raw_measures.append(
            RawMeasureAnalysis(
                index=i,
                start_time=t0,
                end_time=t1,
                section=rhythm.measure_sections[i],
                original_chords=final_measures_chords[i],
                energy=rhythm.measure_energies[i],
                groove_density=rhythm.measure_grooves[i],
                lyrics=m_lyrics,
                jianpu=jianpu_by_measure.get(i, []),
                strum_score=s_score,
                bar_strum_steps=bar_steps,
            )
        )

    stem_urls: Dict[str, str] = {}
    if stem_url_prefix and stems.stem_files:
        for name, fpath in stems.stem_files.items():
            stem_urls[name] = f"{stem_url_prefix}/{fpath.name}"

    elapsed = time.perf_counter() - t_start
    diagnostics = AnalysisDiagnostics(
        total_measures=len(raw_measures),
        beat_count=len(rhythm.beat_times),
        downbeat_shift_applied=rhythm.downbeat_shift_applied,
        chord_change_on_strong_beat_ratio=chord_res.strong_beat_change_ratio,
        slash_chord_count=chord_res.slash_chord_count,
        intro_melody_notes=len(intro_notes),
        lyrics_aligned_tokens=total_lyric_tokens,
        processing_seconds=round(elapsed, 3),
        device=stems.device,
        stereo_guitar_info=stereo_guitar_info,
    )

    analysis = AudioAnalysisResult(
        song_id=sid,
        title=song_title,
        artist=artist,
        duration=loaded.duration,
        bpm=rhythm.bpm,
        beats_per_measure=beats_per_measure,
        original_key=chord_res.original_key,
        measures=raw_measures,
        intro_melody_notes=intro_notes,
        poly_guitar_notes=poly_guitar_notes,
        guitar_audio=fused_guitar_audio,
        audio_sr=loaded.sr,
        guitar_presence=stems.guitar_presence,
        stem_mix=compute_stem_mix_ratios(
            vocals=stems.vocals,
            guitar=stems.guitar,
            piano=stems.piano,
            bass=stems.bass,
            drums=stems.percussive,
            other=stems.other,
        ),
        guitar_play_style=guitar_analysis.dominant_style,
        has_mute_groove=guitar_analysis.has_mute_groove,
        extracted_strum_steps=guitar_analysis.extracted_strum_steps,
        extracted_strum_hint=guitar_analysis.extracted_strum_hint or None,
        separation_engine=stems.engine,
        audio_url=audio_url,
        stem_urls=stem_urls,
        diagnostics=diagnostics,
    )

    guitar_wav = stems.stem_files.get("guitar") if stems.stem_files else None
    spec = arrange_song(
        analysis,
        capo=capo,
        difficulty=difficulty,
        arrangement_style=arrangement_style,
        guitar_wav_path=str(guitar_wav) if guitar_wav else None,
    )
    return spec, intro_notes, guitar_analysis.extracted_strum_steps
