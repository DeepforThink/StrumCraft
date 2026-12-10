"""Shared workspace paths, in-memory song caches, and spec persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import HTTPException

from backend.arranger.fretboard_dp import MelodyNote
from backend.arranger.patterns import PatternStep
from backend.audio.music_profile import compute_stem_mix_ratios, infer_genre_and_profile
from backend.audio.polyphonic_guitar import (
    PolyGuitarNote,
    select_guitar_transcription_audio,
    transcribe_polyphonic_guitar,
    verify_and_correct_guitar_pitches_cqt,
)
from backend.schema import SongSpec
from backend.services.desktop_capture import DesktopCaptureManager

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = DATA_DIR / "media"
CAPTURES_DIR = DATA_DIR / "captures"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

CAPTURE_MGR = DesktopCaptureManager(CAPTURES_DIR)

# In-memory store (persisted JSON copies also written into data/media/<song_id>/spec.json)
SONG_STORE: Dict[str, SongSpec] = {}
SONG_UNDO_STACK: Dict[str, List[SongSpec]] = {}
MELODY_STORE: Dict[str, List[MelodyNote]] = {}
STRUM_STORE: Dict[str, tuple[PatternStep, ...]] = {}
POLY_NOTES_STORE: Dict[str, List[PolyGuitarNote]] = {}


def persist_spec(spec: SongSpec) -> None:
    song_dir = MEDIA_DIR / spec.meta.song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    (song_dir / "spec.json").write_text(
        spec.model_dump_json(indent=2), encoding="utf-8"
    )


def hydrate_music_profile(spec: SongSpec) -> SongSpec:
    """Populate SongMusicProfile lazily for older cached songs (measuring real stems if available)."""
    if spec.music_profile is not None:
        return spec
    stems_dir = MEDIA_DIR / spec.meta.song_id / "stems"
    stem_mix = None
    if stems_dir.exists():
        try:
            import soundfile as sf

            def _r(name: str):
                p = stems_dir / f"{name}.wav"
                if not p.exists():
                    return None
                y, _ = sf.read(str(p), dtype="float32", always_2d=False)
                return y.mean(axis=1) if y.ndim > 1 else y

            stem_mix = compute_stem_mix_ratios(
                vocals=_r("vocals"),
                guitar=_r("guitar"),
                piano=_r("piano"),
                bass=_r("bass"),
                drums=_r("drums"),
                other=_r("other"),
            )
        except Exception:
            stem_mix = None

    has_slap = any(ev.technique == "slap" for m in spec.measures for ev in m.events)
    has_mute = any(
        ev.event_type == "mute" and ev.technique != "slap"
        for m in spec.measures
        for ev in m.events
    )
    spec.music_profile = infer_genre_and_profile(
        original_key=spec.meta.original_key,
        play_key=spec.meta.play_key,
        capo=spec.meta.capo,
        bpm=spec.meta.bpm,
        measures_orig_chords=[m.original_chords for m in spec.measures],
        guitar_presence=spec.meta.guitar_presence,
        guitar_play_style=spec.meta.guitar_play_style,
        has_mute_groove=has_mute,
        has_slap_groove=has_slap,
        stem_mix=stem_mix,
    )
    persist_spec(spec)
    return spec


def load_spec_or_404(song_id: str) -> SongSpec:
    if song_id in SONG_STORE:
        return hydrate_music_profile(SONG_STORE[song_id])
    spec_file = MEDIA_DIR / song_id / "spec.json"
    if spec_file.exists():
        spec = SongSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
        spec = hydrate_music_profile(spec)
        SONG_STORE[song_id] = spec
        return spec
    raise HTTPException(status_code=404, detail=f"Song {song_id} not found")


def load_or_transcribe_poly_context(
    song_id: str, spec: SongSpec
) -> tuple[List[PolyGuitarNote], Optional[object], int]:
    """Load fused solo/guitar audio + cached polyphonic notes (transcribing lazily if needed)."""
    song_dir = MEDIA_DIR / song_id
    stems_dir = song_dir / "stems"
    acc_p = stems_dir / "accompaniment.wav"
    if not acc_p.exists():
        acc_p = song_dir / "original.wav"

    fused_audio = None
    sr_out = 22050
    acc = guitar = bass = piano = drums = other = None

    if acc_p.exists():
        import soundfile as sf

        def _read_mono(p: Path):
            if not p.exists():
                return None, None
            y, s = sf.read(str(p), dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            return y, int(s)

        acc, sr_read = _read_mono(acc_p)
        if acc is not None and sr_read is not None:
            sr_out = sr_read
            guitar, _ = _read_mono(stems_dir / "guitar.wav")
            bass, _ = _read_mono(stems_dir / "bass.wav")
            piano, _ = _read_mono(stems_dir / "piano.wav")
            drums, _ = _read_mono(stems_dir / "drums.wav")
            other, _ = _read_mono(stems_dir / "other.wav")
            bounds = [(m.start_time, m.end_time) for m in spec.measures]
            fused_audio = select_guitar_transcription_audio(
                accompaniment=acc,
                guitar=guitar,
                bass=bass,
                piano=piano,
                drums=drums,
                other=other,
                sr=sr_out,
                measure_bounds=bounds,
            )

    notes: List[PolyGuitarNote] = []
    if song_id in POLY_NOTES_STORE and POLY_NOTES_STORE[song_id]:
        notes = POLY_NOTES_STORE[song_id]
    else:
        notes_path = song_dir / "guitar_notes.json"
        if notes_path.exists():
            try:
                raw = json.loads(notes_path.read_text(encoding="utf-8"))
                notes = [PolyGuitarNote(**item) for item in raw]
                POLY_NOTES_STORE[song_id] = notes
            except Exception:
                notes = []
        if not notes and acc is not None:
            bounds = [(m.start_time, m.end_time) for m in spec.measures]
            notes = transcribe_polyphonic_guitar(
                accompaniment=acc,
                guitar=guitar,
                bass=bass,
                piano=piano,
                drums=drums,
                other=other,
                sr=sr_out,
                measure_bounds=bounds,
            )
            if notes and fused_audio is not None:
                notes, _ = verify_and_correct_guitar_pitches_cqt(
                    poly_notes=notes,
                    guitar_audio=fused_audio,
                    sr=sr_out,
                    original_key=spec.meta.original_key,
                )
            if notes:
                POLY_NOTES_STORE[song_id] = notes
                notes_path.write_text(json.dumps([n.__dict__ for n in notes]), encoding="utf-8")

    return notes, fused_audio, sr_out
