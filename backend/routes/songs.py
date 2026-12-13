"""Song upload/analysis, demo generation, library CRUD, rearrangement, editing, and export routes."""

from __future__ import annotations

import urllib.parse
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from backend.arranger.engine import (
    patch_measure_in_spec,
    rearrange_song_spec,
    swap_chord_voicing,
)
from backend.arranger.patterns import list_patterns
from backend.arranger.voicings import get_voicing_options
from backend.audio.polyphonic_guitar import PolyGuitarNote
from backend.exporters.midi import export_midi
from backend.exporters.musicxml import export_musicxml
from backend.exporters.pdf import export_pdf
from backend.pipeline import analyze_and_arrange_audio
from backend.schema import (
    ArrangementStyle,
    DifficultyLevel,
    MeasurePatchRequest,
    RearrangeRequest,
    SongSpec,
)
from backend.services.lrclib import search_lrclib
from backend.services.multimodal_audio_llm import transcribe_audio_with_multimodal_llm
from backend.services.pdf_tab_importer import import_pdf_tab_to_song_spec
from backend.services.tab_importer import import_external_tab_to_song_spec
from backend.state import (
    MEDIA_DIR,
    MELODY_STORE,
    SONG_STORE,
    STRUM_STORE,
    load_or_transcribe_poly_context,
    load_spec_or_404,
    persist_spec,
)
from scripts.generate_demo_song import generate_demo_pop_song

router = APIRouter(tags=["songs"])


class SwapVoicingRequest(BaseModel):
    symbol: str
    voicing_index: Optional[int] = None


@router.get("/api/lyrics/search")
def lyrics_search(q: str = Query(..., min_length=1, max_length=120)) -> Dict[str, object]:
    try:
        items = search_lrclib(q, limit=8)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LRCLIB 歌词库请求失败（请检查网络连接）：{exc}",
        ) from exc
    return {"query": q, "results": items}


@router.get("/api/patterns")
def get_patterns(beats_per_measure: Optional[int] = None) -> Dict[str, object]:
    return {"patterns": list_patterns(beats_per_measure=beats_per_measure)}


@router.post("/api/demo", response_model=SongSpec)
def create_demo_song(
    difficulty: DifficultyLevel = "standard",
) -> SongSpec:
    """Synthesize and analyze the built-in Bb-major Chinese pop demo song."""
    song_id = "demo_starlight"
    song_dir = MEDIA_DIR / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    wav_path = song_dir / "original.wav"
    lrc_path = song_dir / "lyrics.lrc"

    info = generate_demo_pop_song(wav_path, lrc_path)
    stems_dir = song_dir / "stems"
    spec, intro_notes, strum_steps = analyze_and_arrange_audio(
        audio_path=wav_path,
        title=str(info["title"]),
        artist=str(info["artist"]),
        lyrics_text=str(info["lrc"]),
        beats_per_measure=4,
        capo=None,
        difficulty=difficulty,
        arrangement_style="pop_arrange",
        prefer_demucs=False,
        song_id=song_id,
        stems_dir=stems_dir,
        audio_url=f"/media/{song_id}/original.wav",
        stem_url_prefix=f"/media/{song_id}/stems",
    )
    SONG_STORE[song_id] = spec
    MELODY_STORE[song_id] = intro_notes
    STRUM_STORE[song_id] = strum_steps
    persist_spec(spec)
    return spec


@router.post("/api/analyze", response_model=SongSpec)
async def analyze_upload(
    audio: UploadFile = File(...),
    title: Optional[str] = Form(None),
    artist: str = Form("Unknown Artist"),
    lyrics: str = Form(""),
    beats_per_measure: int = Form(4),
    difficulty: DifficultyLevel = Form("standard"),
    arrangement_style: ArrangementStyle = Form("auto"),
    capo: Optional[int] = Form(None),
    prefer_demucs: bool = Form(True),
) -> SongSpec:
    if beats_per_measure not in {3, 4, 6}:
        raise HTTPException(status_code=400, detail="beats_per_measure 仅支持 3、4 或 6")

    song_id = uuid.uuid4().hex[:10]
    song_dir = MEDIA_DIR / song_id
    song_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(audio.filename or "upload.wav").suffix.lower() or ".wav"
    if ext not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".aiff"}:
        raise HTTPException(status_code=400, detail=f"不支持的音频格式: {ext}")

    saved_path = song_dir / f"original{ext}"
    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的音频文件为空")
    saved_path.write_bytes(content)

    song_title = (title or "").strip() or Path(audio.filename or "Untitled").stem
    stems_dir = song_dir / "stems"

    try:
        if arrangement_style == "llm_direct":
            spec = transcribe_audio_with_multimodal_llm(
                audio_path=saved_path,
                song_id=song_id,
                title=song_title,
                artist=artist.strip() or "Unknown Artist",
                lyrics_text=lyrics,
                beats_per_measure=beats_per_measure,
                capo=capo,
                difficulty=difficulty,
                audio_url=f"/media/{song_id}/{saved_path.name}",
            )
            intro_notes, strum_steps = [], ()
        else:
            spec, intro_notes, strum_steps = analyze_and_arrange_audio(
                audio_path=saved_path,
                title=song_title,
                artist=artist.strip() or "Unknown Artist",
                lyrics_text=lyrics,
                beats_per_measure=beats_per_measure,
                capo=capo,
                difficulty=difficulty,
                arrangement_style=arrangement_style,
                prefer_demucs=prefer_demucs,
                song_id=song_id,
                stems_dir=stems_dir,
                audio_url=f"/media/{song_id}/{saved_path.name}",
                stem_url_prefix=f"/media/{song_id}/stems",
            )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"音频分析失败: {exc}") from exc

    SONG_STORE[song_id] = spec
    MELODY_STORE[song_id] = intro_notes
    STRUM_STORE[song_id] = strum_steps
    persist_spec(spec)
    return spec


@router.post("/api/import-tab", response_model=SongSpec)
async def import_tab_endpoint(
    tab_text: str = Form(""),
    tab_file: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    title: Optional[str] = Form(None),
    artist: str = Form("Unknown Artist"),
    bpm: float = Form(90.0),
    play_key: str = Form("C"),
    capo: Optional[int] = Form(None),
    beats_per_measure: int = Form(4),
    lyrics: str = Form(""),
) -> SongSpec:
    """Import an external TAB (PDF, ASCII 6-line TAB, LLM JSON, or MusicXML) from Codex/GPT-6.3 Astra/etc.,
    optionally paired with original audio for synchronized playback."""
    content = tab_text.strip()
    pdf_bytes: Optional[bytes] = None
    fname_stem = ""
    if tab_file is not None and tab_file.filename:
        raw_bytes = await tab_file.read()
        fname_stem = Path(tab_file.filename).stem
        if Path(tab_file.filename).suffix.lower() == ".pdf" or raw_bytes[:5] == b"%PDF-":
            pdf_bytes = raw_bytes
        else:
            content = raw_bytes.decode("utf-8", errors="ignore").strip()
    if not content and not pdf_bytes:
        raise HTTPException(status_code=400, detail="请粘贴六线谱/JSON/MusicXML，或上传 PDF/谱面文件")

    song_id = uuid.uuid4().hex[:10]
    song_dir = MEDIA_DIR / song_id
    song_dir.mkdir(parents=True, exist_ok=True)

    audio_url: Optional[str] = None
    audio_dur = 0.0
    if audio is not None and audio.filename:
        ext = Path(audio.filename).suffix.lower() or ".wav"
        if ext in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".aiff"}:
            ab = await audio.read()
            if ab:
                saved_audio = song_dir / f"original{ext}"
                saved_audio.write_bytes(ab)
                audio_url = f"/media/{song_id}/{saved_audio.name}"
                try:
                    from backend.audio.loader import load_audio

                    audio_dur = load_audio(saved_audio).duration
                except Exception:
                    audio_dur = 0.0

    song_title = (title or "").strip() or fname_stem or "导入吉他谱"
    try:
        if pdf_bytes is not None:
            spec = import_pdf_tab_to_song_spec(
                pdf_bytes,
                song_id=song_id,
                title=song_title,
                artist=artist.strip() or "Unknown Artist",
                duration=audio_dur,
                bpm=bpm,
                play_key=play_key.strip() or "C",
                capo=capo,
                beats_per_measure=beats_per_measure if beats_per_measure in {3, 4, 6} else 4,
                lyrics_text=lyrics,
                audio_url=audio_url,
            )
        else:
            spec = import_external_tab_to_song_spec(
                content,
                song_id=song_id,
                title=song_title,
                artist=artist.strip() or "Unknown Artist",
                duration=audio_dur,
                bpm=bpm,
                play_key=play_key.strip() or "C",
                capo=capo,
                beats_per_measure=beats_per_measure if beats_per_measure in {3, 4, 6} else 4,
                lyrics_text=lyrics,
                audio_url=audio_url,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"谱面解析失败: {exc}") from exc

    SONG_STORE[song_id] = spec
    persist_spec(spec)
    return spec


@router.get("/api/songs")
def list_saved_songs() -> Dict[str, object]:
    """List recently analyzed songs persisted under data/media/*/spec.json."""
    items = []
    for spec_file in sorted(
        MEDIA_DIR.glob("*/spec.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:15]:
        try:
            spec = SongSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
            items.append(
                {
                    "song_id": spec.meta.song_id,
                    "title": spec.meta.title,
                    "artist": spec.meta.artist,
                    "bpm": spec.meta.bpm,
                    "play_key": spec.meta.play_key,
                    "capo": spec.meta.capo,
                    "separation_engine": spec.meta.separation_engine,
                }
            )
        except Exception:
            continue
    return {"songs": items}


@router.get("/api/songs/{song_id}", response_model=SongSpec)
def get_song(song_id: str) -> SongSpec:
    return load_spec_or_404(song_id)


@router.post("/api/songs/{song_id}/rearrange", response_model=SongSpec)
def rearrange_song(song_id: str, req: RearrangeRequest) -> SongSpec:
    spec = load_spec_or_404(song_id)
    target_style = req.arrangement_style or spec.meta.arrangement_style
    poly_notes: List[PolyGuitarNote] = []
    guitar_audio = None
    audio_sr = 22050
    if target_style == "transcribe":
        poly_notes, guitar_audio, audio_sr = load_or_transcribe_poly_context(song_id, spec)

    updated = rearrange_song_spec(
        spec,
        capo=req.capo,
        difficulty=req.difficulty,
        arrangement_style=req.arrangement_style,
        intro_melody_notes=MELODY_STORE.get(song_id, []),
        extracted_strum_steps=STRUM_STORE.get(song_id, ()),
        poly_guitar_notes=poly_notes,
        guitar_audio=guitar_audio,
        audio_sr=audio_sr,
    )
    SONG_STORE[song_id] = updated
    persist_spec(updated)
    return updated


@router.patch("/api/songs/{song_id}/measures/{measure_idx}", response_model=SongSpec)
def patch_measure(
    song_id: str, measure_idx: int, req: MeasurePatchRequest
) -> SongSpec:
    spec = load_spec_or_404(song_id)
    try:
        updated = patch_measure_in_spec(spec, measure_idx, req)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    SONG_STORE[song_id] = updated
    persist_spec(updated)
    return updated


@router.post("/api/songs/{song_id}/voicing")
def swap_song_voicing(song_id: str, req: SwapVoicingRequest) -> dict:
    spec = load_spec_or_404(song_id)
    updated, idx, total = swap_chord_voicing(
        spec,
        symbol=req.symbol,
        voicing_index=req.voicing_index,
        extracted_strum_steps=STRUM_STORE.get(song_id, ()),
    )
    SONG_STORE[song_id] = updated
    persist_spec(updated)
    return {
        "spec": updated.model_dump(),
        "symbol": req.symbol,
        "selected_index": idx,
        "total_options": total,
    }


@router.get("/api/songs/{song_id}/voicing-options")
def get_song_voicing_options(song_id: str) -> dict:
    spec = load_spec_or_404(song_id)
    counts: Dict[str, int] = {}
    for sym in (spec.chord_diagrams or {}).keys():
        counts[sym] = len(get_voicing_options(sym))
    return {"counts": counts}


def _content_disposition(title: str, fallback_id: str, ext: str) -> str:
    ascii_name = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_"
        for ch in title
    ).strip("_") or fallback_id
    utf8_name = urllib.parse.quote(f"{title}.{ext}", safe="")
    return f"attachment; filename=\"{ascii_name}.{ext}\"; filename*=UTF-8''{utf8_name}"


@router.get("/api/songs/{song_id}/export/{fmt}")
def export_song(song_id: str, fmt: str) -> Response:
    spec = load_spec_or_404(song_id)
    fmt_l = fmt.lower()
    if fmt_l == "json":
        return Response(
            content=spec.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": _content_disposition(spec.meta.title, song_id, "json")},
        )
    if fmt_l in {"musicxml", "xml"}:
        xml_str = export_musicxml(spec)
        return Response(
            content=xml_str,
            media_type="application/vnd.recordare.musicxml+xml",
            headers={"Content-Disposition": _content_disposition(spec.meta.title, song_id, "musicxml")},
        )
    if fmt_l in {"midi", "mid"}:
        midi_bytes = export_midi(spec)
        return Response(
            content=midi_bytes,
            media_type="audio/midi",
            headers={"Content-Disposition": _content_disposition(spec.meta.title, song_id, "mid")},
        )
    if fmt_l == "pdf":
        pdf_bytes = export_pdf(spec)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": _content_disposition(spec.meta.title, song_id, "pdf")},
        )
    raise HTTPException(status_code=400, detail=f"不支持的导出格式: {fmt}")
