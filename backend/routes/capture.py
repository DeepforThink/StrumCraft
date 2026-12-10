"""Desktop audio capture routes (macOS ScreenCaptureKit)."""

from __future__ import annotations

import shutil
import uuid
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.pipeline import analyze_and_arrange_audio
from backend.schema import ArrangementStyle, DifficultyLevel, SongSpec
from backend.services.desktop_capture import (
    is_desktop_capture_available,
    list_running_audio_apps,
)
from backend.state import (
    CAPTURE_MGR,
    MEDIA_DIR,
    MELODY_STORE,
    SONG_STORE,
    STRUM_STORE,
    persist_spec,
)

router = APIRouter(tags=["capture"])


class StartCaptureRequest(BaseModel):
    bundle_id: str = "all"
    app_name: str = "系统音频"


class StopAndAnalyzeRequest(BaseModel):
    title: str = "桌面直采曲目"
    artist: str = "Unknown Artist"
    lyrics: str = ""
    beats_per_measure: int = 4
    difficulty: DifficultyLevel = "standard"
    arrangement_style: ArrangementStyle = "auto"
    capo: Optional[int] = None
    prefer_demucs: bool = True


@router.get("/api/capture/apps")
def capture_apps() -> Dict[str, object]:
    return {
        "available": is_desktop_capture_available(),
        "apps": list_running_audio_apps(),
    }


@router.post("/api/capture/start")
def capture_start(req: StartCaptureRequest) -> Dict[str, object]:
    try:
        return CAPTURE_MGR.start(bundle_id=req.bundle_id, app_name=req.app_name)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/capture/status")
def capture_status() -> Dict[str, object]:
    return CAPTURE_MGR.status()


@router.post("/api/capture/cancel")
def capture_cancel() -> Dict[str, object]:
    try:
        wav = CAPTURE_MGR.stop()
        wav.unlink(missing_ok=True)
    except Exception:
        pass
    return {"active": False}


@router.post("/api/capture/stop-and-analyze", response_model=SongSpec)
def capture_stop_and_analyze(req: StopAndAnalyzeRequest) -> SongSpec:
    try:
        captured_wav = CAPTURE_MGR.stop()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    song_id = uuid.uuid4().hex[:10]
    song_dir = MEDIA_DIR / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    saved_path = song_dir / "original.wav"
    shutil.move(str(captured_wav), str(saved_path))

    stems_dir = song_dir / "stems"
    try:
        spec, intro_notes, strum_steps = analyze_and_arrange_audio(
            audio_path=saved_path,
            title=req.title.strip() or "桌面直采曲目",
            artist=req.artist.strip() or "Unknown Artist",
            lyrics_text=req.lyrics,
            beats_per_measure=req.beats_per_measure if req.beats_per_measure in {3, 4, 6} else 4,
            capo=req.capo,
            difficulty=req.difficulty,
            arrangement_style=req.arrangement_style,
            prefer_demucs=req.prefer_demucs,
            song_id=song_id,
            stems_dir=stems_dir,
            audio_url=f"/media/{song_id}/original.wav",
            stem_url_prefix=f"/media/{song_id}/stems",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"录制音频分析失败: {exc}") from exc

    SONG_STORE[song_id] = spec
    MELODY_STORE[song_id] = intro_notes
    STRUM_STORE[song_id] = strum_steps
    persist_spec(spec)
    return spec
