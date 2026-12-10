"""StrumCraft FastAPI application entrypoint.

Routes are organized by domain under `backend/routes/`:
  - `backend/routes/songs.py`   — upload/analyze, demo, library, rearrange, edit, export
  - `backend/routes/ai.py`      — LLM login/OAuth, holistic song review, copilot assistant, undo
  - `backend/routes/capture.py` — macOS ScreenCaptureKit desktop audio capture
"""

from __future__ import annotations

import shutil
import sys
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.audio.separator import detect_compute_device, is_mlx_separator_available
from backend.routes.ai import router as ai_router
from backend.routes.capture import router as capture_router
from backend.routes.songs import router as songs_router
from backend.services.desktop_capture import is_desktop_capture_available
from backend.state import (  # noqa: F401 (re-exported for backwards compatibility & tests)
    CAPTURES_DIR,
    DATA_DIR,
    FRONTEND_DIR,
    MEDIA_DIR,
    ROOT_DIR,
    SONG_STORE,
    SONG_UNDO_STACK,
)

app = FastAPI(
    title="StrumCraft — AI 流行歌吉他弹唱编配工作台",
    version="0.2.0",
    description="Convert any pop song into playable acoustic guitar sing-along tabs.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_frontend(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")

app.include_router(songs_router)
app.include_router(ai_router)
app.include_router(capture_router)


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> Dict[str, object]:
    mlx_ok = is_mlx_separator_available()
    return {
        "status": "ok",
        "version": "0.2.0",
        "python": sys.version.split()[0],
        "device": detect_compute_device(),
        "mlx_sota_available": mlx_ok,
        "demucs_available": mlx_ok,
        "afconvert_available": shutil.which("afconvert") is not None,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "desktop_capture_available": is_desktop_capture_available(),
    }
