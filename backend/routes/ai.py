"""AI account login, OAuth, holistic song review, copilot assistant, and undo routes."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel

from backend.arranger.arrangement_critic import review_and_refine_arrangement
from backend.arranger.engine import rearrange_song_spec
from backend.audio.lyrics import snap_lyrics_to_playing_beats
from backend.audio.polyphonic_guitar import PolyGuitarNote
from backend.schema import SongSpec
from backend.services.ai_copilot import handle_score_assistant
from backend.services.llm_provider import (
    build_google_oauth_url,
    clear_ai_account,
    exchange_google_oauth_code,
    get_public_ai_account,
    save_ai_account,
    test_ai_connection,
)
from backend.services.local_llm import get_local_llm_status
from backend.state import (
    MEDIA_DIR,
    MELODY_STORE,
    SONG_STORE,
    SONG_UNDO_STACK,
    STRUM_STORE,
    load_or_transcribe_poly_context,
    load_spec_or_404,
    persist_spec,
)

router = APIRouter(tags=["ai"])


class AssistantRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []
    selected_measure: Optional[int] = None
    llm_config: Optional[Dict[str, str]] = None


class AiAccountRequest(BaseModel):
    provider: str = "google"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    account_label: Optional[str] = None
    account_email: Optional[str] = None


@router.get("/api/ai/status")
def ai_status() -> Dict[str, object]:
    st = dict(get_local_llm_status())
    st["account"] = get_public_ai_account()
    return st


@router.get("/api/ai/account")
def ai_account_get() -> Dict[str, object]:
    return get_public_ai_account()


@router.post("/api/ai/account")
def ai_account_save(req: AiAccountRequest) -> Dict[str, object]:
    return save_ai_account(req.model_dump(exclude_none=True))


@router.post("/api/ai/account/test")
def ai_account_test(req: Optional[AiAccountRequest] = None) -> Dict[str, object]:
    return test_ai_connection(req.model_dump(exclude_none=True) if req else None)


@router.post("/api/ai/account/logout")
def ai_account_logout() -> Dict[str, object]:
    return clear_ai_account()


@router.get("/api/ai/oauth/google/start")
def ai_oauth_google_start(request: Request):
    redirect_uri = str(request.url_for("ai_oauth_google_callback"))
    url = build_google_oauth_url(redirect_uri)
    if not url:
        raise HTTPException(
            status_code=400,
            detail="尚未配置 GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET，可直接使用 Google AI Studio API Key 一键连接。",
        )
    return RedirectResponse(url=url)


@router.get("/api/ai/oauth/google/callback")
def ai_oauth_google_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    if error or not code:
        return HTMLResponse(
            f"<html><body><script>window.opener&&window.opener.postMessage({{type:'google-oauth-error',error:{json.dumps(error or '授权已取消')}}},'*');window.close();</script><p>Google 登录未完成，可关闭此窗口。</p></body></html>"
        )
    redirect_uri = str(request.url_for("ai_oauth_google_callback"))
    try:
        acct = exchange_google_oauth_code(code=code, state=state, redirect_uri=redirect_uri)
        return HTMLResponse(
            f"<html><body><script>window.opener&&window.opener.postMessage({{type:'google-oauth-success',account:{json.dumps(acct, ensure_ascii=False)}}},'*');window.close();</script><p>Google 账号连接成功，正在返回 StrumCraft...</p></body></html>"
        )
    except Exception as exc:
        return HTMLResponse(
            f"<html><body><script>window.opener&&window.opener.postMessage({{type:'google-oauth-error',error:{json.dumps(str(exc), ensure_ascii=False)}}},'*');window.close();</script><p>授权失败：{exc}</p></body></html>"
        )


@router.post("/api/songs/{song_id}/ai-review")
def song_ai_review(song_id: str) -> Dict[str, object]:
    """Run full-song post-arrangement Musical Critic + Auto-Refiner using the user's connected LLM."""
    spec = load_spec_or_404(song_id)
    prev_snapshot = spec.model_copy(deep=True)
    poly_notes, _, _ = load_or_transcribe_poly_context(song_id, spec)

    g_wav = MEDIA_DIR / song_id / "stems" / "guitar.wav"
    report = review_and_refine_arrangement(
        spec,
        raw_poly_notes=poly_notes or None,
        use_llm=True,
        guitar_wav_path=str(g_wav) if g_wav.exists() else None,
    )
    changed = bool(report.get("fixed_bars", 0) > 0)
    if changed:
        snap_lyrics_to_playing_beats(spec.measures, beats_per_measure=spec.meta.beats_per_measure)
        stack = SONG_UNDO_STACK.setdefault(song_id, [])
        stack.append(prev_snapshot)
        if len(stack) > 15:
            del stack[:-15]
        SONG_STORE[song_id] = spec
        persist_spec(spec)
    return {
        "spec": spec.model_dump(),
        "spec_updated": changed,
        "review": report,
        "can_undo": changed,
        "undo_depth": len(SONG_UNDO_STACK.get(song_id) or []),
    }


@router.post("/api/songs/{song_id}/undo")
def undo_song_change(song_id: str) -> Dict[str, object]:
    stack = SONG_UNDO_STACK.get(song_id) or []
    if not stack:
        raise HTTPException(status_code=400, detail="没有可撤回的修改记录")
    prev = stack.pop()
    SONG_STORE[song_id] = prev
    persist_spec(prev)
    return {
        "spec": prev.model_dump(),
        "remaining_undo": len(stack),
    }


@router.post("/api/songs/{song_id}/assistant")
def song_ai_assistant(song_id: str, req: AssistantRequest) -> dict:
    spec = load_spec_or_404(song_id)

    def _rearrange_cb(cur_spec: SongSpec, capo=None, difficulty=None, arrangement_style=None) -> SongSpec:
        target_style = arrangement_style or cur_spec.meta.arrangement_style
        poly_notes: List[PolyGuitarNote] = []
        guitar_audio = None
        audio_sr = 22050
        if target_style == "transcribe":
            poly_notes, guitar_audio, audio_sr = load_or_transcribe_poly_context(song_id, cur_spec)
        return rearrange_song_spec(
            cur_spec,
            capo=capo,
            difficulty=difficulty,
            arrangement_style=arrangement_style,
            intro_melody_notes=MELODY_STORE.get(song_id, []),
            extracted_strum_steps=STRUM_STORE.get(song_id, ()),
            poly_guitar_notes=poly_notes,
            guitar_audio=guitar_audio,
            audio_sr=audio_sr,
        )

    res = handle_score_assistant(
        spec=spec,
        message=req.message,
        rearrange_cb=_rearrange_cb,
        history=req.history,
        selected_measure=req.selected_measure,
        llm_config=req.llm_config,
    )
    if res.get("spec_updated") and res.get("spec") is not None:
        stack = SONG_UNDO_STACK.setdefault(song_id, [])
        stack.append(spec.model_copy(deep=True))
        if len(stack) > 15:
            del stack[:-15]
        updated = SongSpec.model_validate(res["spec"])
        SONG_STORE[song_id] = updated
        persist_spec(updated)
        res["can_undo"] = True
        res["undo_depth"] = len(stack)
    else:
        res["can_undo"] = False
        res["undo_depth"] = len(SONG_UNDO_STACK.get(song_id) or [])
    return res
