"""Pure Audio-Native Multimodal Frontier LLM Guitar Transcriber & Arranger.

Philosophy (Zero Heuristic Override):
  When a user connects a native audio-capable frontier model (e.g. OpenAI `gpt-6.3-astra`,
  `gpt-4o-audio-preview`, or Google `gemini-2.5-pro` / `gemini-2.5-flash`), StrumCraft sends
  the audio directly to the model with ONE clean musical brief and ZERO rule-based post-hoc
  overwriting:
    1. If the recording contains an original guitar part -> faithfully restore the authentic
       guitar playing (voicings, fingerpicking, strumming, slaps, slides, hammer-ons/pull-offs,
       harmonics, sustains, and repeating song structure).
    2. If the recording has NO original guitar part -> extract the true chord progression and
       arrange an expressive acoustic guitar accompaniment guided by the song's emotion and
       dynamics (freely choosing where to arpeggiate, where to strum, and which techniques fit).

StrumCraft only performs minimal schema hydration (clamping string 1..6 / fret 0..24 and filling
chord diagram metadata) before rendering directly into the interactive TAB + fretboard studio.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.arranger.voicings import get_voicing
from backend.audio.loader import load_audio
from backend.audio.lyrics import align_lyrics_to_measures, snap_lyrics_to_playing_beats
from backend.audio.music_profile import infer_genre_and_profile
from backend.schema import (
    AnalysisDiagnostics,
    ChordSpan,
    DifficultyLevel,
    MeasureSpec,
    SectionType,
    SongMeta,
    SongSpec,
    StringFret,
    TabEvent,
)
from backend.services.http_utils import build_ssl_context as _ssl_context
from backend.services.llm_provider import GOOGLE_DEFAULT_MODEL, load_ai_account

logger = logging.getLogger(__name__)

_VALID_SECTIONS = {"intro", "verse", "pre_chorus", "chorus", "interlude", "bridge", "outro"}
_VALID_EVENT_TYPES = {"pluck", "strum_down", "strum_up", "mute", "arpeggio", "rest"}
_SECTION_LABELS_ZH = {
    "intro": "前奏",
    "verse": "主歌",
    "pre_chorus": "预副歌",
    "chorus": "副歌",
    "interlude": "间奏",
    "bridge": "桥段",
    "outro": "尾奏",
}


SYSTEM_PROMPT_AUDIO_DIRECT = """你是世界顶级的原声吉他扒谱大师与弹唱编曲家。请直接仔细聆听用户发来的音频，完全凭借你的音乐听觉、乐理与吉他演奏经验生成完整吉他六线谱。

唯一创作原则（无需套用僵化模板）：
1. 如果原曲本身有吉他演奏：请尽可能忠实还原原曲吉他的真实弹法（包括原调/变调夹、真实和弦指型、分解/扫弦/拍弦/切音/击勾弦/滑音/泛音、高把位旋律线、自然延音，以及全曲重复段落的一致性）。
2. 如果原曲没有吉他（如钢琴、合成器、管弦或纯乐队编曲）：请先听准全曲真实和声进行与曲式结构，再根据歌曲的情感起伏与段落张力，自主决定哪里用轻柔分解和弦、哪里用饱满扫弦、哪里加切音/拍弦或留白，编出一份吉他手上手既顺手又富有音乐性的弹唱谱。
3. 你同时全权决定整曲默认与每一小节/段落最贴合原曲氛围的吉他音色 (`guitar_tone`)：可选 "acoustic_steel"（清脆钢弦木吉他）、"nylon_finger"（温暖尼龙古典指弹）、"clean_electric"（R&B/Neo-Soul 颈拾音器清音电吉他）、"ambient_electric"（梦幻空间混响电吉他/尾奏氛围层）。如果歌曲在不同段落切换了吉他或氛围，直接在对应小节填写新的 `guitar_tone`。

严格输出单个 JSON 对象（不要输出 Markdown 解释文字）：
{
  "meta": {
    "bpm": 81.0,
    "beats_per_measure": 4,
    "original_key": "Ab",
    "play_key": "Ab",
    "capo": 0,
    "has_original_guitar": true,
    "guitar_play_style": "fingerstyle",
    "guitar_tone": "clean_electric",
    "summary_zh": "一句话概括本曲吉他演奏特点、音色选择或编配思路"
  },
  "measures": [
    {
      "index": 0,
      "start_sec": 0.0,
      "end_sec": 2.96,
      "section": "verse",
      "pattern_name": "拍弦分解",
      "guitar_tone": "clean_electric",
      "chords": [{"beat": 0.0, "symbol": "Abmaj7"}],
      "events": [
        {"beat": 0.0, "dur": 1.0, "type": "pluck", "notes": [[6, 4], [3, 5]], "tech": "let_ring", "accent": 0.88},
        {"beat": 1.0, "dur": 0.5, "type": "pluck", "notes": [[4, 5], [3, 5], [2, 4]], "tech": "slap", "accent": 0.75}
      ]
    }
  ]
}

字段说明：
- string: 1=最细高音e弦，6=最粗低音E弦；fret: 相对 Capo 的品数 (0..24)。
- type: "pluck" | "strum_down" | "strum_up" | "mute" | "arpeggio" | "rest"。
- tech (可选): "normal" | "slap" | "let_ring" | "hammer" | "pull" | "slide" | "harmonic" | "palm_mute"。
- section: "intro" | "verse" | "pre_chorus" | "chorus" | "interlude" | "bridge" | "outro"。
- guitar_play_style: "fingerstyle" | "strum" | "arpeggio" | "hybrid"。"""


def _encode_wav_base64(y: np.ndarray, sr: int, target_sr: int = 16000) -> str:
    """Resample mono audio to compact 16kHz PCM16 WAV and base64-encode for multimodal audio APIs."""
    if sr != target_sr and len(y) > 0:
        import librosa

        y_rs = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target_sr)
    else:
        y_rs = y.astype(np.float32)
    y_rs = np.clip(y_rs, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, y_rs, target_sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _call_openai_audio_direct(
    audio_b64: str,
    user_prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout: int = 180,
) -> Tuple[str, str]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.15,
        "max_tokens": 16384,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_AUDIO_DIRECT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                ],
            },
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "StrumCraft/0.2.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="ignore")[:360]
        raise RuntimeError(f"OpenAI Audio API HTTP {he.code}: {err_body}") from he

    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content).strip(), model


def _call_gemini_audio_direct(
    audio_b64: str,
    user_prompt: str,
    model: str,
    api_key: str = "",
    bearer_token: str = "",
    timeout: int = 180,
) -> Tuple[str, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT_AUDIO_DIRECT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.15,
            "maxOutputTokens": 16384,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "StrumCraft/0.2.0",
    }
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    elif api_key:
        headers["x-goog-api-key"] = api_key
    else:
        raise RuntimeError("未配置 Google Gemini API Key 或 OAuth Token")

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="ignore")[:360]
        raise RuntimeError(f"Google Gemini Audio API HTTP {he.code}: {err_body}") from he

    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini 未返回有效候选结果: {str(data)[:220]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
    return text, model


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"```(?:json)?", "", raw_text or "").strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        raise ValueError("大模型返回中未找到合法 JSON 对象")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("解析结果不是 JSON 对象")
    return parsed


def hydrate_llm_json_to_song_spec(
    parsed: Dict[str, Any],
    *,
    song_id: str,
    title: str,
    artist: str,
    duration: float,
    beats_per_measure: int = 4,
    capo_override: Optional[int] = None,
    difficulty: DifficultyLevel = "standard",
    lyrics_text: str = "",
    audio_url: Optional[str] = None,
    model_label: str = "multimodal_llm",
    elapsed_sec: float = 0.0,
) -> SongSpec:
    """Minimally hydrate raw multimodal LLM JSON into a valid `SongSpec` WITHOUT altering the
    model's musical choices (zero heuristic overrides!)."""
    raw_meta = parsed.get("meta") if isinstance(parsed.get("meta"), dict) else {}
    raw_measures = parsed.get("measures") if isinstance(parsed.get("measures"), list) else []
    if not raw_measures:
        raise ValueError("大模型未返回任何小节 (measures 为空)")

    bpm = float(raw_meta.get("bpm") or 90.0)
    bpm = max(40.0, min(220.0, bpm))
    bpm_beats = int(raw_meta.get("beats_per_measure") or beats_per_measure or 4)
    if bpm_beats not in {3, 4, 6}:
        bpm_beats = 4
    time_sig = "6/8" if bpm_beats == 6 else f"{bpm_beats}/4"
    sec_per_bar = (60.0 / bpm) * (3.0 if bpm_beats == 6 else float(bpm_beats))

    orig_key = str(raw_meta.get("original_key") or "C").strip() or "C"
    play_key = str(raw_meta.get("play_key") or orig_key).strip() or orig_key
    capo = int(capo_override) if capo_override is not None else int(raw_meta.get("capo") or 0)
    capo = max(0, min(12, capo))
    has_orig_guitar = bool(raw_meta.get("has_original_guitar", True))
    play_style = str(raw_meta.get("guitar_play_style") or "hybrid").strip().lower()
    if play_style not in {"fingerstyle", "strum", "arpeggio", "hybrid"}:
        play_style = "hybrid"
    valid_tones = {"acoustic_steel", "clean_electric", "nylon_finger", "ambient_electric"}
    song_tone_raw = str(raw_meta.get("guitar_tone") or "").strip().lower()
    song_tone = song_tone_raw if song_tone_raw in valid_tones else None

    chord_diagrams: Dict[str, Any] = {}
    measures: List[MeasureSpec] = []
    cur_t = 0.0

    for i, rm in enumerate(raw_measures):
        if not isinstance(rm, dict):
            continue
        t0 = float(rm.get("start_sec") if rm.get("start_sec") is not None else cur_t)
        t1 = float(rm.get("end_sec") if rm.get("end_sec") is not None else (t0 + sec_per_bar))
        if t1 <= t0 + 0.05:
            t1 = t0 + sec_per_bar
        cur_t = t1

        sec_raw = str(rm.get("section") or "verse").strip().lower()
        sec: SectionType = sec_raw if sec_raw in _VALID_SECTIONS else "verse"  # type: ignore[assignment]

        # Chords
        play_chords: List[ChordSpan] = []
        raw_chords = rm.get("chords") or rm.get("play_chords") or []
        if isinstance(raw_chords, str):
            raw_chords = [{"beat": 0.0, "symbol": raw_chords}]
        for ci, rc in enumerate(raw_chords):
            if isinstance(rc, str):
                sym, cb = rc.strip(), 0.0
            elif isinstance(rc, dict):
                sym = str(rc.get("symbol") or "").strip()
                cb = float(rc.get("beat", rc.get("beat_offset", 0.0)) or 0.0)
            else:
                continue
            if not sym or sym == "N":
                continue
            cb = max(0.0, min(float(bpm_beats) - 0.25, cb))
            play_chords.append(ChordSpan(symbol=sym, beat_offset=cb, duration_beats=float(bpm_beats), confidence=1.0))
            if sym not in chord_diagrams:
                v = get_voicing(sym)
                if v is not None:
                    chord_diagrams[sym] = v
        # Compute chord durations cleanly
        for ci, cs in enumerate(play_chords):
            nxt_b = play_chords[ci + 1].beat_offset if ci + 1 < len(play_chords) else float(bpm_beats)
            cs.duration_beats = max(0.25, round(nxt_b - cs.beat_offset, 3))

        # Events — strictly preserving the LLM's chosen notes, beats, types, and techniques!
        events: List[TabEvent] = []
        for rev in (rm.get("events") or []):
            if not isinstance(rev, dict):
                continue
            bo = float(rev.get("beat", rev.get("beat_offset", 0.0)) or 0.0)
            bo = round(max(0.0, min(float(bpm_beats) - 0.05, bo)), 3)
            dur = float(rev.get("dur", rev.get("duration_beats", 0.5)) or 0.5)
            dur = round(max(0.125, min(float(bpm_beats) - bo, dur)), 3)
            et = str(rev.get("type", rev.get("event_type", "pluck")) or "pluck").strip().lower()
            if et not in _VALID_EVENT_TYPES:
                et = "pluck"
            tech = rev.get("tech", rev.get("technique"))
            tech_str = str(tech).strip() if tech else None
            acc = float(rev.get("accent", 0.8) or 0.8)
            acc = max(0.1, min(1.0, acc))

            notes: List[StringFret] = []
            for rn in (rev.get("notes") or []):
                if isinstance(rn, (list, tuple)) and len(rn) >= 2:
                    s, f = int(rn[0]), int(rn[1])
                elif isinstance(rn, dict) and "string" in rn and "fret" in rn:
                    s, f = int(rn["string"]), int(rn["fret"])
                else:
                    continue
                if 1 <= s <= 6 and 0 <= f <= 24:
                    notes.append(StringFret(string=s, fret=f))
            if notes or et == "rest" or tech_str == "slap" or et == "mute":
                events.append(
                    TabEvent(
                        beat_offset=bo,
                        duration_beats=dur,
                        event_type=et,  # type: ignore[arg-type]
                        notes=notes,
                        accent=acc,
                        technique=tech_str,
                    )
                )
        events.sort(key=lambda e: e.beat_offset)

        pname = str(rm.get("pattern_name") or "").strip() or (
            "大模型直听还原" if has_orig_guitar else "大模型情感编配"
        )
        m_tone_raw = str(rm.get("guitar_tone") or "").strip().lower()
        m_tone = m_tone_raw if m_tone_raw in valid_tones else None
        measures.append(
            MeasureSpec(
                index=len(measures),
                start_time=round(t0, 3),
                end_time=round(t1, 3),
                section=sec,
                section_label_zh=_SECTION_LABELS_ZH.get(sec, "主歌"),
                original_chords=[c.model_copy(deep=True) for c in play_chords],
                play_chords=play_chords,
                pattern_id="llm_direct",
                pattern_name=pname,
                guitar_tone=m_tone,
                events=events,
            )
        )

    total_dur = max(duration, measures[-1].end_time if measures else duration)

    # Optional user LRC lyrics alignment
    aligned_tokens = 0
    if lyrics_text and lyrics_text.strip() and measures:
        bounds = [(m.start_time, m.end_time) for m in measures]
        secs = [m.section for m in measures]
        by_m = align_lyrics_to_measures(
            lyrics_text=lyrics_text,
            measure_bounds=bounds,
            measure_sections=secs,
            beats_per_measure=bpm_beats,
            song_duration=total_dur,
        )
        for idx, toks in by_m.items():
            if 0 <= idx < len(measures):
                measures[idx].lyrics = toks
                aligned_tokens += len(toks)
        snap_lyrics_to_playing_beats(measures, beats_per_measure=bpm_beats)

    has_slap = any(ev.technique == "slap" for m in measures for ev in m.events)
    has_mute = any(ev.event_type == "mute" and ev.technique != "slap" for m in measures for ev in m.events)
    profile = infer_genre_and_profile(
        original_key=orig_key,
        play_key=play_key,
        capo=capo,
        bpm=bpm,
        measures_orig_chords=[m.original_chords for m in measures],
        guitar_presence=1.0 if has_orig_guitar else 0.15,
        guitar_play_style=play_style,
        has_mute_groove=has_mute,
        has_slap_groove=has_slap,
    )
    summary_zh = str(raw_meta.get("summary_zh") or "").strip()
    if summary_zh:
        profile.summary_zh = summary_zh

    meta = SongMeta(
        song_id=song_id,
        title=title,
        artist=artist,
        duration=round(total_dur, 3),
        bpm=round(bpm, 1),
        time_signature=time_sig,
        beats_per_measure=bpm_beats,
        original_key=orig_key,
        play_key=play_key,
        capo=capo,
        difficulty=difficulty,
        arrangement_style="llm_direct",
        guitar_presence=1.0 if has_orig_guitar else 0.15,
        guitar_play_style=play_style,
        guitar_tone=song_tone,
        separation_engine=f"llm_direct:{model_label}",
        audio_url=audio_url,
    )
    diag = AnalysisDiagnostics(
        total_measures=len(measures),
        beat_count=len(measures) * bpm_beats,
        lyrics_aligned_tokens=aligned_tokens,
        processing_seconds=round(elapsed_sec, 2),
        device="cloud_multimodal_audio",
        arrangement_review={
            "critic_engine": f"audio_native_llm:{model_label}",
            "model_label": model_label,
            "flagged_bars": 0,
            "fixed_bars": 0,
            "summary_zh": summary_zh or f"已由多模态音频大模型（{model_label}）直接听歌生成完整吉他谱（无规则覆盖）。",
        },
    )
    return SongSpec(
        meta=meta,
        music_profile=profile,
        chord_diagrams=chord_diagrams,
        measures=measures,
        diagnostics=diag,
    )


def transcribe_audio_with_multimodal_llm(
    audio_path: Path,
    *,
    song_id: str,
    title: str,
    artist: str = "Unknown Artist",
    lyrics_text: str = "",
    beats_per_measure: int = 4,
    capo: Optional[int] = None,
    difficulty: DifficultyLevel = "standard",
    audio_url: Optional[str] = None,
) -> SongSpec:
    """Send song audio directly to the user's connected multimodal audio LLM (OpenAI GPT-6.3 Astra /
    GPT-4o-Audio or Google Gemini 2.5 Pro/Flash) with ZERO heuristic rule overrides."""
    t0 = time.perf_counter()
    acct = load_ai_account()
    provider = str(acct.get("provider") or "local").lower()
    if provider not in {"google", "openai_compat"}:
        raise RuntimeError(
            "「大模型直听」需要先在右上角【模型登录】连接支持原生音频输入的云端大模型（如 OpenAI GPT-6.3 Astra 或 Google Gemini 2.5 Pro/Flash）。"
        )

    loaded = load_audio(audio_path, target_sr=16000)
    audio_b64 = _encode_wav_base64(loaded.mono, loaded.sr, target_sr=16000)

    capo_hint = f"用户希望使用 Capo {capo} 品。" if capo is not None else "请自行判断最自然顺手的变调夹（Capo 0..7）。"
    diff_map = {"beginner": "偏新手友好", "standard": "标准弹唱质感", "advanced": "进阶原味完整细节"}
    user_prompt = (
        f"歌曲名：{title} | 歌手：{artist} | 总时长：{loaded.duration:.1f} 秒 | 建议拍号：{beats_per_measure}/4 | 难度倾向：{diff_map.get(difficulty, '标准')}。\n"
        f"{capo_hint}\n"
        "请直接完整聆听音频：\n"
        "1) 如果原曲里有吉他声部，尽可能忠实还原原曲吉他弹法（所有和弦指型、分解、扫弦、拍弦、高把位旋律、延音与重复段落一致性）；\n"
        "2) 如果原曲没有吉他，请精准听出和弦进行，并根据歌曲的情感与段落起伏自主编配分解和弦、扫弦或其他技巧。\n"
        "请输出完整覆盖整首歌曲时长的严格 JSON。"
    )

    if provider == "google":
        api_key = str(acct.get("api_key") or "").strip()
        bearer = str(acct.get("oauth_access_token") or "").strip() if acct.get("auth_mode") == "oauth" else ""
        model = str(acct.get("model") or GOOGLE_DEFAULT_MODEL).strip()
        raw_out, model_label = _call_gemini_audio_direct(
            audio_b64=audio_b64,
            user_prompt=user_prompt,
            model=model,
            api_key=api_key,
            bearer_token=bearer,
        )
    else:
        base_url = str(acct.get("base_url") or "").strip()
        model = str(acct.get("model") or "").strip()
        api_key = str(acct.get("api_key") or "").strip()
        if not base_url or not model:
            raise RuntimeError("请先在【模型登录】中填写完整的 OpenAI / 兼容 API Base URL 与模型名称（如 gpt-6.3-astra）")
        raw_out, model_label = _call_openai_audio_direct(
            audio_b64=audio_b64,
            user_prompt=user_prompt,
            base_url=base_url,
            model=model,
            api_key=api_key,
        )

    parsed = extract_json_object(raw_out)
    elapsed = time.perf_counter() - t0
    return hydrate_llm_json_to_song_spec(
        parsed,
        song_id=song_id,
        title=title,
        artist=artist,
        duration=loaded.duration,
        beats_per_measure=beats_per_measure,
        capo_override=capo,
        difficulty=difficulty,
        lyrics_text=lyrics_text,
        audio_url=audio_url,
        model_label=model_label,
        elapsed_sec=elapsed,
    )
