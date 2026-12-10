from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from backend.schema import LyricToken, MeasureSpec, SectionType

_LRC_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")


@dataclass
class TimedLyricLine:
    start_time: float
    end_time: float
    text: str


def _tokenize_lyric_text(text: str) -> List[str]:
    """Split Chinese characters individually while keeping English words together."""
    tokens: List[str] = []
    buf = ""
    for ch in text.strip():
        if "\u4e00" <= ch <= "\u9fff":
            if buf.strip():
                tokens.append(buf.strip())
                buf = ""
            tokens.append(ch)
        elif ch.isspace():
            if buf.strip():
                tokens.append(buf.strip())
                buf = ""
        elif ch in ",.!?;:，。！？；：、":
            if buf.strip():
                tokens.append(buf.strip())
                buf = ""
            if tokens:
                tokens[-1] = tokens[-1] + ch
        else:
            buf += ch
    if buf.strip():
        tokens.append(buf.strip())
    return tokens


def parse_lrc(lrc_text: str, song_duration: float) -> List[TimedLyricLine]:
    """Parse standard [mm:ss.xx] LRC lyrics into timed lyric lines."""
    entries: List[Tuple[float, str]] = []
    for raw_line in lrc_text.splitlines():
        tags = list(_LRC_TAG_RE.finditer(raw_line))
        if not tags:
            continue
        text = _LRC_TAG_RE.sub("", raw_line).strip()
        if not text:
            continue
        for m in tags:
            mins = int(m.group(1))
            secs = int(m.group(2))
            frac_str = m.group(3) or "0"
            frac = int(frac_str) / (10 ** len(frac_str))
            ts = mins * 60.0 + secs + frac
            entries.append((ts, text))

    entries.sort(key=lambda x: x[0])
    lines: List[TimedLyricLine] = []
    for i, (ts, text) in enumerate(entries):
        next_ts = entries[i + 1][0] if i + 1 < len(entries) else min(song_duration, ts + 4.5)
        end_ts = max(ts + 0.6, min(next_ts, ts + 6.0))
        lines.append(TimedLyricLine(start_time=ts, end_time=end_ts, text=text))
    return lines


def _estimate_vocal_token_times(
    line_start: float,
    line_end: float,
    n_tokens: int,
    vocals_audio: Optional[np.ndarray],
    sr: int,
) -> List[Tuple[float, float]]:
    """Map `n_tokens` inside an LRC line onto real sung vocal timestamps using `vocals.wav`.

    Trims leading/trailing breath silence and anchors words to cumulative active vocal energy +
    syllable onset peaks instead of naive uniform stretching.
    """
    if n_tokens <= 0:
        return []
    line_dur = max(0.30, line_end - line_start)
    if vocals_audio is None or sr <= 0 or len(vocals_audio) < sr // 2:
        active_dur = line_dur * 0.88
        dt = active_dur / n_tokens
        return [(line_start + i * dt, dt) for i in range(n_tokens)]

    s0 = max(0, int(line_start * sr))
    s1 = min(len(vocals_audio), int(line_end * sr))
    seg = np.asarray(vocals_audio[s0:s1], dtype=np.float32)
    if len(seg) < max(512, int(0.25 * sr)):
        active_dur = line_dur * 0.88
        dt = active_dur / n_tokens
        return [(line_start + i * dt, dt) for i in range(n_tokens)]

    hop = 256
    rms = librosa.feature.rms(y=seg, frame_length=1024, hop_length=hop, center=True)[0]
    if len(rms) < 4 or float(np.max(rms)) < 0.008:
        active_dur = line_dur * 0.88
        dt = active_dur / n_tokens
        return [(line_start + i * dt, dt) for i in range(n_tokens)]

    fps = sr / float(hop)
    peak_rms = float(np.max(rms))
    active_mask = rms >= max(0.008, 0.14 * peak_rms)
    active_idxs = np.where(active_mask)[0]
    if len(active_idxs) < 3:
        active_dur = line_dur * 0.88
        dt = active_dur / n_tokens
        return [(line_start + i * dt, dt) for i in range(n_tokens)]

    # Trim silent leading/trailing dead space inside the LRC line
    t_sing_start = line_start + float(active_idxs[0]) / fps
    t_sing_end = line_start + float(active_idxs[-1] + 1) / fps
    # Don't shift start more than 0.65s from LRC tag unless clearly silent
    if t_sing_start - line_start > 0.85:
        t_sing_start = line_start + 0.55 * (t_sing_start - line_start)
    if t_sing_end - t_sing_start < 0.25:
        t_sing_start = line_start
        t_sing_end = line_start + line_dur * 0.88

    # Build combined vocal-activity + syllable-onset density curve inside [t_sing_start, t_sing_end]
    f0 = max(0, int((t_sing_start - line_start) * fps))
    f1 = min(len(rms), max(f0 + 2, int((t_sing_end - line_start) * fps)))
    sub_rms = rms[f0:f1]
    oenv = librosa.onset.onset_strength(y=seg, sr=sr, hop_length=hop)
    sub_oenv = oenv[f0 : min(len(oenv), f1)]
    if len(sub_oenv) != len(sub_rms):
        sub_oenv = np.resize(sub_oenv, len(sub_rms))

    w_rms = sub_rms / (float(np.max(sub_rms)) + 1e-6)
    w_ons = sub_oenv / (float(np.max(sub_oenv)) + 1e-6)
    # Weight active vocal frames + syllable onset bursts (keeps words moving through sung phrases,
    # while skipping silent mid-line pauses!)
    density = np.where(w_rms >= 0.14, 0.55 + 0.30 * w_rms + 0.45 * w_ons, 0.04)
    cdf = np.cumsum(density)
    cdf = cdf / (float(cdf[-1]) + 1e-6)

    # Quantile placement of n_tokens along active vocal energy CDF
    out: List[Tuple[float, float]] = []
    times: List[float] = []
    for i in range(n_tokens):
        q = (i + 0.08) / float(n_tokens)
        frame_rel = int(np.searchsorted(cdf, q))
        frame_rel = max(0, min(len(sub_rms) - 1, frame_rel))
        t_i = t_sing_start + frame_rel / fps
        times.append(t_i)

    # Enforce strict monotonic minimal spacing
    for i in range(1, len(times)):
        if times[i] <= times[i - 1] + 0.06:
            times[i] = times[i - 1] + 0.06

    for i in range(n_tokens):
        t_cur = times[i]
        t_nxt = times[i + 1] if i + 1 < n_tokens else max(t_cur + 0.22, t_sing_end)
        out.append((t_cur, max(0.12, t_nxt - t_cur)))
    return out


def snap_lyrics_to_playing_beats(
    measures: Sequence[MeasureSpec],
    beats_per_measure: int = 4,
) -> None:
    """Magnet-snap lyric tokens within ±0.28 beats onto the exact guitar TAB attack beat
    (or vocal Jianpu melody beat) so each lyric sits right under the strum/pluck where it's sung!"""
    for m in measures:
        if not m.lyrics:
            continue
        ev_beats = sorted({round(ev.beat_offset, 3) for ev in m.events if ev.event_type != "rest"})
        jp_beats = sorted({round(j.beat_offset, 3) for j in m.jianpu if j.degree != "0"})

        snapped_beats: List[float] = []
        for idx, tok in enumerate(m.lyrics):
            raw_b = float(tok.beat_offset)
            chosen = raw_b
            # 1. Prefer snapping to an exact guitar TAB playing beat within ±0.28 beats
            if ev_beats:
                cand_ev = min(ev_beats, key=lambda b: abs(b - raw_b))
                if abs(cand_ev - raw_b) <= 0.28:
                    chosen = cand_ev
            # 2. Otherwise try vocal Jianpu melody onset within ±0.24 beats
            if chosen == raw_b and jp_beats:
                cand_jp = min(jp_beats, key=lambda b: abs(b - raw_b))
                if abs(cand_jp - raw_b) <= 0.24:
                    chosen = cand_jp
            # 3. Clean 16th-note quantization fallback
            if chosen == raw_b:
                chosen = round(raw_b * 4.0) / 4.0

            # Preserve strict monotonic order (prevent two words stacking on the exact same beat)
            if snapped_beats and chosen <= snapped_beats[-1] + 0.12:
                # Only allow advancing if next distinct TAB beat is close, else nudge by 0.25 beat
                later_evs = [b for b in ev_beats if snapped_beats[-1] + 0.12 < b <= raw_b + 0.35]
                chosen = later_evs[0] if later_evs else round(snapped_beats[-1] + 0.25, 3)

            chosen = round(max(0.0, min(beats_per_measure - 0.125, chosen)), 3)
            snapped_beats.append(chosen)
            tok.beat_offset = chosen


def align_lyrics_to_measures(
    lyrics_text: str,
    measure_bounds: Sequence[Tuple[float, float]],
    measure_sections: Sequence[SectionType],
    beats_per_measure: int = 4,
    song_duration: float = 0.0,
    vocals_audio: Optional[np.ndarray] = None,
    sr: int = 22050,
) -> Dict[int, List[LyricToken]]:
    """Align LRC-timed or plain-text lyrics onto exact measures and beat offsets.

    When `vocals_audio` is provided, uses real vocal singing energy + syllable onsets from the
    isolated vocals stem so words align to actual singing moments rather than naive uniform spacing!
    """
    if not lyrics_text or not lyrics_text.strip() or not measure_bounds:
        return {}

    total_dur = song_duration or measure_bounds[-1][1]
    lrc_lines = parse_lrc(lyrics_text, total_dur)
    result: Dict[int, List[LyricToken]] = {i: [] for i in range(len(measure_bounds))}

    if lrc_lines:
        for line in lrc_lines:
            tokens = _tokenize_lyric_text(line.text)
            if not tokens:
                continue
            # Snap line start forward if it falls within 140ms before a measure downbeat
            line_start = line.start_time
            for m_start, _ in measure_bounds:
                if 0.0 < (m_start - line_start) <= 0.14:
                    line_start = m_start
                    break

            timed_tokens = _estimate_vocal_token_times(
                line_start=line_start,
                line_end=max(line_start + 0.35, line.end_time),
                n_tokens=len(tokens),
                vocals_audio=vocals_audio,
                sr=sr,
            )

            for tok, (t_tok, dt) in zip(tokens, timed_tokens):
                # Find enclosing measure
                m_idx = None
                for i, (m_start, m_end) in enumerate(measure_bounds):
                    if m_start <= t_tok < m_end:
                        m_idx = i
                        break
                if m_idx is None:
                    # Handle very start before measure 0
                    if t_tok < measure_bounds[0][0] and (measure_bounds[0][0] - t_tok) <= 0.25:
                        m_idx = 0
                    else:
                        continue
                m_start, m_end = measure_bounds[m_idx]
                m_dur = max(1e-3, m_end - m_start)
                beat_off = max(
                    0.0,
                    min(beats_per_measure - 0.125, ((t_tok - m_start) / m_dur) * beats_per_measure),
                )
                dur_beats = max(0.2, (dt / m_dur) * beats_per_measure)
                result[m_idx].append(
                    LyricToken(
                        text=tok,
                        beat_offset=round(beat_off, 3),
                        duration_beats=round(dur_beats, 3),
                    )
                )
        return result

    # Plain-text fallback: distribute non-empty lines across vocal measures (skip intro/outro)
    plain_lines = [ln.strip() for ln in lyrics_text.splitlines() if ln.strip()]
    vocal_measures = [
        i for i, sec in enumerate(measure_sections)
        if sec not in {"intro", "interlude", "outro"}
    ]
    if not vocal_measures:
        vocal_measures = list(range(len(measure_bounds)))

    if not plain_lines:
        return result

    measures_per_line = max(1.0, len(vocal_measures) / len(plain_lines))
    for line_idx, line_str in enumerate(plain_lines):
        tokens = _tokenize_lyric_text(line_str)
        if not tokens:
            continue
        start_slot = int(round(line_idx * measures_per_line))
        end_slot = min(len(vocal_measures), max(start_slot + 1, int(round((line_idx + 1) * measures_per_line))))
        target_ms = vocal_measures[start_slot:end_slot]
        if not target_ms:
            continue
        total_beats = len(target_ms) * beats_per_measure
        step = (total_beats * 0.9) / len(tokens)
        for t_idx, tok in enumerate(tokens):
            global_beat = t_idx * step
            local_m = min(len(target_ms) - 1, int(global_beat // beats_per_measure))
            local_beat = global_beat - local_m * beats_per_measure
            result[target_ms[local_m]].append(
                LyricToken(
                    text=tok,
                    beat_offset=round(local_beat, 3),
                    duration_beats=round(step, 3),
                )
            )
    return result
