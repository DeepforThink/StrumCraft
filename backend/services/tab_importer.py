"""Universal Guitar TAB Importer (JSON / Standard 6-Line ASCII TAB / MusicXML).

Designed so tabs generated externally by frontier models (e.g. Codex + GPT-6.3 Astra,
Gemini Web, or Guitar Pro MusicXML exports) can be dropped straight into StrumCraft's
interactive TAB + glowing rosewood fretboard + Karplus-Strong playback studio with ZERO
rule-based distortion.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from backend.schema import DifficultyLevel, SongSpec
from backend.services.multimodal_audio_llm import hydrate_llm_json_to_song_spec

_CHORD_TOKEN_RE = re.compile(r"\b([A-G][b#]?(?:maj7|maj9|m7b5|m7|m9|m6|dim7|dim|aug|sus2|sus4|add9|m|7|9|6)?(?:/[A-G][b#]?)?)\b")
_ASCII_STRING_RE = re.compile(r"^\s*([eBGDAE1-6])\s*\|(.*)$")


def _parse_ascii_guitar_tab(
    text: str,
    *,
    bpm: float = 90.0,
    play_key: str = "C",
    capo: int = 0,
    beats_per_measure: int = 4,
) -> Dict[str, Any]:
    """Parse standard 6-line ASCII guitar TAB blocks (`e|...|` down to `E|...|`) with optional
    chord symbols & section headers above each block."""
    lines = text.splitlines()
    # Extract metadata hints from header text if present (e.g. "BPM: 81", "Capo: 1", "Key: Ab")
    m_bpm = re.search(r"(?:BPM|Tempo)\s*[:：=]?\s*(\d{2,3}(?:\.\d+)?)", text, re.I)
    if m_bpm:
        bpm = float(m_bpm.group(1))
    m_capo = re.search(r"Capo\s*[:：=]?\s*(\d{1,2})", text, re.I)
    if m_capo:
        capo = int(m_capo.group(1))
    m_key = re.search(r"(?:Key|调式|原调)\s*[:：=]?\s*([A-G][b#]?m?)", text)
    if m_key:
        play_key = m_key.group(1)

    measures_out: List[Dict[str, Any]] = []
    cur_section = "verse"
    sec_map = {
        "intro": "intro", "前奏": "intro",
        "verse": "verse", "主歌": "verse",
        "pre-chorus": "pre_chorus", "pre_chorus": "pre_chorus", "预副歌": "pre_chorus",
        "chorus": "chorus", "副歌": "chorus",
        "bridge": "bridge", "桥段": "bridge",
        "interlude": "interlude", "间奏": "interlude",
        "outro": "outro", "尾奏": "outro",
    }

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        low = line.lower()
        for k, v in sec_map.items():
            if re.search(rf"(?:\[|【|^|\s){re.escape(k)}(?:\]|】|:|：|\s|$)", low):
                cur_section = v
                break

        # Detect start of a 6-string ASCII TAB block
        if _ASCII_STRING_RE.match(line):
            block_rows: List[str] = []
            j = i
            while j < n and len(block_rows) < 6:
                m_row = _ASCII_STRING_RE.match(lines[j])
                if m_row:
                    block_rows.append(m_row.group(2))
                    j += 1
                else:
                    break
            if len(block_rows) == 6:
                # Look 1-2 lines above the TAB block for chord labels aligned by character column
                chord_line = ""
                for back in (1, 2):
                    if i - back >= 0 and not _ASCII_STRING_RE.match(lines[i - back]):
                        cand = lines[i - back]
                        if _CHORD_TOKEN_RE.search(cand) and not cand.strip().startswith("["):
                            chord_line = cand
                            break

                # Split all 6 rows on vertical bar '|' boundaries
                split_rows = [r.split("|") for r in block_rows]
                n_bars = min(len(sr) for sr in split_rows)
                # Compute column offset of each bar inside the row to align chords above
                col_offset = 2  # approximate "e|" prefix
                for b_idx in range(n_bars):
                    seg6 = [split_rows[s][b_idx] for s in range(6)]
                    bar_w = max((len(s) for s in seg6), default=0)
                    if bar_w < 3 or all(set(s.strip()) <= {"-", " ", ""} for s in seg6):
                        col_offset += bar_w + 1
                        continue

                    # Pad all 6 strings to equal width
                    seg6 = [s.ljust(bar_w, "-") for s in seg6]

                    # Extract chord(s) above this measure's column span
                    bar_chords: List[Dict[str, Any]] = []
                    if chord_line:
                        for cm in _CHORD_TOKEN_RE.finditer(chord_line):
                            c_pos = cm.start()
                            if (col_offset - 2) <= c_pos < (col_offset + bar_w + 1):
                                rel_b = max(0.0, (c_pos - col_offset) / max(1, bar_w)) * float(beats_per_measure)
                                qb = round(rel_b * 2.0) / 2.0
                                qb = max(0.0, min(float(beats_per_measure) - 0.5, qb))
                                bar_chords.append({"beat": qb, "symbol": cm.group(1)})
                    if not bar_chords and measures_out and measures_out[-1]["chords"]:
                        bar_chords = [{"beat": 0.0, "symbol": measures_out[-1]["chords"][-1]["symbol"]}]

                    # Scan columns left-to-right for notes (including 2-digit frets like 10..24 and 'x' slaps)
                    col_notes: Dict[int, List[Tuple[int, int, Optional[str]]]] = {}
                    for s_idx in range(6):
                        string_num = s_idx + 1  # row 0 = string 1 (high e), row 5 = string 6 (low E)
                        row_str = seg6[s_idx]
                        c = 0
                        while c < bar_w:
                            ch = row_str[c]
                            if ch.isdigit():
                                num_str = ch
                                c_next = c + 1
                                if c_next < bar_w and row_str[c_next].isdigit():
                                    num_str += row_str[c_next]
                                    c_next += 1
                                fret = int(num_str)
                                tech = None
                                if c > 0 and row_str[c - 1] in {"h", "H"}:
                                    tech = "hammer"
                                elif c > 0 and row_str[c - 1] in {"p", "P"}:
                                    tech = "pull"
                                elif c > 0 and row_str[c - 1] in {"/", "\\", "s"}:
                                    tech = "slide"
                                if 0 <= fret <= 24:
                                    col_notes.setdefault(c, []).append((string_num, fret, tech))
                                c = c_next
                            elif ch in {"x", "X"}:
                                col_notes.setdefault(c, []).append((string_num, 0, "slap"))
                                c += 1
                            else:
                                c += 1

                    events: List[Dict[str, Any]] = []
                    for col in sorted(col_notes.keys()):
                        items = col_notes[col]
                        rel_beat = (col / max(1, bar_w)) * float(beats_per_measure)
                        qb = round(rel_beat * 4.0) / 4.0
                        qb = max(0.0, min(float(beats_per_measure) - 0.25, qb))
                        is_slap = all(t == "slap" for _, _, t in items)
                        if is_slap:
                            events.append(
                                {
                                    "beat": qb,
                                    "dur": 0.5,
                                    "type": "pluck",
                                    "notes": [[s, 0] for s, _, _ in items[:3]],
                                    "tech": "slap",
                                    "accent": 0.72,
                                }
                            )
                        else:
                            pitched = [(s, f, t) for s, f, t in items if t != "slap"]
                            tech = next((t for _, _, t in pitched if t), "normal")
                            et = "strum_down" if len(pitched) >= 4 else "pluck"
                            events.append(
                                {
                                    "beat": qb,
                                    "dur": 0.5,
                                    "type": et,
                                    "notes": [[s, f] for s, f, _ in sorted(pitched, key=lambda x: -x[0])],
                                    "tech": tech,
                                    "accent": 0.85 if qb <= 0.05 else 0.78,
                                }
                            )

                    measures_out.append(
                        {
                            "index": len(measures_out),
                            "section": cur_section,
                            "pattern_name": "导入六线谱",
                            "chords": bar_chords or [{"beat": 0.0, "symbol": play_key}],
                            "events": events,
                        }
                    )
                    col_offset += bar_w + 1
                i = j
                continue
        i += 1

    if not measures_out:
        raise ValueError("未在文本中识别到有效的 6 行标准 ASCII 六线谱（需要 e| B| G| D| A| E| 格式）")

    return {
        "meta": {
            "bpm": bpm,
            "beats_per_measure": beats_per_measure,
            "original_key": play_key,
            "play_key": play_key,
            "capo": capo,
            "has_original_guitar": True,
            "guitar_play_style": "fingerstyle",
            "summary_zh": f"由标准 ASCII 六线谱直接导入（共 {len(measures_out)} 小节，完整保留原始指法）。",
        },
        "measures": measures_out,
    }


def _parse_musicxml_tab(
    xml_text: str,
    *,
    bpm: float = 90.0,
    play_key: str = "C",
    capo: int = 0,
    beats_per_measure: int = 4,
) -> Dict[str, Any]:
    """Parse MusicXML guitar TAB (`<technical><string><fret>` + `<harmony>`)."""
    root = ET.fromstring(xml_text)

    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    divisions = 1
    measures_out: List[Dict[str, Any]] = []
    for m_el in root.iter():
        if _strip_ns(m_el.tag) != "measure":
            continue
        cur_beat = 0.0
        last_beat = 0.0
        by_beat: Dict[float, List[List[int]]] = {}
        bar_chords: List[Dict[str, Any]] = []

        for child in m_el:
            ctag = _strip_ns(child.tag)
            if ctag == "attributes":
                for sub in child:
                    if _strip_ns(sub.tag) == "divisions" and sub.text:
                        divisions = max(1, int(sub.text))
                    elif _strip_ns(sub.tag) == "time":
                        for ts in sub:
                            if _strip_ns(ts.tag) == "beats" and ts.text:
                                b_val = int(ts.text)
                                if b_val in {3, 4, 6}:
                                    beats_per_measure = b_val
            elif ctag == "sound" and child.attrib.get("tempo"):
                try:
                    bpm = float(child.attrib["tempo"])
                except Exception:
                    pass
            elif ctag == "harmony":
                r_step = r_alt = kind = ""
                for sub in child:
                    st = _strip_ns(sub.tag)
                    if st == "root":
                        for rs in sub:
                            if _strip_ns(rs.tag) == "root-step" and rs.text:
                                r_step = rs.text.strip()
                            elif _strip_ns(rs.tag) == "root-alter" and rs.text:
                                a = int(rs.text)
                                r_alt = "#" if a > 0 else ("b" if a < 0 else "")
                    elif st == "kind" and sub.text:
                        kind = sub.text.strip().lower()
                if r_step:
                    q_map = {"major": "", "minor": "m", "major-seventh": "maj7", "minor-seventh": "m7", "dominant": "7"}
                    sym = f"{r_step}{r_alt}{q_map.get(kind, '')}"
                    bar_chords.append({"beat": round(cur_beat, 2), "symbol": sym})
            elif ctag == "note":
                is_chord = any(_strip_ns(s.tag) == "chord" for s in child)
                is_rest = any(_strip_ns(s.tag) == "rest" for s in child)
                dur_el = next((s for s in child if _strip_ns(s.tag) == "duration"), None)
                dur_b = (int(dur_el.text) / float(divisions)) if (dur_el is not None and dur_el.text) else 0.5
                note_b = last_beat if is_chord else cur_beat
                if not is_rest:
                    sf_pair = None
                    for s in child.iter():
                        if _strip_ns(s.tag) == "technical":
                            st_el = next((x for x in s if _strip_ns(x.tag) == "string"), None)
                            fr_el = next((x for x in s if _strip_ns(x.tag) == "fret"), None)
                            if st_el is not None and fr_el is not None and st_el.text and fr_el.text:
                                sf_pair = [int(st_el.text), int(fr_el.text)]
                    if sf_pair:
                        qb = round(note_b * 4.0) / 4.0
                        by_beat.setdefault(qb, []).append(sf_pair)
                if not is_chord:
                    last_beat = cur_beat
                    cur_beat += dur_b

        events = [
            {
                "beat": qb,
                "dur": 0.5,
                "type": "strum_down" if len(ns) >= 4 else "pluck",
                "notes": sorted(ns, key=lambda x: -x[0]),
                "tech": "normal",
                "accent": 0.85 if qb <= 0.05 else 0.78,
            }
            for qb, ns in sorted(by_beat.items())
        ]
        if events or bar_chords:
            measures_out.append(
                {
                    "index": len(measures_out),
                    "section": "verse",
                    "pattern_name": "导入 MusicXML",
                    "chords": bar_chords or [{"beat": 0.0, "symbol": play_key}],
                    "events": events,
                }
            )

    if not measures_out:
        raise ValueError("MusicXML 文件中未找到包含指板弦/品（<string>/<fret>）或和弦的小节")
    return {
        "meta": {
            "bpm": bpm,
            "beats_per_measure": beats_per_measure,
            "original_key": play_key,
            "play_key": play_key,
            "capo": capo,
            "has_original_guitar": True,
            "guitar_play_style": "fingerstyle",
            "summary_zh": f"由 MusicXML 六线谱直接导入（共 {len(measures_out)} 小节，完整保留原始指法）。",
        },
        "measures": measures_out,
    }


def import_external_tab_to_song_spec(
    tab_content: str,
    *,
    song_id: str,
    title: str = "导入吉他谱",
    artist: str = "Unknown Artist",
    duration: float = 0.0,
    bpm: float = 90.0,
    play_key: str = "C",
    capo: Optional[int] = None,
    beats_per_measure: int = 4,
    difficulty: DifficultyLevel = "standard",
    lyrics_text: str = "",
    audio_url: Optional[str] = None,
) -> SongSpec:
    """Auto-detect & import JSON (SongSpec or compact LLM JSON), standard 6-line ASCII TAB,
    or MusicXML directly into a playable StrumCraft `SongSpec`."""
    raw = (tab_content or "").strip()
    if not raw:
        raise ValueError("导入的谱面内容为空")

    # 1. JSON (Full SongSpec OR compact LLM JSON)
    cleaned_json = re.sub(r"```(?:json)?", "", raw).strip()
    if cleaned_json.startswith("{"):
        parsed = json.loads(cleaned_json)
        if isinstance(parsed, dict) and "meta" in parsed and "measures" in parsed and "diagnostics" in parsed:
            spec = SongSpec.model_validate(parsed)
            spec.meta.song_id = song_id
            if title:
                spec.meta.title = title
            if artist and artist != "Unknown Artist":
                spec.meta.artist = artist
            if audio_url:
                spec.meta.audio_url = audio_url
            return spec
        return hydrate_llm_json_to_song_spec(
            parsed,
            song_id=song_id,
            title=title,
            artist=artist,
            duration=duration,
            beats_per_measure=beats_per_measure,
            capo_override=capo,
            difficulty=difficulty,
            lyrics_text=lyrics_text,
            audio_url=audio_url,
            model_label="imported_json",
        )

    # 2. MusicXML
    if raw.startswith("<?xml") or "<score-partwise" in raw[:400]:
        parsed = _parse_musicxml_tab(
            raw,
            bpm=bpm,
            play_key=play_key,
            capo=capo or 0,
            beats_per_measure=beats_per_measure,
        )
        return hydrate_llm_json_to_song_spec(
            parsed,
            song_id=song_id,
            title=title,
            artist=artist,
            duration=duration,
            beats_per_measure=beats_per_measure,
            capo_override=capo,
            difficulty=difficulty,
            lyrics_text=lyrics_text,
            audio_url=audio_url,
            model_label="imported_musicxml",
        )

    # 3. Standard 6-line ASCII Guitar TAB
    parsed = _parse_ascii_guitar_tab(
        raw,
        bpm=bpm,
        play_key=play_key,
        capo=capo or 0,
        beats_per_measure=beats_per_measure,
    )
    return hydrate_llm_json_to_song_spec(
        parsed,
        song_id=song_id,
        title=title,
        artist=artist,
        duration=duration,
        beats_per_measure=beats_per_measure,
        capo_override=capo,
        difficulty=difficulty,
        lyrics_text=lyrics_text,
        audio_url=audio_url,
        model_label="imported_ascii_tab",
    )
