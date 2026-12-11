from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.arranger.theory import FLAT_NAMES, NOTE_TO_PC, SHARP_NAMES, chord_pitch_classes, parse_chord
from backend.audio.polyphonic_guitar import note_onset_latency_sec
from backend.schema import ChordSpan, SongMusicProfile

# Genre display metadata
GENRE_META: Dict[str, Tuple[str, str]] = {
    "rnb_soul": ("R&B / Neo-Soul", "节奏布鲁斯・灵魂乐"),
    "folk_acoustic": ("Acoustic Folk", "原声民谣・木吉他弹唱"),
    "mandopop_ballad": ("Pop Ballad", "流行抒情・钢琴/吉他弹唱"),
    "synth_pop": ("Modern Pop", "现代流行・电子/合成器流行"),
    "indie_alt": ("Indie / Alternative", "独立流行・另类吉他"),
    "bossa_jazz": ("Jazz / Bossa", "轻爵士・波萨诺瓦"),
}

# Roman numeral labels by scale degree interval from tonic (major vs minor key)
_MAJOR_DEGREE_ROMAN: Dict[Tuple[int, bool], str] = {
    (0, False): "I",
    (2, True): "ii",
    (2, False): "II",      # secondary dominant V/V (iconic in R&B!)
    (4, True): "iii",
    (4, False): "III",     # secondary dominant V/vi (iconic in R&B/Pop!)
    (5, False): "IV",
    (5, True): "iv",       # modal interchange minor plagal
    (7, False): "V",
    (7, True): "v",
    (9, True): "vi",
    (9, False): "VI",      # secondary dominant V/ii
    (10, False): "bVII",   # rock/indie modal chord
    (8, False): "bVI",
    (3, False): "bIII",
    (11, True): "vii°",
}

_MINOR_DEGREE_ROMAN: Dict[Tuple[int, bool], str] = {
    (0, True): "i",
    (2, True): "ii°",
    (3, False): "III",
    (5, True): "iv",
    (5, False): "IV",
    (7, True): "v",
    (7, False): "V",
    (8, False): "VI",
    (10, False): "VII",
}

# Classic progression signature templates (major degrees, base numeral without 7)
_FAMOUS_PROGRESSIONS: List[Tuple[str, Tuple[str, ...]]] = [
    ("经典 1–6–4–5 流行进行", ("I", "vi", "IV", "V")),
    ("经典 1–5–6–4 流行进行", ("I", "V", "vi", "IV")),
    ("黄金 4–5–3–6 抒情进行", ("IV", "V", "iii", "vi")),
    ("卡农 1–5–6–3–4 进行", ("I", "V", "vi", "iii", "IV")),
    ("华语 6–4–1–5 副歌进行", ("vi", "IV", "I", "V")),
    ("复古 R&B I–vi–II–ii 律动进行", ("I", "vi", "II", "ii")),
    ("灵魂乐 ii7–V–Imaj7–vi7 经典进行", ("ii", "V", "I", "vi")),
    ("灵魂乐 IV–V–iii–vi 扩展进行", ("IV", "V", "iii", "vi")),
    ("爵士 ii–V–I 终止进行", ("ii", "V", "I")),
]


def _key_tonic_and_mode(key_name: str) -> Tuple[int, bool]:
    is_minor = key_name.endswith("m")
    root = key_name[:-1] if is_minor else key_name
    return NOTE_TO_PC.get(root, 0), is_minor


def chord_to_roman(symbol: str, key_name: str) -> str:
    """Convert a chord symbol (e.g., 'Fm7', 'Bb7', 'Dbmaj7') to Roman numeral in `key_name`."""
    if not symbol or symbol == "N":
        return ""
    parsed = parse_chord(symbol)
    if parsed is None:
        return ""
    tonic_pc, is_minor_key = _key_tonic_and_mode(key_name)
    interval = (parsed.root_pc - tonic_pc) % 12
    is_minor_ch = parsed.quality.startswith("m") and not parsed.quality.startswith("maj")

    table = _MINOR_DEGREE_ROMAN if is_minor_key else _MAJOR_DEGREE_ROMAN
    base = table.get((interval, is_minor_ch))
    if base is None:
        base = table.get((interval, not is_minor_ch), "?")

    # Append meaningful color suffix (maj7 / 7 / m7 -> '7' on minor numeral)
    q = parsed.quality
    if "maj7" in q:
        return f"{base}maj7"
    if "7" in q:
        return f"{base}7"
    if "sus" in q:
        return f"{base}{q}"
    return base


def compute_stem_mix_ratios(
    vocals: Optional[np.ndarray],
    guitar: Optional[np.ndarray],
    piano: Optional[np.ndarray],
    bass: Optional[np.ndarray],
    drums: Optional[np.ndarray],
    other: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute normalized [0..1] stem energy shares for UI instrumentation display & genre classification."""
    def _rms(arr: Optional[np.ndarray]) -> float:
        if arr is None or len(arr) == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))

    raw = {
        "vocals": _rms(vocals),
        "guitar": _rms(guitar),
        "piano": _rms(piano),
        "bass": _rms(bass),
        "drums": _rms(drums),
        "other": _rms(other),
    }
    total = sum(raw.values()) + 1e-6
    return {k: round(v / total, 3) for k, v in raw.items()}


def infer_genre_and_profile(
    original_key: str,
    play_key: str,
    capo: int,
    bpm: float,
    measures_orig_chords: Sequence[Sequence[ChordSpan]],
    guitar_presence: float,
    guitar_play_style: str = "mixed",
    has_mute_groove: bool = False,
    has_slap_groove: bool = False,
    stem_mix: Optional[Dict[str, float]] = None,
) -> SongMusicProfile:
    """Analyze harmonic vocabulary, rhythm feel, and instrumentation to classify song genre
    and produce music-theory context & playing guidance.
    """
    mix = stem_mix or {
        "guitar": round(min(0.65, guitar_presence * 0.55), 3),
        "vocals": 0.25,
        "bass": 0.12,
        "drums": 0.18 if guitar_presence < 0.5 else 0.08,
        "piano": 0.12 if guitar_presence < 0.4 else 0.04,
        "other": 0.05,
    }

    # Flatten non-'N' chord sequence (deduplicated consecutive chords for progression analysis)
    flat_chords: List[str] = []
    for mc in measures_orig_chords:
        for ch in mc:
            if ch.symbol and ch.symbol != "N":
                flat_chords.append(ch.symbol)

    seq_dedup: List[str] = []
    for sym in flat_chords:
        if not seq_dedup or seq_dedup[-1] != sym:
            seq_dedup.append(sym)

    roman_seq = [chord_to_roman(s, original_key) for s in seq_dedup if chord_to_roman(s, original_key)]
    base_roman_seq = [
        r.replace("maj7", "").replace("7", "").replace("sus4", "").replace("sus2", "")
        for r in roman_seq
    ]

    # Measure harmonic sophistication (7th chords, secondary dominants, chord variety)
    total_ch = max(1, len(flat_chords))
    seventh_cnt = sum(1 for s in flat_chords if "7" in s or "maj" in s or "add9" in s)
    seventh_ratio = seventh_cnt / total_ch
    unique_count = len(set(flat_chords))

    sec_dom_cnt = sum(1 for r in roman_seq if r in {"II", "II7", "III", "III7", "VI", "VI7"})
    sec_dom_ratio = sec_dom_cnt / max(1, len(roman_seq))

    drums_share = mix.get("drums", 0.0)
    piano_share = mix.get("piano", 0.0)
    guitar_share = max(mix.get("guitar", 0.0), guitar_presence * 0.55)

    # Score the 6 genres using transparent musicological features
    scores: Dict[str, float] = {
        "rnb_soul": 0.0,
        "folk_acoustic": 0.0,
        "mandopop_ballad": 0.0,
        "synth_pop": 0.0,
        "indie_alt": 0.0,
        "bossa_jazz": 0.0,
    }

    # R&B / Neo-Soul: 62..96 BPM, 7th chords / secondary dominants / slap or mute groove
    if 60 <= bpm <= 98:
        scores["rnb_soul"] += 1.2
    scores["rnb_soul"] += 3.2 * seventh_ratio + 2.6 * sec_dom_ratio
    if has_slap_groove:
        scores["rnb_soul"] += 1.8
    if has_mute_groove and bpm <= 92:
        scores["rnb_soul"] += 0.9

    # Jazz / Bossa: very high 7th density + high chord variety
    if seventh_ratio >= 0.45 and unique_count >= 7:
        scores["bossa_jazz"] += 2.8 + 1.5 * seventh_ratio

    # Acoustic Folk: high guitar presence, low drums, clean triads
    scores["folk_acoustic"] += 2.6 * guitar_presence + (1.2 if drums_share < 0.14 else 0.0)
    if seventh_ratio < 0.20:
        scores["folk_acoustic"] += 0.9

    # Mandopop / Pop Ballad: slow-mid tempo, piano presence, classic 4536/1645 progressions
    if 62 <= bpm <= 96:
        scores["mandopop_ballad"] += 1.0
    scores["mandopop_ballad"] += 2.8 * piano_share + (0.8 if drums_share < 0.25 else 0.0)
    if unique_count >= 5 and seventh_ratio < 0.35:
        scores["mandopop_ballad"] += 0.6

    # Modern Synth Pop: strong drums/bass, fast-mid tempo, concise 4-chord diatonic loop
    if bpm >= 90:
        scores["synth_pop"] += 1.4
    scores["synth_pop"] += 2.8 * drums_share + (1.3 if unique_count <= 5 else 0.0)
    if guitar_presence < 0.45:
        scores["synth_pop"] += 1.0
    if seventh_ratio < 0.15:
        scores["synth_pop"] += 0.7

    # Indie / Alternative Guitar: guitar-forward + modal/non-diatonic triads + medium drums/bass
    if guitar_presence >= 0.50 and drums_share < 0.22 and 70 <= bpm <= 115:
        scores["indie_alt"] += 1.6
    if has_slap_groove and seventh_ratio < 0.22:
        scores["indie_alt"] += 1.3

    genre_id = max(scores.items(), key=lambda kv: kv[1])[0]
    genre_en, genre_zh = GENRE_META[genre_id]

    # Detect most prominent 4-chord Roman progression motif
    prog_name = ""
    base_str = " ".join(base_roman_seq)
    for label, pat in _FAMOUS_PROGRESSIONS:
        if " ".join(pat) in base_str:
            prog_name = label
            break

    # Extract top recurring 4-step Roman progression window for clear display
    roman_summary = ""
    if len(roman_seq) >= 4:
        win_counts: Counter[Tuple[str, ...]] = Counter()
        for i in range(len(roman_seq) - 3):
            w = tuple(roman_seq[i : i + 4])
            if len(set(w)) >= 3:
                win_counts[w] += 1
        if win_counts:
            top_win = win_counts.most_common(1)[0][0]
            roman_summary = " → ".join(top_win)
    if not roman_summary and roman_seq:
        roman_summary = " → ".join(roman_seq[:6])

    # Build concise tags
    tags: List[str] = [f"{int(round(bpm))} BPM"]
    if guitar_presence >= 0.65:
        tags.append("原声/木吉他主导")
    elif guitar_presence >= 0.35:
        tags.append("吉他融合编曲")
    else:
        tags.append("非吉他原曲改编")

    # Respect classified guitar_play_style boundaries: pure strumming songs never get labeled as fingerstyle slap!
    effective_slap = bool(has_slap_groove and guitar_play_style != "strum")
    if guitar_play_style == "strum":
        if has_mute_groove or has_slap_groove:
            tags.append("16分切音扫弦")
        else:
            tags.append("扫弦律动主导")
    elif effective_slap:
        tags.append("指弹拍弦律动")
    elif has_mute_groove:
        tags.append("16分切音扫弦")
    elif guitar_play_style == "arpeggio":
        tags.append("分解和弦主导")

    if seventh_ratio >= 0.25:
        tags.append("丰富七和弦色彩")
    elif unique_count <= 5:
        tags.append("极简四和弦循环")
    if prog_name:
        tags.append(prog_name)

    # Craft concise Chinese music-theory introduction & playing advice
    capo_tip = (
        f"建议夹 Capo {capo} 品采用 {play_key} 调指法弹奏"
        if capo > 0
        else f"建议不夹变调夹直接用 {play_key} 调原把位弹奏"
    )
    if genre_id == "rnb_soul":
        summary = (
            f"本曲属于典型的 {genre_en}（{genre_zh}）风格，原调 {original_key}，"
            f"核心和声包含较多七和弦与离调色彩（常见级数：{roman_summary or 'I → vi7 → ii7 → V'}）。"
            f"{capo_tip}，右手注意切分重拍与{'拇指拍弦（拍✕）' if effective_slap else '轻快切音扫弦'}的松弛感。"
        )
        prior_desc = (
            "弹奏要点：突出七和弦（maj7 / m7）的松弛延音，反拍轻带拍弦或切分律动。"
            if effective_slap
            else "弹奏要点：保持稳定 16 分扫弦摆动与切音律动，清晰带出七和弦色彩。"
        )
    elif genre_id == "indie_alt":
        summary = (
            f"本曲偏向 {genre_en}（{genre_zh}）气质，原调 {original_key}，吉他声部空间感强且{'带有明显指弹拍弦（拍✕）与反拍抓弦' if effective_slap else '注重干净分解与延音共鸣'}。"
            f"{capo_tip}，保持左手和弦手型稳定，让每根弦自然延音即可还原原曲氛围。"
        )
        prior_desc = "弹奏要点：保持开放或中把位手型稳定，让各弦自然留白延音。"
    elif genre_id == "synth_pop":
        summary = (
            f"本曲为节奏明快的 {genre_en}（{genre_zh}），原调 {original_key}，鼓组与低音占比高，"
            f"核心采用精炼的四和弦循环（{roman_summary or 'I → vi → IV → V'}）。"
            f"{capo_tip}，用干脆的民谣/流行扫弦就能轻松撑起整首弹唱的律动。"
        )
        prior_desc = "弹奏要点：右手保持稳定八分或十六分扫弦摆动，副歌适当加重下扫力度。"
    elif genre_id == "folk_acoustic":
        summary = (
            f"本曲是原汁原味的 {genre_en}（{genre_zh}），原调 {original_key}，原曲木吉他声部清晰突出。"
            f"{capo_tip}，主歌以清晰分解和弦托底，副歌自然过渡到开放把位扫弦即可完整呈现原曲质感。"
        )
        prior_desc = "弹奏要点：主歌分解清晰突出低音根音，段落过渡处留意斜杠低音下行连接。"
    elif genre_id == "bossa_jazz":
        summary = (
            f"本曲带有明显的 {genre_en}（{genre_zh}）和声色彩，原调 {original_key}，大量使用七和弦与延伸和弦进行（{roman_summary}）。"
            f"{capo_tip}，推荐尝试轻柔抓弦或摇摆切分律动。"
        )
        prior_desc = "弹奏要点：使用精简高把位七和弦把位，右手轻抓高音三弦突出摇摆感。"
    else:
        summary = (
            f"本曲属于 {genre_en}（{genre_zh}）风格，原调 {original_key}，旋律线条抒情连贯"
            f"（核心级数：{roman_summary or 'IV → V → iii → vi'}）。"
            f"{capo_tip}，注意副歌情绪推起时与主歌分解和弦的强弱对比。"
        )
        prior_desc = "弹奏要点：主歌轻柔分解托底，副歌转为宽广扫弦拉开强弱对比。"

    return SongMusicProfile(
        genre_id=genre_id,
        genre_en=genre_en,
        genre_zh=genre_zh,
        tags=tags[:5],
        progression_roman=roman_summary,
        progression_name=prog_name or None,
        summary_zh=summary,
        theory_prior_note=prior_desc,
        seventh_chord_ratio=round(seventh_ratio, 3),
        stem_mix=mix,
    )


def build_music_theory_log_priors(
    idx_to_chord: Dict[int, str],
    original_key: str,
    genre_hint: str = "auto",
) -> np.ndarray:
    """Build a soft, music-theory-grounded log-prior vector over BTC's 170 chord states.
    Helps BTC-170 resolve ambiguous / noisy frames toward musically valid diatonic & genre-typical chords
    without overriding strong acoustic evidence!
    """
    priors = np.zeros(170, dtype=np.float32)
    tonic_pc, is_minor_key = _key_tonic_and_mode(original_key)

    # Core diatonic (interval, is_minor) sets
    if is_minor_key:
        diatonic_triads = {(0, True), (3, False), (5, True), (7, True), (7, False), (8, False), (10, False)}
        secondary_doms = {(2, False), (5, False)}
    else:
        diatonic_triads = {(0, False), (2, True), (4, True), (5, False), (7, False), (9, True)}
        secondary_doms = {(2, False), (4, False), (9, False)}  # II7, III7, VI7

    is_rnb_or_jazz = genre_hint in {"rnb_soul", "bossa_jazz"}
    is_pop_or_folk = genre_hint in {"synth_pop", "folk_acoustic", "mandopop_ballad"}

    for idx, lbl in idx_to_chord.items():
        if idx >= 168 or lbl in {"N", "X"}:
            continue
        if ":" in lbl:
            r_str, q_str = lbl.split(":", 1)
        else:
            r_str, q_str = lbl, "maj"

        r_pc = NOTE_TO_PC.get(r_str)
        if r_pc is None:
            continue
        interval = (r_pc - tonic_pc) % 12
        is_min = q_str.startswith("min")
        is_7th = "7" in q_str
        is_rare = any(tok in q_str for tok in ("aug", "dim", "hdim", "minmaj"))

        if (interval, is_min) in diatonic_triads:
            # Gentle diatonic boost (enough to break noisy ties, soft enough not to erase real modulations)
            priors[idx] += 0.22
            if is_rnb_or_jazz and is_7th:
                priors[idx] += 0.14
            elif is_pop_or_folk and q_str in {"maj", "min"}:
                priors[idx] += 0.10
        elif (interval, False) in secondary_doms and q_str in {"7", "maj"}:
            priors[idx] += 0.16 if is_rnb_or_jazz else 0.08
        elif interval == 5 and is_min and not is_minor_key:
            # Classic minor plagal iv / iv7 (hugely common in pop/R&B/indie)
            priors[idx] += 0.08

        if is_rare and not is_rnb_or_jazz:
            priors[idx] -= 0.25

    return priors


def _pc_name(pc: int, use_flats: bool) -> str:
    return (FLAT_NAMES if use_flats else SHARP_NAMES)[pc % 12]


def refine_chords_with_guitar_bass_theory(
    measures_chords: Sequence[Sequence[ChordSpan]],
    measure_bounds: Sequence[Tuple[float, float]],
    poly_guitar_notes: Sequence[object],
    original_key: str,
    beats_per_measure: int = 4,
) -> Tuple[List[List[ChordSpan]], int]:
    """Music-theory Guitar Bass-Root × Upper-Triad Fusion (山口和也 Rootless Equivalence Law):

    In fingerstyle R&B / Neo-Soul / acoustic pop (e.g. Frank Ocean 'Self Control'), the guitarist
    plucks a bass root on Beat 1 and then plucks the upper 3-note triad on Beats 2-4.
    Chroma-based chord models frequently hear the ringing upper triad and miss the true 7th chord:
      - Upper Major triad a minor 3rd above bass root -> true m7  (e.g. Bb bass + Db -> Bbm7; F bass + Ab -> Fm7)
      - Upper Minor triad a major 3rd above bass root -> true maj7 (e.g. Ab bass + Cm -> Abmaj7; C bass + Em -> Cmaj7)
      - Same root + strong upper 7th tone in Basic Pitch -> enrich triad to m7 / maj7!

    Returns (refined_measures_chords, num_chords_refined).
    """
    if not poly_guitar_notes or not measures_chords:
        return [list(mc) for mc in measures_chords], 0

    tonic_pc, is_minor_key = _key_tonic_and_mode(original_key)
    use_flats = original_key in {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm"}
    if is_minor_key:
        diatonic_minor_roots = {(tonic_pc + iv) % 12 for iv in (0, 5, 7)}
        diatonic_major_roots = {(tonic_pc + iv) % 12 for iv in (3, 8, 10)}
    else:
        diatonic_minor_roots = {(tonic_pc + iv) % 12 for iv in (2, 4, 9)}  # ii, iii, vi
        diatonic_major_roots = {(tonic_pc + iv) % 12 for iv in (0, 5)}     # I, IV

    bp_latency = note_onset_latency_sec(poly_guitar_notes)
    refined_all: List[List[ChordSpan]] = []
    refined_count = 0

    for m_idx, spans in enumerate(measures_chords):
        if m_idx >= len(measure_bounds) or not spans:
            refined_all.append(list(spans))
            continue

        t0, t1 = measure_bounds[m_idx]
        m_dur = max(0.25, t1 - t0)
        new_spans: List[ChordSpan] = []

        for span in spans:
            if not span.symbol or span.symbol == "N":
                new_spans.append(span)
                continue
            parsed = parse_chord(span.symbol)
            if parsed is None:
                new_spans.append(span)
                continue

            s_start = t0 + (span.beat_offset / beats_per_measure) * m_dur
            s_end = t0 + ((span.beat_offset + span.duration_beats) / beats_per_measure) * m_dur
            s_dur = max(0.15, s_end - s_start)

            bass_weights: Dict[int, float] = {}
            bass_max_vel: Dict[int, float] = {}
            upper_max_vel: Dict[int, float] = {}
            all_pc_weights: Dict[int, float] = {}

            for n in poly_guitar_notes:
                if getattr(n, "is_slap", False):
                    continue
                nt = float(getattr(n, "start_sec", 0.0)) - bp_latency
                if not (s_start - 0.14 <= nt < s_end - 0.04):
                    continue
                pitch = int(getattr(n, "midi_pitch", 0))
                vel = float(getattr(n, "velocity", 0.0))
                if vel < 0.55:
                    continue
                pc = pitch % 12
                dur_w = max(0.15, min(1.5, float(getattr(n, "end_sec", nt + 0.25)) - float(getattr(n, "start_sec", nt))))
                all_pc_weights[pc] = all_pc_weights.get(pc, 0.0) + vel * dur_w
                if vel < 0.60:
                    continue
                if pitch <= 54:
                    # Emphasize strong bass attacks near the beginning of the chord span
                    rel_pos = max(0.0, (nt - s_start) / s_dur)
                    pos_w = 1.85 if rel_pos <= 0.35 else (1.05 if rel_pos <= 0.70 else 0.65)
                    # True 6th/5th-string guitar bass notes (E2..C3, MIDI 40..48) strongly outweigh
                    # inner 4th-string chord tones (D3..Gb3, MIDI 50..54) when picking the root!
                    if pitch <= 48:
                        reg_w = 1.85
                    elif pitch <= 50:
                        reg_w = 1.25
                    else:
                        reg_w = 0.72
                    bass_weights[pc] = bass_weights.get(pc, 0.0) + vel * pos_w * reg_w
                    bass_max_vel[pc] = max(bass_max_vel.get(pc, 0.0), vel)
                else:
                    upper_max_vel[pc] = max(upper_max_vel.get(pc, 0.0), vel)

            new_sym = span.symbol
            if bass_weights:
                dom_bass_pc, dom_w = max(bass_weights.items(), key=lambda kv: kv[1])
                dom_vel = bass_max_vel.get(dom_bass_pc, 0.0)
                rel_upper = (parsed.root_pc - dom_bass_pc) % 12
                q = parsed.quality

                # Law 1: Major upper triad a minor 3rd (+3) above strong diatonic minor bass -> m7!
                # (e.g. Bb2 bass + Db triad -> Bbm7; F2 bass + Ab triad -> Fm7)
                if (
                    dom_vel >= 0.70
                    and dom_w >= 1.10
                    and rel_upper == 3
                    and q in {"", "maj7", "6", "add9"}
                    and dom_bass_pc in diatonic_minor_roots
                ):
                    b_name = _pc_name(dom_bass_pc, use_flats=use_flats)
                    new_sym = f"{b_name}m7"

                # Law 2: Minor upper triad a major 3rd (+4) above strong diatonic major bass -> maj7!
                # (e.g. Ab2 bass + Cm triad -> Abmaj7; C3 bass + Em triad -> Cmaj7)
                elif (
                    dom_vel >= 0.70
                    and dom_w >= 1.10
                    and rel_upper == 4
                    and q in {"m", "m7"}
                    and dom_bass_pc in diatonic_major_roots
                ):
                    b_name = _pc_name(dom_bass_pc, use_flats=use_flats)
                    new_sym = f"{b_name}maj7"

                # Law 3: Same root, enrich triad with clearly-plucked upper 7th tone in guitar stem!
                elif dom_bass_pc == parsed.root_pc and dom_vel >= 0.68:
                    if q == "m" and upper_max_vel.get((parsed.root_pc + 10) % 12, 0.0) >= 0.74:
                        r_name = _pc_name(parsed.root_pc, use_flats=use_flats)
                        new_sym = f"{r_name}m7"
                    elif (
                        q == ""
                        and parsed.root_pc in diatonic_major_roots
                        and upper_max_vel.get((parsed.root_pc + 11) % 12, 0.0) >= 0.76
                    ):
                        r_name = _pc_name(parsed.root_pc, use_flats=use_flats)
                        new_sym = f"{r_name}maj7"

                # Law 4: Symbolic polyphonic template verification (corrects chroma chord mis-IDs
                # whenever the transcribed guitar clearly plays >=3 pitch classes matching a
                # bass-rooted chord far better than the chroma estimate).
                elif len(all_pc_weights) >= 3 and dom_vel >= 0.72 and dom_w >= 1.05:
                    total_pc_w = sum(all_pc_weights.values()) + 1e-6
                    cur_pcs = chord_pitch_classes(span.symbol)
                    cur_cov = sum(w for pc, w in all_pc_weights.items() if pc in cur_pcs) / total_pc_w
                    if cur_cov < 0.58:
                        templates = [
                            ("", (0, 4, 7)),
                            ("m", (0, 3, 7)),
                            ("m7", (0, 3, 7, 10)),
                            ("maj7", (0, 4, 7, 11)),
                            ("7", (0, 4, 7, 10)),
                            ("sus4", (0, 5, 7)),
                            ("sus2", (0, 2, 7)),
                        ]
                        best_cand_sym = None
                        best_cand_score = cur_cov + 0.24
                        for tq, ivs in templates:
                            t_pcs = {(dom_bass_pc + iv) % 12 for iv in ivs}
                            cov = sum(w for pc, w in all_pc_weights.items() if pc in t_pcs) / total_pc_w
                            # Require at least 3 matched tones for 7th chords, 2+ for triads
                            hits = sum(1 for pc in t_pcs if all_pc_weights.get(pc, 0.0) > 0.08 * total_pc_w)
                            min_hits = 3 if len(ivs) >= 4 else 2
                            if cov >= 0.82 and hits >= min_hits:
                                # Slight parsimony preference for triads over 7ths on equal coverage
                                adj = cov - (0.02 if len(ivs) >= 4 else 0.0)
                                if adj > best_cand_score:
                                    best_cand_score = adj
                                    b_name = _pc_name(dom_bass_pc, use_flats=use_flats)
                                    best_cand_sym = f"{b_name}{tq}"
                        if best_cand_sym:
                            new_sym = best_cand_sym

            if new_sym != span.symbol:
                refined_count += 1
                new_spans.append(
                    ChordSpan(
                        symbol=new_sym,
                        beat_offset=span.beat_offset,
                        duration_beats=span.duration_beats,
                        confidence=max(span.confidence, 0.88),
                    )
                )
            else:
                new_spans.append(span)

        refined_all.append(new_spans)

    return refined_all, refined_count


_VITERBI_CHORD_TEMPLATES: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("", (0, 4, 7)),
    ("m", (0, 3, 7)),
    ("7", (0, 4, 7, 10)),
    ("maj7", (0, 4, 7, 11)),
    ("m7", (0, 3, 7, 10)),
    ("sus2", (0, 2, 7)),
    ("sus4", (0, 5, 7)),
)


def decode_symbolic_chords_viterbi(
    measures_chords: Sequence[Sequence[ChordSpan]],
    measure_bounds: Sequence[Tuple[float, float]],
    poly_guitar_notes: Sequence[object],
    original_key: str,
    beats_per_measure: int = 4,
) -> Tuple[List[List[ChordSpan]], int]:
    """Symbolic Polyphonic Viterbi HMM Chord Decoder over CQT-verified guitar notes.

    Directly decodes playable guitar chords from transcribed polyphonic MIDI notes (weighted by
    velocity, sustain duration, and bass-string register) with:
      - Exact guitar bass-root × upper-triad scoring (naturally recovering Abmaj7 / Fm7 / Bbm7
        without fragile rule patches),
      - Diatonic key prior + mild BTC-170 acoustic agreement bonus (and graceful fallback to
        BTC-170 on vocal-only / guitar-silent bars),
      - Smooth Viterbi bar-to-bar transition matrix,
      - Guarded half-bar split verification (preserves genuine 2-chord bars like Am7 -> C while
        eliminating chroma-bleed false splits like Fm -> Ab or Ab -> Cm).

    Returns (decoded_measures_chords, num_measures_changed).
    """
    n_bars = len(measures_chords)
    if not poly_guitar_notes or n_bars == 0 or len(measure_bounds) < n_bars:
        return [list(mc) for mc in measures_chords], 0

    tonic_pc, is_minor_key = _key_tonic_and_mode(original_key)
    use_flats = original_key in {
        "F", "Bb", "Eb", "Ab", "Db", "Gb",
        "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm",
    }

    if is_minor_key:
        diatonic_triads = {(0, "m"), (3, ""), (5, "m"), (7, "m"), (7, ""), (8, ""), (10, "")}
        diatonic_7ths = {(0, "m7"), (3, "maj7"), (5, "m7"), (7, "m7"), (7, "7"), (8, "maj7"), (10, "7")}
        sec_dom_roots = {(tonic_pc + 2) % 12, (tonic_pc + 5) % 12, (tonic_pc + 7) % 12}
    else:
        diatonic_triads = {(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m")}
        diatonic_7ths = {(0, "maj7"), (2, "m7"), (4, "m7"), (5, "maj7"), (7, "7"), (9, "m7")}
        sec_dom_roots = {(tonic_pc + 2) % 12, (tonic_pc + 4) % 12, (tonic_pc + 9) % 12}

    # Build 84 clean guitar chord states: (symbol, root_pc, quality, intervals, pcs_frozenset)
    states: List[Tuple[str, int, str, Tuple[int, ...], frozenset[int]]] = []
    sym_to_idx: Dict[str, int] = {}
    for r_pc in range(12):
        r_name = _pc_name(r_pc, use_flats=use_flats)
        for q, ivs in _VITERBI_CHORD_TEMPLATES:
            sym = f"{r_name}{q}"
            pcs = frozenset((r_pc + iv) % 12 for iv in ivs)
            sym_to_idx[sym] = len(states)
            states.append((sym, r_pc, q, ivs, pcs))
    n_states = len(states)

    # Precompute diatonic key prior vector
    key_prior = np.zeros(n_states, dtype=np.float64)
    for s_idx, (_, r_pc, q, _, _) in enumerate(states):
        iv_root = (r_pc - tonic_pc) % 12
        base_q = "m" if q in {"m", "m7"} else ""
        if (iv_root, q) in diatonic_triads or (iv_root, q) in diatonic_7ths:
            key_prior[s_idx] = 0.28
        elif q in {"sus2", "sus4"} and (iv_root, "") in diatonic_triads:
            key_prior[s_idx] = 0.12
        elif q in {"7", ""} and r_pc in sec_dom_roots:
            key_prior[s_idx] = 0.10
        elif not is_minor_key and iv_root == 5 and base_q == "m":
            # Minor plagal iv / iv7 (very common in R&B / pop)
            key_prior[s_idx] = 0.10
        else:
            key_prior[s_idx] = -0.14

    # Precompute pitched notes list with latency removed
    bp_latency = note_onset_latency_sec(poly_guitar_notes)
    pitched_notes: List[Tuple[float, float, int, float]] = []
    for n in poly_guitar_notes:
        if getattr(n, "is_slap", False):
            continue
        vel = float(getattr(n, "velocity", 0.0))
        if vel < 0.36:
            continue
        st = float(getattr(n, "start_sec", 0.0)) - bp_latency
        et = float(getattr(n, "end_sec", st + 0.25)) - bp_latency
        pitch = int(getattr(n, "midi_pitch", 0))
        if 36 <= pitch <= 96:
            pitched_notes.append((st, max(st + 0.05, et), pitch, vel))

    def _window_features(
        w0: float, w1: float
    ) -> Tuple[np.ndarray, np.ndarray, float, float, int, Optional[int], float]:
        """Extract normalized pitch-class weights, bass weights, total weight, bass weight,
        distinct pitch-class count, dominant bass pc, and dominant bass lowest midi."""
        pc_w = np.zeros(12, dtype=np.float64)
        bass_w = np.zeros(12, dtype=np.float64)
        bass_min_midi: Dict[int, int] = {}
        w_dur = max(0.15, w1 - w0)

        for st, et, pitch, vel in pitched_notes:
            # Include attacks inside window plus notes still sustaining strongly into window
            if st < w0 - 0.10:
                overlap = min(et, w1) - w0
                if overlap < 0.16:
                    continue
                eff_dur = min(1.4, overlap)
                atk_factor = 0.65
                rel_pos = 0.0
            elif st < w1 - 0.03:
                eff_dur = max(0.14, min(1.8, min(et, w1 + 0.35) - st))
                atk_factor = 1.0
                rel_pos = max(0.0, (st - w0) / w_dur)
            else:
                continue

            pc = pitch % 12
            reg_boost = 1.35 if pitch <= 52 else 1.0
            w = vel * eff_dur * atk_factor * reg_boost
            pc_w[pc] += w

            if pitch <= 54 and vel >= 0.45:
                pos_w = 1.80 if rel_pos <= 0.38 else (1.00 if rel_pos <= 0.72 else 0.60)
                low_w = 1.90 if pitch <= 48 else (1.25 if pitch <= 50 else 0.72)
                bw = vel * eff_dur * pos_w * low_w * (1.0 if atk_factor > 0.8 else 0.70)
                bass_w[pc] += bw
                if pc not in bass_min_midi or pitch < bass_min_midi[pc]:
                    bass_min_midi[pc] = pitch

        tot_pc = float(np.sum(pc_w))
        tot_bass = float(np.sum(bass_w))
        pc_norm = pc_w / tot_pc if tot_pc > 1e-6 else pc_w
        bass_norm = bass_w / tot_bass if tot_bass > 1e-6 else bass_w
        distinct_pcs = int(np.sum(pc_norm >= 0.06)) if tot_pc > 1e-6 else 0
        dom_bass_pc = int(np.argmax(bass_w)) if tot_bass > 1e-6 else None
        dom_bass_midi = float(bass_min_midi.get(dom_bass_pc, 60)) if dom_bass_pc is not None else 60.0
        return pc_norm, bass_norm, tot_pc, tot_bass, distinct_pcs, dom_bass_pc, dom_bass_midi

    def _btc_prior_for_spans(spans: Sequence[ChordSpan], strong_fallback: bool = False) -> np.ndarray:
        bonus = np.zeros(n_states, dtype=np.float64)
        if not spans:
            return bonus
        # Weight by span duration
        tot_d = sum(max(0.25, sp.duration_beats) for sp in spans if sp.symbol and sp.symbol != "N")
        if tot_d <= 0:
            return bonus
        for sp in spans:
            if not sp.symbol or sp.symbol == "N":
                continue
            parsed = parse_chord(sp.symbol)
            if parsed is None:
                continue
            frac = max(0.25, sp.duration_beats) / tot_d
            p_is_min = parsed.quality in {"m", "m7", "m6", "m9", "dim"}
            exact_q = parsed.quality if parsed.quality in {"", "m", "7", "maj7", "m7", "sus2", "sus4"} else ("m" if p_is_min else "")
            for s_idx, (_, r_pc, q, _, _) in enumerate(states):
                s_is_min = q in {"m", "m7"}
                if r_pc == parsed.root_pc and q == exact_q:
                    bonus[s_idx] += frac * (3.20 if strong_fallback else 0.34)
                elif r_pc == parsed.root_pc and s_is_min == p_is_min:
                    bonus[s_idx] += frac * (1.80 if strong_fallback else 0.22)
                elif not strong_fallback:
                    # Mild relative-chord empathy (e.g. BTC heard Cm on Abmaj7, or Ab on Fm7)
                    if (not p_is_min and s_is_min and (parsed.root_pc - r_pc) % 12 == 3) or (
                        p_is_min and not s_is_min and (parsed.root_pc - r_pc) % 12 == 4
                    ):
                        bonus[s_idx] += frac * 0.12
        return bonus

    def _score_states_for_window(
        w0: float,
        w1: float,
        btc_spans: Sequence[ChordSpan],
    ) -> Tuple[np.ndarray, np.ndarray, float, int, Optional[int], float]:
        pc_norm, bass_norm, tot_pc, tot_bass, distinct_pcs, dom_bass_pc, dom_bass_midi = _window_features(w0, w1)
        is_sparse = tot_pc < 0.35 or distinct_pcs < 2
        btc_b = _btc_prior_for_spans(btc_spans, strong_fallback=is_sparse)

        if is_sparse:
            return key_prior + btc_b, pc_norm, tot_pc, distinct_pcs, dom_bass_pc, dom_bass_midi

        scores = np.empty(n_states, dtype=np.float64)
        dom_bass_share = float(bass_norm[dom_bass_pc]) if dom_bass_pc is not None else 0.0

        for s_idx, (_, r_pc, q, ivs, pcs) in enumerate(states):
            # 1. Pitch-class coverage of actual guitar notes (0..1)
            cov = float(sum(pc_norm[pc] for pc in pcs))

            # 2. Chord-tone completeness (guitar-aware: 5th may be omitted in shell 7ths)
            r_pres = min(1.0, float(pc_norm[r_pc]) / 0.14)
            third_pc = (r_pc + ivs[1]) % 12
            t_pres = min(1.0, float(pc_norm[third_pc]) / 0.12)
            fifth_pc = (r_pc + ivs[2]) % 12
            f_pres = min(1.0, float(pc_norm[fifth_pc]) / 0.10)

            if len(ivs) == 4:
                sev_pc = (r_pc + ivs[3]) % 12
                s_pres = min(1.0, float(pc_norm[sev_pc]) / 0.11)
                comp = 0.32 * r_pres + 0.30 * t_pres + 0.30 * s_pres + 0.08 * f_pres
                # Guard: never hallucinate a 7th chord unless the 7th pitch class actually sounds!
                # Non-diatonic 7ths (e.g. Vmaj7 with out-of-key 7th) need stronger evidence so a
                # brief chromatic passing note doesn't rename a clean V chord.
                iv_root = (r_pc - tonic_pc) % 12
                is_diat_7 = (iv_root, q) in diatonic_7ths or (q == "7" and r_pc in sec_dom_roots)
                min_sev_share = 0.075 if is_diat_7 else 0.16
                sev_pen = -0.68 if pc_norm[sev_pc] < min_sev_share else -0.04
            else:
                comp = 0.42 * r_pres + 0.40 * t_pres + 0.18 * f_pres
                sev_pen = -0.09 if q in {"sus2", "sus4"} else 0.0

            # 3. Guitar bass-root alignment
            bass_sc = 0.0
            if tot_bass > 0.12:
                bass_sc += 1.60 * float(bass_norm[r_pc])
                # Mild credit for 3rd/5th inversion bass
                for inv_iv in ivs[1:3]:
                    bass_sc += 0.20 * float(bass_norm[(r_pc + inv_iv) % 12])
                if dom_bass_pc is not None and dom_bass_share >= 0.45 and dom_bass_pc not in pcs:
                    bass_sc -= 0.85

            scores[s_idx] = (
                2.55 * cov
                + 1.05 * comp
                + bass_sc
                + sev_pen
                + key_prior[s_idx]
                + btc_b[s_idx]
            )

        return scores, pc_norm, tot_pc, distinct_pcs, dom_bass_pc, dom_bass_midi

    # Step 1: Compute per-bar emission scores
    emissions = np.zeros((n_bars, n_states), dtype=np.float64)
    bar_meta: List[Tuple[np.ndarray, float, int, Optional[int], float]] = []
    for m_idx in range(n_bars):
        t0, t1 = measure_bounds[m_idx]
        sc, pc_norm, tot_pc, distinct_pcs, dom_b_pc, dom_b_midi = _score_states_for_window(
            t0, t1, measures_chords[m_idx]
        )
        emissions[m_idx] = sc
        bar_meta.append((pc_norm, tot_pc, distinct_pcs, dom_b_pc, dom_b_midi))

    # Step 2: Smooth Viterbi HMM decoding across bars
    trans = np.full((n_states, n_states), -0.18, dtype=np.float64)
    for i in range(n_states):
        ri = states[i][1]
        for j in range(n_states):
            if i == j:
                trans[i, j] = 0.0
            else:
                rj = states[j][1]
                diff = (rj - ri) % 12
                if diff in {1, 6, 11}:
                    trans[i, j] = -0.40

    dp = np.zeros((n_bars, n_states), dtype=np.float64)
    backptr = np.zeros((n_bars, n_states), dtype=np.int32)
    dp[0] = emissions[0]
    for m_idx in range(1, n_bars):
        # prev[i, j] = dp[m_idx-1, i] + trans[i, j]
        cand = dp[m_idx - 1][:, None] + trans
        best_prev = np.argmax(cand, axis=0)
        backptr[m_idx] = best_prev
        dp[m_idx] = emissions[m_idx] + cand[best_prev, np.arange(n_states)]

    path = [0] * n_bars
    path[-1] = int(np.argmax(dp[-1]))
    for m_idx in range(n_bars - 2, -1, -1):
        path[m_idx] = int(backptr[m_idx + 1, path[m_idx + 1]])

    # Step 3: Assemble bar chords + guarded half-bar split verification
    decoded_all: List[List[ChordSpan]] = []
    changed_bars = 0

    def _is_rootless_upper_triad(sym_a: str, sym_b: str) -> bool:
        """True if sym_b is merely the upper triad of a 7th chord rooted on sym_a (e.g. Fm -> Ab, Ab -> Cm)."""
        pa, pb = parse_chord(sym_a), parse_chord(sym_b)
        if pa is None or pb is None:
            return False
        diff = (pb.root_pc - pa.root_pc) % 12
        a_min = pa.quality in {"m", "m7"}
        b_min = pb.quality in {"m", "m7"}
        return (a_min and not b_min and diff == 3) or (not a_min and b_min and diff == 4)

    for m_idx in range(n_bars):
        orig_spans = list(measures_chords[m_idx])
        t0, t1 = measure_bounds[m_idx]
        pc_norm_full, tot_pc_full, distinct_full, _, _ = bar_meta[m_idx]

        # Preserve original BTC-170 spans verbatim on silent / non-guitar bars (e.g. vocal-only intro)
        if tot_pc_full < 0.35 or distinct_full < 2:
            decoded_all.append(orig_spans)
            continue

        bar_s_idx = path[m_idx]
        bar_sym, bar_root_pc, _, _, bar_pcs = states[bar_s_idx]
        out_spans: List[ChordSpan] = [
            ChordSpan(
                symbol=bar_sym,
                beat_offset=0.0,
                duration_beats=float(beats_per_measure),
                confidence=0.90,
            )
        ]

        # Test genuine half-bar split on 4/4 bars (e.g., Am7 -> C)
        if beats_per_measure == 4:
            t_mid = 0.5 * (t0 + t1)
            btc_h1 = [sp for sp in orig_spans if sp.beat_offset < 2.0]
            btc_h2 = [sp for sp in orig_spans if sp.beat_offset + sp.duration_beats > 2.0]
            sc1, pc1, tot1, dist1, b1_pc, b1_midi = _score_states_for_window(t0, t_mid, btc_h1)
            sc2, pc2, tot2, dist2, b2_pc, b2_midi = _score_states_for_window(t_mid, t1, btc_h2)

            if tot1 >= 0.42 and tot2 >= 0.42 and dist1 >= 2 and dist2 >= 2:
                i1 = int(np.argmax(sc1))
                i2 = int(np.argmax(sc2))
                c1_sym, c1_root, _, _, c1_pcs = states[i1]
                c2_sym, c2_root, _, _, c2_pcs = states[i2]

                if c1_root != c2_root:
                    btc_split = len(orig_spans) >= 2
                    distinct_bass = (b1_pc is not None and b2_pc is not None and b1_pc != b2_pc)
                    # Reject bogus chroma-decay upper-triad splits (e.g. Fm -> Ab, Ab -> Cm)
                    # UNLESS BTC-170 also heard a 2-chord split AND Half 2 moves to a genuinely new
                    # low bass note (e.g. Bbm7 -> Db/Eb turnaround in R&B/Pop)!
                    upper_alias = _is_rootless_upper_triad(c1_sym, c2_sym) or _is_rootless_upper_triad(c2_sym, c1_sym)
                    h2_new_low_bass = (distinct_bass and b2_midi <= 52.0)
                    if not (upper_alias and not (btc_split and h2_new_low_bass)):
                        # Compare combined symbolic coverage of (c1, c2) vs single bar_sym
                        cov_single = (
                            tot1 * float(sum(pc1[p] for p in bar_pcs))
                            + tot2 * float(sum(pc2[p] for p in bar_pcs))
                        ) / (tot1 + tot2 + 1e-6)
                        cov_split = (
                            tot1 * float(sum(pc1[p] for p in c1_pcs))
                            + tot2 * float(sum(pc2[p] for p in c2_pcs))
                        ) / (tot1 + tot2 + 1e-6)
                        gain_thresh = 0.09 if (btc_split and distinct_bass) else 0.18
                        score_gain = float((sc1[i1] + sc2[i2]) - (sc1[bar_s_idx] + sc2[bar_s_idx]))
                        if distinct_bass and (
                            (cov_split - cov_single) >= gain_thresh
                            or (
                                btc_split
                                and h2_new_low_bass
                                and key_prior[i2] >= 0.25
                                and score_gain >= 1.35
                            )
                        ):
                            out_spans = [
                                ChordSpan(symbol=c1_sym, beat_offset=0.0, duration_beats=2.0, confidence=0.88),
                                ChordSpan(symbol=c2_sym, beat_offset=2.0, duration_beats=2.0, confidence=0.88),
                            ]

        orig_sig = [(s.symbol, round(s.beat_offset, 2)) for s in orig_spans]
        new_sig = [(s.symbol, round(s.beat_offset, 2)) for s in out_spans]
        if orig_sig != new_sig:
            changed_bars += 1
        decoded_all.append(out_spans)

    return decoded_all, changed_bars
