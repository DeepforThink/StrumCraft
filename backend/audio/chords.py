from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.theory import (
    FLAT_NAMES,
    SHARP_NAMES,
    diatonic_chords_for_key,
    key_prefers_flats,
    parse_chord,
    pc_to_note,
)
from backend.schema import ChordSpan

# Krumhansl-Schmuckler tonal key profiles
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float32,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float32,
)


@dataclass
class ChordDecodeResult:
    original_key: str
    measures_chords: List[List[ChordSpan]]
    slash_chord_count: int
    strong_beat_change_ratio: float


def estimate_global_key(chroma_mean: np.ndarray) -> str:
    """Estimate musical key (e.g. 'Bb', 'G', 'Am') using Krumhansl-Schmuckler correlation."""
    c = chroma_mean.astype(np.float32)
    if np.sum(c) < 1e-6:
        return "C"
    c_norm = (c - np.mean(c)) / (np.std(c) + 1e-6)

    best_score = -1e9
    best_key = "C"

    maj_prof = (_KS_MAJOR - np.mean(_KS_MAJOR)) / np.std(_KS_MAJOR)
    min_prof = (_KS_MINOR - np.mean(_KS_MINOR)) / np.std(_KS_MINOR)

    for root_pc in range(12):
        maj_rot = np.roll(maj_prof, root_pc)
        min_rot = np.roll(min_prof, root_pc)
        s_maj = float(np.dot(c_norm, maj_rot))
        s_min = float(np.dot(c_norm, min_rot))

        # Slight preference for standard pop spelling
        flat_n = FLAT_NAMES[root_pc]
        sharp_n = SHARP_NAMES[root_pc]
        maj_name = flat_n if flat_n in {"F", "Bb", "Eb", "Ab", "Db"} else sharp_n
        min_name = f"{flat_n}m" if f"{flat_n}m" in {"Dm", "Gm", "Cm", "Fm", "Bbm"} else f"{sharp_n}m"

        if s_maj > best_score:
            best_score = s_maj
            best_key = maj_name
        # Require minor to slightly beat relative major to avoid over-predicting minor on pop songs
        if s_min - 0.06 > best_score:
            best_score = s_min - 0.06
            best_key = min_name

    return best_key


def refine_key_from_chords(
    measures_chords: Sequence[Sequence[ChordSpan]],
    fallback_key: str,
) -> str:
    """Confirm or refine global key using the decoded chord progression's diatonic fit."""
    spans: List[Tuple[int, bool, float]] = []  # (root_pc, is_minor, duration_beats)
    for m_chords in measures_chords:
        for ch in m_chords:
            if not ch.symbol or ch.symbol == "N":
                continue
            parsed = parse_chord(ch.symbol)
            if parsed is None:
                continue
            is_minor = parsed.quality.startswith("m") and not parsed.quality.startswith("maj")
            spans.append((parsed.root_pc, is_minor, float(ch.duration_beats)))

    if len(spans) < 4:
        return fallback_key

    total_beats = sum(d for _, _, d in spans)
    if total_beats <= 0:
        return fallback_key

    # Diatonic degree weights: (interval_from_tonic, is_minor) -> weight
    maj_weights = {
        (0, False): 1.35,  # I
        (2, True): 1.00,   # ii
        (4, True): 0.90,   # iii
        (5, False): 1.15,  # IV
        (7, False): 1.15,  # V
        (9, True): 1.05,   # vi
    }
    min_weights = {
        (0, True): 1.30,   # i
        (3, False): 1.00,  # III
        (5, True): 1.05,   # iv
        (7, True): 1.00,   # v
        (7, False): 1.05,  # V (harmonic minor)
        (8, False): 1.05,  # VI
        (10, False): 1.00, # VII
    }

    first_root, first_min, _ = spans[0]
    last_root, last_min, _ = spans[-1]

    best_key = fallback_key
    best_score = -1e9

    for root_pc in range(12):
        flat_n = FLAT_NAMES[root_pc]
        sharp_n = SHARP_NAMES[root_pc]
        maj_name = flat_n if flat_n in {"F", "Bb", "Eb", "Ab", "Db"} else sharp_n
        min_name = f"{flat_n}m" if f"{flat_n}m" in {"Dm", "Gm", "Cm", "Fm", "Bbm"} else f"{sharp_n}m"

        # Major candidate
        s_maj = 0.0
        for r_pc, is_m, dur in spans:
            s_maj += dur * maj_weights.get(((r_pc - root_pc) % 12, is_m), 0.0)
        if first_root == root_pc and not first_min:
            s_maj += 0.08 * total_beats
        if last_root == root_pc and not last_min:
            s_maj += 0.06 * total_beats
        if maj_name == fallback_key:
            s_maj += 0.04 * total_beats

        if s_maj > best_score:
            best_score = s_maj
            best_key = maj_name

        # Minor candidate (slight tie-break preference for major in pop)
        s_min = -0.05 * total_beats
        for r_pc, is_m, dur in spans:
            s_min += dur * min_weights.get(((r_pc - root_pc) % 12, is_m), 0.0)
        if first_root == root_pc and first_min:
            s_min += 0.08 * total_beats
        if last_root == root_pc and last_min:
            s_min += 0.06 * total_beats
        if min_name == fallback_key:
            s_min += 0.04 * total_beats

        if s_min > best_score:
            best_score = s_min
            best_key = min_name

    return best_key


def _respell_chords_for_key(measures_chords: List[List[ChordSpan]], key: str) -> None:
    """Re-spell sharp/flat accidentals on decoded chords to match the final key signature."""
    prefer_flats = key_prefers_flats(key)
    for m_chords in measures_chords:
        for ch in m_chords:
            if not ch.symbol or ch.symbol == "N":
                continue
            parsed = parse_chord(ch.symbol)
            if parsed is None:
                continue
            root_str = pc_to_note(parsed.root_pc, prefer_flats=prefer_flats)
            sym = f"{root_str}{parsed.quality}"
            if parsed.bass_pc is not None:
                sym = f"{sym}/{pc_to_note(parsed.bass_pc, prefer_flats=prefer_flats)}"
            ch.symbol = sym


def _build_triad_templates(prefer_flats: bool) -> Tuple[List[str], np.ndarray, List[Tuple[int, str]]]:
    """Build 24 normalized major/minor triad templates (12 major + 12 minor)."""
    labels: List[str] = []
    meta: List[Tuple[int, str]] = []
    templates: List[np.ndarray] = []

    for root in range(12):
        # Major triad (root slightly emphasized, fifth, major third)
        v_maj = np.zeros(12, dtype=np.float32)
        v_maj[root] = 1.15
        v_maj[(root + 4) % 12] = 1.00
        v_maj[(root + 7) % 12] = 0.92
        v_maj /= np.linalg.norm(v_maj)
        labels.append(pc_to_note(root, prefer_flats))
        meta.append((root, ""))
        templates.append(v_maj)

        # Minor triad
        v_min = np.zeros(12, dtype=np.float32)
        v_min[root] = 1.15
        v_min[(root + 3) % 12] = 1.00
        v_min[(root + 7) % 12] = 0.92
        v_min /= np.linalg.norm(v_min)
        labels.append(f"{pc_to_note(root, prefer_flats)}m")
        meta.append((root, "m"))
        templates.append(v_min)

    return labels, np.stack(templates, axis=0), meta


def _compute_bass_chroma(bass: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """Compute low-register (C1..B3) pitch-class energy from the isolated bass stem."""
    cqt = np.abs(
        librosa.cqt(
            y=bass,
            sr=sr,
            hop_length=hop_length,
            fmin=float(librosa.note_to_hz("C1")),
            n_bins=36,
            bins_per_octave=12,
        )
    )
    # Fold 3 octaves (C1, C2, C3) into 12 pitch classes, weighting octave 2 (E2..B2) highest
    weights = np.array([0.85, 1.25, 0.90], dtype=np.float32)
    bass_pc = np.zeros((12, cqt.shape[1]), dtype=np.float32)
    for oct_idx in range(3):
        bass_pc += weights[oct_idx] * cqt[oct_idx * 12 : (oct_idx + 1) * 12, :]
    # Normalize per frame
    denom = np.linalg.norm(bass_pc, axis=0, keepdims=True) + 1e-6
    return bass_pc / denom


def _segment_mean(feat: np.ndarray, t_start: float, t_end: float, sr: int, hop_length: int) -> np.ndarray:
    f0 = max(0, int(librosa.time_to_frames(t_start, sr=sr, hop_length=hop_length)))
    f1 = max(f0 + 1, int(librosa.time_to_frames(t_end, sr=sr, hop_length=hop_length)))
    f1 = min(feat.shape[1], f1)
    if f0 >= feat.shape[1]:
        return np.zeros(feat.shape[0], dtype=np.float32)
    return np.mean(feat[:, f0:f1], axis=1).astype(np.float32)


def decode_chords_with_bass(
    harmonic: np.ndarray,
    bass: np.ndarray,
    sr: int,
    measure_bounds: Sequence[Tuple[float, float]],
    beats_per_measure: int = 4,
    use_neural: bool = False,
) -> ChordDecodeResult:
    """Neural 170-class BTC Transformer (when enabled) or key-conditioned Viterbi HMM chord decoding,
    combined with bass-stem slash-chord recovery.
    """
    if not measure_bounds:
        return ChordDecodeResult("C", [], 0, 1.0)

    hop_length = 512
    tuning = float(librosa.estimate_tuning(y=harmonic, sr=sr))
    chroma = librosa.feature.chroma_cqt(
        y=harmonic,
        sr=sr,
        hop_length=hop_length,
        tuning=tuning,
        bins_per_octave=36,
    ).astype(np.float32)
    bass_chroma = _compute_bass_chroma(bass, sr=sr, hop_length=hop_length)

    # Global key estimation weighted by RMS energy
    rms = librosa.feature.rms(y=harmonic, hop_length=hop_length)[0]
    min_len = min(chroma.shape[1], len(rms))
    chroma_mean = np.average(chroma[:, :min_len], axis=1, weights=rms[:min_len] + 1e-4)
    original_key = estimate_global_key(chroma_mean)

    # Try 170-class BTC Transformer Neural Chord Recognizer when requested
    if use_neural:
        from backend.audio.neural_chords import decode_neural_chords_with_bass

        neural_out = decode_neural_chords_with_bass(
            audio_for_btc=harmonic,
            bass_chroma=bass_chroma,
            sr=sr,
            hop_length=hop_length,
            measure_bounds=measure_bounds,
            beats_per_measure=beats_per_measure,
            original_key=original_key,
        )
        if neural_out is not None:
            m_chords, s_count, strong_r = neural_out
            refined_key = refine_key_from_chords(m_chords, original_key)
            if key_prefers_flats(refined_key) != key_prefers_flats(original_key):
                _respell_chords_for_key(m_chords, refined_key)
            return ChordDecodeResult(
                original_key=refined_key,
                measures_chords=m_chords,
                slash_chord_count=s_count,
                strong_beat_change_ratio=strong_r,
            )

    prefer_flats = key_prefers_flats(original_key)

    labels, templates, chord_meta = _build_triad_templates(prefer_flats)
    diatonic = diatonic_chords_for_key(original_key)
    diatonic_bonus = np.array(
        [0.14 if lbl in diatonic else 0.0 for lbl in labels], dtype=np.float32
    )

    # Sub-measure slots: 2 slots per measure in 4/4 (beat 0 and beat 2), 1 slot in 3/4
    slots_per_measure = 2 if beats_per_measure == 4 else 1
    slot_bounds: List[Tuple[int, float, float, float, float]] = []
    # (measure_idx, beat_offset, dur_beats, t_start, t_end)
    for m_idx, (m_start, m_end) in enumerate(measure_bounds):
        m_dur = m_end - m_start
        for s_idx in range(slots_per_measure):
            b_off = (s_idx * beats_per_measure) / slots_per_measure
            b_dur = beats_per_measure / slots_per_measure
            t0 = m_start + (s_idx / slots_per_measure) * m_dur
            t1 = m_start + ((s_idx + 1) / slots_per_measure) * m_dur
            slot_bounds.append((m_idx, b_off, b_dur, t0, t1))

    T = len(slot_bounds)
    N = len(labels)
    emissions = np.zeros((T, N), dtype=np.float32)
    slot_bass_vecs: List[np.ndarray] = []
    slot_chroma_vecs: List[np.ndarray] = []

    for t, (_, _, _, t0, t1) in enumerate(slot_bounds):
        c_vec = _segment_mean(chroma, t0, t1, sr, hop_length)
        b_vec = _segment_mean(bass_chroma, t0, t1, sr, hop_length)
        slot_chroma_vecs.append(c_vec)
        slot_bass_vecs.append(b_vec)

        c_norm = c_vec / (np.linalg.norm(c_vec) + 1e-6)
        b_norm = b_vec / (np.linalg.norm(b_vec) + 1e-6)

        # Blend harmonic chroma similarity + subtle bass root confirmation + diatonic prior
        sim = templates @ c_norm
        root_pcs = np.array([m[0] for m in chord_meta], dtype=np.int32)
        bass_root_boost = 0.16 * b_norm[root_pcs]
        emissions[t] = sim + bass_root_boost + diatonic_bonus

    # Viterbi decoding: strong penalty for changing chord mid-measure (beat 2) unless clear
    dp = np.zeros((T, N), dtype=np.float32)
    backptr = np.zeros((T, N), dtype=np.int32)
    dp[0] = emissions[0]

    for t in range(1, T):
        is_measure_start = slot_bounds[t][1] == 0.0
        # Changing on beat 1 of a measure is cheap; changing mid-measure requires stronger evidence
        change_penalty = 0.10 if is_measure_start else 0.24
        for j in range(N):
            # Stay on chord j vs transition from any k != j
            scores = dp[t - 1] - change_penalty
            scores[j] = dp[t - 1, j]
            best_k = int(np.argmax(scores))
            dp[t, j] = scores[best_k] + emissions[t, j]
            backptr[t, j] = best_k

    path = [0] * T
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = int(backptr[t, path[t]])

    # Bass-guided Slash Chord Recovery (e.g., F/A, Bb/D, G/B, D/F#, Am/G)
    decoded_symbols: List[str] = []
    decoded_conf: List[float] = []
    slash_count = 0

    for t, state_idx in enumerate(path):
        root_pc, quality = chord_meta[state_idx]
        base_sym = labels[state_idx]
        conf = float(np.clip(emissions[t, state_idx], 0.2, 1.0))

        b_vec = slot_bass_vecs[t]
        b_energy = float(np.max(b_vec))
        best_bass_pc = int(np.argmax(b_vec))
        root_bass_val = float(b_vec[root_pc])

        # Valid inversion / passing bass intervals relative to chord root:
        # Major triad: 3rd (+4), 5th (+7), major 7th passing (+11)
        # Minor triad: b3rd (+3), 5th (+7), b7th passing (+10)
        valid_bass_intervals = {3, 7, 10} if quality == "m" else {4, 7, 11}
        interval = (best_bass_pc - root_pc) % 12

        # 7th-chord color enrichment (maj7 / m7 / dom7) when the 7th pitch class is clearly prominent
        c_vec = slot_chroma_vecs[t]
        third_pc = (root_pc + (3 if quality == "m" else 4)) % 12
        fifth_pc = (root_pc + 7) % 12
        triad_mean = float((c_vec[root_pc] + c_vec[third_pc] + c_vec[fifth_pc]) / 3.0) + 1e-6
        enriched_base = base_sym
        if quality == "m":
            m7_pc = (root_pc + 10) % 12
            if c_vec[m7_pc] / triad_mean >= 0.58 and c_vec[m7_pc] >= 0.25:
                enriched_base = f"{base_sym}7"  # e.g., Am -> Am7
        else:
            maj7_pc = (root_pc + 11) % 12
            dom7_pc = (root_pc + 10) % 12
            if c_vec[maj7_pc] / triad_mean >= 0.62 and c_vec[maj7_pc] > c_vec[dom7_pc] * 1.15:
                enriched_base = f"{base_sym}maj7"
            elif c_vec[dom7_pc] / triad_mean >= 0.64 and c_vec[dom7_pc] > c_vec[maj7_pc] * 1.15:
                enriched_base = f"{base_sym}7"

        sym = enriched_base
        if (
            interval in valid_bass_intervals
            and b_energy >= 0.45
            and b_vec[best_bass_pc] >= 1.38 * (root_bass_val + 0.05)
        ):
            # Confirm bass note creates smooth motion (stepwise or <= 4 semitones) with neighbor
            neighbor_pcs = []
            if t > 0:
                neighbor_pcs.append(int(np.argmax(slot_bass_vecs[t - 1])))
            if t + 1 < T:
                neighbor_pcs.append(int(np.argmax(slot_bass_vecs[t + 1])))
            smooth = any(
                min((best_bass_pc - np_pc) % 12, (np_pc - best_bass_pc) % 12) in {1, 2}
                for np_pc in neighbor_pcs
            )
            if smooth or interval in {3, 4}:
                bass_name = pc_to_note(best_bass_pc, prefer_flats=prefer_flats)
                sym = f"{base_sym}/{bass_name}"
                slash_count += 1

        decoded_symbols.append(sym)
        decoded_conf.append(round(conf, 3))

    # Group slots back into measures and merge identical adjacent halves
    measures_chords: List[List[ChordSpan]] = [[] for _ in range(len(measure_bounds))]
    total_changes = 0
    strong_beat_changes = 0

    for t, (m_idx, b_off, b_dur, _, _) in enumerate(slot_bounds):
        sym = decoded_symbols[t]
        conf = decoded_conf[t]
        if t > 0 and sym != decoded_symbols[t - 1]:
            total_changes += 1
            if b_off in {0.0, 2.0}:
                strong_beat_changes += 1

        m_list = measures_chords[m_idx]
        if m_list and m_list[-1].symbol == sym:
            m_list[-1].duration_beats = round(m_list[-1].duration_beats + b_dur, 3)
            m_list[-1].confidence = round(0.5 * (m_list[-1].confidence + conf), 3)
        else:
            m_list.append(
                ChordSpan(
                    symbol=sym,
                    beat_offset=round(b_off, 3),
                    duration_beats=round(b_dur, 3),
                    confidence=conf,
                )
            )

    strong_ratio = strong_beat_changes / total_changes if total_changes > 0 else 1.0
    return ChordDecodeResult(
        original_key=original_key,
        measures_chords=measures_chords,
        slash_chord_count=slash_count,
        strong_beat_change_ratio=round(strong_ratio, 3),
    )
