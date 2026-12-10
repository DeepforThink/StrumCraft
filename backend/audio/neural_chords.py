from __future__ import annotations

import importlib
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.arranger.theory import (
    NOTE_TO_PC,
    key_prefers_flats,
    pc_to_note,
)
from backend.schema import ChordSpan

try:
    import certifi as _certifi  # type: ignore

    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
except Exception:
    pass

logger = logging.getLogger(__name__)

_BTC_REPO_ID = "puar-playground/btc-chord"
_BTC_LOCK = threading.Lock()
_BTC_BUNDLE: Optional[Dict[str, object]] = None

_BTC_MODEL_CFG = dict(
    feature_size=144,
    timestep=108,
    input_dropout=0.2,
    layer_dropout=0.2,
    attention_dropout=0.2,
    relu_dropout=0.2,
    num_layers=8,
    num_heads=4,
    hidden_size=128,
    total_key_depth=128,
    total_value_depth=128,
    filter_size=128,
    loss="ce",
    probs_out=True,
    num_chords=170,
)

# Map BTC 14-quality tokens to standard acoustic guitar chord notation
_BTC_QUALITY_MAP: Dict[str, str] = {
    "maj": "",
    "min": "m",
    "dim": "dim",
    "aug": "aug",
    "min6": "m6",
    "maj6": "6",
    "min7": "m7",
    "minmaj7": "m7",
    "maj7": "maj7",
    "7": "7",
    "dim7": "dim7",
    "hdim7": "m7",  # half-diminished -> practical acoustic m7 (or kept as m7b5 in advanced)
    "sus2": "sus2",
    "sus4": "sus4",
}


def _load_btc_bundle() -> Optional[Dict[str, object]]:
    """Lazy-load cached 170-class BTC Transformer model on CPU (runs <0.5s on Apple M5)."""
    global _BTC_BUNDLE
    with _BTC_LOCK:
        if _BTC_BUNDLE is not None:
            return _BTC_BUNDLE
        try:
            import torch  # type: ignore
            from huggingface_hub import snapshot_download  # type: ignore

            repo_root = Path(
                snapshot_download(
                    _BTC_REPO_ID,
                    allow_patterns=["*.py", "*.json", "btc_model_large_voca.pt", "btc_src/*.py"],
                )
            )
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))

            btc_model_mod = importlib.import_module("btc_src.btc_model")
            features_mod = importlib.import_module("btc_src.features")

            model = btc_model_mod.BTC_model(config=_BTC_MODEL_CFG)
            ckpt = torch.load(
                str(repo_root / "btc_model_large_voca.pt"),
                map_location="cpu",
                weights_only=False,
            )
            model.load_state_dict(ckpt["model"])
            model.eval()

            _BTC_BUNDLE = {
                "model": model,
                "mean": ckpt["mean"],
                "std": ckpt["std"],
                "idx_to_chord": features_mod.idx2voca_chord(),
                "audio_to_features": features_mod.audio_to_features,
            }
            return _BTC_BUNDLE
        except Exception as exc:
            logger.warning("BTC neural chord model unavailable (%s)", exc)
            return None


def _btc_label_to_guitar_symbol(btc_label: str, prefer_flats: bool) -> Tuple[str, int, str]:
    """Convert BTC label like 'G#:maj7', 'A#:min7', 'C' -> ('Abmaj7', 8, 'maj7')."""
    if btc_label in {"N", "X"}:
        return "N", -1, ""
    if ":" in btc_label:
        raw_root, raw_q = btc_label.split(":", 1)
    else:
        raw_root, raw_q = btc_label, "maj"

    root_pc = NOTE_TO_PC.get(raw_root, -1)
    if root_pc < 0:
        return "N", -1, ""
    root_name = pc_to_note(root_pc, prefer_flats=prefer_flats)
    q = _BTC_QUALITY_MAP.get(raw_q, "")
    return f"{root_name}{q}", root_pc, q


def predict_btc_frame_probs(
    audio_mono: np.ndarray,
    sr: int = 22050,
) -> Optional[Tuple[np.ndarray, float, Dict[int, str]]]:
    """Run 170-class BTC Transformer and return (probs [T, 170], frame_sec, idx_to_chord)."""
    bundle = _load_btc_bundle()
    if bundle is None:
        return None

    import torch  # type: ignore

    audio_to_features = bundle["audio_to_features"]  # type: ignore[assignment]
    model = bundle["model"]
    mean = bundle["mean"]
    std = bundle["std"]
    idx_to_chord: Dict[int, str] = bundle["idx_to_chord"]  # type: ignore[assignment]

    # Resample to 22050 if needed
    y = audio_mono.astype(np.float32)
    if sr != 22050:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=22050).astype(np.float32)

    feat = audio_to_features(
        y,
        sr_target=22050,
        inst_len=10.0,
        n_bins=144,
        bins_per_octave=24,
        hop_length=2048,
    )
    feat = feat.T  # [T, 144]
    orig_T = feat.shape[0]
    feat = (feat - mean) / std

    n = 108
    frame_sec = 10.0 / n
    num_pad = (n - (orig_T % n)) % n
    if num_pad > 0:
        feat = np.pad(feat, ((0, num_pad), (0, 0)), mode="constant", constant_values=0.0)
    num_chunks = feat.shape[0] // n

    x = torch.tensor(feat, dtype=torch.float32)
    probs_chunks: List[np.ndarray] = []

    with torch.no_grad():
        for c in range(num_chunks):
            chunk = x[c * n : (c + 1) * n, :].unsqueeze(0)  # [1, 108, 144]
            attn_out, _ = model.self_attn_layers(chunk)  # type: ignore[attr-defined]
            # Extract logits/probs from output_layer
            out = model.output_layer(attn_out)  # type: ignore[attr-defined]
            # BTC output_layer with probs_out=True returns (pred_idx, softmax_probs) or probs tensor
            if isinstance(out, tuple) and len(out) >= 2:
                p = out[1].squeeze(0)
            else:
                p = out.squeeze(0)
            if p.dim() == 2 and p.shape[-1] == 170:
                # Ensure valid probability distribution (apply softmax if raw logits)
                row_sum = float(p[0].sum().item())
                if not (0.95 <= row_sum <= 1.05) or float(p.min().item()) < -1e-4:
                    p = torch.softmax(p, dim=-1)
                probs_chunks.append(p.cpu().numpy())
            else:
                # Fallback: one-hot from predicted indices
                pred_idx = out[0].squeeze(0).cpu().numpy() if isinstance(out, tuple) else out.squeeze(0).cpu().numpy()
                oh = np.zeros((n, 170), dtype=np.float32)
                oh[np.arange(n), pred_idx] = 1.0
                probs_chunks.append(oh)

    all_probs = np.concatenate(probs_chunks, axis=0)[:orig_T]
    return all_probs, frame_sec, idx_to_chord


def decode_neural_chords_with_bass(
    audio_for_btc: np.ndarray,
    bass_chroma: np.ndarray,
    sr: int,
    hop_length: int,
    measure_bounds: Sequence[Tuple[float, float]],
    beats_per_measure: int,
    original_key: str,
) -> Optional[Tuple[List[List[ChordSpan]], int, float]]:
    """Beat-synchronous 170-class BTC Transformer decoding + Bass-stem slash-chord recovery."""
    res = predict_btc_frame_probs(audio_for_btc, sr=sr)
    if res is None or not measure_bounds:
        return None

    frame_probs, frame_sec, idx_to_chord = res
    prefer_flats = key_prefers_flats(original_key)

    # Half-measure slots (beat 0 & beat 2 in 4/4, full measure in 3/4)
    slots_per_measure = 2 if beats_per_measure == 4 else 1
    slot_bounds: List[Tuple[int, float, float, float, float]] = []
    for m_idx, (m_start, m_end) in enumerate(measure_bounds):
        m_dur = m_end - m_start
        for s_idx in range(slots_per_measure):
            b_off = (s_idx * beats_per_measure) / slots_per_measure
            b_dur = beats_per_measure / slots_per_measure
            t0 = m_start + (s_idx / slots_per_measure) * m_dur
            t1 = m_start + ((s_idx + 1) / slots_per_measure) * m_dur
            slot_bounds.append((m_idx, b_off, b_dur, t0, t1))

    T = len(slot_bounds)
    N = 170
    log_emissions = np.zeros((T, N), dtype=np.float32)
    slot_bass_vecs: List[np.ndarray] = []

    import librosa

    for t, (_, _, _, t0, t1) in enumerate(slot_bounds):
        f0 = max(0, int(t0 / frame_sec))
        f1 = max(f0 + 1, min(frame_probs.shape[0], int(np.ceil(t1 / frame_sec))))
        if f0 >= frame_probs.shape[0]:
            avg_p = np.full(N, 1.0 / N, dtype=np.float32)
        else:
            avg_p = np.mean(frame_probs[f0:f1], axis=0).astype(np.float32)

        # Suppress unknown 'X' (168) and silence 'N' (169) when the audio slot is not silent
        s0 = max(0, int(t0 * sr))
        s1 = min(len(audio_for_btc), max(s0 + 1, int(t1 * sr)))
        slot_rms = float(np.sqrt(np.mean(audio_for_btc[s0:s1] ** 2))) if s0 < s1 else 0.0

        avg_p[168] *= 0.10
        best_chord_p = float(np.max(avg_p[:168]))
        if slot_rms >= 0.012 and best_chord_p >= 0.02:
            # Sparse pop verses/intros often give 'N' high prior mass even when bass/synth harmony is present
            avg_p[169] *= 0.015
        elif best_chord_p >= 0.15:
            avg_p[169] *= 0.15
        log_emissions[t] = np.log(np.clip(avg_p, 1e-6, 1.0))

        bf0 = max(0, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length)))
        bf1 = max(bf0 + 1, min(bass_chroma.shape[1], int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))))
        b_vec = np.mean(bass_chroma[:, bf0:bf1], axis=1) if bf0 < bass_chroma.shape[1] else np.zeros(12, dtype=np.float32)
        slot_bass_vecs.append(b_vec.astype(np.float32))

    def _run_viterbi(emissions: np.ndarray) -> List[int]:
        dp = np.zeros((T, N), dtype=np.float32)
        backptr = np.zeros((T, N), dtype=np.int32)
        dp[0] = emissions[0]
        for t in range(1, T):
            is_measure_start = slot_bounds[t][1] == 0.0
            change_pen = 0.45 if is_measure_start else 1.25
            prev_best_idx = int(np.argmax(dp[t - 1]))
            prev_best_val = dp[t - 1, prev_best_idx]
            for j in range(N):
                stay_val = dp[t - 1, j]
                switch_val = prev_best_val - change_pen
                if stay_val >= switch_val:
                    dp[t, j] = stay_val + emissions[t, j]
                    backptr[t, j] = j
                else:
                    dp[t, j] = switch_val + emissions[t, j]
                    backptr[t, j] = prev_best_idx
        out_path = [0] * T
        out_path[-1] = int(np.argmax(dp[-1]))
        for t in range(T - 1, 0, -1):
            out_path[t - 1] = int(backptr[t, out_path[t]])
        return out_path

    # Pass 1: Fast raw neural Viterbi to confirm true key & harmonic style (R&B 7ths vs Pop/Folk triads)
    raw_path = _run_viterbi(log_emissions)
    from backend.audio.chords import refine_key_from_chords
    from backend.audio.music_profile import build_music_theory_log_priors

    prelim_spans: List[List[ChordSpan]] = []
    seventh_hits = 0
    valid_hits = 0
    for st_idx in raw_path:
        lbl = idx_to_chord.get(st_idx, "N")
        s_sym, _, _ = _btc_label_to_guitar_symbol(lbl, prefer_flats=prefer_flats)
        if s_sym != "N":
            valid_hits += 1
            if "7" in s_sym or "maj" in s_sym:
                seventh_hits += 1
            prelim_spans.append([ChordSpan(symbol=s_sym, beat_offset=0.0, duration_beats=2.0, confidence=0.8)])

    confirmed_key = refine_key_from_chords(prelim_spans, original_key) if prelim_spans else original_key
    prefer_flats = key_prefers_flats(confirmed_key)
    rough_genre = "rnb_soul" if (valid_hits > 0 and (seventh_hits / valid_hits) >= 0.22) else "synth_pop"

    # Pass 2: Music-Theory-Guided Viterbi (adds gentle diatonic + genre harmonic priors over 170 states)
    theory_priors = build_music_theory_log_priors(idx_to_chord, confirmed_key, genre_hint=rough_genre)
    guided_emissions = log_emissions + theory_priors[None, :]
    path = _run_viterbi(guided_emissions)

    # Convert to guitar symbols + Bass-stem Slash-Chord Recovery
    decoded_symbols: List[str] = []
    decoded_conf: List[float] = []
    slash_count = 0

    for t, st_idx in enumerate(path):
        btc_lbl = idx_to_chord.get(st_idx, "N")
        sym, root_pc, quality = _btc_label_to_guitar_symbol(btc_lbl, prefer_flats=prefer_flats)
        conf = float(np.clip(np.exp(log_emissions[t, st_idx]), 0.2, 1.0))

        if root_pc >= 0 and sym != "N":
            b_vec = slot_bass_vecs[t]
            b_energy = float(np.max(b_vec))
            best_bass_pc = int(np.argmax(b_vec))
            root_bass_val = float(b_vec[root_pc])

            is_minor = quality.startswith("m") and not quality.startswith("maj")
            valid_bass_intervals = {3, 7, 10} if is_minor else {4, 7, 11}
            interval = (best_bass_pc - root_pc) % 12

            if (
                interval in valid_bass_intervals
                and b_energy >= 0.48
                and b_vec[best_bass_pc] >= 1.45 * (root_bass_val + 0.05)
            ):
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
                    sym = f"{sym}/{bass_name}"
                    slash_count += 1

        decoded_symbols.append(sym)
        decoded_conf.append(round(conf, 3))

    # Group into measures & merge identical adjacent halves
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
    return measures_chords, slash_count, round(strong_ratio, 3)
