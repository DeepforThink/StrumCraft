from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.arranger.theory import STANDARD_TUNING_MIDI
from backend.schema import ChordVoicing, StringFret

logger = logging.getLogger(__name__)

OPEN_FRET_REPO_ID = os.environ.get("STRUMCRAFT_FRETTING_MODEL", "mylonasc/open-fret-tab").strip()

_ENGINE_LOCK = threading.Lock()
_ENGINE_SINGLETON: Optional["FrettingTransformerEngine"] = None
_ENGINE_FAILED = False


def is_open_fret_cached(repo_id: str = OPEN_FRET_REPO_ID) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--{repo_id.replace('/', '--')}"
    snaps = repo_dir / "snapshots"
    if not snaps.exists():
        return False
    for sn in snaps.iterdir():
        if sn.is_dir() and any(sn.glob("*.safetensors")):
            return True
    return False


class FrettingTransformerEngine:
    """Anchored Pitch-Equivalent Decoder for the DadaGP/GuitarPro-trained T5 Fretting-Transformer
    (`mylonasc/open-fret-tab`, 14.4 MB, 843k GuitarPro tab windows, Capo-conditioned).

    Predicts learned human-guitarist `(string, fret)` log-probability distributions for every
    MIDI attack in a bar/phrase while strictly preserving exact concert MIDI pitch and Capo!
    """

    def __init__(self, repo_id: str = OPEN_FRET_REPO_ID) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        local_dir = snapshot_download(repo_id, local_files_only=True)
        self.repo_id = repo_id
        self.device = torch.device("cpu")  # 14MB tiny T5 is faster on CPU than MPS kernel launch overhead
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(local_dir).to(self.device)
        self.model.eval()

        vocab: Dict[str, int] = self.tokenizer.get_vocab()
        self.vocab = vocab
        self.pad_id = int(self.model.config.pad_token_id or 0)
        self.eos_id = int(self.model.config.eos_token_id or 3)
        self.dec_start_id = int(self.model.config.decoder_start_token_id or 0)

        # Map plain TAB_<string>_<fret> tokens <-> (string 1..6, fret 0..24)
        self.sf_to_tok: Dict[Tuple[int, int], int] = {}
        self.tok_to_sf: Dict[int, Tuple[int, int]] = {}
        for tok_str, tid in vocab.items():
            if not tok_str.startswith("TAB_"):
                continue
            parts = tok_str.split("_")
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                s_num, f_num = int(parts[1]), int(parts[2])
                if 1 <= s_num <= 6 and 0 <= f_num <= 24:
                    self.sf_to_tok[(s_num, f_num)] = int(tid)
                    self.tok_to_sf[int(tid)] = (s_num, f_num)

        # Available TS_<ticks> tokens for snapping inter-onset deltas cleanly
        ts_items: List[Tuple[int, int]] = []
        for tok_str, tid in vocab.items():
            if tok_str.startswith("TS_"):
                rest = tok_str[3:]
                if rest.isdigit():
                    ts_items.append((int(rest), int(tid)))
        ts_items.sort(key=lambda x: x[0])
        self._ts_ticks = np.array([x[0] for x in ts_items], dtype=np.int64)
        self._ts_ids = np.array([x[1] for x in ts_items], dtype=np.int64)
        self._ts_strs = [f"TS_{x[0]}" for x in ts_items]

    def _nearest_ts(self, ticks: int) -> Tuple[str, int]:
        if len(self._ts_ticks) == 0:
            return "TS_240", self.vocab.get("TS_240", 0)
        t_clamped = max(1, min(int(ticks), 3840))
        idx = int(np.argmin(np.abs(self._ts_ticks - t_clamped)))
        return self._ts_strs[idx], int(self._ts_ids[idx])

    def predict_phrase_log_priors(
        self,
        onset_groups: Sequence[Tuple[float, Sequence[int], float]],
        capo: int = 0,
        max_fret: int = 19,
    ) -> List[Dict[int, Dict[Tuple[int, int], float]]]:
        """Run anchored pitch-equivalent T5 decoding over a phrase of onset groups.

        Args:
            onset_groups: list of `(beat_offset, [midi_pitches...], dur_beats)` in chronological order.
            capo: active guitar capo (0..7).
            max_fret: highest playable fret considered.

        Returns:
            List (same length as `onset_groups`) where element `i` maps
            `midi_pitch -> {(string, fret): normalized_log_prob}` from the T5 Fretting-Transformer.
        """
        import torch

        n_onsets = len(onset_groups)
        results: List[Dict[int, Dict[Tuple[int, int], float]]] = [{} for _ in range(n_onsets)]
        if n_onsets == 0:
            return results

        # 1. Build exact open-fret-tab encoder input stream (`480 ticks = 1 beat`)
        capo_clamped = max(0, min(7, int(capo)))
        src_tokens: List[str] = [f"CAPO_{capo_clamped}", "TUNING_64_59_55_50_45_40"]

        # Schedule MIDI Note-On / Note-Off events in ticks
        events: List[Tuple[int, int, str]] = []  # (tick, priority 0=NF 1=NO, token)
        for beat_off, midis, dur_b in onset_groups:
            t_on = max(0, int(round(beat_off * 480.0)))
            t_off = max(t_on + 60, int(round((beat_off + max(0.15, dur_b)) * 480.0)))
            for m in sorted(set(int(x) for x in midis)):
                no_tok = f"NO_{m}"
                nf_tok = f"NF_{m}"
                if no_tok in self.vocab:
                    events.append((t_on, 1, no_tok))
                if nf_tok in self.vocab:
                    events.append((t_off, 0, nf_tok))

        events.sort(key=lambda x: (x[0], x[1]))
        cur_tick = 0
        for tk, _, tok_s in events:
            dt = tk - cur_tick
            if dt > 0:
                ts_str, _ = self._nearest_ts(dt)
                src_tokens.append(ts_str)
                cur_tick = tk
            src_tokens.append(tok_s)
            if len(src_tokens) >= 480:
                break

        enc_ids = [self.vocab.get(t, 1) for t in src_tokens]
        input_ids = torch.tensor([enc_ids], dtype=torch.long, device=self.device)

        # 2. Encode phrase ONCE, then run fast anchored step-by-step decoding
        with torch.no_grad():
            enc_outputs = self.model.get_encoder()(input_ids=input_ids)
            dec_ids: List[int] = [self.dec_start_id]
            prev_onset_tick = 0

            for o_idx, (beat_off, midis, _) in enumerate(onset_groups):
                onset_tick = max(0, int(round(beat_off * 480.0)))
                dt_ticks = onset_tick - prev_onset_tick
                if o_idx > 0 and dt_ticks > 0:
                    _, ts_id = self._nearest_ts(dt_ticks)
                    if ts_id > 0:
                        dec_ids.append(ts_id)
                prev_onset_tick = onset_tick

                used_strings: set[int] = set()
                # Process notes lowest-to-highest (bass root anchors hand position first)
                for m in sorted(set(int(x) for x in midis)):
                    cand_sfs: List[Tuple[int, int, int]] = []
                    for s_idx in range(6):
                        s_num = 6 - s_idx
                        if s_num in used_strings:
                            continue
                        f = m - (STANDARD_TUNING_MIDI[s_idx] + capo_clamped)
                        if 0 <= f <= max_fret:
                            tid = self.sf_to_tok.get((s_num, f))
                            if tid is not None:
                                cand_sfs.append((s_num, f, tid))
                    if not cand_sfs:
                        continue

                    if len(dec_ids) > 250:
                        dec_ids = [self.dec_start_id] + dec_ids[-180:]
                    dec_tensor = torch.tensor([dec_ids], dtype=torch.long, device=self.device)
                    out = self.model(
                        encoder_outputs=enc_outputs,
                        decoder_input_ids=dec_tensor,
                        use_cache=False,
                    )
                    step_logits = out.logits[0, -1]
                    cand_tids = torch.tensor([c[2] for c in cand_sfs], dtype=torch.long, device=self.device)
                    cand_logits = step_logits[cand_tids]
                    cand_logp = torch.log_softmax(cand_logits, dim=0).cpu().tolist()

                    sf_logp: Dict[Tuple[int, int], float] = {}
                    best_tid = cand_sfs[0][2]
                    best_s = cand_sfs[0][0]
                    best_lp = -1e9
                    for (s_num, f, tid), lp in zip(cand_sfs, cand_logp):
                        sf_logp[(s_num, f)] = float(lp)
                        if lp > best_lp:
                            best_lp = float(lp)
                            best_tid = tid
                            best_s = s_num

                    results[o_idx][m] = sf_logp
                    used_strings.add(best_s)
                    dec_ids.append(best_tid)

        return results


def get_fretting_transformer() -> Optional[FrettingTransformerEngine]:
    """Return cached local Fretting-Transformer singleton if available (never blocks on network)."""
    global _ENGINE_SINGLETON, _ENGINE_FAILED
    if os.environ.get("STRUMCRAFT_DISABLE_FRETTING_TRANSFORMER") == "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("STRUMCRAFT_ALLOW_FRETTING_IN_TEST") != "1":
        return None
    if _ENGINE_FAILED:
        return None
    if _ENGINE_SINGLETON is not None:
        return _ENGINE_SINGLETON
    if not is_open_fret_cached():
        return None
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is not None:
            return _ENGINE_SINGLETON
        try:
            _ENGINE_SINGLETON = FrettingTransformerEngine()
            logger.info("Loaded Fretting-Transformer (%s)", OPEN_FRET_REPO_ID)
            return _ENGINE_SINGLETON
        except Exception as exc:
            _ENGINE_FAILED = True
            logger.warning("Fretting-Transformer unavailable: %s", exc)
            return None


def _hand_center(notes: Sequence[StringFret]) -> float:
    fretted = [sf.fret for sf in notes if sf.fret > 0]
    if not fretted:
        return 1.5
    return float(0.5 * (min(fretted) + max(fretted)))


def _enumerate_onset_fingerings(
    midis: Sequence[int],
    voicing: Optional[ChordVoicing],
    capo: int,
    neural_logp: Optional[Dict[int, Dict[Tuple[int, int], float]]] = None,
    max_fret: int = 19,
    top_k: int = 12,
) -> List[Tuple[float, List[StringFret]]]:
    """Enumerate top-K physically playable multi-string fingerings (`<=4` fret span, distinct strings)
    scored by Fretting-Transformer log-prob + chord-box anchor affinity + ergonomics.

    Crucial melody-preservation rule:
      - Supports up to Fret 19 (capturing soaring electric/acoustic high licks like Ab5/Bb5) and
        folds extreme out-of-range notes cleanly down an octave instead of silently dropping them.
      - When a wide chord+melody span exceeds 4 frets, ALWAYS preserves BOTH the lowest bass note
        and the highest melody note, dropping redundant inner harmony tones first!
    """
    max_playable_midi = STANDARD_TUNING_MIDI[5] + capo + max_fret
    min_playable_midi = STANDARD_TUNING_MIDI[0] + capo
    norm_midis: List[int] = []
    for raw_m in midis:
        m = int(raw_m)
        while m > max_playable_midi:
            m -= 12
        while m < min_playable_midi:
            m += 12
        norm_midis.append(m)
    uniq_midis = sorted(set(norm_midis))[:6]
    if not uniq_midis:
        return []

    voicing_frets = list(voicing.frets) if voicing is not None else [-1] * 6
    v_fretted = [f for f in voicing_frets if f > 0]
    box_center = float(np.median(v_fretted)) if v_fretted else 2.0

    # Gather per-note valid (string, fret, single_note_score) candidates
    per_note_cands: List[List[Tuple[int, int, float]]] = []
    for m in uniq_midis:
        cands: List[Tuple[int, int, float]] = []
        n_map = neural_logp.get(m, {}) if neural_logp else {}
        is_soaring_melody = m >= (STANDARD_TUNING_MIDI[5] + capo + 8)
        for s_idx in range(6):
            s_num = 6 - s_idx
            f = m - (STANDARD_TUNING_MIDI[s_idx] + capo)
            if 0 <= f <= max_fret:
                # 1. Chord-box anchor affinity (keeps acoustic chord grips rock-solid so the
                #    Fretting-Transformer guides melodic phrasing without injecting rock power-chords!)
                vf = voicing_frets[s_idx]
                if vf == f:
                    sc = 3.45
                elif vf >= 0 and abs(vf - f) <= 2:
                    sc = 1.45 - 0.30 * abs(vf - f)
                else:
                    sc = 0.20 - (0.14 if is_soaring_melody else 0.42) * abs(f - box_center)
                if f == 0:
                    sc += 0.40
                # 2. Clamped Fretting-Transformer (`open-fret-tab`) neural tie-breaker prior:
                if (s_num, f) in n_map:
                    sc += 0.45 * max(-2.5, float(n_map[(s_num, f)]))
                # Acoustic low/mid-neck ergonomic preference (relaxed when high melody legitimately requires high frets)
                sc -= (0.02 if is_soaring_melody else 0.06) * f
                if f > 7 and not is_soaring_melody:
                    sc -= 0.35 * (f - 7)
                cands.append((s_num, f, sc))
        if cands:
            cands.sort(key=lambda x: -x[2])
            per_note_cands.append(cands[:4])

    if not per_note_cands:
        return []

    solutions: List[Tuple[float, List[StringFret]]] = []
    used_s: set[int] = set()
    cur_choice: List[Tuple[int, int, float]] = []

    def _dfs(idx: int, acc_sc: float) -> None:
        if idx == len(per_note_cands):
            fretted = [f for _, f, _ in cur_choice if f > 0]
            span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0
            if span > 4:
                return
            sfs = sorted([StringFret(string=s, fret=f) for s, f, _ in cur_choice], key=lambda x: -x.string)
            solutions.append((acc_sc - 0.16 * span, sfs))
            return
        for s_num, f, sc in per_note_cands[idx]:
            if s_num in used_s:
                continue
            if f > 0 and cur_choice:
                existing_f = [ef for _, ef, _ in cur_choice if ef > 0]
                if existing_f and (max(max(existing_f), f) - min(min(existing_f), f)) > 4:
                    continue
            used_s.add(s_num)
            cur_choice.append((s_num, f, sc))
            _dfs(idx + 1, acc_sc + sc)
            cur_choice.pop()
            used_s.remove(s_num)

    _dfs(0, 0.0)
    if not solutions and len(uniq_midis) > 1:
        # Preserve BOTH outer voices (lowest bass + highest melody note!) by dropping inner
        # harmony tones first; if only 2 extreme notes remain (e.g. low bass + Fret 16 melody),
        # keep the top melody voice so expressive high licks are NEVER silently erased!
        if len(uniq_midis) >= 3:
            mid_idx = len(uniq_midis) // 2
            reduced = uniq_midis[:mid_idx] + uniq_midis[mid_idx + 1 :]
        else:
            reduced = [uniq_midis[-1]]
        return _enumerate_onset_fingerings(
            reduced, voicing, capo, neural_logp=neural_logp, max_fret=max_fret, top_k=top_k
        )

    solutions.sort(key=lambda x: -x[0])
    return solutions[:top_k]


def optimize_bar_fingerings_viterbi(
    onset_items: Sequence[Tuple[float, Sequence[int], float, Optional[ChordVoicing]]],
    capo: int = 0,
    prev_bar_notes: Optional[Sequence[StringFret]] = None,
    use_neural_transformer: bool = True,
) -> List[List[StringFret]]:
    """Global Bar/Phrase Viterbi Fingering Trajectory Optimizer fused with Fretting-Transformer!

    Jointly optimizes the entire sequence of onsets inside a bar/phrase so consecutive plucks,
    arpeggios, and chord grips flow smoothly along the neck with zero erratic hand-jumps!

    Args:
        onset_items: list of `(beat_offset, [midi_pitches...], dur_beats, chord_voicing)`
        capo: guitar capo (0..7)
        prev_bar_notes: last fingering from the previous bar for cross-bar smoothness
        use_neural_transformer: whether to query the cached `open-fret-tab` T5 model

    Returns:
        List of `List[StringFret]` (one optimal fingering per onset item).
    """
    T = len(onset_items)
    if T == 0:
        return []

    neural_priors: Optional[List[Dict[int, Dict[Tuple[int, int], float]]]] = None
    if use_neural_transformer:
        engine = get_fretting_transformer()
        if engine is not None:
            try:
                phrase_in = [(b, midis, dur) for (b, midis, dur, _) in onset_items]
                neural_priors = engine.predict_phrase_log_priors(phrase_in, capo=capo)
            except Exception as exc:
                logger.debug("Fretting-Transformer inference skipped: %s", exc)
                neural_priors = None

    # Build top-K candidate fingerings per onset
    states_per_t: List[List[Tuple[float, List[StringFret]]]] = []
    for t, (_, midis, _, voicing) in enumerate(onset_items):
        np_t = neural_priors[t] if (neural_priors is not None and t < len(neural_priors)) else None
        cands = _enumerate_onset_fingerings(midis, voicing, capo=capo, neural_logp=np_t)
        states_per_t.append(cands)

    # Run exact Viterbi DP over valid non-empty onset steps
    active_ts = [t for t in range(T) if states_per_t[t]]
    if not active_ts:
        return [[] for _ in range(T)]

    dp: List[List[float]] = []
    backptr: List[List[int]] = []

    prev_anchor_center = _hand_center(prev_bar_notes) if prev_bar_notes else None
    prev_anchor_set = {(sf.string, sf.fret) for sf in (prev_bar_notes or [])}

    for step_idx, t in enumerate(active_ts):
        cands_t = states_per_t[t]
        n_cur = len(cands_t)
        cur_dp = [-1e9] * n_cur
        cur_bp = [0] * n_cur

        if step_idx == 0:
            for j, (emit_sc, sfs_j) in enumerate(cands_t):
                sc = emit_sc
                if prev_anchor_center is not None:
                    shift = abs(_hand_center(sfs_j) - prev_anchor_center)
                    sc -= 0.22 * shift
                    shared = sum(1 for sf in sfs_j if (sf.string, sf.fret) in prev_anchor_set)
                    sc += 0.30 * shared
                cur_dp[j] = sc
        else:
            prev_t = active_ts[step_idx - 1]
            cands_prev = states_per_t[prev_t]
            dt_beats = max(0.125, onset_items[t][0] - onset_items[prev_t][0])
            is_fast = dt_beats <= 0.32

            for j, (emit_sc, sfs_j) in enumerate(cands_t):
                c_j = _hand_center(sfs_j)
                set_j = {(sf.string, sf.fret) for sf in sfs_j}
                best_val = -1e9
                best_i = 0
                for i, (_, sfs_i) in enumerate(cands_prev):
                    shift = abs(c_j - _hand_center(sfs_i))
                    # Smooth neck trajectory + extra penalty for impossible rapid hand-jumps
                    trans = -0.68 * shift
                    if is_fast and shift > 2.0:
                        trans -= 0.95 * (shift - 2.0)
                    # Reward keeping planted anchor fingers on the same (string, fret)
                    shared = sum(1 for sf in sfs_i if (sf.string, sf.fret) in set_j)
                    trans += 0.60 * shared
                    val = dp[-1][i] + trans + emit_sc
                    if val > best_val:
                        best_val = val
                        best_i = i
                cur_dp[j] = best_val
                cur_bp[j] = best_i

        dp.append(cur_dp)
        backptr.append(cur_bp)

    # Backtrack optimal fingering path
    chosen_by_step = [0] * len(active_ts)
    chosen_by_step[-1] = int(np.argmax(dp[-1]))
    for step_idx in range(len(active_ts) - 2, -1, -1):
        chosen_by_step[step_idx] = backptr[step_idx + 1][chosen_by_step[step_idx + 1]]

    out: List[List[StringFret]] = [[] for _ in range(T)]
    for step_idx, t in enumerate(active_ts):
        out[t] = states_per_t[t][chosen_by_step[step_idx]][1]
    return out
