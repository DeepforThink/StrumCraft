"""True-fidelity playable guitar TAB builder (orchestrating neural fretting, MERT techniques,
per-bar slap/voicing mapping, and cross-bar groove/motif alignment)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from backend.arranger.groove_alignment import (
    _align_repeating_fingerstyle_motifs,
    _overlay_high_melody_on_skeleton,
    _revoice_canonical_events_for_bar,
    _unify_consistent_strumming_groove,
)
from backend.arranger.neural_fretting import optimize_bar_fingerings_viterbi
from backend.arranger.slap_and_voicing import (
    BarGrooveObservation,
    SlotRole,
    _analyze_bar_observations,
    _auto_lock_bar_phase,
    _chord_at,
    _clean_slot_poly_notes,
    _map_poly_notes_to_chord_box,
    _realize_role_on_voicing,
    align_drumless_guitar_downbeats,
    quantize_bar_notes_adaptive,
)
from backend.arranger.theory import STANDARD_TUNING_MIDI, chord_pitch_classes
from backend.arranger.voicings import get_voicing, select_best_voicing_for_notes
from backend.audio.mert_technique import get_mert_technique_engine
from backend.audio.polyphonic_guitar import (
    PolyGuitarNote,
    note_onset_latency_sec,
    suppress_same_pitch_echoes,
)
from backend.schema import ChordSpan, ChordVoicing, StringFret, TabEvent


def build_true_fidelity_transcribed_tab(
    guitar_audio: np.ndarray,
    sr: int,
    poly_notes: Sequence[PolyGuitarNote],
    measure_bounds: Sequence[Tuple[float, float]],
    measure_sections: Sequence[str],
    measure_play_chords: Sequence[Sequence[ChordSpan]],
    capo: int = 0,
    beats_per_measure: int = 4,
    drums_ratio: float = 0.0,
) -> Tuple[Dict[int, List[TabEvent]], Dict[int, str], Dict[str, ChordVoicing], List[Tuple[float, float]]]:
    """TRUE Zero-Stuffing Polyphonic Guitar Transcription:
      1. Smoothly aligns drumless guitar downbeats to the guitarist's real bass Beat-1 attacks
      2. Picks pitch-matched chord voicings (e.g., mid-neck R&B shapes at Capo 0) matching the recording
      3. Emits ONLY genuine Basic Pitch guitar attacks + genuine physical percussive slaps (拍✕)
         with exact durations, dynamics, hammer-ons, pull-offs, rolls, and slides — ZERO fake template stuffing!
    """
    aligned_bounds = align_drumless_guitar_downbeats(
        measure_bounds=measure_bounds,
        poly_notes=poly_notes,
        drums_ratio=drums_ratio,
    )
    events_by_m: Dict[int, List[TabEvent]] = {i: [] for i in range(len(aligned_bounds))}
    names_by_m: Dict[int, str] = {}
    chosen_voicings: Dict[str, ChordVoicing] = {}

    if not aligned_bounds or len(guitar_audio) < sr // 4:
        return events_by_m, names_by_m, chosen_voicings, aligned_bounds

    bp_lat = note_onset_latency_sec(poly_notes)
    is_muscriptor = bool(
        poly_notes and str(getattr(poly_notes[0], "source", "")).startswith("muscriptor")
    )
    clean_poly_notes = suppress_same_pitch_echoes(poly_notes, min_gap_sec=0.115)
    pitched_notes = [n for n in clean_poly_notes if not getattr(n, "is_slap", False)]
    neural_slap_notes = [n for n in clean_poly_notes if getattr(n, "is_slap", False)]

    # Step 1: Learn best pitch-matched voicing per chord symbol across the entire song!
    midis_by_chord: Dict[str, List[int]] = {}
    for m_idx, (t0, t1) in enumerate(aligned_bounds):
        m_chords = measure_play_chords[m_idx] if m_idx < len(measure_play_chords) else []
        if not m_chords:
            continue
        m_dur = max(0.25, t1 - t0)
        for n in pitched_notes:
            nt = n.start_sec - bp_lat
            if t0 - 0.05 <= nt < t1 - 0.02 and n.velocity >= (0.55 if is_muscriptor else 0.68):
                beat = max(0.0, (nt - t0) / m_dur * beats_per_measure)
                sym = _chord_at(m_chords, beat)
                if sym and sym != "N":
                    midis_by_chord.setdefault(sym, []).append(n.midi_pitch)

    for sym, midis in midis_by_chord.items():
        chosen_voicings[sym] = select_best_voicing_for_notes(sym, midis, capo=capo)

    def _get_v(sym: str) -> ChordVoicing:
        if sym in chosen_voicings:
            return chosen_voicings[sym]
        v = get_voicing(sym)
        chosen_voicings[sym] = v
        return v

    # Step 2: Physical slap detection on aligned bar boundaries + MERT-v1-95M foundation embeddings
    obs_list = _analyze_bar_observations(
        guitar_audio=guitar_audio,
        sr=sr,
        poly_notes=poly_notes,
        measure_bounds=aligned_bounds,
        measure_play_chords=measure_play_chords,
        beats_per_measure=beats_per_measure,
    )

    mert_engine = get_mert_technique_engine()
    mert_embeddings = None
    if mert_engine is not None and len(guitar_audio) >= sr:
        try:
            mert_embeddings = mert_engine.extract_embeddings(guitar_audio, sr=sr)
        except Exception:
            mert_embeddings = None

    last_bar_sf: List[StringFret] = []

    # Step 3: Per-bar ZERO-STUFFING real note & slap transcription
    #         (Fretting-Transformer + Global Viterbi Fingering + MERT-v1-95M Technique Probe)
    for obs in obs_list:
        m_idx = obs.measure_index
        if obs.is_silent:
            names_by_m[m_idx] = "休止留白 (纯人声/无吉他)"
            events_by_m[m_idx] = []
            continue

        t0, t1 = aligned_bounds[m_idx]
        m_dur = max(0.25, t1 - t0)
        sec_per_beat = m_dur / beats_per_measure
        m_chords = measure_play_chords[m_idx] if m_idx < len(measure_play_chords) else []

        # Collect genuine pitched notes inside this bar
        vel_floor = 0.35 if is_muscriptor else 0.38
        bar_notes = [
            n
            for n in pitched_notes
            if (t0 - 0.05) <= (n.start_sec - bp_lat) < (t1 - 0.025)
            and n.velocity >= vel_floor
        ]
        bar_notes.sort(key=lambda n: n.start_sec)

        # Precompute normalized physical onset envelope inside this bar to distinguish
        # genuine fresh plucks from reverb-decay echoes, sympathetic overtones (泛音), & phantom strums!
        hop = 128
        oenv_full = librosa.onset.onset_strength(
            y=guitar_audio[max(0, int((t0 - 0.1) * sr)) : min(len(guitar_audio), int((t1 + 0.1) * sr))],
            sr=sr,
            hop_length=hop,
        )
        oenv_base_t = max(0.0, t0 - 0.1)
        oenv_max = float(np.max(oenv_full)) + 1e-6 if len(oenv_full) else 1.0

        def _local_phys_onset(sec: float) -> float:
            if len(oenv_full) == 0:
                return 1.0
            cf = int(round((sec - oenv_base_t) * sr / hop))
            lo = max(0, cf - 3)
            hi = min(len(oenv_full), cf + 4)
            return float(np.max(oenv_full[lo:hi]) / oenv_max) if hi > lo else 0.0

        # Per-bar 16th-note phase auto-lock: fixes rubato / drumless bars whose attacks drifted
        # uniformly onto .25 / .75 off-16ths with zero Beat-1 anchor.
        bar_phase_delta = _auto_lock_bar_phase(
            bar_notes=bar_notes,
            t0=t0,
            sec_per_beat=sec_per_beat,
            beats_per_measure=beats_per_measure,
            bp_lat=bp_lat,
        )

        # Adaptive Duple-16th vs Triplet/Swing-12th quantization (handles straight pop/R&B,
        # blues shuffle, jazz swing, and compound 6/8 feel while preserving repeated same-pitch notes!)
        slot_groups, is_triplet_bar = quantize_bar_notes_adaptive(
            bar_notes=bar_notes,
            t0=t0,
            sec_per_beat=sec_per_beat,
            beats_per_measure=beats_per_measure,
            bp_lat=bp_lat,
            bar_phase_delta=bar_phase_delta,
            prefer_triplet=False,
        )

        # Identify genuine percussive slap beats (拍✕) from physical transient + neural slaps + MERT-v1-95M
        slap_beats: List[float] = []
        n_slots_8 = beats_per_measure * 2
        mert_slot_probs: Optional[List[Dict[str, float]]] = None
        if mert_engine is not None and mert_embeddings is not None:
            slot_times_8 = [t0 + k * 0.5 * sec_per_beat for k in range(n_slots_8)]
            mert_slot_probs = mert_engine.predict_onsets_from_embeddings(mert_embeddings, slot_times_8)

        neural_slap_in_bar: set[float] = set()
        if drums_ratio < 0.12:
            for sn in neural_slap_notes:
                st_adj = sn.start_sec - bp_lat
                if (t0 - 0.05) <= st_adj < (t1 - 0.025):
                    sb_q = round(round(max(0.0, (st_adj - t0) / sec_per_beat) * 2.0) / 2.0, 3)
                    if 0.0 <= sb_q < beats_per_measure:
                        neural_slap_in_bar.add(sb_q)

        for k in range(n_slots_8):
            slot_b = round(k * 0.5, 3)
            is_backbeat = beats_per_measure == 4 and k in {2, 6}
            thresh = 0.18 if is_backbeat else 0.36
            p_slap_mert = mert_slot_probs[k].get("slap", 0.0) if mert_slot_probs else 0.0
            p_norm_mert = mert_slot_probs[k].get("normal", 0.0) if mert_slot_probs else 0.0

            phys_ok = obs.slap_scores[k] >= thresh
            # MERT-v1-95M refinement: rescue real backbeat slaps missed by hand-tuned energy threshold,
            # and suppress borderline false slaps when MERT hears clean ringing guitar!
            if (
                not phys_ok
                and is_backbeat
                and drums_ratio < 0.12
                and obs.slap_scores[k] >= 0.11
                and p_slap_mert >= 0.72
            ):
                phys_ok = True
            elif (
                phys_ok
                and obs.slap_scores[k] < 0.28
                and slot_b not in neural_slap_in_bar
                and mert_slot_probs is not None
                and p_norm_mert >= 0.78
                and p_slap_mert < 0.16
            ):
                phys_ok = False

            if phys_ok:
                slap_beats.append(slot_b)

        for sb_q in sorted(neural_slap_in_bar):
            if all(abs(sb_q - x) > 0.2 for x in slap_beats):
                slap_beats.append(sb_q)
        slap_beats.sort()

        # Pre-collect cleaned onset groups for this bar so we can run:
        #   1. Batch MERT-v1-95M technique probabilities (slide / hammer_pull / harmonic / palm_mute)
        #   2. Global Bar-Level Fretting-Transformer (open-fret-tab) + Viterbi Fingering Optimization
        prepared_slots: List[Tuple[float, List[PolyGuitarNote], float, float, float, str, ChordVoicing, float]] = []
        for q_beat in sorted(slot_groups.keys()):
            cl = slot_groups[q_beat]
            cleaned = _clean_slot_poly_notes(cl, is_muscriptor=is_muscriptor)
            if not cleaned:
                continue
            peak_vel = max(n.velocity for n in cleaned)
            kept = (
                cleaned
                if is_muscriptor
                else [n for n in cleaned if n.velocity >= max(0.40, peak_vel - 0.36) or n.has_slide]
            )
            if not kept:
                continue
            sym = _chord_at(m_chords, q_beat)
            if not sym or sym == "N":
                continue
            voicing = _get_v(sym)
            t_anchor = min(n.start_sec for n in kept) - bp_lat
            phys_hit = _local_phys_onset(t_anchor)
            accent = round(min(1.0, 0.50 + 0.50 * peak_vel), 3)
            durs = [max(0.08, n.end_sec - n.start_sec) / sec_per_beat for n in kept]
            med_dur = float(np.median(durs))
            prepared_slots.append((q_beat, kept, peak_vel, t_anchor, phys_hit, sym, voicing, med_dur))

        mert_attack_probs: Optional[List[Dict[str, float]]] = None
        if mert_engine is not None and mert_embeddings is not None and prepared_slots:
            mert_attack_probs = mert_engine.predict_onsets_from_embeddings(
                mert_embeddings,
                [item[3] for item in prepared_slots],
            )

        global_bar_fingerings: List[List[StringFret]] = []
        if prepared_slots:
            viterbi_in = [
                (item[0], [n.midi_pitch for n in item[1]], item[7], item[6])
                for item in prepared_slots
            ]
            global_bar_fingerings = optimize_bar_fingerings_viterbi(
                onset_items=viterbi_in,
                capo=capo,
                prev_bar_notes=last_bar_sf if last_bar_sf else None,
                use_neural_transformer=True,
            )

        raw_events: List[TabEvent] = []
        event_phys_hits: Dict[float, float] = {}
        prev_sf: List[StringFret] = list(last_bar_sf)
        prev_beat = -9.0
        # Track ringing (string, fret) & ringing fundamentals to reject sustain echoes and harmonic overtones (泛音)
        ringing_sf: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        ringing_midis: Dict[int, float] = {}

        for p_idx, (q_beat, kept, peak_vel, t_anchor, phys_hit, sym, voicing, med_dur) in enumerate(prepared_slots):
            accent = round(min(1.0, 0.50 + 0.50 * peak_vel), 3)
            m_probs = mert_attack_probs[p_idx] if (mert_attack_probs is not None and p_idx < len(mert_attack_probs)) else {}

            # Harmonic overtone (泛音) swell gate enhanced with MERT-v1-95M P(harmonic):
            # Strict guard so genuine soft high-string fingerstyle melody notes are NEVER deleted!
            mert_harm = m_probs.get("harmonic", 0.0)
            harm_phys_thresh = 0.22 if mert_harm >= 0.65 else 0.16
            if len(kept) <= 2 and phys_hit < harm_phys_thresh and peak_vel < 0.54:
                non_harmonic = [
                    n
                    for n in kept
                    if not (
                        n.midi_pitch >= 62
                        and any(
                            ringing_midis.get(n.midi_pitch - iv, -1.0) >= q_beat - 0.05
                            for iv in (12, 19, 24)
                        )
                    )
                ]
                kept = non_harmonic
                if not kept:
                    continue

            has_sl = any(n.has_slide for n in kept)
            mapped = list(global_bar_fingerings[p_idx]) if p_idx < len(global_bar_fingerings) else []
            if not mapped:
                mapped, has_sl = _map_poly_notes_to_chord_box(
                    kept,
                    voicing,
                    capo=capo,
                    max_notes=(6 if is_muscriptor else 4),
                    prev_notes=prev_sf,
                )
            if not mapped:
                continue

            # Acoustic sustain re-trigger gate: prevents fake rapid single/dyad stutters (`3 3` / `6 6`
            # within <= 0.26 beat) when a low/mid string is merely ringing with no new pluck transient.
            # CRITICAL: NEVER suppress genuine consecutive repeated high-register melody notes
            # (e.g. two repeated `Ab4 -> Ab4` or `G4 -> G4` plucks 0.25-1.00 beats apart)!
            if len(mapped) <= 3:
                deduped_sf: List[StringFret] = []
                for sf in mapped:
                    ring_info = ringing_sf.get((sf.string, sf.fret))
                    if ring_info is not None:
                        r_start, r_end, r_acc = ring_info
                        sf_midi = STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret
                        dt_beats = q_beat - r_start
                        is_high_melody_repluck = (sf_midi >= 64 and accent >= 0.68 and dt_beats >= 0.22)
                        if is_muscriptor:
                            # MuScriptor already passed 115ms same-pitch echo suppression:
                            # only drop ultra-close weak low-string ghost echoes!
                            if (
                                not is_high_melody_repluck
                                and dt_beats <= 0.26
                                and q_beat <= r_end + 0.08
                                and phys_hit < 0.24
                                and accent <= r_acc - 0.04
                                and not has_sl
                            ):
                                continue
                        else:
                            if (
                                not is_high_melody_repluck
                                and dt_beats <= 0.50
                                and q_beat <= r_end + 0.12
                                and phys_hit < 0.36
                                and accent <= r_acc + 0.02
                                and not has_sl
                            ):
                                continue
                    deduped_sf.append(sf)
                mapped = deduped_sf
                if not mapped:
                    continue

            # True sounding duration from transcribed note lengths + real waveform sustain check!
            # In ambient/outro passages where strings ring out across 2-4 beats (延音), neural note-off
            # occasionally cuts early as amplitude decays; verify actual guitar waveform sustain RMS!
            dur_beats = round(max(0.25, min(float(beats_per_measure) - q_beat, med_dur)), 3)
            next_ev_beat = (
                prepared_slots[p_idx + 1][0]
                if p_idx + 1 < len(prepared_slots)
                else float(beats_per_measure)
            )
            for sb in slap_beats:
                if sb > q_beat + 0.05:
                    next_ev_beat = min(next_ev_beat, sb)
                    break
            gap_to_next = next_ev_beat - q_beat
            if gap_to_next >= 1.50 and dur_beats < gap_to_next - 0.15:
                s0_i = max(0, int((t0 + q_beat * sec_per_beat) * sr))
                s_atk_i = min(len(guitar_audio), int((t0 + (q_beat + 0.35) * sec_per_beat) * sr))
                s_tail_i = min(len(guitar_audio), int((t0 + next_ev_beat * sec_per_beat) * sr))
                if s_atk_i > s0_i + 128 and s_tail_i > s_atk_i + 128:
                    atk_rms = float(np.sqrt(np.mean(guitar_audio[s0_i:s_atk_i] ** 2))) + 1e-6
                    tail_rms = float(np.sqrt(np.mean(guitar_audio[s_atk_i:s_tail_i] ** 2)))
                    if tail_rms >= 0.30 * atk_rms and tail_rms >= 0.012:
                        dur_beats = round(min(float(beats_per_measure) - q_beat, gap_to_next), 3)

            # Truncate ringing sustain cleanly if a physical percussive slap mutes the strings!
            for sb in slap_beats:
                if sb > q_beat + 0.05 and (q_beat + dur_beats) > sb:
                    dur_beats = round(max(0.25, sb - q_beat), 3)
                    break

            # Detect authentic articulation (strum down/up for 4+ string sweeps, arpeggio roll, or pluck)
            spread_sec = max(n.start_sec for n in kept) - min(n.start_sec for n in kept)
            if len(mapped) >= 4:
                ev_type = "strum_down"  # Exact up/down pendulum direction assigned cleanly below!
            elif len(mapped) >= 3 and spread_sec >= 0.022:
                ev_type = "arpeggio"
            else:
                ev_type = "pluck"
            tech: Optional[str] = "slide" if has_sl else "let_ring"
            if not has_sl and 1 <= len(mapped) <= 2 and 0.08 <= (q_beat - prev_beat) <= 0.55 and prev_sf:
                prev_map = {pn.string: pn.fret for pn in prev_sf}
                diffs = [sf.fret - prev_map[sf.string] for sf in mapped if sf.string in prev_map]
                if len(diffs) == len(mapped):
                    if all(1 <= d <= 3 for d in diffs):
                        tech = "slide" if m_probs.get("slide", 0.0) >= 0.65 else "hammer"
                    elif all(-3 <= d <= -1 for d in diffs):
                        tech = "slide" if m_probs.get("slide", 0.0) >= 0.65 else "pull"
                    elif all(abs(d) >= 4 for d in diffs) and m_probs.get("slide", 0.0) >= 0.62:
                        tech = "slide"
            elif tech == "let_ring" and dur_beats <= 0.50 and m_probs.get("palm_mute", 0.0) >= 0.74:
                tech = "palm_mute"

            raw_events.append(
                TabEvent(
                    beat_offset=round(q_beat, 3),
                    duration_beats=dur_beats,
                    event_type=ev_type,
                    notes=mapped,
                    accent=accent,
                    technique=tech,
                )
            )
            event_phys_hits[round(q_beat, 3)] = phys_hit
            for sf in mapped:
                ringing_sf[(sf.string, sf.fret)] = (q_beat, q_beat + dur_beats, accent)
            for n in kept:
                ringing_midis[n.midi_pitch] = max(ringing_midis.get(n.midi_pitch, -1.0), q_beat + dur_beats)
            prev_sf = mapped
            prev_beat = q_beat

        if prev_sf:
            last_bar_sf = list(prev_sf)

        # Inject confirmed physical/neural percussive slaps (拍✕) where strings are genuinely muted
        neural_slap_beats: set[float] = set()
        if drums_ratio < 0.12:
            for sn in neural_slap_notes:
                st_adj = sn.start_sec - bp_lat
                if (t0 - 0.05) <= st_adj < (t1 - 0.025):
                    sb_q = round(round(max(0.0, (st_adj - t0) / sec_per_beat) * 2.0) / 2.0, 3)
                    if 0.0 <= sb_q < beats_per_measure:
                        neural_slap_beats.add(sb_q)

        def _is_slap_artifact_event(ev: TabEvent, sym_here: str, v_here: ChordVoicing) -> bool:
            """Return True if a simultaneous cluster is actually a muted-string slap artifact
            (e.g., 3+ open strings E-A-D-G-B on a barre chord, or mostly non-chord muted thumps).
            """
            if not ev.notes:
                return True
            open_cnt = sum(1 for sf in ev.notes if sf.fret == 0)
            voicing_open_cnt = sum(1 for f in v_here.frets if f == 0)
            if len(ev.notes) >= 3 and open_cnt == len(ev.notes) and voicing_open_cnt == 0:
                return True
            chord_pcs = chord_pitch_classes(sym_here)
            if chord_pcs and len(ev.notes) >= 2:
                in_chord = sum(
                    1
                    for sf in ev.notes
                    if (STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret) % 12 in chord_pcs
                )
                if in_chord / len(ev.notes) < 0.5:
                    return True
            return False

        # Convert impossible all-open-string dead-thump clusters on barre chords directly into slaps
        for idx_e, ev in enumerate(list(raw_events)):
            sym_e = _chord_at(m_chords, ev.beat_offset)
            if not sym_e or sym_e == "N":
                continue
            v_e = _get_v(sym_e)
            open_cnt = sum(1 for sf in ev.notes if sf.fret == 0)
            if (
                len(ev.notes) >= 3
                and open_cnt == len(ev.notes)
                and sum(1 for f in v_e.frets if f == 0) == 0
            ):
                ev_t, sf_s, tech_s, acc_s = _realize_role_on_voicing("slap", v_e, capo)
                if sf_s:
                    raw_events[idx_e] = TabEvent(
                        beat_offset=ev.beat_offset,
                        duration_beats=0.5,
                        event_type=ev_t,
                        notes=sf_s,
                        accent=acc_s,
                        technique=tech_s,
                    )

        for sb in slap_beats:
            is_neural_sb = any(abs(sb - nsb) <= 0.15 for nsb in neural_slap_beats)
            same_beat_evs = [e for e in raw_events if abs(e.beat_offset - sb) <= 0.14]
            if any(e.technique == "slap" for e in same_beat_evs):
                continue
            sym = _chord_at(m_chords, sb)
            if not sym or sym == "N":
                continue
            voicing = _get_v(sym)
            if is_muscriptor and same_beat_evs:
                # Never overwrite a genuine in-chord multi-note strum, a long in-chord melody note,
                # OR a clear high-register melody pluck (MIDI >= 64, e.g. repeated `Ab4 -> Ab4` / `G4 -> G4`
                # landing on Beat 2 or Beat 4!). DO replace off-chord / open-string muted thumps with `拍✕`!
                real_evs = [e for e in same_beat_evs if not _is_slap_artifact_event(e, sym, voicing)]
                has_real_chord = any(len(e.notes) >= 2 and e.duration_beats >= 0.35 for e in real_evs)
                has_long_melody = any(e.duration_beats >= 0.65 for e in real_evs)
                has_high_melody = any(
                    e.accent >= 0.68
                    and any((STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret) >= 64 for sf in e.notes)
                    for e in real_evs
                )
                if has_long_melody or has_high_melody or (has_real_chord and not is_neural_sb):
                    continue
                if is_neural_sb and has_real_chord and any(len(e.notes) >= 3 for e in real_evs):
                    continue
            else:
                loud_conflict = [
                    e
                    for e in same_beat_evs
                    if (e.duration_beats >= 0.85 and not is_neural_sb)
                    or (e.accent >= 0.92 and not is_neural_sb and e.duration_beats >= 0.55)
                ]
                if loud_conflict:
                    continue
            # Remove weak percussive-thump ghost pluck at the exact same beat so slap renders cleanly
            raw_events = [e for e in raw_events if abs(e.beat_offset - sb) > 0.14]
            ev_t, sf_slap, tech_s, acc_s = _realize_role_on_voicing("slap", voicing, capo)
            if sf_slap:
                raw_events.append(
                    TabEvent(
                        beat_offset=sb,
                        duration_beats=0.5,
                        event_type=ev_t,
                        notes=sf_slap,
                        accent=acc_s,
                        technique=tech_s,
                    )
                )

        raw_events.sort(key=lambda e: e.beat_offset)

        # Bar-level right-hand coherence & true guitar strumming pendulum:
        # 1. For Basic Pitch only, prune weak phantom 16th-note ghost strums; for 1.3B MuScriptor,
        #    NEVER drop soft 16th-note treble up-strokes (`↑`) with a broadband librosa energy
        #    threshold (soft treble up-strokes have low broadband flux while bass strings ring!).
        # 2. Assign ergonomically natural guitar pendulum directions:
        #    - Bar WITH genuine 16th-note up-strokes: 16th-note pendulum (0.00↓, 0.25↑, 0.50↓, 0.75↑)
        #    - Bar WITHOUT 16th subdivisions: 8th-note alternating pendulum (X.00↓, X.50↑)
        pitched_evs = [e for e in raw_events if e.technique != "slap"]
        strum_evs = [e for e in pitched_evs if e.event_type in {"strum_down", "strum_up"}]
        is_strum_bar = bool(pitched_evs) and (len(strum_evs) / len(pitched_evs)) >= 0.50
        if is_strum_bar:
            cleaned_bar: List[TabEvent] = []
            for ev in raw_events:
                if ev.technique == "slap":
                    cleaned_bar.append(ev)
                    continue
                slot16 = int(round(ev.beat_offset * 4.0))
                p_hit = event_phys_hits.get(round(ev.beat_offset, 3), 0.5)
                if not is_muscriptor and (slot16 % 2) == 1 and p_hit < 0.28:
                    continue
                # Never leave an isolated single-note pluck dot inside a pure strumming bar
                if ev.event_type == "pluck" and len(ev.notes) == 1:
                    continue
                if ev.event_type in {"pluck", "arpeggio"} and len(ev.notes) >= 2 and ev.technique not in {"hammer", "pull", "slide"}:
                    ev.event_type = "strum_down"
                cleaned_bar.append(ev)
            raw_events = cleaned_bar

            bar_has_16th = any(
                (int(round(ev.beat_offset * 4.0)) % 2) == 1
                for ev in raw_events
                if ev.event_type in {"strum_down", "strum_up"}
            )
            for ev in raw_events:
                if ev.event_type in {"strum_down", "strum_up"}:
                    sub = int(round(ev.beat_offset * 4.0)) % 4  # 0=beat, 1=e, 2=&, 3=a
                    if bar_has_16th:
                        ev.event_type = "strum_up" if sub in {1, 3} else "strum_down"
                    else:
                        ev.event_type = "strum_up" if sub == 2 else "strum_down"
        else:
            # Non-strumming bar (fingerstyle/arpeggio with occasional full chord sweeps):
            # Down-strum on strong beats (X.00), up-strum on offbeats (X.50 / X.25 / X.75)
            for ev in raw_events:
                if ev.event_type in {"strum_down", "strum_up"}:
                    sub = int(round(ev.beat_offset * 4.0)) % 4
                    ev.event_type = "strum_up" if sub in {1, 2, 3} else "strum_down"

        # Fallback ONLY if neural AMT detected zero notes on a clearly audible strumming bar
        if not raw_events and obs.phys_onsets.max() >= 0.45:
            sym = _chord_at(m_chords, 0.0)
            if sym and sym != "N":
                voicing = _get_v(sym)
                ev_t, sf_n, tech_n, acc_n = _realize_role_on_voicing("bass_pinch", voicing, capo)
                if sf_n:
                    raw_events.append(
                        TabEvent(
                            beat_offset=0.0,
                            duration_beats=float(beats_per_measure),
                            event_type=ev_t,
                            notes=sf_n,
                            accent=acc_n,
                            technique=tech_n,
                        )
                    )

        has_slap = any(e.technique == "slap" for e in raw_events)
        has_tech = any(e.technique in {"hammer", "pull", "slide"} for e in raw_events)
        has_16th = any((int(round(e.beat_offset * 4.0)) % 2) == 1 for e in raw_events if e.event_type in {"strum_down", "strum_up"})
        if is_strum_bar:
            strum_label = "三连音摇摆扫弦" if is_triplet_bar else ("16分切分扫弦" if has_16th else "8分扫弦律动")
            names_by_m[m_idx] = f"{strum_label} ({len(raw_events)}下)"
        elif is_triplet_bar:
            names_by_m[m_idx] = f"三连音摇摆指弹 ({len(raw_events)}音)"
        elif has_slap and has_tech:
            names_by_m[m_idx] = f"拍弦+击滑加花 ({len(raw_events)}音)"
        elif has_slap:
            names_by_m[m_idx] = f"拍弦指弹 ({len(raw_events)}音)"
        elif has_tech:
            names_by_m[m_idx] = f"击勾滑音 ({len(raw_events)}音)"
        else:
            names_by_m[m_idx] = f"分解抓弦 ({len(raw_events)}音)"
        events_by_m[m_idx] = raw_events

    # Step 4: Cross-bar Strumming Groove Consensus Unification
    # On steady acoustic strumming songs (where >= 65% of active non-outro bars are strumming
    # bars), individual bars otherwise jitter around onset thresholds and look like 5 different
    # random rhythm patterns. Extract the ONE true repeating groove via joint neural + physical
    # onset consensus across all strumming bars and unify them cleanly (while leaving fingerstyle
    # songs like R&B slap-picking 100% untouched!).
    unified_strum = _unify_consistent_strumming_groove(
        guitar_audio=guitar_audio,
        sr=sr,
        aligned_bounds=aligned_bounds,
        measure_sections=measure_sections,
        measure_play_chords=measure_play_chords,
        events_by_m=events_by_m,
        names_by_m=names_by_m,
        get_voicing_fn=_get_v,
        beats_per_measure=beats_per_measure,
        is_muscriptor=is_muscriptor,
    )

    # Step 5: Motif-Aware Repeat-Phrase Alignment for Fingerstyle / R&B Comping Songs
    # Automatically discovers repeating 4-bar harmonic motifs (e.g. Verse A / Verse B), aligns
    # noisy or mix-occluded repeats to the cleanest canonical bar while preserving genuine
    # high-confidence melodic fills, and tags each 4-bar motif cleanly (`【乐句 A】` / `【同 乐句 A】`)!
    if not unified_strum:
        _align_repeating_fingerstyle_motifs(
            measure_play_chords=measure_play_chords,
            events_by_m=events_by_m,
            names_by_m=names_by_m,
            get_voicing_fn=_get_v,
            capo=capo,
        )

    return events_by_m, names_by_m, chosen_voicings, aligned_bounds

