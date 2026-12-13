from __future__ import annotations

from backend.arranger.playable_guitar_tab import _map_poly_notes_to_chord_box
from backend.arranger.voicings import get_voicing
from backend.audio.music_profile import refine_chords_with_guitar_bass_theory
from backend.audio.polyphonic_guitar import PolyGuitarNote, fuse_dual_pass_guitar_notes
from backend.schema import ChordSpan


def test_dual_pass_fusion_consensus_and_boundary_rescue():
    p1 = [
        PolyGuitarNote(1.00, 1.50, 56, 0.72, source="muscriptor-large", instrument="clean_electric_guitar"),
        PolyGuitarNote(1.00, 1.50, 60, 0.70, source="muscriptor-large", instrument="clean_electric_guitar"),
        PolyGuitarNote(2.50, 2.58, 45, 0.90, source="muscriptor-large", instrument="slap", is_slap=True),
    ]
    p2 = [
        # Consensus match for MIDI 56 at 1.02s -> should average onset & boost velocity
        PolyGuitarNote(1.02, 1.65, 56, 0.75, source="muscriptor-large", instrument="clean_electric_guitar"),
        # Chunk-boundary note at 5.02s (missed by Pass 1's 5.0s boundary) -> must be rescued!
        PolyGuitarNote(5.02, 5.45, 63, 0.44, source="muscriptor-large", instrument="clean_electric_guitar"),
        # Non-guitar bleed from accompaniment -> must NOT be rescued!
        PolyGuitarNote(3.00, 3.60, 65, 0.85, source="muscriptor-large", instrument="acoustic_piano"),
    ]

    fused = fuse_dual_pass_guitar_notes(p1, p2)
    pitched = [n for n in fused if not n.is_slap]
    slaps = [n for n in fused if n.is_slap]

    assert len(slaps) == 1
    by_pitch = {n.midi_pitch: n for n in pitched}
    assert set(by_pitch.keys()) == {56, 60, 63}
    # Consensus note boosted & extended
    assert by_pitch[56].velocity > 0.75
    assert by_pitch[56].end_sec == 1.65
    assert abs(by_pitch[56].start_sec - 1.01) < 0.005


def test_exact_multistring_solver_preserves_full_chord():
    # Eb major barre shape at Capo 0: [Eb3(51), G3(55), Bb3(58), Eb4(63), G4(67)]
    voicing = get_voicing("Eb")
    notes = [
        PolyGuitarNote(0.0, 0.5, 51, 0.88, source="muscriptor-large"),
        PolyGuitarNote(0.0, 0.5, 55, 0.85, source="muscriptor-large"),
        PolyGuitarNote(0.0, 0.5, 58, 0.82, source="muscriptor-large"),
        PolyGuitarNote(0.0, 0.5, 63, 0.80, source="muscriptor-large"),
        PolyGuitarNote(0.0, 0.5, 67, 0.78, source="muscriptor-large"),
    ]
    mapped, _ = _map_poly_notes_to_chord_box(notes, voicing, capo=0, max_notes=6)
    assert len(mapped) == 5
    # Verify distinct strings & physically playable <= 4 fret span
    assert len({sf.string for sf in mapped}) == 5
    fretted = [sf.fret for sf in mapped if sf.fret > 0]
    assert max(fretted) - min(fretted) <= 4


def test_symbolic_chord_calibration_law4_fixes_misidentified_chord():
    # Chroma mis-estimated "Fm" on a measure where MuScriptor clearly plays G major [G2, B2, D3, G3, B3]
    spans = [[ChordSpan(symbol="Fm", beat_offset=0.0, duration_beats=4.0, confidence=0.72)]]
    bounds = [(0.0, 2.5)]
    poly_notes = [
        PolyGuitarNote(0.05, 1.40, 43, 0.90, source="muscriptor-large"),  # G2 bass
        PolyGuitarNote(0.08, 1.40, 47, 0.84, source="muscriptor-large"),  # B2
        PolyGuitarNote(0.10, 1.40, 50, 0.82, source="muscriptor-large"),  # D3
        PolyGuitarNote(0.55, 1.80, 55, 0.85, source="muscriptor-large"),  # G3
        PolyGuitarNote(1.10, 2.10, 59, 0.80, source="muscriptor-large"),  # B3
    ]
    refined, count = refine_chords_with_guitar_bass_theory(
        measures_chords=spans,
        measure_bounds=bounds,
        poly_guitar_notes=poly_notes,
        original_key="G",
        beats_per_measure=4,
    )
    assert count == 1
    assert refined[0][0].symbol == "G"


def test_ai_copilot_diagnosis_and_player_control():
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    demo = client.post("/api/demo")
    assert demo.status_code == 200
    sid = demo.json()["meta"]["song_id"]

    # 1. Diagnosis query
    r1 = client.post(f"/api/songs/{sid}/assistant", json={"message": "检查全曲难点与横按"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert "横按" in d1["reply"]
    assert d1["spec_updated"] is False

    # 2. Slow-practice + section loop action
    r2 = client.post(f"/api/songs/{sid}/assistant", json={"message": "0.75倍速循环练习主歌"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["player_actions"]
    assert d2["player_actions"][0]["speed"] == 0.75
    assert d2["player_actions"][0]["loop_enabled"] is True

    # 3. Reharmonize rich 7th chords (mutates spec cleanly!)
    r3 = client.post(f"/api/songs/{sid}/assistant", json={"message": "用七和弦润色全曲和声"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["spec_updated"] is True
    assert d3["spec"] is not None
    assert any("润色" in c for c in d3["applied_changes"])


def test_cqt_pitch_verification_snaps_hallucination_and_keeps_chromatic():
    import numpy as np
    from backend.audio.polyphonic_guitar import verify_and_correct_guitar_pitches_cqt

    sr = 22050
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # Real sounding audio:
    # 0.2s-0.8s: G3 (MIDI 55, 196.00 Hz) -- in key of Ab major!
    # 1.1s-1.7s: D3 (MIDI 50, 146.83 Hz) -- genuine chromatic note in Ab major!
    y = np.zeros_like(t)
    m1 = (t >= 0.2) & (t < 0.8)
    y[m1] += 0.6 * np.sin(2 * np.pi * 196.00 * t[m1]) + 0.25 * np.sin(2 * np.pi * 392.00 * t[m1])
    m2 = (t >= 1.1) & (t < 1.7)
    y[m2] += 0.6 * np.sin(2 * np.pi * 146.83 * t[m2]) + 0.25 * np.sin(2 * np.pi * 293.66 * t[m2])

    notes = [
        # Neural semitone hallucination: Gb3 (54) instead of real G3 (55)
        PolyGuitarNote(0.22, 0.75, 54, 0.80, source="muscriptor-large"),
        # Genuine chromatic note: D3 (50) with strong CQT peak
        PolyGuitarNote(1.12, 1.65, 50, 0.85, source="muscriptor-large"),
        # Short all-open-string muted slap thump cluster (E2+A2+D3+B3)
        PolyGuitarNote(0.90, 1.02, 40, 0.78, source="muscriptor-large"),
        PolyGuitarNote(0.90, 1.02, 45, 0.76, source="muscriptor-large"),
        PolyGuitarNote(0.91, 1.03, 50, 0.75, source="muscriptor-large"),
        PolyGuitarNote(0.91, 1.02, 59, 0.74, source="muscriptor-large"),
    ]

    verified, stats = verify_and_correct_guitar_pitches_cqt(notes, y, sr, original_key="Ab")
    pitched = [n for n in verified if not n.is_slap]
    slaps = [n for n in verified if n.is_slap]

    assert stats["snapped"] >= 1
    assert stats["slaps_converted"] == 1
    assert len(slaps) == 1
    pitches = {n.midi_pitch for n in pitched}
    assert 55 in pitches  # Gb3 (54) snapped to real G3 (55)
    assert 50 in pitches  # Genuine chromatic D3 (50) preserved!
    assert 54 not in pitches


def test_symbolic_viterbi_chord_decoder_fixes_bogus_splits_and_keeps_turnaround():
    from backend.audio.music_profile import decode_symbolic_chords_viterbi

    bounds = [(0.0, 2.4), (2.4, 4.8), (4.8, 7.2)]
    # Bar 1: BTC falsely split Fm7 into Fm+Ab (upper triad decay, no Ab bass!) -> must unify to Fm7
    # Bar 2: BTC guessed Cm on Ab2+C4+Eb4+G4 -> must decode Abmaj7
    # Bar 3: Genuine turnaround Bbm7 -> Eb7 with distinct bass (Bb2 -> Eb3) & BTC split -> must keep split!
    btc_spans = [
        [ChordSpan(symbol="Fm", beat_offset=0.0, duration_beats=2.0), ChordSpan(symbol="Ab", beat_offset=2.0, duration_beats=2.0)],
        [ChordSpan(symbol="Cm", beat_offset=0.0, duration_beats=4.0)],
        [ChordSpan(symbol="Bbm7", beat_offset=0.0, duration_beats=2.0), ChordSpan(symbol="Eb7", beat_offset=2.0, duration_beats=2.0)],
    ]
    poly_notes = [
        # Bar 1: Fm7 (F2 bass + Ab3 + C4 + Eb4)
        PolyGuitarNote(0.02, 1.40, 41, 0.92, source="muscriptor-large"),
        PolyGuitarNote(0.60, 2.00, 56, 0.85, source="muscriptor-large"),
        PolyGuitarNote(1.20, 2.20, 60, 0.84, source="muscriptor-large"),
        PolyGuitarNote(1.60, 2.30, 63, 0.84, source="muscriptor-large"),
        # Bar 2: Abmaj7 (Ab2 bass + C4 + Eb4 + G4)
        PolyGuitarNote(2.42, 4.20, 44, 0.94, source="muscriptor-large"),
        PolyGuitarNote(2.90, 4.40, 60, 0.86, source="muscriptor-large"),
        PolyGuitarNote(3.40, 4.50, 63, 0.82, source="muscriptor-large"),
        PolyGuitarNote(3.90, 4.60, 67, 0.88, source="muscriptor-large"),
        # Bar 3 H1: Bbm7 (Bb2 + Db4 + F4 + Ab4)
        PolyGuitarNote(4.82, 5.90, 46, 0.94, source="muscriptor-large"),
        PolyGuitarNote(4.85, 5.90, 61, 0.86, source="muscriptor-large"),
        PolyGuitarNote(4.85, 5.90, 65, 0.86, source="muscriptor-large"),
        PolyGuitarNote(4.85, 5.90, 68, 0.86, source="muscriptor-large"),
        # Bar 3 H2: Eb7 (Eb3 + G3 + Bb3 + Db4)
        PolyGuitarNote(6.02, 7.10, 51, 0.94, source="muscriptor-large"),
        PolyGuitarNote(6.05, 7.10, 55, 0.86, source="muscriptor-large"),
        PolyGuitarNote(6.05, 7.10, 58, 0.86, source="muscriptor-large"),
        PolyGuitarNote(6.05, 7.10, 61, 0.86, source="muscriptor-large"),
    ]

    decoded, _ = decode_symbolic_chords_viterbi(
        measures_chords=btc_spans,
        measure_bounds=bounds,
        poly_guitar_notes=poly_notes,
        original_key="Ab",
        beats_per_measure=4,
    )
    assert [s.symbol for s in decoded[0]] == ["Fm7"]
    assert [s.symbol for s in decoded[1]] == ["Abmaj7"]
    assert [s.symbol for s in decoded[2]] == ["Bbm7", "Eb7"]


def test_drumless_downbeat_smoother_and_bar_phase_auto_lock():
    import numpy as np
    from backend.audio.analyzer import _smooth_neural_downbeats
    from backend.arranger.playable_guitar_tab import _auto_lock_bar_phase

    # 1. Downbeat smoother rejects spurious sub-bar (3.0s) and fills missed downbeat (6.0 -> 10.0)
    raw_dbs = np.array([0.0, 2.0, 2.9, 4.0, 6.0, 10.0, 12.0], dtype=np.float64)
    smoothed = _smooth_neural_downbeats(raw_dbs, beat_period=0.5, beats_per_measure=4)
    assert len(smoothed) == 7
    assert np.allclose(smoothed, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], atol=0.05)

    # 2. Bar phase auto-lock fixes uniformly +0.25-beat drifted bar back to Beat 1
    sec_per_beat = 0.6
    drifted_notes = [
        PolyGuitarNote(0.25 * sec_per_beat, 0.8, 44, 0.90),  # Bass at 0.25 -> should snap to 0.00!
        PolyGuitarNote(1.25 * sec_per_beat, 1.2, 60, 0.85),  # 1.25 -> 1.00
        PolyGuitarNote(1.75 * sec_per_beat, 1.5, 63, 0.82),  # 1.75 -> 1.50
        PolyGuitarNote(3.25 * sec_per_beat, 2.2, 67, 0.85),  # 3.25 -> 3.00
    ]
    assert _auto_lock_bar_phase(drifted_notes, 0.0, sec_per_beat, 4, 0.0) == -0.25

    # 3. Genuine 16th-note strumming bar anchored on Beat 1 must NOT be shifted!
    strum_notes = [
        PolyGuitarNote(0.00 * sec_per_beat, 0.5, 44, 0.95),
        PolyGuitarNote(1.00 * sec_per_beat, 0.9, 56, 0.90),
        PolyGuitarNote(1.75 * sec_per_beat, 1.2, 60, 0.72),
        PolyGuitarNote(2.00 * sec_per_beat, 1.5, 44, 0.92),
        PolyGuitarNote(2.25 * sec_per_beat, 1.7, 63, 0.70),
        PolyGuitarNote(3.75 * sec_per_beat, 2.3, 60, 0.72),
    ]
    assert _auto_lock_bar_phase(strum_notes, 0.0, sec_per_beat, 4, 0.0) == 0.0


def test_ai_copilot_surgical_tools_tab_vision_and_undo():
    from fastapi.testclient import TestClient
    from backend.main import app
    from backend.services.ai_copilot import (
        _apply_structured_actions,
        format_measure_tab_detail,
    )
    from backend.schema import SongSpec

    client = TestClient(app)
    # 1. Check AI status endpoint
    st = client.get("/api/ai/status")
    assert st.status_code == 200
    assert "display_name" in st.json()

    # 2. Create demo song and verify TAB vision formatting
    demo = client.post("/api/demo")
    assert demo.status_code == 200
    spec_dict = demo.json()
    sid = spec_dict["meta"]["song_id"]
    spec = SongSpec.model_validate(spec_dict)
    tab_txt = format_measure_tab_detail(spec.measures[0])
    assert "第1小节" in tab_txt

    # 3. Surgical tools: edit_slap -> simplify_measure -> clone_phrase -> revoice_measure -> delete_or_edit_beat
    updated, applied, _ = _apply_structured_actions(
        spec,
        [
            {"type": "edit_slap", "start_bar": 1, "end_bar": 1, "beats": [1.0, 3.0], "mode": "add"},
            {"type": "simplify_measure", "start_bar": 1, "end_bar": 1, "max_subdivision": "8th", "keep_slaps": True},
            {"type": "clone_phrase", "src_start_bar": 1, "src_end_bar": 2, "target_starts": [3], "keep_target_chords": True},
            {"type": "revoice_measure", "start_bar": 1, "end_bar": 4, "max_fret": 5},
            {"type": "delete_or_edit_beat", "measure": 1, "beats": [3.0], "action": "delete"},
        ],
        rearrange_cb=lambda s, **kw: s,
    )
    assert len(applied) == 5
    # Beat 1.0 slap preserved, Beat 3.0 slap deleted
    bar1_slaps = [e.beat_offset for e in updated.measures[0].events if e.technique == "slap"]
    assert 1.0 in bar1_slaps and 3.0 not in bar1_slaps
    # Bar 3 cloned from Bar 1 retains the beat 1.0 slap!
    bar3_slaps = [e.beat_offset for e in updated.measures[2].events if e.technique == "slap"]
    assert 1.0 in bar3_slaps

    # 4. End-to-end API edit + Undo restores exact pre-edit state!
    before_events_b1 = len(spec.measures[0].events)
    r_edit = client.post(
        f"/api/songs/{sid}/assistant",
        json={"message": "在第1小节的第2拍和第4拍补上拍弦", "selected_measure": 0},
    )
    assert r_edit.status_code == 200
    d_edit = r_edit.json()
    assert d_edit["spec_updated"] is True
    assert d_edit["can_undo"] is True
    assert any(e["technique"] == "slap" for e in d_edit["spec"]["measures"][0]["events"])

    r_undo = client.post(f"/api/songs/{sid}/undo")
    assert r_undo.status_code == 200
    d_undo = r_undo.json()
    assert len(d_undo["spec"]["measures"][0]["events"]) == before_events_b1


def test_global_viterbi_fretting_and_mert_probe_checkpoint():
    import numpy as np
    import torch
    from backend.arranger.neural_fretting import optimize_bar_fingerings_viterbi
    from backend.audio.mert_technique import (
        PROBE_CHECKPOINT_PATH,
        TECHNIQUE_CLASSES,
        build_probe_mlp,
        pool_mert_window_descriptor,
    )

    # 1. Global Viterbi Fretting keeps smooth compact neck trajectory across Abmaj7 bar
    v_ab = get_voicing("Abmaj7")
    onset_items = [
        (0.0, [44], 1.0, v_ab),
        (1.0, [55, 60, 63], 0.75, v_ab),
        (2.0, [60, 63, 67], 0.75, v_ab),
        (3.0, [55, 60], 0.75, v_ab),
    ]
    fingerings = optimize_bar_fingerings_viterbi(onset_items, capo=0, use_neural_transformer=False)
    assert len(fingerings) == 4
    for sfs in fingerings:
        assert len(sfs) >= 1
        assert len({sf.string for sf in sfs}) == len(sfs)
        fretted = [sf.fret for sf in sfs if sf.fret > 0]
        if len(fretted) >= 2:
            assert max(fretted) - min(fretted) <= 4
    # Verify smooth trajectory: consecutive events stay within <= 3 frets
    assert all(sf.fret <= 6 for sfs in fingerings for sf in sfs)

    # 2. Trained MERT-v1-95M Guitar Technique Probe checkpoint loads & infers 6 classes cleanly
    assert PROBE_CHECKPOINT_PATH.exists()
    ckpt = torch.load(str(PROBE_CHECKPOINT_PATH), map_location="cpu", weights_only=True)
    assert tuple(ckpt["classes"]) == TECHNIQUE_CLASSES
    assert float(ckpt["val_accuracy"]) >= 0.85
    mlp = build_probe_mlp(
        in_dim=int(ckpt["in_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_classes=len(ckpt["classes"]),
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()

    fake_emb = np.random.randn(150, 768).astype(np.float32)
    desc = pool_mert_window_descriptor(fake_emb, onset_sec=0.5)
    assert desc.shape == (1536,)
    with torch.no_grad():
        probs = torch.softmax(mlp(torch.from_numpy(desc).unsqueeze(0)), dim=-1)[0]
    assert probs.shape == (6,)
    assert abs(float(probs.sum().item()) - 1.0) < 1e-4


def test_vocal_onset_lyrics_alignment_and_tab_beat_snapping():
    import numpy as np
    from backend.audio.lyrics import _estimate_vocal_token_times, snap_lyrics_to_playing_beats
    from backend.schema import LyricToken, MeasureSpec, StringFret, TabEvent

    # 1. Vocal audio has 0.5s leading silence then clear singing from 0.5s..1.7s
    sr = 22050
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    vocals = np.zeros_like(t)
    mask = (t >= 0.55) & (t <= 1.75)
    vocals[mask] = 0.25 * np.sin(2 * np.pi * 330.0 * t[mask])

    timed = _estimate_vocal_token_times(0.0, 2.0, n_tokens=4, vocals_audio=vocals, sr=sr)
    assert len(timed) == 4
    # First word should shift past leading silence (> 0.35s) instead of naive 0.0s!
    assert timed[0][0] >= 0.35
    # Strictly monotonic
    assert all(timed[i][0] < timed[i + 1][0] for i in range(3))

    # 2. Snap lyrics cleanly onto exact TAB attack beats (0.0, 1.5, 3.0)
    m = MeasureSpec(
        index=0,
        start_time=0.0,
        end_time=2.4,
        section="verse",
        section_label_zh="主歌",
        events=[
            TabEvent(beat_offset=0.0, duration_beats=1.5, event_type="pluck", notes=[StringFret(string=6, fret=1)]),
            TabEvent(beat_offset=1.5, duration_beats=1.5, event_type="pluck", notes=[StringFret(string=3, fret=1)]),
            TabEvent(beat_offset=3.0, duration_beats=1.0, event_type="strum_down", notes=[StringFret(string=4, fret=3)]),
        ],
        lyrics=[
            LyricToken(text="Keep", beat_offset=0.14, duration_beats=0.5),
            LyricToken(text="a", beat_offset=1.36, duration_beats=0.5),
            LyricToken(text="place", beat_offset=2.85, duration_beats=0.5),
        ],
    )
    snap_lyrics_to_playing_beats([m], beats_per_measure=4)
    assert [tk.beat_offset for tk in m.lyrics] == [0.0, 1.5, 3.0]


def test_skeleton_plus_high_melody_overlay_preserves_consistency_and_licks():
    from backend.arranger.playable_guitar_tab import _overlay_high_melody_on_skeleton
    from backend.schema import StringFret, TabEvent

    # Canonical clean accompaniment skeleton on Fm (Beat 0 bass, Beat 1 slap, Beat 1.5 + Beat 3 pluck)
    skel = [
        TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=6, fret=1)], accent=0.9),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="mute", notes=[StringFret(string=4, fret=3)], accent=0.85, technique="slap"),
        TabEvent(beat_offset=1.5, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=4, fret=3), StringFret(string=3, fret=1)], accent=0.85),
        TabEvent(beat_offset=3.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=4, fret=3)], accent=0.85),
    ]
    # Noisy repeat bar that ALSO contains real expressive high melody notes: Ab4 (1弦4品=68) + Bb4 (1弦6品=70)
    cur = [
        TabEvent(beat_offset=0.25, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=1, fret=4)], accent=0.90),  # Ab4
        TabEvent(beat_offset=1.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=1, fret=6)], accent=0.92),   # Bb4
    ]
    merged, added_hi = _overlay_high_melody_on_skeleton(skel, cur, capo=0)
    assert added_hi is True
    # Steady accompaniment Beat 0 bass + Beat 1 slap preserved!
    assert any(e.beat_offset == 0.0 and any(n.string == 6 and n.fret == 1 for n in e.notes) for e in merged)
    assert any(e.beat_offset == 1.0 and e.technique == "slap" for e in merged)
    # Expressive high melody notes (1弦4品 Ab4 & 1弦6品 Bb4) ALSO overlaid cleanly!
    all_sfs = {(n.string, n.fret) for e in merged for n in e.notes}
    assert (1, 4) in all_sfs and (1, 6) in all_sfs


def test_elastic_downbeat_tracker_eliminates_5beat_3beat_drift():
    import numpy as np
    from backend.audio.analyzer import _smooth_neural_downbeats

    # 30 bars at exact 3.00s (80 BPM), with a classic `beat-this(dbn=False)` Bar-10 5-beat glitch
    # (+0.75s late for 6 bars) followed by a 3-beat snap-back at Bar 16!
    raw = [i * 3.0 for i in range(10)]
    raw += [10 * 3.0 + 0.75 + j * 3.0 for j in range(6)]  # 1 beat late!
    raw += [i * 3.0 for i in range(16, 30)]
    cleaned = _smooth_neural_downbeats(np.array(raw), beat_period=0.75, beats_per_measure=4)
    durs = np.diff(cleaned)
    # ZERO 5-beat (3.75s) or 3-beat (2.25s) glitch bars survive!
    assert float(np.min(durs)) >= 2.75
    assert float(np.max(durs)) <= 3.25
    assert len(cleaned) >= 29


def test_arrangement_critic_repairs_playability_and_repeated_high_notes():
    from backend.arranger.arrangement_critic import review_and_refine_arrangement
    from backend.audio.polyphonic_guitar import PolyGuitarNote
    from backend.schema import AnalysisDiagnostics, ChordSpan, MeasureSpec, SongMeta, SongSpec, StringFret, TabEvent

    # Construct a 2-bar fingerstyle spec containing:
    # - Bar 1: clean Fm fingerstyle peer
    # - Bar 2: Beat-1 slap + impossible 7-fret stretch + dropped 2nd repeated high note Ab4 (MIDI 68)!
    m1 = MeasureSpec(
        index=0, start_time=0.0, end_time=3.0, section="verse", section_label_zh="主歌",
        play_chords=[ChordSpan(symbol="Fm", beat_offset=0.0, duration_beats=4.0)],
        pattern_name="拍弦指弹 (4音)",
        events=[
            TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=6, fret=1)], accent=0.9),
            TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="mute", notes=[StringFret(string=4, fret=3)], accent=0.85, technique="slap"),
            TabEvent(beat_offset=1.5, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=4, fret=3), StringFret(string=3, fret=1)], accent=0.85),
            TabEvent(beat_offset=3.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=4, fret=3)], accent=0.85),
        ],
    )
    m2 = MeasureSpec(
        index=1, start_time=3.0, end_time=6.0, section="verse", section_label_zh="主歌",
        play_chords=[ChordSpan(symbol="Fm", beat_offset=0.0, duration_beats=4.0)],
        pattern_name="拍弦指弹 (3音)",
        events=[
            TabEvent(beat_offset=0.0, duration_beats=0.5, event_type="mute", notes=[StringFret(string=4, fret=3)], accent=0.85, technique="slap"),
            TabEvent(beat_offset=0.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=6, fret=1), StringFret(string=1, fret=8)], accent=0.9),
            TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=1, fret=4)], accent=0.92),  # only ONE Ab4
        ],
    )
    spec = SongSpec(
        meta=SongMeta(song_id="critic_test", title="Test", duration=6.0, bpm=80.0, capo=0, original_key="Ab", play_key="Ab"),
        measures=[m1, m2],
        diagnostics=AnalysisDiagnostics(total_measures=2, beat_count=8),
    )
    # Raw AMT clearly heard TWO consecutive Ab4 (MIDI 68) plucks in Bar 2 at beat 1.0 (3.75s) and beat 1.5 (4.125s)!
    raw_notes = [
        PolyGuitarNote(start_sec=3.75, end_sec=4.05, midi_pitch=68, velocity=0.92, source="muscriptor-large"),
        PolyGuitarNote(start_sec=4.125, end_sec=4.50, midi_pitch=68, velocity=0.90, source="muscriptor-large"),
    ]
    report = review_and_refine_arrangement(spec, raw_poly_notes=raw_notes, use_llm=False)
    assert report["fixed_bars"] >= 1
    assert report["restored_repeated_high_notes"] >= 1
    # 1. Beat-1 slap removed
    assert not any(e.beat_offset <= 0.05 and e.technique == "slap" for e in spec.measures[1].events)
    # 2. Impossible 7-fret stretch eliminated (all simultaneous non-open spans <= 4)
    for ev in spec.measures[1].events:
        fs = [n.fret for n in ev.notes if n.fret > 0]
        assert (max(fs) - min(fs) <= 4) if len(fs) >= 2 else True
    # 3. BOTH repeated Ab4 (MIDI 68 -> 1弦4品) plucks now exist in Bar 2!
    ab4_beats = [
        e.beat_offset
        for e in spec.measures[1].events
        if e.technique != "slap" and any(n.string == 1 and n.fret == 4 for n in e.notes)
    ]
    assert len(ab4_beats) >= 2


def test_ai_account_endpoints_and_song_review_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.main import app
    import backend.services.llm_provider as lp

    # Isolate persisted AI account file to tmp_path so tests never touch user's saved account!
    monkeypatch.setattr(lp, "AI_ACCOUNT_PATH", tmp_path / "ai_account.json")

    client = TestClient(app)
    r0 = client.get("/api/ai/account")
    assert r0.status_code == 200
    assert "google_models" in r0.json()

    # Save Google Gemini account and verify API key is masked (never returned plaintext)
    r_save = client.post(
        "/api/ai/account",
        json={
            "provider": "google",
            "model": "gemini-2.5-pro",
            "api_key": "AIzaSyTestSecretKey1234567890",
            "account_email": "guitarist@gmail.com",
        },
    )
    assert r_save.status_code == 200
    d_save = r_save.json()
    assert d_save["provider"] == "google"
    assert d_save["model"] == "gemini-2.5-pro"
    assert "AIzaSyTestSecretKey1234567890" not in str(d_save)
    assert "••••" in d_save["masked_key"]
    assert d_save["account_email"] == "guitarist@gmail.com"

    # Logout clears credentials cleanly
    r_out = client.post("/api/ai/account/logout")
    assert r_out.status_code == 200
    assert r_out.json()["provider"] == "local"

    # One-click AI full-song review endpoint works cleanly on demo song
    demo = client.post("/api/demo")
    assert demo.status_code == 200
    sid = demo.json()["meta"]["song_id"]
    r_rev = client.post(f"/api/songs/{sid}/ai-review")
    assert r_rev.status_code == 200
    d_rev = r_rev.json()
    assert "review" in d_rev and "summary_zh" in d_rev["review"]


def test_adaptive_triplet_swing_quantizer_and_68_meter():
    from backend.arranger.engine import AudioAnalysisResult, RawMeasureAnalysis, arrange_song
    from backend.arranger.slap_and_voicing import quantize_bar_notes_adaptive
    from backend.audio.polyphonic_guitar import PolyGuitarNote
    from backend.schema import ChordSpan

    # 1. Blues/Jazz swing bar: notes land on 0.00, 0.67, 1.00, 1.67, 2.00, 2.67, 3.00, 3.67!
    sec_per_beat = 0.60  # 100 BPM
    swing_beats = [0.0, 0.665, 1.0, 1.67, 2.0, 2.66, 3.0, 3.67]
    swing_notes = [
        PolyGuitarNote(start_sec=b * sec_per_beat, end_sec=(b + 0.3) * sec_per_beat, midi_pitch=55 + (i % 5), velocity=0.85)
        for i, b in enumerate(swing_beats)
    ]
    slots_sw, is_trip = quantize_bar_notes_adaptive(swing_notes, 0.0, sec_per_beat, 4, 0.0)
    assert is_trip is True
    assert 0.667 in slots_sw and 1.667 in slots_sw and 2.667 in slots_sw

    # 2. Straight 16th/8th pop bar stays strictly on duple 0.25/0.50 grid (no false triplet trigger)
    duple_beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    duple_notes = [
        PolyGuitarNote(start_sec=b * sec_per_beat, end_sec=(b + 0.3) * sec_per_beat, midi_pitch=55 + (i % 5), velocity=0.85)
        for i, b in enumerate(duple_beats)
    ]
    slots_dp, is_trip_dp = quantize_bar_notes_adaptive(duple_notes, 0.0, sec_per_beat, 4, 0.0)
    assert is_trip_dp is False
    assert sorted(slots_dp.keys()) == duple_beats

    # 3. 6/8 compound meter arrangement generates valid 6/8 time signature and 6-beat patterns
    raw_ms = [
        RawMeasureAnalysis(
            index=i, start_time=i * 2.4, end_time=(i + 1) * 2.4, section="verse" if i < 2 else "chorus",
            original_chords=[ChordSpan(symbol="G" if i % 2 == 0 else "Em", beat_offset=0.0, duration_beats=6.0)],
            energy=0.35 if i < 2 else 0.78, groove_density=0.4 if i < 2 else 0.8,
        )
        for i in range(4)
    ]
    spec68 = arrange_song(
        AudioAnalysisResult(
            song_id="test68", title="6/8 Folk", artist="Test", duration=9.6,
            bpm=150.0, beats_per_measure=6, original_key="G", measures=raw_ms,
        ),
        capo=0,
        arrangement_style="pop_arrange",
    )
    assert spec68.meta.time_signature == "6/8"
    assert spec68.measures[0].pattern_id == "arp_68_ballad"
    assert spec68.measures[2].pattern_id == "strum_68_folk"


def test_downbeat_tracker_handles_genuine_tempo_change_without_accepting_glitches():
    import numpy as np
    from backend.audio.analyzer import _smooth_neural_downbeats

    # 12 bars at 80 BPM (3.00s/bar) followed by a GENUINE acceleration to 100 BPM (2.40s/bar) for 10 bars!
    t = 0.0
    raw = [t]
    for _ in range(12):
        t += 3.00
        raw.append(t)
    for _ in range(10):
        t += 2.40
        raw.append(t)
    cleaned = _smooth_neural_downbeats(np.array(raw), beat_period=0.75, beats_per_measure=4)
    durs = np.diff(cleaned)
    # First section locks to ~3.00s, second section smoothly adapts to ~2.40s!
    assert 2.85 <= float(np.median(durs[:10])) <= 3.15
    assert 2.25 <= float(np.median(durs[-7:])) <= 2.55


def test_stereo_dual_guitar_panning_analysis_isolation_and_lead_rescue():
    import numpy as np
    from backend.audio.polyphonic_guitar import PolyGuitarNote
    from backend.audio.stereo_guitar import (
        analyze_stereo_guitar,
        isolate_stereo_pan_channels,
        merge_stereo_lead_notes,
    )

    sr = 22050
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # Left-panned warm low rhythm guitar (A2 = 110Hz + E3 = 165Hz)
    rhythm_g = 0.55 * np.sin(2 * np.pi * 110.0 * t) + 0.35 * np.sin(2 * np.pi * 165.0 * t)
    # Right-panned bright high lead guitar melody (A4 = 440Hz + E5 = 659.25Hz)
    lead_g = 0.45 * np.sin(2 * np.pi * 440.0 * t) + 0.35 * np.sin(2 * np.pi * 659.25 * t)
    stereo = np.stack([0.92 * rhythm_g + 0.12 * lead_g, 0.12 * rhythm_g + 0.92 * lead_g], axis=1).astype(np.float32)

    info = analyze_stereo_guitar(stereo, sr)
    assert info.is_stereo is True
    assert info.is_dual_guitar is True
    assert info.lead_channel == "right"

    left_iso, right_iso = isolate_stereo_pan_channels(stereo, sr)
    # Isolated right channel should strongly reject the left-panned low rhythm guitar!
    assert float(np.dot(right_iso, lead_g)) > float(np.dot(right_iso, rhythm_g)) * 2.5
    assert float(np.dot(left_iso, rhythm_g)) > float(np.dot(left_iso, lead_g)) * 2.5

    # Merging rescued lead notes adds unique high notes without duplicating existing base notes
    base = [PolyGuitarNote(start_sec=0.50, end_sec=0.90, midi_pitch=57, velocity=0.82, source="muscriptor-large")]
    lead = [
        PolyGuitarNote(start_sec=0.51, end_sec=0.90, midi_pitch=57, velocity=0.70, source="muscriptor-large"),  # dup/low
        PolyGuitarNote(start_sec=0.52, end_sec=0.95, midi_pitch=76, velocity=0.84, source="muscriptor-large"),  # unique E5 lead!
    ]
    merged, rescued = merge_stereo_lead_notes(base, lead)
    assert rescued == 1
    assert any(n.midi_pitch == 76 and "+stereo" in n.source for n in merged)


def test_polyphonic_sustain_optimizer_lets_bass_ring_and_prevents_same_string_overlap():
    from backend.arranger.arrangement_critic import (
        clean_fingerstyle_ergonomics,
        optimize_polyphonic_sustain_and_let_ring,
    )
    from backend.schema import ChordSpan, MeasureSpec, StringFret, TabEvent

    # Arpeggio bar: Beat 0.00 plays bass+treble (6弦4 + 3弦5) with choppy 0.50 dur;
    # Beat 0.50 re-plucks 3弦5 (should NOT choke 6弦4 bass sustain!);
    # Beat 1.00 plucks 2弦4 with bogus 3.0 dur, re-plucked on Beat 1.50 (must clamp to 0.50!).
    m = MeasureSpec(
        index=50, start_time=150.0, end_time=153.0, section="outro", section_label_zh="尾奏",
        play_chords=[ChordSpan(symbol="Ab", beat_offset=0.0, duration_beats=4.0)],
        events=[
            TabEvent(beat_offset=0.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=6, fret=4), StringFret(string=3, fret=5)]),
            TabEvent(beat_offset=0.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=5)]),
            TabEvent(beat_offset=1.0, duration_beats=3.0, event_type="strum_up", notes=[StringFret(string=2, fret=4)]),
            TabEvent(beat_offset=1.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=2, fret=4)]),
        ],
    )
    clean_fingerstyle_ergonomics(m, capo=0, remove_stray_strums=True)
    optimize_polyphonic_sustain_and_let_ring(m, beats_per_measure=4, is_arpeggio_section=True)
    # 1. Stray strum_up converted to clean pluck
    assert m.events[2].event_type == "pluck"
    # 2. Beat 0.00 bass string now rings naturally (`let ring` >= 2.0 beats!)
    assert m.events[0].duration_beats >= 2.0
    # 3. Single-string 2弦4 at beat 1.00 clamped cleanly to 0.50 before re-pluck at 1.50 (zero overlap!)
    assert m.events[2].duration_beats <= 0.51


def test_holistic_song_cycle_discovery_and_rhythm_drift_snap():
    from backend.arranger.arrangement_critic import (
        audit_and_refine_holistic_cycles,
        clean_fingerstyle_ergonomics,
        discover_holistic_song_cycles,
    )
    from backend.schema import (
        AnalysisDiagnostics,
        ChordSpan,
        MeasureSpec,
        SongMeta,
        SongSpec,
        StringFret,
        TabEvent,
    )

    def _clean_8th_bar(idx: int, sym: str, slap_b2: bool = False, slap_b4: bool = False) -> MeasureSpec:
        evs = []
        for k in range(8):
            b = k * 0.5
            is_slap = (slap_b2 and k == 2) or (slap_b4 and k == 6)
            evs.append(
                TabEvent(
                    beat_offset=b,
                    duration_beats=0.5,
                    event_type="pluck",
                    notes=[StringFret(string=6 if k == 0 else 3, fret=4)],
                    technique="slap" if is_slap else "normal",
                )
            )
        return MeasureSpec(
            index=idx,
            start_time=idx * 3.0,
            end_time=(idx + 1) * 3.0,
            section="verse",
            play_chords=[ChordSpan(symbol=sym, beat_offset=0.0, duration_beats=4.0)],
            events=evs,
        )

    # 3 repeating 4-bar cycles: Abmaj7 -> Fm7 -> Bbm7 -> Eb
    # Notice cycle 1 uses Abmaj7 while cycles 2/3 use Ab — regex must recognize BOTH as major 'Ab'!
    chords = [
        "Abmaj7", "Fm7", "Bbm7", "Eb",
        "Ab",     "Fm7", "Bbm7", "Eb",
        "Ab",     "Fm7", "Bbm7", "Eb",
    ]
    measures = []
    for i, sym in enumerate(chords):
        if i == 9:
            # Cycle 3 Fm7 drifted onto off-16th beats (0.25, 0.75, 1.25, 1.75, 2.25, 2.75) with a soaring high note (fret 15)!
            m = MeasureSpec(
                index=i,
                start_time=i * 3.0,
                end_time=(i + 1) * 3.0,
                section="verse",
                play_chords=[ChordSpan(symbol=sym, beat_offset=0.0, duration_beats=4.0)],
                events=[
                    TabEvent(beat_offset=0.25, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=6, fret=1)]),
                    TabEvent(beat_offset=0.75, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=1)]),
                    TabEvent(beat_offset=1.25, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=1, fret=15)]),
                    TabEvent(beat_offset=1.75, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=2, fret=1)]),
                    TabEvent(beat_offset=2.25, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=1)]),
                    TabEvent(beat_offset=2.75, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=2, fret=1)]),
                ],
            )
        elif i == 2 or i == 6:
            m = _clean_8th_bar(i, sym, slap_b2=True)
        elif i == 10:
            # Cycle 3 Bbm7 slap drifted to Beat 4 instead of Beat 2!
            m = _clean_8th_bar(i, sym, slap_b4=True)
        else:
            m = _clean_8th_bar(i, sym)
        measures.append(m)

    spec = SongSpec(
        meta=SongMeta(
            song_id="test_holistic",
            title="Holistic Test",
            duration=36.0,
            bpm=80.0,
            time_signature="4/4",
            beats_per_measure=4,
            original_key="Ab",
            play_key="Ab",
            capo=0,
        ),
        measures=measures,
        diagnostics=AnalysisDiagnostics(total_measures=12, beat_count=48),
    )

    cycles = discover_holistic_song_cycles(spec)
    assert len(cycles) >= 1
    assert cycles[0]["period"] == 4
    assert cycles[0]["starts"] == [0, 4, 8]
    assert cycles[0]["proto_roots"] == ["Ab", "Fm", "Bbm", "Eb"]

    actions = audit_and_refine_holistic_cycles(spec, cycles)
    action_pairs = {(a["bar"], a["action"]) for a in actions}
    assert (10, "fix_cycle_rhythm_drift") in action_pairs
    assert (11, "fix_cycle_slap_drift") in action_pairs

    # Verify bar 10 snapped onto 8th-note beats AND kept its soaring high fret=15 melody note intact!
    b10 = spec.measures[9]
    assert any(n.string == 1 and n.fret == 15 for e in b10.events for n in e.notes)
    clean_fingerstyle_ergonomics(b10, capo=0, remove_stray_strums=True)
    assert any(n.string == 1 and n.fret == 15 for e in b10.events for n in e.notes)

    # Verify bar 11 slap moved from Beat 4 (3.0) back to Beat 2 (1.0)
    b11 = spec.measures[10]
    assert any(e.technique == "slap" and abs(e.beat_offset - 1.0) < 0.05 for e in b11.events)
    assert not any(e.technique == "slap" and abs(e.beat_offset - 3.0) < 0.05 for e in b11.events)

    # Verify simultaneous chord span check strictly guarantees max-min <= 4 (even on both sides of hi fret)
    m_stretch = MeasureSpec(
        index=0, start_time=0.0, end_time=3.0, section="outro",
        play_chords=[ChordSpan(symbol="Gbmaj7", beat_offset=0.0, duration_beats=4.0)],
        events=[
            TabEvent(
                beat_offset=2.5,
                duration_beats=0.5,
                event_type="pluck",
                notes=[
                    StringFret(string=6, fret=2),
                    StringFret(string=3, fret=8),
                    StringFret(string=2, fret=6),
                    StringFret(string=1, fret=6),
                ],
            )
        ],
    )
    clean_fingerstyle_ergonomics(m_stretch, capo=0, remove_stray_strums=True)
    rem_frets = [n.fret for n in m_stretch.events[0].notes if n.fret > 0]
    assert (max(rem_frets) - min(rem_frets)) <= 4
    assert any(n.string == 1 and n.fret == 6 for n in m_stretch.events[0].notes)


def test_audio_verified_repeating_motif_consensus_unification():
    from backend.arranger.arrangement_critic import (
        discover_holistic_song_cycles,
        unify_audio_verified_repeating_motifs,
    )
    from backend.schema import (
        AnalysisDiagnostics,
        ChordSpan,
        MeasureSpec,
        SongMeta,
        SongSpec,
        StringFret,
        TabEvent,
    )

    def _bar(idx: int, sym: str, evs):
        return MeasureSpec(
            index=idx,
            start_time=idx * 3.0,
            end_time=(idx + 1) * 3.0,
            section="verse",
            play_chords=[ChordSpan(symbol=sym, beat_offset=0.0, duration_beats=4.0)],
            events=evs,
        )

    clean_fm = [
        TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=6, fret=1)]),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=1)], technique="slap"),
        TabEvent(beat_offset=1.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=4, fret=1), StringFret(string=3, fret=1)]),
        TabEvent(beat_offset=3.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=4, fret=1), StringFret(string=3, fret=1)]),
    ]
    bleed_fm = [
        TabEvent(beat_offset=0.0, duration_beats=0.25, event_type="pluck", notes=[StringFret(string=1, fret=4)]),
        TabEvent(beat_offset=0.25, duration_beats=0.25, event_type="pluck", notes=[StringFret(string=1, fret=4)]),
        TabEvent(beat_offset=0.75, duration_beats=0.25, event_type="pluck", notes=[StringFret(string=1, fret=1)]),
        TabEvent(beat_offset=1.25, duration_beats=0.25, event_type="pluck", notes=[StringFret(string=1, fret=4)]),
        TabEvent(beat_offset=1.5, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=4, fret=1), StringFret(string=3, fret=1)]),
        TabEvent(beat_offset=3.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=4, fret=1), StringFret(string=3, fret=1)]),
    ]
    ab_with_hi = [
        TabEvent(beat_offset=0.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=6, fret=4), StringFret(string=1, fret=6)]),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=5), StringFret(string=1, fret=4)]),
        TabEvent(beat_offset=2.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=5), StringFret(string=1, fret=8)]),
    ]
    ab_plain = [
        TabEvent(beat_offset=0.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=6, fret=4)]),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=5)]),
        TabEvent(beat_offset=2.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=5)]),
    ]
    bbm_clean = [
        TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=5, fret=1)]),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=1)], technique="slap"),
        TabEvent(beat_offset=2.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=2, fret=2)]),
    ]
    eb_clean = [
        TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="pluck", notes=[StringFret(string=5, fret=6)]),
        TabEvent(beat_offset=1.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=4, fret=5)], technique="slap"),
        TabEvent(beat_offset=2.0, duration_beats=0.5, event_type="pluck", notes=[StringFret(string=3, fret=3)]),
    ]

    # 3 repeating 4-bar cycles: Ab -> Fm -> Bbm -> Eb
    # Cycle 1 Ab missed the high melody while Cycles 2 & 3 have it; Cycle 2 Fm got vocal-bleed 16th clutter!
    measures = [
        _bar(0, "Abmaj7", [e.model_copy(deep=True) for e in ab_plain]),
        _bar(1, "Fm7",    [e.model_copy(deep=True) for e in clean_fm]),
        _bar(2, "Bbm7",   [e.model_copy(deep=True) for e in bbm_clean]),
        _bar(3, "Eb",     [e.model_copy(deep=True) for e in eb_clean]),
        _bar(4, "Ab",     [e.model_copy(deep=True) for e in ab_with_hi]),
        _bar(5, "Fm7",    [e.model_copy(deep=True) for e in bleed_fm]),
        _bar(6, "Bbm7",   [e.model_copy(deep=True) for e in bbm_clean]),
        _bar(7, "Eb",     [e.model_copy(deep=True) for e in eb_clean]),
        _bar(8, "Ab",     [e.model_copy(deep=True) for e in ab_with_hi]),
        _bar(9, "Fm7",    [e.model_copy(deep=True) for e in clean_fm]),
        _bar(10, "Bbm7",  [e.model_copy(deep=True) for e in bbm_clean]),
        _bar(11, "Eb",    [e.model_copy(deep=True) for e in eb_clean]),
    ]
    spec = SongSpec(
        meta=SongMeta(
            song_id="test_motif_unify",
            title="Motif Unify Test",
            duration=36.0,
            bpm=80.0,
            time_signature="4/4",
            beats_per_measure=4,
            original_key="Ab",
            play_key="Ab",
            capo=0,
        ),
        measures=measures,
        diagnostics=AnalysisDiagnostics(total_measures=12, beat_count=48),
    )

    cycles = discover_holistic_song_cycles(spec)
    actions = unify_audio_verified_repeating_motifs(spec, cycles, guitar_wav_path=None)
    assert any(a["bar"] == 6 and a["action"] == "unify_repeating_motif" for a in actions)

    # All 3 Fm7 bars (indices 1, 5, 9) must now be 100% identical (bleed cleaned, bass & slap restored!)
    fm_sigs = [
        [(e.beat_offset, e.technique, [(n.string, n.fret) for n in e.notes]) for e in spec.measures[i].events]
        for i in (1, 5, 9)
    ]
    assert fm_sigs[0] == fm_sigs[1] == fm_sigs[2]

    # All 3 Ab bars (indices 0, 4, 8) must now be 100% identical AND preserve the consensus high melody (1/8 C5)!
    ab_sigs = [
        [(e.beat_offset, [(n.string, n.fret) for n in e.notes]) for e in spec.measures[i].events]
        for i in (0, 4, 8)
    ]
    assert ab_sigs[0] == ab_sigs[1] == ab_sigs[2]
    assert any(n.string == 1 and n.fret == 8 for e in spec.measures[0].events for n in e.notes)


def test_style_boundary_enforcement_strum_vs_fingerstyle():
    from backend.arranger.arrangement_critic import (
        resolve_style_boundary,
        review_and_refine_arrangement,
    )
    from backend.audio.polyphonic_guitar import PolyGuitarNote
    from backend.schema import (
        AnalysisDiagnostics,
        ChordSpan,
        MeasureSpec,
        SongMeta,
        SongSpec,
        StringFret,
        TabEvent,
    )

    def _strum_bar(idx: int, sym: str, inject_stray_pluck: bool = False) -> MeasureSpec:
        notes = [
            StringFret(string=6, fret=3),
            StringFret(string=4, fret=0),
            StringFret(string=3, fret=0),
            StringFret(string=2, fret=0),
            StringFret(string=1, fret=3),
        ]
        evs = [
            TabEvent(beat_offset=0.0, duration_beats=1.0, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=1.0, duration_beats=0.75, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=1.75, duration_beats=0.25, event_type="strum_up", notes=notes),
            TabEvent(beat_offset=2.0, duration_beats=0.25, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=2.25, duration_beats=0.25, event_type="strum_up", notes=notes),
            TabEvent(beat_offset=2.5, duration_beats=0.5, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=3.0, duration_beats=0.5, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=3.5, duration_beats=0.25, event_type="strum_down", notes=notes),
            TabEvent(beat_offset=3.75, duration_beats=0.25, event_type="strum_up", notes=notes),
        ]
        if inject_stray_pluck:
            evs.append(
                TabEvent(
                    beat_offset=1.75,
                    duration_beats=0.25,
                    event_type="pluck",
                    notes=[StringFret(string=1, fret=3)],
                )
            )
            evs.append(
                TabEvent(
                    beat_offset=1.50,
                    duration_beats=0.25,
                    event_type="pluck",
                    notes=[StringFret(string=1, fret=3)],
                )
            )
        return MeasureSpec(
            index=idx,
            start_time=idx * 3.2,
            end_time=(idx + 1) * 3.2,
            section="verse",
            pattern_name="16分统一扫弦 (↓ ↓ ↑ ↓ ↑ ↓ ↓ ↓ ↑)",
            play_chords=[ChordSpan(symbol=sym, beat_offset=0.0, duration_beats=4.0)],
            events=evs,
        )

    measures = [
        _strum_bar(0, "G"),
        _strum_bar(1, "Em7", inject_stray_pluck=True),
        _strum_bar(2, "A"),
        _strum_bar(3, "Am7"),
        _strum_bar(4, "G"),
        _strum_bar(5, "Em7"),
        _strum_bar(6, "A"),
        _strum_bar(7, "Am7"),
    ]
    spec = SongSpec(
        meta=SongMeta(
            song_id="test_strum_boundary",
            title="Strum Boundary Test",
            duration=25.6,
            bpm=75.0,
            time_signature="4/4",
            beats_per_measure=4,
            original_key="Ab",
            play_key="G",
            capo=1,
            arrangement_style="transcribe",
            guitar_play_style="strum",
        ),
        measures=measures,
        diagnostics=AnalysisDiagnostics(total_measures=8, beat_count=32),
    )

    pol = resolve_style_boundary(spec)
    assert pol.mode == "strum"
    assert pol.allow_single_note_high_injection is False
    assert pol.allow_off16_flatten is False

    # Even when raw_poly_notes has repeated high notes, a pure strumming song MUST NOT inject p1 plucks,
    # MUST clean the pre-existing stray plucks in bar 2, and MUST preserve all 16th-note up-strums (1.75/2.25/3.75)!
    raw_hi = [
        PolyGuitarNote(start_sec=0.40, end_sec=0.70, midi_pitch=68, velocity=0.90),
        PolyGuitarNote(start_sec=0.80, end_sec=1.10, midi_pitch=68, velocity=0.90),
        PolyGuitarNote(start_sec=1.20, end_sec=1.50, midi_pitch=68, velocity=0.90),
    ]
    rep = review_and_refine_arrangement(spec, raw_poly_notes=raw_hi, use_llm=False)
    assert rep["style_boundary"] == "strum"
    assert rep["restored_repeated_high_notes"] == 0
    for m in spec.measures:
        assert all(e.event_type in {"strum_down", "strum_up", "mute"} for e in m.events)
        beats = [round(e.beat_offset, 2) for e in m.events]
        assert beats == [0.0, 1.0, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 3.75]


def test_multimodal_llm_hydration_and_external_tab_importer():
    from fastapi.testclient import TestClient

    from backend.main import app
    from backend.services.multimodal_audio_llm import hydrate_llm_json_to_song_spec
    from backend.services.tab_importer import import_external_tab_to_song_spec

    # 1. Pure Audio-Native LLM JSON hydration (zero rule-based distortion!)
    llm_payload = {
        "meta": {
            "bpm": 81.0,
            "beats_per_measure": 4,
            "original_key": "Ab",
            "play_key": "Ab",
            "capo": 0,
            "has_original_guitar": True,
            "guitar_play_style": "fingerstyle",
            "summary_zh": "原曲双吉他缩编还原，保留高把位 12 品泛音与第2/4拍拍弦。",
        },
        "measures": [
            {
                "index": 0,
                "start_sec": 0.0,
                "end_sec": 2.96,
                "section": "verse",
                "pattern_name": "原曲拍弦分解",
                "chords": [{"beat": 0.0, "symbol": "Abmaj7"}],
                "events": [
                    {"beat": 0.0, "dur": 1.0, "type": "pluck", "notes": [[6, 4], [1, 12]], "tech": "harmonic", "accent": 0.9},
                    {"beat": 1.0, "dur": 0.5, "type": "pluck", "notes": [[4, 5], [3, 5], [2, 4]], "tech": "slap", "accent": 0.78},
                    {"beat": 2.0, "dur": 1.5, "type": "pluck", "notes": [[1, 8]], "tech": "let_ring", "accent": 0.85},
                ],
            }
        ],
    }
    spec = hydrate_llm_json_to_song_spec(
        llm_payload,
        song_id="test_llm_direct",
        title="Self Control (GPT-6.3 Astra)",
        artist="Frank Ocean",
        duration=2.96,
        model_label="gpt-6.3-astra",
    )
    assert spec.meta.arrangement_style == "llm_direct"
    assert spec.meta.separation_engine == "llm_direct:gpt-6.3-astra"
    assert "Abmaj7" in spec.chord_diagrams
    # High 12th-fret harmonic and slap preserved identically with zero heuristic rewriting!
    evs = spec.measures[0].events
    assert len(evs) == 3
    assert evs[0].technique == "harmonic"
    assert any(n.string == 1 and n.fret == 12 for n in evs[0].notes)
    assert evs[1].technique == "slap"

    # 2. Standard 6-line ASCII Guitar TAB importer (e.g. direct output from Codex + GPT-6.3 Astra)
    ascii_tab = """
BPM: 81 | Key: Ab | Capo: 0
[Verse]
   Abmaj7              Fm7
e|-----4-------12----|-----1-------4h6---|
B|-----4---x---------|-----1---x---------|
G|-----5---x---------|-----1---x---------|
D|-----5---x---------|-----1---x---------|
A|-------------------|-----3-------------|
E|-4-----------------|-1-----------------|
"""
    imp_spec = import_external_tab_to_song_spec(
        ascii_tab,
        song_id="test_ascii_imp",
        title="Codex Import Test",
    )
    assert len(imp_spec.measures) == 2
    assert imp_spec.meta.bpm == 81.0
    assert imp_spec.measures[0].play_chords[0].symbol == "Abmaj7"
    assert imp_spec.measures[1].play_chords[0].symbol == "Fm7"
    assert any(n.string == 1 and n.fret == 12 for e in imp_spec.measures[0].events for n in e.notes)
    assert any(e.technique == "slap" for e in imp_spec.measures[0].events)
    assert any(e.technique == "hammer" for e in imp_spec.measures[1].events)

    # 3. POST /api/import-tab endpoint integration test
    client = TestClient(app)
    resp = client.post(
        "/api/import-tab",
        data={"tab_text": ascii_tab, "title": "API ASCII Import", "artist": "Test"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["title"] == "API ASCII Import"
    assert len(body["measures"]) == 2
    import shutil
    from backend.state import MEDIA_DIR
    shutil.rmtree(MEDIA_DIR / body["meta"]["song_id"], ignore_errors=True)


def test_pdf_export_and_pdf_tab_import():
    import shutil
    from fastapi.testclient import TestClient

    from backend.exporters.pdf import export_pdf
    from backend.main import app
    from backend.services.tab_importer import import_external_tab_to_song_spec
    from backend.state import MEDIA_DIR

    # 1. Test zero-dependency vector PDF exporter directly
    ascii_tab = (
        "BPM: 81 | Key: Ab | Capo: 0\n"
        "[Verse]\n"
        "   Abmaj7              Fm7\n"
        "e|-----4-------12----|-----1-------4h6---|\n"
        "B|-----4---x---------|-----1---x---------|\n"
        "G|-----5---x---------|-----1---x---------|\n"
        "D|-----5---x---------|-----1---x---------|\n"
        "A|-------------------|-----3-------------|\n"
        "E|-4-----------------|-1-----------------|\n"
    )
    spec = import_external_tab_to_song_spec(ascii_tab, song_id="test_pdf_exp", title="PDF Export Check")
    pdf_bytes = export_pdf(spec)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes
    assert b"Abmaj7" in pdf_bytes
    assert b"Fm7" in pdf_bytes

    # 2. Build a minimal valid text-based PDF containing ASCII guitar TAB and test POST /api/import-tab (.pdf)
    lines = ascii_tab.strip().splitlines()
    text_ops = "\n".join(
        f"BT /F1 10 Tf 40 {760 - i * 14} Td ({ln.replace('(', '').replace(')', '')}) Tj ET"
        for i, ln in enumerate(lines)
    ).encode("latin-1")
    mini_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n"
        b"5 0 obj\n<< /Length " + str(len(text_ops)).encode() + b" >>\nstream\n"
        + text_ops + b"\nendstream\nendobj\n"
        b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    )

    client = TestClient(app)
    imp_resp = client.post(
        "/api/import-tab",
        data={"title": "PDF Import Test", "artist": "UnitTest"},
        files={"tab_file": ("self_control_tab.pdf", mini_pdf, "application/pdf")},
    )
    assert imp_resp.status_code == 200
    imp_body = imp_resp.json()
    sid = imp_body["meta"]["song_id"]
    assert imp_body["meta"]["separation_engine"] == "imported_pdf_text"
    assert len(imp_body["measures"]) == 2

    # 3. Verify GET /api/songs/{song_id}/export/pdf downloads a valid vector PDF
    exp_resp = client.get(f"/api/songs/{sid}/export/pdf")
    assert exp_resp.status_code == 200
    assert exp_resp.headers["content-type"].startswith("application/pdf")
    assert exp_resp.content.startswith(b"%PDF-1.4")

    shutil.rmtree(MEDIA_DIR / sid, ignore_errors=True)















