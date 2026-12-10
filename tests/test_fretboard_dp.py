from backend.arranger.fretboard_dp import (
    MelodyNote,
    build_intro_tab_events,
    map_melody_to_fretboard_dp,
)
from backend.schema import ChordSpan


def test_dp_keeps_melody_in_comfortable_open_box():
    # Melody in Bb major played with Capo 3 (G major shapes): F4 G4 Bb4 D5 C5 Bb4 A4 F4
    pitches = [65, 67, 70, 74, 72, 70, 69, 65]
    notes = [
        MelodyNote(measure_index=0, beat_offset=i * 0.5, duration_beats=0.5, midi_pitch=p)
        for i, p in enumerate(pitches)
    ]
    mapped = map_melody_to_fretboard_dp(
        notes, capo=3, chord_symbols=["G"] * 4 + ["D/F#"] * 4
    )
    assert len(mapped) == len(notes)

    frets = [sf.fret for _, sf in mapped]
    # All notes should stay in comfortable low frets (0..5) above Capo 3
    assert max(frets) <= 5
    # Verify consecutive fretted jumps respect human 4-fret span
    for i in range(1, len(frets)):
        if frets[i] > 0 and frets[i - 1] > 0:
            assert abs(frets[i] - frets[i - 1]) <= 4


def test_intro_tab_merges_bass_without_string_collision():
    notes = [
        MelodyNote(measure_index=0, beat_offset=0.0, duration_beats=0.5, midi_pitch=67),
        MelodyNote(measure_index=0, beat_offset=1.0, duration_beats=1.0, midi_pitch=70),
        MelodyNote(measure_index=0, beat_offset=2.0, duration_beats=1.0, midi_pitch=74),
    ]
    mapped = map_melody_to_fretboard_dp(notes, capo=3, chord_symbols=["G", "G", "G"])
    events = build_intro_tab_events(
        mapped, [ChordSpan(symbol="G", beat_offset=0.0, duration_beats=4.0)]
    )
    assert len(events) >= 3
    # Beat 0 should include both the G bass root (6th string) and the melody note
    beat0_strings = [n.string for n in events[0].notes]
    assert len(set(beat0_strings)) == len(beat0_strings)
    assert 6 in beat0_strings


def test_polyphonic_viterbi_fretting_preserves_fingerpicking_without_collisions():
    from backend.arranger.neural_fretting import optimize_bar_fingerings_viterbi
    from backend.arranger.voicings import get_voicing

    v_em7 = get_voicing("Em7")
    onset_items = [
        (0.0, [40, 55, 59], 0.75, v_em7),
        (1.5, [62, 64], 0.75, v_em7),
        (2.5, [40], 0.5, v_em7),
        (3.0, [55, 59, 62], 0.75, v_em7),
    ]
    res = optimize_bar_fingerings_viterbi(onset_items, capo=0, use_neural_transformer=False)
    assert len(res) == 4
    # Every simultaneous cluster must have unique strings and playable <= 4 fret span
    for notes in res:
        strings = [n.string for n in notes]
        assert len(set(strings)) == len(strings)
        fretted = [n.fret for n in notes if n.fret > 0]
        if fretted:
            assert max(fretted) - min(fretted) <= 4
    # Beat 0 pinch should use open 6th string (E2 = s6f0)
    assert any(n.string == 6 and n.fret == 0 for n in res[0])
