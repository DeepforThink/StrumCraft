from backend.arranger.capo import evaluate_capo_candidates
from backend.arranger.theory import (
    parse_chord,
    simplify_chord,
    transpose_chord,
    transpose_key,
)
from backend.arranger.voicings import get_voicing


def test_parse_and_transpose_slash_chords():
    p = parse_chord("F/A")
    assert p.root == "F"
    assert p.quality == ""
    assert p.bass == "A"

    # Bb major -> G major (Capo 3, -3 semitones)
    assert transpose_key("Bb", -3) == "G"
    assert transpose_chord("Bb", -3, target_key="G") == "G"
    assert transpose_chord("F/A", -3, target_key="G") == "D/F#"
    assert transpose_chord("Gm", -3, target_key="G") == "Em"
    assert transpose_chord("Eb", -3, target_key="G") == "C"
    assert transpose_chord("Bb/D", -3, target_key="G") == "G/B"
    assert transpose_chord("Cm", -3, target_key="G") == "Am"


def test_capo_optimizer_prefers_g_capo3_for_bb_major():
    prog = ["Bb", "F/A", "Gm", "Dm", "Eb", "Bb/D", "Cm", "F"] * 2
    cands = evaluate_capo_candidates("Bb", prog, difficulty="standard")
    best = cands[0]
    capo0 = next(c for c in cands if c.capo == 0)

    assert best.capo == 3
    assert best.play_key == "G"
    assert best.score > capo0.score
    assert best.open_ratio > capo0.open_ratio
    assert best.barre_count <= 1


def test_difficulty_simplification():
    assert simplify_chord("F", "beginner") == "Fmaj7"
    assert simplify_chord("Bm", "beginner") == "Bm7"
    assert simplify_chord("D/F#", "beginner") == "D"
    assert simplify_chord("D/F#", "standard") == "D/F#"
    assert simplify_chord("G/B", "standard") == "G/B"
    assert simplify_chord("Cmaj7", "beginner") == "C"
    assert simplify_chord("Cmaj7", "standard") == "Cmaj7"


def test_voicings_curated_and_fallback():
    g = get_voicing("G")
    assert g.is_open and not g.is_barre
    assert g.bass_string == 6

    df = get_voicing("D/F#")
    assert df.bass_string == 6
    assert df.frets[0] == 2

    # Rare chord fallback should not crash
    rare = get_voicing("G#m7")
    assert len(rare.frets) == 6
    assert any(f >= 0 for f in rare.frets)


def test_btc_label_mapping_and_chord_key_refinement():
    from backend.audio.chords import refine_key_from_chords
    from backend.audio.neural_chords import _btc_label_to_guitar_symbol
    from backend.schema import ChordSpan

    assert _btc_label_to_guitar_symbol("F:min7", prefer_flats=True)[0] == "Fm7"
    assert _btc_label_to_guitar_symbol("C#:maj7", prefer_flats=True)[0] == "Dbmaj7"
    assert _btc_label_to_guitar_symbol("A#:7", prefer_flats=True)[0] == "Bb7"
    assert _btc_label_to_guitar_symbol("N", prefer_flats=False)[0] == "N"

    # Blank Space chord progression should resolve to F major even if chroma fallback guessed Gm
    blank_space_bars = [
        [ChordSpan(symbol="F", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="Dm", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="Bb", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="C", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
    ] * 2
    assert refine_key_from_chords(blank_space_bars, fallback_key="Gm") == "F"


def test_music_profile_genre_and_theory_priors():
    from backend.audio.music_profile import (
        build_music_theory_log_priors,
        chord_to_roman,
        infer_genre_and_profile,
    )
    from backend.schema import ChordSpan

    assert chord_to_roman("Fm7", "Ab") == "vi7"
    assert chord_to_roman("Bb7", "Ab") == "II7"
    assert chord_to_roman("Dbmaj7", "Ab") == "IVmaj7"

    # R&B song with 7th chords + secondary dominant -> classifies as rnb_soul
    rnb_bars = [
        [ChordSpan(symbol="Ab", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="Fm7", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="Bb7", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
        [ChordSpan(symbol="Bbm7", beat_offset=0.0, duration_beats=4.0, confidence=0.9)],
    ] * 2
    prof = infer_genre_and_profile(
        original_key="Ab",
        play_key="G",
        capo=1,
        bpm=75.0,
        measures_orig_chords=rnb_bars,
        guitar_presence=0.95,
        guitar_play_style="strum",
        has_mute_groove=True,
    )
    assert prof.genre_id == "rnb_soul"
    assert "I → vi7" in prof.progression_roman

    # Prior should boost diatonic G major & E minor in G major, and penalize rare aug
    idx_map = {0: "G:maj", 1: "E:min", 2: "C#:aug", 169: "N"}
    priors = build_music_theory_log_priors(idx_map, "G", genre_hint="synth_pop")
    assert priors[0] > 0.2
    assert priors[1] > 0.2
    assert priors[2] < 0.0


def test_guitar_bass_upper_triad_rootless_fusion():
    from backend.audio.music_profile import refine_chords_with_guitar_bass_theory
    from backend.audio.polyphonic_guitar import PolyGuitarNote
    from backend.schema import ChordSpan

    # Ab major fingerstyle progression where chroma sees upper triads Db, Cm, Ab
    # while guitar bass plucks Bb2 (46), Ab2 (44), F2 (41) -> should recover Bbm7, Abmaj7, Fm7!
    chords = [
        [ChordSpan(symbol="Db", beat_offset=0.0, duration_beats=4.0, confidence=0.8)],
        [ChordSpan(symbol="Cm", beat_offset=0.0, duration_beats=4.0, confidence=0.8)],
        [ChordSpan(symbol="Ab", beat_offset=0.0, duration_beats=4.0, confidence=0.8)],
    ]
    bounds = [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]
    notes = [
        PolyGuitarNote(start_sec=0.12, end_sec=0.8, midi_pitch=46, velocity=0.88),  # Bb2
        PolyGuitarNote(start_sec=1.20, end_sec=1.9, midi_pitch=61, velocity=0.85),  # Db4
        PolyGuitarNote(start_sec=3.12, end_sec=3.8, midi_pitch=44, velocity=0.90),  # Ab2
        PolyGuitarNote(start_sec=4.20, end_sec=4.9, midi_pitch=60, velocity=0.85),  # C4
        PolyGuitarNote(start_sec=6.12, end_sec=6.8, midi_pitch=41, velocity=0.88),  # F2
        PolyGuitarNote(start_sec=7.20, end_sec=7.9, midi_pitch=56, velocity=0.85),  # Ab3
    ]

    refined, count = refine_chords_with_guitar_bass_theory(chords, bounds, notes, original_key="Ab")
    assert count == 3
    assert refined[0][0].symbol == "Bbm7"
    assert refined[1][0].symbol == "Abmaj7"
    assert refined[2][0].symbol == "Fm7"
