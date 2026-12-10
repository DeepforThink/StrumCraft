from pathlib import Path

from backend.arranger.theory import parse_chord
from backend.pipeline import analyze_and_arrange_audio
from scripts.generate_demo_song import generate_demo_pop_song


def test_end_to_end_demo_pop_song_accuracy(tmp_path: Path):
    wav_path = tmp_path / "demo.wav"
    lrc_path = tmp_path / "demo.lrc"
    gt = generate_demo_pop_song(wav_path, lrc_path)

    spec, intro_notes, _ = analyze_and_arrange_audio(
        audio_path=wav_path,
        title=str(gt["title"]),
        artist=str(gt["artist"]),
        lyrics_text=str(gt["lrc"]),
        beats_per_measure=4,
        capo=None,
        difficulty="standard",
        arrangement_style="pop_arrange",
        prefer_demucs=False,
    )

    # 1. BPM accuracy (ground truth 92.0 BPM)
    assert abs(spec.meta.bpm - 92.0) <= 3.0, f"Detected BPM={spec.meta.bpm}"

    # 2. Key & Capo optimization (ground truth Bb major -> G major Capo 3)
    assert spec.meta.original_key in {"Bb", "Gm"}, f"Detected key={spec.meta.original_key}"
    assert spec.meta.capo == 3, f"Expected Capo 3, got {spec.meta.capo} ({spec.capo_candidates[:3]})"
    assert spec.meta.play_key in {"G", "Em"}

    # 3. Chord recognition accuracy (compare base root+quality against ground truth)
    gt_chords = list(gt["chords"])  # type: ignore[arg-type]
    n_compare = min(len(gt_chords), len(spec.measures))
    assert n_compare >= 16

    matches = 0
    for i in range(n_compare):
        pred_sym = spec.measures[i].original_chords[0].symbol
        p_gt = parse_chord(gt_chords[i])
        p_pr = parse_chord(pred_sym)
        if p_gt.root_pc == p_pr.root_pc and p_gt.quality == p_pr.quality:
            matches += 1
    acc = matches / n_compare
    assert acc >= 0.80, f"Chord accuracy too low: {acc:.2%}"

    # 4. Bass-guided slash chord recovery (F/A and Bb/D exist in demo)
    assert spec.diagnostics.slash_chord_count >= 2, "Expected bass-guided slash chords to be recovered"

    # 5. Section energy arrangement: Verse uses arpeggio, Chorus uses strumming!
    verse_patterns = [m.pattern_id for m in spec.measures if m.section == "verse"]
    chorus_patterns = [m.pattern_id for m in spec.measures if m.section == "chorus"]
    assert verse_patterns, "Expected verse measures"
    assert chorus_patterns, "Expected chorus measures"
    assert any(p.startswith("arp_") for p in verse_patterns), f"Verse patterns: {verse_patterns}"
    assert any(p.startswith("strum_") for p in chorus_patterns), f"Chorus patterns: {chorus_patterns}"

    # 6. Intro melody DP extraction & LRC lyrics alignment
    assert len(intro_notes) >= 4
    assert spec.diagnostics.lyrics_aligned_tokens >= 80
