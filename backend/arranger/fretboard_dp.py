from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from backend.arranger.theory import STANDARD_TUNING_MIDI
from backend.arranger.voicings import get_voicing
from backend.schema import ChordSpan, StringFret, TabEvent


@dataclass
class MelodyNote:
    measure_index: int
    beat_offset: float
    duration_beats: float
    midi_pitch: int
    confidence: float = 1.0


def valid_positions_for_midi(
    midi_pitch: int, capo: int = 0, max_fret: int = 12
) -> List[Tuple[int, int]]:
    """Return playable (string_1_to_6, relative_fret) pairs for an absolute MIDI pitch."""
    positions: List[Tuple[int, int]] = []
    # Shift extreme octaves gently into playable acoustic guitar melody register (E3..E5)
    p = midi_pitch
    while p < 40 + capo:
        p += 12
    while p > 64 + capo + max_fret:
        p -= 12

    for idx, open_midi in enumerate(STANDARD_TUNING_MIDI):
        string_num = 6 - idx  # 6..1
        rel_fret = p - (open_midi + capo)
        if 0 <= rel_fret <= max_fret:
            positions.append((string_num, rel_fret))
    return positions


def map_melody_to_fretboard_dp(
    notes: Sequence[MelodyNote],
    capo: int = 0,
    chord_symbols: Optional[Sequence[Optional[str]]] = None,
    max_fret: int = 12,
    prefer_open_box: bool = True,
) -> List[Tuple[MelodyNote, StringFret]]:
    """Playability-aware Viterbi DP mapping melody MIDI pitches to 6-string guitar TAB.

    Minimizes:
      - high-position discomfort (prefers open strings and frets 0..5)
      - left-hand position jump (>4 frets penalized heavily)
      - unnecessary wide string skips
      - rewards matching the active chord's open voicing frets
    """
    if not notes:
        return []

    # Smart acoustic guitar register adaptation:
    # Piano/synth intros often sit 1 octave above the guitar's open-position sweet spot.
    # If shifting the entire phrase down 1 octave keeps every note above the 4th string open
    # (leaving 5th/6th strings free for bass) and eliminates high-neck frets (>5), apply it!
    pitches = [n.midi_pitch for n in notes]
    open_high_e = STANDARD_TUNING_MIDI[5] + capo
    open_d_str = STANDARD_TUNING_MIDI[2] + capo
    octave_shift = 0
    if prefer_open_box and max(pitches) > open_high_e + 5 and (min(pitches) - 12) >= open_d_str:
        octave_shift = -12

    candidates_per_step: List[List[Tuple[int, int]]] = []
    for n in notes:
        shifted_pitch = n.midi_pitch + octave_shift
        pos = valid_positions_for_midi(shifted_pitch, capo=capo, max_fret=max_fret)
        if not pos:
            pos = valid_positions_for_midi(shifted_pitch - 12, capo=capo, max_fret=max_fret)
        if not pos:
            pos = [(1, 0)]
        candidates_per_step.append(pos)

    T = len(notes)
    dp: List[List[float]] = []
    backptr: List[List[int]] = []

    def unary_cost(step_idx: int, s: int, f: int) -> float:
        cost = 0.0
        # Open string is effortless and resonant on acoustic guitar
        if f == 0:
            cost -= 0.75
        elif prefer_open_box:
            if f <= 4:
                cost += 0.25 * f
            elif f <= 7:
                cost += 1.0 + 0.55 * (f - 4)
            else:
                cost += 3.2 + 0.9 * (f - 7)
        else:
            cost += 0.3 * f

        # Prefer melody on treble strings (1, 2, 3) when possible so bass strings stay free
        if s >= 5:
            cost += 0.8
        elif s == 4:
            cost += 0.2

        # Reward landing on a fret already held by the active chord voicing!
        if chord_symbols and step_idx < len(chord_symbols) and chord_symbols[step_idx]:
            voicing = get_voicing(chord_symbols[step_idx])  # type: ignore[arg-type]
            if voicing.frets[6 - s] == f:
                cost -= 0.65
        return cost

    def transition_cost(prev_pos: Tuple[int, int], curr_pos: Tuple[int, int]) -> float:
        s1, f1 = prev_pos
        s2, f2 = curr_pos
        string_jump = abs(s2 - s1)
        # Open strings allow free hand repositioning
        if f1 == 0 or f2 == 0:
            fret_jump = 0.15 * max(f1, f2)
        else:
            diff = abs(f2 - f1)
            if diff <= 3:
                fret_jump = 0.45 * diff
            elif diff == 4:
                fret_jump = 2.2
            else:
                # Exceeding human 4-fret span forces full hand shift
                fret_jump = 3.5 + 1.4 * (diff - 4)
        return fret_jump + 0.35 * max(0, string_jump - 1)

    # Init
    first_costs = [unary_cost(0, s, f) for s, f in candidates_per_step[0]]
    dp.append(first_costs)
    backptr.append([-1] * len(first_costs))

    # Forward DP
    for t in range(1, T):
        curr_cands = candidates_per_step[t]
        prev_cands = candidates_per_step[t - 1]
        step_costs: List[float] = []
        step_prev: List[int] = []
        for s2, f2 in curr_cands:
            u = unary_cost(t, s2, f2)
            best_val = float("inf")
            best_idx = 0
            for j, prev_pos in enumerate(prev_cands):
                val = dp[t - 1][j] + transition_cost(prev_pos, (s2, f2)) + u
                if val < best_val:
                    best_val = val
                    best_idx = j
            step_costs.append(best_val)
            step_prev.append(best_idx)
        dp.append(step_costs)
        backptr.append(step_prev)

    # Backtrack
    best_last = min(range(len(dp[-1])), key=lambda i: dp[-1][i])
    chosen_indices = [0] * T
    chosen_indices[-1] = best_last
    for t in range(T - 1, 0, -1):
        chosen_indices[t - 1] = backptr[t][chosen_indices[t]]

    result: List[Tuple[MelodyNote, StringFret]] = []
    for t, idx in enumerate(chosen_indices):
        s, f = candidates_per_step[t][idx]
        result.append((notes[t], StringFret(string=s, fret=f)))
    return result


def build_intro_tab_events(
    measure_notes: Sequence[Tuple[MelodyNote, StringFret]],
    play_chords: Sequence[ChordSpan],
) -> List[TabEvent]:
    """Combine DP-mapped melody notes with feasible strong-beat bass roots for an acoustic intro."""
    events: List[TabEvent] = []
    bass_placed_beats = set()

    def chord_at(beat: float) -> Optional[ChordSpan]:
        if not play_chords:
            return None
        active = play_chords[0]
        for c in play_chords:
            if c.beat_offset <= beat + 1e-4:
                active = c
        return active

    # Group simultaneous polyphonic notes at the same beat_offset without string collisions
    grouped: dict[float, List[Tuple[MelodyNote, StringFret]]] = {}
    for note, sf in measure_notes:
        key = round(note.beat_offset, 3)
        grouped.setdefault(key, []).append((note, sf))

    for beat_key in sorted(grouped.keys()):
        group = grouped[beat_key]
        primary_note = group[0][0]
        simultaneous: List[StringFret] = []
        used_strings = set()

        for _, sf in group:
            if sf.string not in used_strings:
                # Ensure all simultaneous fretted notes stay within a comfortable 4-fret span
                fretted = [x.fret for x in simultaneous if x.fret > 0]
                if sf.fret == 0 or not fretted or max(abs(sf.fret - f) for f in fretted) <= 4:
                    simultaneous.append(sf)
                    used_strings.add(sf.string)

        if not simultaneous:
            continue

        # On strong beat 0.0 or 2.0, add the active chord's bass string if physically feasible
        if beat_key in {0.0, 2.0} and beat_key not in bass_placed_beats:
            span = chord_at(beat_key)
            if span and span.symbol != "N":
                v = get_voicing(span.symbol)
                bs = v.bass_string
                bf = v.frets[6 - bs]
                if bf >= 0 and bs not in used_strings:
                    fretted = [x.fret for x in simultaneous if x.fret > 0]
                    span_ok = bf == 0 or not fretted or max(abs(bf - f) for f in fretted) <= 4
                    if span_ok:
                        simultaneous.insert(0, StringFret(string=bs, fret=bf))
                        used_strings.add(bs)
                        bass_placed_beats.add(beat_key)

        events.append(
            TabEvent(
                beat_offset=beat_key,
                duration_beats=primary_note.duration_beats,
                event_type="pluck",
                notes=simultaneous,
                accent=0.85 if beat_key in {0.0, 2.0} else 0.72,
                technique="let_ring",
            )
        )

    # Ensure beat 0 has at least a bass root anchor if melody enters later in the measure
    if 0.0 not in bass_placed_beats and play_chords:
        v = get_voicing(play_chords[0].symbol)
        bf = v.frets[6 - v.bass_string]
        if bf >= 0 and not any(abs(e.beat_offset) < 0.05 for e in events):
            events.insert(
                0,
                TabEvent(
                    beat_offset=0.0,
                    duration_beats=0.5,
                    event_type="pluck",
                    notes=[StringFret(string=v.bass_string, fret=bf)],
                    accent=0.85,
                    technique="let_ring",
                ),
            )
    events.sort(key=lambda e: e.beat_offset)
    return events
