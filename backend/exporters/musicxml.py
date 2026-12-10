from __future__ import annotations

import xml.etree.ElementTree as ET
from xml.dom import minidom

from backend.arranger.theory import STANDARD_TUNING_MIDI, parse_chord
from backend.schema import SongSpec

_STEP_ALTER = {
    "C": ("C", 0), "C#": ("C", 1), "Db": ("D", -1),
    "D": ("D", 0), "D#": ("D", 1), "Eb": ("E", -1),
    "E": ("E", 0),
    "F": ("F", 0), "F#": ("F", 1), "Gb": ("G", -1),
    "G": ("G", 0), "G#": ("G", 1), "Ab": ("A", -1),
    "A": ("A", 0), "A#": ("A", 1), "Bb": ("B", -1),
    "B": ("B", 0),
}

_QUALITY_TO_KIND = {
    "": "major",
    "m": "minor",
    "7": "dominant",
    "maj7": "major-seventh",
    "m7": "minor-seventh",
    "sus4": "suspended-fourth",
    "sus2": "suspended-second",
    "dim": "diminished",
    "aug": "augmented",
    "add9": "major",
    "6": "major-sixth",
    "m6": "minor-sixth",
}

_MIDI_STEP = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]


def _midi_to_pitch(midi_val: int) -> tuple[str, int, int]:
    step, alter = _MIDI_STEP[midi_val % 12]
    octave = (midi_val // 12) - 1
    return step, alter, octave


def export_musicxml(spec: SongSpec) -> str:
    """Export SongSpec to valid MusicXML 4.0 score-partwise with 6-string guitar TAB & chords."""
    score = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = spec.meta.title

    ident = ET.SubElement(score, "identification")
    creator = ET.SubElement(ident, "creator", type="composer")
    creator.text = spec.meta.artist

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = f"Acoustic Guitar (Capo {spec.meta.capo})"

    part = ET.SubElement(score, "part", id="P1")
    divisions = 4  # 4 divisions per quarter note (16th-note resolution)

    for m_idx, m in enumerate(spec.measures):
        m_el = ET.SubElement(part, "measure", number=str(m_idx + 1))

        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(divisions)
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(spec.meta.beats_per_measure)
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"

            staff_details = ET.SubElement(attrs, "staff-details")
            ET.SubElement(staff_details, "staff-lines").text = "6"
            tuning_specs = [
                ("1", "E", "4"), ("2", "B", "3"), ("3", "G", "3"),
                ("4", "D", "3"), ("5", "A", "2"), ("6", "E", "2"),
            ]
            for line_num, step_s, oct_s in tuning_specs:
                st = ET.SubElement(staff_details, "staff-tuning", line=line_num)
                ET.SubElement(st, "tuning-step").text = step_s
                ET.SubElement(st, "tuning-octave").text = oct_s

            # Tempo & Capo header direction
            direction = ET.SubElement(m_el, "direction", placement="above")
            dt = ET.SubElement(direction, "direction-type")
            ET.SubElement(dt, "words").text = (
                f"原调 {spec.meta.original_key} | 选调 {spec.meta.play_key} | Capo {spec.meta.capo} | BPM {int(round(spec.meta.bpm))}"
            )
            ET.SubElement(direction, "sound", tempo=str(int(round(spec.meta.bpm))))

        # Emit harmony tags for chords in this measure
        chord_map = {round(c.beat_offset, 2): c.symbol for c in m.play_chords}
        emitted_chords = set()

        # Map lyrics to closest event index
        lyric_by_ev: dict[int, str] = {}
        if m.lyrics and m.events:
            for lt in m.lyrics:
                best_i = min(
                    range(len(m.events)),
                    key=lambda idx: abs(m.events[idx].beat_offset - lt.beat_offset),
                )
                lyric_by_ev[best_i] = lyric_by_ev.get(best_i, "") + lt.text

        for ev_idx, ev in enumerate(m.events):
            b_key = round(ev.beat_offset, 2)
            chord_sym = None
            if b_key in chord_map and b_key not in emitted_chords:
                chord_sym = chord_map[b_key]
                emitted_chords.add(b_key)
            elif ev_idx == 0 and m.play_chords and 0.0 not in emitted_chords:
                chord_sym = m.play_chords[0].symbol
                emitted_chords.add(0.0)

            if chord_sym and chord_sym != "N":
                parsed = parse_chord(chord_sym)
                if parsed.root in _STEP_ALTER:
                    harm = ET.SubElement(m_el, "harmony")
                    root_el = ET.SubElement(harm, "root")
                    r_step, r_alt = _STEP_ALTER[parsed.root]
                    ET.SubElement(root_el, "root-step").text = r_step
                    if r_alt != 0:
                        ET.SubElement(root_el, "root-alter").text = str(r_alt)
                    ET.SubElement(harm, "kind").text = _QUALITY_TO_KIND.get(parsed.quality, "major")
                    if parsed.bass and parsed.bass in _STEP_ALTER:
                        bass_el = ET.SubElement(harm, "bass")
                        b_step, b_alt = _STEP_ALTER[parsed.bass]
                        ET.SubElement(bass_el, "bass-step").text = b_step
                        if b_alt != 0:
                            ET.SubElement(bass_el, "bass-alter").text = str(b_alt)

            dur_divs = max(1, int(round(ev.duration_beats * divisions)))
            note_type = (
                "whole" if ev.duration_beats >= 3.5 else
                "half" if ev.duration_beats >= 1.75 else
                "quarter" if ev.duration_beats >= 0.85 else
                "eighth" if ev.duration_beats >= 0.4 else
                "16th"
            )

            if ev.event_type == "rest" or not ev.notes:
                n_el = ET.SubElement(m_el, "note")
                ET.SubElement(n_el, "rest")
                ET.SubElement(n_el, "duration").text = str(dur_divs)
                ET.SubElement(n_el, "type").text = note_type
                continue

            for n_i, sf in enumerate(ev.notes):
                n_el = ET.SubElement(m_el, "note")
                if n_i > 0:
                    ET.SubElement(n_el, "chord")
                midi_val = STANDARD_TUNING_MIDI[6 - sf.string] + spec.meta.capo + sf.fret
                step, alter, octave = _midi_to_pitch(midi_val)
                pitch = ET.SubElement(n_el, "pitch")
                ET.SubElement(pitch, "step").text = step
                if alter != 0:
                    ET.SubElement(pitch, "alter").text = str(alter)
                ET.SubElement(pitch, "octave").text = str(octave)
                ET.SubElement(n_el, "duration").text = str(dur_divs)
                ET.SubElement(n_el, "type").text = note_type
                notations = ET.SubElement(n_el, "notations")
                tech = ET.SubElement(notations, "technical")
                ET.SubElement(tech, "string").text = str(sf.string)
                ET.SubElement(tech, "fret").text = str(sf.fret)
                if n_i == 0 and ev_idx in lyric_by_ev:
                    lyr = ET.SubElement(n_el, "lyric", number="1")
                    ET.SubElement(lyr, "text").text = lyric_by_ev[ev_idx]

    rough = ET.tostring(score, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8")
    return pretty.decode("utf-8")
