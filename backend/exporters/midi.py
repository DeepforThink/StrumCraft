from __future__ import annotations

import struct
from typing import Dict, List, Tuple

from backend.arranger.theory import NOTE_TO_PC, STANDARD_TUNING_MIDI
from backend.schema import SongSpec

PPQ = 480  # Standard 480 ticks per quarter note


def _encode_vlq(value: int) -> bytes:
    """Encode an integer as MIDI Variable-Length Quantity (VLQ)."""
    v = max(0, int(value))
    out = [v & 0x7F]
    v >>= 7
    while v > 0:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.reverse()
    return bytes(out)


def _build_track(events: List[Tuple[int, bytes]]) -> bytes:
    """Sort (abs_tick, raw_midi_bytes) events, convert to delta-times, and wrap in MTrk chunk."""
    # Sort by tick; keep note-off (0x80) before note-on (0x90) at identical ticks
    def sort_key(item: Tuple[int, bytes]) -> Tuple[int, int]:
        tick, data = item
        status = data[0] if data else 0xFF
        priority = 0 if status == 0xFF else (1 if (status & 0xF0) == 0x80 else 2)
        return (tick, priority)

    events_sorted = sorted(events, key=sort_key)
    buf = bytearray()
    prev_tick = 0
    for tick, data in events_sorted:
        delta = max(0, tick - prev_tick)
        buf.extend(_encode_vlq(delta))
        buf.extend(data)
        prev_tick = tick
    # End of Track meta-event
    buf.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(buf)) + bytes(buf)


def _jianpu_degree_to_midi(degree: str, octave_shift: int, original_key: str) -> int:
    deg_to_semi: Dict[str, int] = {
        "1": 0, "#1": 1, "b2": 1, "2": 2, "#2": 3, "b3": 3, "3": 4,
        "4": 5, "#4": 6, "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9,
        "#6": 10, "b7": 10, "7": 11,
    }
    is_minor = original_key.endswith("m")
    root = original_key[:-1] if is_minor else original_key
    pc = NOTE_TO_PC.get(root, 0)
    tonic_pc = (pc + 3) % 12 if is_minor else pc
    base = 60 + tonic_pc
    if base > 66:
        base -= 12
    semi = deg_to_semi.get(degree, 0)
    return max(36, min(96, base + semi + octave_shift * 12))


def export_midi(spec: SongSpec) -> bytes:
    """Export a SongSpec as a Standard MIDI File (SMF Type 1) playable in any DAW / Guitar Pro / MuseScore."""
    bpm = max(30.0, min(240.0, float(spec.meta.bpm or 100.0)))
    beats_per_bar = int(spec.meta.beats_per_measure or 4)
    capo = int(spec.meta.capo or 0)
    us_per_beat = int(round(60_000_000.0 / bpm))
    ticks_per_sec = (PPQ * bpm) / 60.0

    # --- Track 0: Tempo, Time Signature, Track Title ---
    title_bytes = spec.meta.title.encode("utf-8", errors="ignore")[:80]
    meta_events: List[Tuple[int, bytes]] = [
        (0, b"\xFF\x03" + _encode_vlq(len(title_bytes)) + title_bytes),
        (0, b"\xFF\x51\x03" + struct.pack(">I", us_per_beat)[1:]),
        (0, bytes([0xFF, 0x58, 0x04, beats_per_bar, 2, 24, 8])),
    ]

    # --- Track 1: Acoustic Steel-String Guitar (GM Program 25, Channel 0) ---
    g_name = b"Acoustic Guitar"
    guitar_events: List[Tuple[int, bytes]] = [
        (0, b"\xFF\x03" + _encode_vlq(len(g_name)) + g_name),
        (0, bytes([0xC0, 25])),  # Program Change: 25 = Acoustic Guitar (steel)
    ]

    # --- Track 2: Vocal Melody Guide (GM Program 73 Flute, Channel 1) ---
    v_name = b"Vocal Melody (Jianpu)"
    vocal_events: List[Tuple[int, bytes]] = [
        (0, b"\xFF\x03" + _encode_vlq(len(v_name)) + v_name),
        (0, bytes([0xC1, 73])),
    ]
    has_vocal = False

    for m in spec.measures:
        bar_start_tick = m.index * beats_per_bar * PPQ

        # Guitar TAB events
        for ev in m.events:
            if ev.event_type == "rest" or not ev.notes:
                continue
            ev_tick = bar_start_tick + int(round(ev.beat_offset * PPQ))
            dur_ticks = max(45, int(round(ev.duration_beats * PPQ)))

            notes = list(ev.notes)
            if ev.event_type == "strum_down":
                notes.sort(key=lambda n: -n.string)
                stagger_ticks = max(1, int(round(0.011 * ticks_per_sec)))
            elif ev.event_type == "strum_up":
                notes.sort(key=lambda n: n.string)
                stagger_ticks = max(1, int(round(0.008 * ticks_per_sec)))
            elif ev.event_type == "arpeggio":
                notes.sort(key=lambda n: -n.string)
                stagger_ticks = max(1, int(round(0.032 * ticks_per_sec)))
            elif ev.event_type == "mute":
                notes = notes[-3:]
                stagger_ticks = max(1, int(round(0.005 * ticks_per_sec)))
                dur_ticks = min(dur_ticks, int(round(0.075 * ticks_per_sec)))
            else:
                stagger_ticks = 0

            base_vel = int(round(max(32, min(122, (ev.accent or 0.78) * 108))))
            if ev.event_type == "mute":
                base_vel = max(30, int(base_vel * 0.6))

            for idx, sf in enumerate(notes):
                midi_note = STANDARD_TUNING_MIDI[6 - sf.string] + capo + sf.fret
                midi_note = max(24, min(108, midi_note))
                on_tick = ev_tick + idx * stagger_ticks
                # Natural acoustic ring-out slightly past nominal grid step unless muted
                ring_mult = 1.15 if ev.technique == "let_ring" else 0.94
                off_tick = max(on_tick + 30, on_tick + int(round(dur_ticks * ring_mult)))
                guitar_events.append((on_tick, bytes([0x90, midi_note, base_vel])))
                guitar_events.append((off_tick, bytes([0x80, midi_note, 0])))

        # Optional vocal melody guide from Jianpu
        for jn in m.jianpu or []:
            if not jn.degree or jn.degree == "0":
                continue
            has_vocal = True
            on_tick = bar_start_tick + int(round(jn.beat_offset * PPQ))
            off_tick = on_tick + max(60, int(round((jn.duration_beats or 0.5) * PPQ * 0.92)))
            pitch = _jianpu_degree_to_midi(jn.degree, jn.octave_shift, spec.meta.original_key)
            vocal_events.append((on_tick, bytes([0x91, pitch, 72])))
            vocal_events.append((off_tick, bytes([0x81, pitch, 0])))

    tracks = [_build_track(meta_events), _build_track(guitar_events)]
    if has_vocal:
        tracks.append(_build_track(vocal_events))

    # SMF Header: MThd, length=6, format=1 (multi-track), ntrks, division=PPQ
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQ)
    return header + b"".join(tracks)
