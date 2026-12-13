"""Zero-dependency Vector Guitar TAB PDF Exporter (A4 multi-page PDF 1.4).

Generates crisp, printable vector 6-string guitar TAB sheets with measure numbers,
chord symbols, beat-aligned fret numbers, slap (`X`) markers, and section headers
using standard PDF built-in Helvetica / Courier fonts (opens cleanly everywhere).
"""

from __future__ import annotations

from typing import List

from backend.schema import MeasureSpec, SongSpec


def _pdf_escape(text: str) -> str:
    # Keep printable ASCII cleanly for PDF Type1 base fonts
    safe = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in (text or ""))
    return safe.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _draw_measure_ops(
    m: MeasureSpec,
    x: float,
    y_top: float,
    w: float,
    beats_per_measure: int,
) -> List[str]:
    """Emit PDF vector drawing operators for one 6-string TAB measure."""
    ops: List[str] = []
    str_gap = 8.5
    staff_h = str_gap * 5.0

    # Measure number & chord symbol above staff
    ops.append("0.42 0.36 0.30 rg")
    ops.append(f"BT /F1 7.5 Tf {x + 1:.2f} {y_top + 18:.2f} Td ({m.index + 1}) Tj ET")
    if m.play_chords:
        ops.append("0.10 0.08 0.06 rg")
        for c in m.play_chords:
            cx = x + 14.0 + (c.beat_offset / max(1.0, float(beats_per_measure))) * (w - 20.0)
            ops.append(f"BT /F2 9.5 Tf {cx:.2f} {y_top + 10:.2f} Td ({_pdf_escape(c.symbol)}) Tj ET")

    # 6 horizontal TAB lines (string 1 top -> string 6 bottom)
    ops.append("0.62 0.56 0.49 RG 0.55 w")
    for s in range(6):
        sy = y_top - s * str_gap
        ops.append(f"{x:.2f} {sy:.2f} m {x + w:.2f} {sy:.2f} l S")

    # Left & right barlines
    ops.append("0.22 0.18 0.14 RG 0.85 w")
    ops.append(f"{x:.2f} {y_top:.2f} m {x:.2f} {y_top - staff_h:.2f} l S")
    ops.append(f"{x + w:.2f} {y_top:.2f} m {x + w:.2f} {y_top - staff_h:.2f} l S")

    # Events (fret numbers & slap markers)
    for ev in m.events:
        if ev.event_type == "rest":
            continue
        ex = x + 12.0 + (ev.beat_offset / max(1.0, float(beats_per_measure))) * (w - 22.0)
        if ev.technique == "slap":
            # Crisp red/amber slap 'X' centered on middle strings
            sy = y_top - 2.3 * str_gap
            ops.append("0.72 0.24 0.12 rg")
            ops.append(f"BT /F2 9.5 Tf {ex - 3:.2f} {sy:.2f} Td (X) Tj ET")
            continue

        # Subtle white mask behind each fret number + crisp ink digit
        for sf in ev.notes:
            s_idx = max(0, min(5, sf.string - 1))
            sy = y_top - s_idx * str_gap
            lbl = str(sf.fret)
            bw = 7.2 if len(lbl) == 1 else 11.5
            ops.append("1 1 1 rg")
            ops.append(f"{ex - bw / 2:.2f} {sy - 3.2:.2f} {bw:.2f} 7.4 re f")
            ops.append("0.10 0.08 0.06 rg")
            ops.append(f"BT /F3 8.0 Tf {ex - bw / 2 + 1.1:.2f} {sy - 2.6:.2f} Td ({lbl}) Tj ET")

        # Strum arrow indicator above top string
        if ev.event_type in {"strum_down", "strum_up"}:
            arrow = "v" if ev.event_type == "strum_down" else "^"
            ops.append("0.72 0.36 0.10 rg")
            ops.append(f"BT /F1 7.0 Tf {ex - 2:.2f} {y_top + 2.5:.2f} Td ({arrow}) Tj ET")

    return ops


def export_pdf(spec: SongSpec) -> bytes:
    """Render `SongSpec` into a multi-page A4 vector PDF bytes payload."""
    page_w, page_h = 595.0, 842.0
    margin_x = 40.0
    usable_w = page_w - 2 * margin_x
    bars_per_row = 4
    bar_w = usable_w / bars_per_row
    row_pitch = 84.0
    beats = spec.meta.beats_per_measure

    page_streams: List[str] = []
    cur_ops: List[str] = []

    def _start_page(page_num: int) -> float:
        cur_ops.clear()
        if page_num == 1:
            # Title banner
            title_ascii = _pdf_escape(spec.meta.title) or spec.meta.song_id
            artist_ascii = _pdf_escape(spec.meta.artist)
            cur_ops.append("0.12 0.09 0.07 rg")
            cur_ops.append(f"BT /F2 17 Tf {margin_x:.2f} {page_h - 46:.2f} Td ({title_ascii}) Tj ET")
            meta_line = (
                f"{artist_ascii}  |  Key: {spec.meta.play_key} (Orig {spec.meta.original_key})  "
                f"|  Capo: {spec.meta.capo}  |  BPM: {spec.meta.bpm:.0f}  |  {spec.meta.time_signature}"
            )
            cur_ops.append("0.42 0.36 0.30 rg")
            cur_ops.append(f"BT /F1 9.5 Tf {margin_x:.2f} {page_h - 63:.2f} Td ({_pdf_escape(meta_line)}) Tj ET")
            cur_ops.append("0.78 0.72 0.65 RG 0.8 w")
            cur_ops.append(f"{margin_x:.2f} {page_h - 72:.2f} m {page_w - margin_x:.2f} {page_h - 72:.2f} l S")
            return page_h - 112.0
        else:
            cur_ops.append("0.48 0.42 0.36 rg")
            cur_ops.append(
                f"BT /F1 8.5 Tf {margin_x:.2f} {page_h - 34:.2f} Td "
                f"({_pdf_escape(spec.meta.title)}  -  Page {page_num}) Tj ET"
            )
            return page_h - 72.0

    page_num = 1
    y_cursor = _start_page(page_num)
    measures = spec.measures

    for row_start in range(0, len(measures), bars_per_row):
        if y_cursor < 95.0:
            # Footer & finish page
            cur_ops.append("0.55 0.50 0.45 rg")
            cur_ops.append(f"BT /F1 7.5 Tf {margin_x:.2f} 26 Td (Generated by StrumCraft  |  Page {page_num}) Tj ET")
            page_streams.append("\n".join(cur_ops))
            page_num += 1
            y_cursor = _start_page(page_num)

        row_ms = measures[row_start : row_start + bars_per_row]
        # Left "TAB" clef label
        cur_ops.append("0.30 0.25 0.20 rg")
        cur_ops.append(f"BT /F2 7.5 Tf {margin_x - 16:.2f} {y_cursor - 9:.2f} Td (T) Tj ET")
        cur_ops.append(f"BT /F2 7.5 Tf {margin_x - 16:.2f} {y_cursor - 22:.2f} Td (A) Tj ET")
        cur_ops.append(f"BT /F2 7.5 Tf {margin_x - 16:.2f} {y_cursor - 35:.2f} Td (B) Tj ET")

        for col_i, m in enumerate(row_ms):
            mx = margin_x + col_i * bar_w
            cur_ops.extend(_draw_measure_ops(m, mx, y_cursor, bar_w, beats))

        y_cursor -= row_pitch

    cur_ops.append("0.55 0.50 0.45 rg")
    cur_ops.append(f"BT /F1 7.5 Tf {margin_x:.2f} 26 Td (Generated by StrumCraft  |  Page {page_num}) Tj ET")
    page_streams.append("\n".join(cur_ops))

    # Assemble minimal valid PDF 1.4 object table
    objects: List[bytes] = []

    def _add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve IDs: 1=Catalog, 2=Pages, 3=F1(Helvetica), 4=F2(Helvetica-Bold), 5=F3(Courier-Bold)
    _add_obj(b"")  # placeholder 1
    _add_obj(b"")  # placeholder 2
    f1_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f2_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    f3_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold >>")

    page_ids: List[int] = []
    for stream_txt in page_streams:
        stream_bytes = stream_txt.encode("latin-1", errors="ignore")
        content_id = _add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = _add_obj(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.0f} {page_h:.0f}] "
                f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: List[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)
