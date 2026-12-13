"""PDF Guitar TAB Importer (Text Extraction + Native Multimodal PDF/Vision Recognition).

Supports two complementary paths so ANY guitar TAB PDF works smoothly:
  1. Text-based PDF (e.g., ASCII TAB / JSON exported to PDF):
     Extracts text via `pypdf` (if installed), macOS native `PDFKit`, or built-in pure-Python
     PDF stream reader, then parses directly with zero network calls.
  2. Graphical / Vector / Scanned PDF guitar sheets (e.g., Guitar Pro, MuseScore, Songscription,
     or Codex-rendered sheet PDFs):
     Sends the PDF natively to the user's connected multimodal cloud model:
       - Google Gemini (`gemini-2.5-pro` / `flash`): native `application/pdf` inline_data
       - OpenAI (`gpt-6.3-astra` / `gpt-4o`): crisp rendered page PNGs via macOS `PDFKit`
     and hydrates the exact returned JSON into a playable `SongSpec` with ZERO rule overrides.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import List, Optional, Tuple

from backend.schema import DifficultyLevel, SongSpec
from backend.services.http_utils import build_ssl_context as _ssl_context
from backend.services.llm_provider import GOOGLE_DEFAULT_MODEL, load_ai_account
from backend.services.multimodal_audio_llm import (
    SYSTEM_PROMPT_AUDIO_DIRECT,
    extract_json_object,
    hydrate_llm_json_to_song_spec,
)
from backend.services.tab_importer import import_external_tab_to_song_spec

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_PDF_SHEET = (
    SYSTEM_PROMPT_AUDIO_DIRECT
    + "\n\n注意：本次输入为吉他谱 PDF 文件/乐谱页面图像，请严格、逐小节忠实读取谱面上的所有和弦、六线谱弦号(1-6)与品位数字(0-24)、拍弦(x/slap)、扫弦方向、击勾滑音与拍点，不要篡改或省略原谱音符。"
)


def _extract_pdf_text_pure_python(pdf_bytes: bytes) -> str:
    """Lightweight pure-Python PDF text extractor for simple uncompressed or FlateDecode PDFs."""
    chunks: List[str] = []

    def _pull_text_ops(stream_bytes: bytes) -> None:
        text = stream_bytes.decode("latin-1", errors="ignore")
        # Extract literal strings inside (...) followed by Tj or TJ
        for m in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", text):
            s = m.group(1).replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
            chunks.append(s)
        for m in re.finditer(r"\[([^\]]+)\]\s*TJ", text):
            inner = "".join(
                p.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
                for p in re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", m.group(1))
            )
            if inner:
                chunks.append(inner)

    for sm in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        raw = sm.group(1)
        try:
            _pull_text_ops(zlib.decompress(raw))
        except Exception:
            _pull_text_ops(raw)

    return "\n".join(chunks)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract embedded text from PDF bytes using pypdf -> macOS PDFKit -> pure-Python fallback."""
    # 1. Try pypdf if installed
    try:
        import io
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = [(p.extract_text() or "") for p in reader.pages]
        joined = "\n\n".join(pages).strip()
        if joined:
            return joined
    except Exception:
        pass

    # 2. Try macOS native PDFKit via swift (fast, handles complex PDF fonts cleanly)
    if shutil.which("swift"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(pdf_bytes)
            tmp_pdf = Path(tf.name)
        try:
            swift_code = (
                "import Foundation; import PDFKit; "
                "if let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])) { "
                "print(doc.string ?? \"\") }"
            )
            proc = subprocess.run(
                ["swift", "-module-cache-path", "/tmp/swift_modcache", "-e", swift_code, str(tmp_pdf)],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass
        finally:
            tmp_pdf.unlink(missing_ok=True)

    # 3. Pure-Python fallback (works anywhere, zero dependencies!)
    return _extract_pdf_text_pure_python(pdf_bytes).strip()


def _render_pdf_pages_to_png_b64(pdf_bytes: bytes, max_pages: int = 8) -> List[str]:
    """Render PDF pages to PNG base64 images via macOS PDFKit (for OpenAI Vision API)."""
    if not shutil.which("swift"):
        return []
    with tempfile.TemporaryDirectory(prefix="strumcraft_pdf_") as tmp_dir:
        pdf_path = Path(tmp_dir) / "sheet.pdf"
        pdf_path.write_bytes(pdf_bytes)
        swift_code = """
import Foundation
import PDFKit
import AppKit

let args = CommandLine.arguments
let pdfURL = URL(fileURLWithPath: args[1])
let outDir = args[2]
let maxPages = Int(args[3]) ?? 8
guard let doc = PDFDocument(url: pdfURL) else { exit(1) }
let count = min(doc.pageCount, maxPages)
for i in 0..<count {
    guard let page = doc.page(at: i) else { continue }
    let img = page.thumbnail(of: NSSize(width: 1400, height: 1980), for: .mediaBox)
    guard let tiff = img.tiffRepresentation,
          let rep = NSBitmapImageRep(data: tiff),
          let png = rep.representation(using: .png, properties: [:]) else { continue }
    try? png.write(to: URL(fileURLWithPath: "\\(outDir)/page_\\(i).png"))
}
"""
        proc = subprocess.run(
            ["swift", "-module-cache-path", "/tmp/swift_modcache", "-e", swift_code, str(pdf_path), tmp_dir, str(max_pages)],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode != 0:
            return []
        out: List[str] = []
        for p in sorted(Path(tmp_dir).glob("page_*.png")):
            out.append(base64.b64encode(p.read_bytes()).decode("ascii"))
        return out


def _call_gemini_pdf_direct(
    pdf_b64: str,
    user_prompt: str,
    model: str,
    api_key: str = "",
    bearer_token: str = "",
    timeout: int = 180,
) -> Tuple[str, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT_PDF_SHEET}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {"inline_data": {"mime_type": "application/pdf", "data": pdf_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 16384,
            "responseMimeType": "application/json",
        },
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "StrumCraft/0.2.0"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    elif api_key:
        headers["x-goog-api-key"] = api_key
    else:
        raise RuntimeError("未配置 Google Gemini API Key")

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        raise RuntimeError(f"Gemini PDF API HTTP {he.code}: {he.read().decode('utf-8', errors='ignore')[:300]}") from he

    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Gemini PDF 识谱未返回候选结果")
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip(), model


def _call_openai_pdf_images(
    png_b64_list: List[str],
    user_prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout: int = 180,
) -> Tuple[str, str]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    content: List[dict] = [{"type": "text", "text": user_prompt}]
    for b64 in png_b64_list:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}})
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 16384,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT_PDF_SHEET},
            {"role": "user", "content": content},
        ],
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "StrumCraft/0.2.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        raise RuntimeError(f"OpenAI Vision PDF API HTTP {he.code}: {he.read().decode('utf-8', errors='ignore')[:300]}") from he

    msg = data["choices"][0]["message"]
    out = msg.get("content") or ""
    if isinstance(out, list):
        out = "\n".join(str(p.get("text") or "") for p in out if isinstance(p, dict))
    return str(out).strip(), model


def import_pdf_tab_to_song_spec(
    pdf_bytes: bytes,
    *,
    song_id: str,
    title: str = "导入 PDF 吉他谱",
    artist: str = "Unknown Artist",
    duration: float = 0.0,
    bpm: float = 90.0,
    play_key: str = "C",
    capo: Optional[int] = None,
    beats_per_measure: int = 4,
    difficulty: DifficultyLevel = "standard",
    lyrics_text: str = "",
    audio_url: Optional[str] = None,
) -> SongSpec:
    """Import a `.pdf` guitar TAB sheet into StrumCraft:
    1. First attempts fast offline text extraction (handles ASCII TAB & JSON PDFs instantly).
    2. If graphical/vector/scanned PDF sheet, sends directly to the connected multimodal LLM
       (Gemini native PDF or OpenAI GPT-6.3 Astra/GPT-4o high-res page vision).
    """
    t0 = time.perf_counter()
    extracted_text = extract_text_from_pdf_bytes(pdf_bytes)
    if extracted_text:
        try:
            spec = import_external_tab_to_song_spec(
                extracted_text,
                song_id=song_id,
                title=title,
                artist=artist,
                duration=duration,
                bpm=bpm,
                play_key=play_key,
                capo=capo,
                beats_per_measure=beats_per_measure,
                difficulty=difficulty,
                lyrics_text=lyrics_text,
                audio_url=audio_url,
            )
            spec.meta.separation_engine = "imported_pdf_text"
            return spec
        except Exception:
            # Graphical / vector PDF (no clean 6-line ASCII text) -> fall through to multimodal vision!
            pass

    acct = load_ai_account()
    provider = str(acct.get("provider") or "local").lower()
    if provider not in {"google", "openai_compat"}:
        raise ValueError(
            "该 PDF 为矢量/图片吉他谱（非纯文本 ASCII TAB）。请在右上角【模型登录】连接 Google Gemini 或 OpenAI（如 GPT-6.3 Astra / GPT-4o），即可直接识图读出完整 PDF 六线谱！"
        )

    user_prompt = (
        f"请逐小节完整识别这份 PDF 吉他六线谱：曲名《{title}》，歌手 {artist}，"
        f"参考 BPM={bpm}、调式={play_key}、Capo={capo if capo is not None else 0}、拍号={beats_per_measure}/4。"
        "请严格按照谱面上的和弦名称、每一拍的弦号(1-6)与品位数字(0-24)、拍弦(slap)/扫弦/击勾滑音输出完整 JSON。"
    )

    if provider == "google":
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
        raw_out, model_label = _call_gemini_pdf_direct(
            pdf_b64=pdf_b64,
            user_prompt=user_prompt,
            model=str(acct.get("model") or GOOGLE_DEFAULT_MODEL).strip(),
            api_key=str(acct.get("api_key") or "").strip(),
            bearer_token=str(acct.get("oauth_access_token") or "").strip() if acct.get("auth_mode") == "oauth" else "",
        )
    else:
        png_pages = _render_pdf_pages_to_png_b64(pdf_bytes, max_pages=8)
        if not png_pages:
            raise ValueError("无法将矢量 PDF 渲染为页面图片，建议切换为 Google Gemini 原生 PDF 识谱或改传 ASCII/JSON/MusicXML。")
        raw_out, model_label = _call_openai_pdf_images(
            png_b64_list=png_pages,
            user_prompt=user_prompt,
            base_url=str(acct.get("base_url") or "").strip(),
            model=str(acct.get("model") or "").strip(),
            api_key=str(acct.get("api_key") or "").strip(),
        )

    parsed = extract_json_object(raw_out)
    return hydrate_llm_json_to_song_spec(
        parsed,
        song_id=song_id,
        title=title,
        artist=artist,
        duration=duration,
        beats_per_measure=beats_per_measure,
        capo_override=capo,
        difficulty=difficulty,
        lyrics_text=lyrics_text,
        audio_url=audio_url,
        model_label=f"pdf_vision:{model_label}",
        elapsed_sec=time.perf_counter() - t0,
    )
