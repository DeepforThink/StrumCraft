<div align="center">

<img src="docs/logo.svg" width="76" height="76" alt="StrumCraft Logo" />

# StrumCraft

**Open-Source, Local-First AI Guitar Transcription, Arrangement & Interactive TAB Studio**

*Built natively for Apple Silicon (M1–M5) · Playability-First Guitar TABs · BYOM LLM Critic*

[English](README.md) · [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20PyTorch-black.svg)](#quick-start)

</div>

---

## Live Demos

### 1. Interactive Studio Playback, Live Rosewood Fretboard & Theme Switch
![StrumCraft Studio Playback & Theme Demo](docs/demo_studio_playback.gif)

*HD Video: [Watch / Download `demo_studio_playback.mp4` (1280×860 H.264)](docs/demo_studio_playback.mp4)*

### 2. Style Boundaries (16th-Note Strumming), BYOM AI Copilot & Guitar Theory Academy
![StrumCraft AI Copilot & Guitar Theory Academy Demo](docs/demo_ai_and_academy.gif)

*HD Video: [Watch / Download `demo_ai_and_academy.mp4` (1280×860 H.264)](docs/demo_ai_and_academy.mp4)*

---

## Why StrumCraft?

Most AI music transcribers stop at raw MIDI notes — leaving guitarists with unplayable 10-fret stretches, inconsistent repeating verses, stray single-note plucks injected into pure strumming songs, and choppy sustain.

**StrumCraft** focuses on **playability-oriented guitar arrangement**:

1. **Dual-Engine: Faithful Guitar Transcription + Non-Guitar Song Arrangement**
   - *Guitar-driven recordings*: Stereo lead-guitar rescue + polyphonic transcription (`MuScriptor-Large`) + CQT pitch verification + guitar technique detection (`MERT` probe).
   - *Piano / synth / full-band pop songs*: Automatic section segmentation, global Capo (`0–7`) ergonomic optimization, and cohesive verse-arpeggio / chorus-strumming arrangement.
2. **Strict Style-Boundary Guardrails (`StyleBoundaryPolicy`)**
   - Pure strumming songs stay clean unified strumming (preserving 16th-note up-strums, blocking stray single-note pluck injections).
   - Fingerstyle / arpeggio songs enforce simultaneous `<= 4`-fret hand spans while preserving expressive high-register single melody licks and natural polyphonic `let ring` sustain.
3. **Audio-Verified Repeating-Motif Consensus**
   - Automatically discovers 4-bar / 8-bar repeating cycles across the whole song and computes per-bar CQT audio similarity on `guitar.wav`.
   - Repeats that are audibly the same riff are unified via multi-occurrence consensus voting — eliminating single-bar vocal bleed while guaranteeing human-consistent TABs.
4. **Local-First & Bring-Your-Own-Model (BYOM) Audio-Native Engine + AI Copilot**
   - Runs locally on Apple Silicon with zero monthly subscription fees (`mlx-audio-separator` + `mlx-lm` offline critic).
   - Connect your own **OpenAI (`gpt-6.3-astra` / `gpt-4o-audio-preview`)** or **Google Gemini (`gemini-2.5-pro` / `flash`)** API key directly in the studio for **Pure Audio-Native LLM Direct Transcription** (zero heuristic rule overrides: faithfully restores original guitar parts, or arranges emotionally driven fingerpicking/strumming from chords for non-guitar songs) + whole-song review & natural-language editing with undo.
   - **External TAB Importer (`/api/import-tab`)**: Paste or drop **PDF guitar sheets** (text PDF offline + graphical/vector PDF via Gemini/GPT-6.3 Astra vision), standard 6-line ASCII TAB, LLM JSON, or MusicXML directly into the live glowing fretboard studio, and export standalone vector `.pdf` / `.mid` / `.musicxml`.
5. **All-in-One Practice & Learning Workbench**
   - Editorial SVG TAB + chord diagrams + beat-aligned lyrics/Jianpu + live animated rosewood fretboard + Karplus-Strong acoustic guitar synthesizer (stem mixing, tempo scaling `0.5×–1.25×`, A–B section looping, count-in).
   - Switchable **Dark Rosewood Studio** / **Warm Ivory Paper** themes, built-in Guitar Theory Academy, and **PDF / MIDI / MusicXML / JSON** export.

---

## How StrumCraft Compares

| Dimension | Commercial Cloud Transcribers *(Songscription / Klangio)* | Backing Track Apps *(Chordify / Moises)* | Notation Players *(Guitar Pro / Soundslice)* | Raw Open-Source Models *(Basic Pitch / MuScriptor)* | **StrumCraft** |
|---|---|---|---|---|---|
| **End-to-End Scope** | Cloud audio → TAB | Chords + stems only | Manual authoring / playback | Raw MIDI notes only | **Transcribe + Arrange + Interactive Edit + Theory Hub** |
| **Guitar Playability** | Detailed, but frequent stretches & repeat drift | Chord boxes only | Human-authored | Unplayable fret jumps, no groove/sustain | **Style boundaries, ≤4-fret pinch span, audio motif consensus, `let ring` physics** |
| **AI Score Refinement** | Closed paid cloud AI | None | None | None | **BYOM (Gemini / OpenAI / DeepSeek / local MLX) + Undo** |
| **Privacy & Cost** | Monthly subscription, cloud upload | Freemium / paid | Paid license / sub | Free, no UI | **MIT Open Source · Local-First · Zero Subscription** |

---

## Quick Start

### One-Click Launch (macOS / Linux)

```bash
git clone https://github.com/DeepforThink/StrumCraft.git
cd StrumCraft
./start.sh
```

On first run, `./start.sh` creates `.venv`, auto-detects Apple Silicon (`arm64`) vs. generic PyTorch, installs dependencies, starts FastAPI at `http://127.0.0.1:8765`, and opens your browser automatically.

> Tip: To skip heavy AI packages and try the fast lightweight core + built-in demo song first:
> ```bash
> INSTALL_AI=none ./start.sh
> ```

### Manual Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Apple Silicon (macOS M1–M5) full local stack:
.venv/bin/pip install -e ".[ai-torch,ai-mlx]"

# Linux / Windows PyTorch stack:
# .venv/bin/pip install -e ".[ai-torch]"

.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` and click **示例曲谱 (Demo)** to test the complete workflow immediately, or upload any `MP3 / WAV / M4A / FLAC` track.

### Full SOTA Model Reproduction (`scripts/download_models.py`)

To avoid blocking startup on slow networks, heavy neural weights (`MuScriptor-Large`, `Fretting-Transformer`, `MERT-v1-95M`, `Qwen2.5-3B-4bit`) load from your local HuggingFace cache and gracefully fall back if not yet cached. To reproduce **full SOTA transcription quality**, run the bundled pre-downloader once:

```bash
# 1. Check which SOTA models are already cached
.venv/bin/python scripts/download_models.py --check

# 2. Download all public SOTA models (~2.5 GB: BTC-Chord, Fretting-Transformer, MERT-95M, local Qwen2.5 MLX)
.venv/bin/python scripts/download_models.py --standard

# 3. Download FULL SOTA stack including gated MuScriptor-Large (~5.1 GB total)
#    Step A: Accept the model license at https://huggingface.co/MuScriptor/muscriptor-large
#    Step B: Pass your HuggingFace token (or run `hf auth login` first)
HF_TOKEN=hf_your_token .venv/bin/python scripts/download_models.py --full
```

> **Network & Platform Notes**:
> - **HuggingFace Mirror**: Set `HF_ENDPOINT=https://hf-mirror.com` before the command above if direct access to `huggingface.co` is slow.
> - **macOS Apple Silicon (M1–M5, 16 GB+ recommended)**: Full native stack (uses macOS `afconvert`, `mlx-audio-separator` BS-RoFormer, `mlx-lm`, and ScreenCaptureKit capture).
> - **Linux / Windows**: Install system `ffmpeg` for MP3/M4A decoding; PyTorch neural models (`Beat This!`, `BTC-Chord`, `MuScriptor`, `Fretting-Transformer`, `MERT`) work out of the box, and you can connect Google Gemini / OpenAI / DeepSeek via the topbar **模型登录** modal instead of local MLX.

---

## Architecture

```text
guitar-arranger/
├── start.sh                       # One-click environment setup & launcher
├── pyproject.toml                 # Layered dependency groups (core / ai-torch / ai-mlx / dev)
├── backend/
│   ├── main.py                    # FastAPI entrypoint, static mounts & health check
│   ├── state.py                   # Workspace paths, song cache & persistence
│   ├── schema.py                  # Pydantic SongSpec data contract
│   ├── pipeline.py                # End-to-end audio analysis -> arrangement pipeline
│   ├── routes/                    # Modular FastAPI routers (songs / ai / capture)
│   ├── audio/                     # Stem separation, Beat This!, chords, MuScriptor, stereo rescue, MERT, lyrics
│   ├── arranger/                  # Capo, fretting DP/neural, style boundaries, motif consensus, sustain physics, critic
│   ├── exporters/                 # Standard MIDI (.mid) & MusicXML (.musicxml)
│   └── services/                  # AI copilot, multi-provider LLM/OAuth, local MLX LLM, macOS capture
├── frontend/                      # Zero-build ES Modules workbench (SVG TAB, fretboard, WebAudio synth, themes)
├── native/                        # macOS ScreenCaptureKit desktop audio capture helper
├── scripts/                       # Synthetic demo song generator & offline MERT probe trainer
└── tests/                         # Unit & API integration test suite (35 tests)
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```

---

## Copyright & Responsible Use

This repository contains **no copyrighted audio recordings or third-party commercial tabs** (only a synthetic demo generator in `scripts/generate_demo_song.py`). Users are responsible for complying with applicable copyright laws for any personal audio files analyzed locally.

## License

Released under the [MIT License](LICENSE).
