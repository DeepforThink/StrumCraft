#!/usr/bin/env python3
"""StrumCraft SOTA Model Pre-Downloader & Cache Health Checker.

Usage:
    # 1. Inspect which models are already cached locally (no network required)
    .venv/bin/python scripts/download_models.py --check

    # 2. Download all public (non-gated) SOTA models (~2.5 GB total)
    .venv/bin/python scripts/download_models.py --standard

    # 3. Download FULL SOTA stack including gated MuScriptor-Large (~5.1 GB total)
    #    (First accept license at https://huggingface.co/MuScriptor/muscriptor-large
    #     and set HF_TOKEN=hf_... or run `hf auth login`)
    HF_TOKEN=hf_xxx .venv/bin/python scripts/download_models.py --full

    # Optional: Use a HuggingFace mirror (e.g. in mainland China):
    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/download_models.py --standard
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class ModelEntry:
    key: str
    repo_id: str
    role: str
    size_hint: str
    gated: bool = False
    macos_mlx_only: bool = False
    required_file: Optional[str] = None


MODELS: List[ModelEntry] = [
    ModelEntry(
        key="btc-chord",
        repo_id="puar-playground/btc-chord",
        role="170-class BTC Transformer chord recognition",
        size_hint="~30 MB",
    ),
    ModelEntry(
        key="open-fret",
        repo_id=os.environ.get("STRUMCRAFT_FRETTING_MODEL", "mylonasc/open-fret-tab").strip(),
        role="DadaGP T5 Fretting-Transformer (neural guitar fingering)",
        size_hint="~240 MB",
    ),
    ModelEntry(
        key="mert",
        repo_id=os.environ.get("STRUMCRAFT_MERT_MODEL", "m-a-p/MERT-v1-95M").strip(),
        role="MERT-v1-95M backbone (pairs with bundled technique probe)",
        size_hint="~380 MB",
    ),
    ModelEntry(
        key="local-llm",
        repo_id=os.environ.get("STRUMCRAFT_LOCAL_LLM", "mlx-community/Qwen2.5-3B-Instruct-4bit").strip(),
        role="Offline Apple Silicon MLX AI Critic & Copilot",
        size_hint="~1.8 GB",
        macos_mlx_only=True,
    ),
    ModelEntry(
        key="muscriptor-large",
        repo_id="MuScriptor/muscriptor-large",
        role="SOTA polyphonic guitar transcription (Gated — requires HF license + token)",
        size_hint="~2.6 GB",
        gated=True,
        required_file="model.safetensors",
    ),
]


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _is_cached(entry: ModelEntry) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--{entry.repo_id.replace('/', '--')}"
    snaps = repo_dir / "snapshots"
    if not snaps.exists():
        return False
    snap_dirs = [p for p in snaps.iterdir() if p.is_dir()]
    if not snap_dirs:
        return False
    if entry.required_file:
        return any((sd / entry.required_file).exists() for sd in snap_dirs)
    return True


def _print_status() -> None:
    is_mlx_host = _is_apple_silicon()
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print("=" * 72)
    print("  StrumCraft Model Cache Status")
    print(f"  Platform : {platform.system()} ({platform.machine()}) | MLX Host: {is_mlx_host}")
    print(f"  HF Hub   : {endpoint} | HF_TOKEN env set: {has_token}")
    print("=" * 72)
    for m in MODELS:
        cached = _is_cached(m)
        if m.macos_mlx_only and not is_mlx_host:
            status = "SKIP (macOS Apple Silicon only)"
        else:
            status = "READY (cached)" if cached else ("MISSING [Gated]" if m.gated else "MISSING")
        print(f"  [{status:20s}] {m.key:17s} {m.size_hint:8s} | {m.repo_id}")
        print(f"      -> {m.role}")
    print("-" * 72)
    print("  Note: BS-RoFormer (stem separation) & Beat This! (downbeats) auto-download")
    print("        automatically on first audio analysis run.")
    print("=" * 72)


def _download_selected(include_gated: bool, skip_mlx: bool, only_keys: Optional[List[str]]) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] huggingface-hub is not installed. Run: .venv/bin/pip install -e '.[ai-torch]'")
        return 1

    is_mlx_host = _is_apple_silicon()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    failures = 0

    for m in MODELS:
        if only_keys and m.key not in only_keys:
            continue
        if m.macos_mlx_only and (skip_mlx or not is_mlx_host):
            print(f"[SKIP] {m.key} ({m.repo_id}) — macOS Apple Silicon MLX only.")
            continue
        if m.gated and not include_gated and not only_keys:
            print(f"[SKIP] {m.key} ({m.repo_id}) — gated model (pass --full to download).")
            continue
        if _is_cached(m):
            print(f"[ OK ] {m.key} already cached ({m.repo_id}).")
            continue

        print(f"[DOWN] Downloading {m.key} ({m.repo_id}, {m.size_hint}) ...")
        try:
            snapshot_download(repo_id=m.repo_id, token=token)
            print(f"[DONE] {m.key} cached successfully.")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {m.key} ({m.repo_id}): {exc}")
            if m.gated:
                print(
                    "       -> This is a gated HuggingFace model. Please:\n"
                    f"          1. Accept the license at https://huggingface.co/{m.repo_id}\n"
                    "          2. Re-run with: HF_TOKEN=hf_your_token .venv/bin/python scripts/download_models.py --full"
                )
    return 0 if failures == 0 else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download & inspect StrumCraft SOTA models.")
    parser.add_argument("--check", action="store_true", help="Show local cache status only (offline).")
    parser.add_argument("--standard", action="store_true", help="Download all public (non-gated) SOTA models.")
    parser.add_argument("--full", action="store_true", help="Download full SOTA stack including gated MuScriptor-Large.")
    parser.add_argument("--skip-mlx", action="store_true", help="Skip macOS MLX local Qwen2.5-3B model.")
    parser.add_argument("--only", nargs="+", choices=[m.key for m in MODELS], help="Download specific model keys only.")
    args = parser.parse_args()

    if args.check or not (args.standard or args.full or args.only):
        _print_status()
        if not (args.standard or args.full or args.only):
            print("\nTip: Run with --standard (public models) or --full (includes gated MuScriptor-Large).")
        return 0

    rc = _download_selected(include_gated=args.full, skip_mlx=args.skip_mlx, only_keys=args.only)
    print()
    _print_status()
    return rc


if __name__ == "__main__":
    sys.exit(main())
