from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

logger = logging.getLogger(__name__)

MERT_REPO_ID = os.environ.get("STRUMCRAFT_MERT_MODEL", "m-a-p/MERT-v1-95M").strip()
MERT_SR = 24000
MERT_FPS = 75.0  # 24000 / 320 stride

TECHNIQUE_CLASSES: Tuple[str, ...] = (
    "normal",
    "slap",
    "palm_mute",
    "slide",
    "hammer_pull",
    "harmonic",
)

PROBE_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "mert_guitar_technique_probe.pt"
)

_MERT_LOCK = threading.Lock()
_MERT_ENGINE: Optional["MERTTechniqueEngine"] = None
_MERT_FAILED = False


def is_mert_cached(repo_id: str = MERT_REPO_ID) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--{repo_id.replace('/', '--')}"
    snaps = repo_dir / "snapshots"
    if not snaps.exists():
        return False
    for sn in snaps.iterdir():
        if sn.is_dir() and (sn / "pytorch_model.bin").exists():
            return True
    return False


def build_probe_mlp(in_dim: int = 1536, hidden_dim: int = 192, num_classes: int = 6):
    import torch.nn as nn

    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim, num_classes),
    )


def pool_mert_window_descriptor(
    embeddings: np.ndarray,
    onset_sec: float,
    fps: float = MERT_FPS,
) -> np.ndarray:
    """Pool 75 Hz MERT embeddings around an onset into a 1536-dim [attack, sustain] descriptor:
      - attack window:  [t - 0.04s, t + 0.07s]  (captures transient snap / slap / pick attack)
      - sustain window: [t + 0.07s, t + 0.28s]  (captures decay damping / glide / harmonic ring)
    """
    T, D = embeddings.shape
    a0 = max(0, min(T - 1, int(round((onset_sec - 0.04) * fps))))
    a1 = max(a0 + 1, min(T, int(round((onset_sec + 0.07) * fps))))
    s0 = max(0, min(T - 1, int(round((onset_sec + 0.07) * fps))))
    s1 = max(s0 + 1, min(T, int(round((onset_sec + 0.28) * fps))))

    atk_vec = np.mean(embeddings[a0:a1], axis=0)
    sus_vec = np.mean(embeddings[s0:s1], axis=0)
    return np.concatenate([atk_vec, sus_vec], axis=0).astype(np.float32)


class MERTTechniqueEngine:
    """Frozen MERT-v1-95M Music Foundation Model + Trained Guitar Playing Technique Probe Head.

    Extracts 75 Hz 768-dim music representations on Apple Silicon MPS in ~20x realtime and
    classifies every guitar onset across 6 playing techniques:
      `normal | slap | palm_mute | slide | hammer_pull | harmonic`.
    """

    def __init__(
        self,
        repo_id: str = MERT_REPO_ID,
        probe_path: Path = PROBE_CHECKPOINT_PATH,
    ) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        local_dir = snapshot_download(
            repo_id,
            local_files_only=True,
            ignore_patterns=["*fairseq*"],
        )
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(local_dir, trust_remote_code=True)
        self.backbone = AutoModel.from_pretrained(local_dir, trust_remote_code=True)
        self.backbone.to(self.device).eval()

        self.probe = None
        self.classes: Tuple[str, ...] = TECHNIQUE_CLASSES
        if probe_path.exists():
            ckpt = torch.load(str(probe_path), map_location="cpu", weights_only=True)
            in_dim = int(ckpt.get("in_dim", 1536))
            hidden_dim = int(ckpt.get("hidden_dim", 192))
            classes = tuple(ckpt.get("classes", TECHNIQUE_CLASSES))
            probe = build_probe_mlp(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=len(classes))
            probe.load_state_dict(ckpt["state_dict"])
            probe.to(self.device).eval()
            self.probe = probe
            self.classes = classes
            logger.info("Loaded MERT-v1-95M + Guitar Technique Probe (%s) on %s", probe_path.name, self.device)
        else:
            logger.warning("MERT backbone loaded, but probe checkpoint missing at %s", probe_path)

    def extract_embeddings(
        self,
        audio_mono: np.ndarray,
        sr: int,
        chunk_sec: float = 10.0,
    ) -> np.ndarray:
        """Extract contiguous 75 Hz (T, 768) MERT-v1-95M embeddings over an arbitrary-length audio track."""
        import torch

        y = np.asarray(audio_mono, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != MERT_SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=MERT_SR).astype(np.float32)
        if len(y) < MERT_SR // 4:
            return np.zeros((1, 768), dtype=np.float32)

        chunk_len = int(chunk_sec * MERT_SR)
        pieces: List[np.ndarray] = []

        with torch.no_grad():
            pos = 0
            while pos < len(y):
                seg = y[pos : pos + chunk_len]
                if len(seg) < int(0.35 * MERT_SR):
                    seg = np.pad(seg, (0, int(0.35 * MERT_SR) - len(seg)))
                inputs = self.processor(seg, sampling_rate=MERT_SR, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.backbone(**inputs)
                emb = out.last_hidden_state[0].detach().cpu().numpy().astype(np.float32)
                pieces.append(emb)
                pos += chunk_len

        return np.concatenate(pieces, axis=0)

    def predict_onsets_from_embeddings(
        self,
        embeddings: np.ndarray,
        onset_times_sec: Sequence[float],
    ) -> List[Dict[str, float]]:
        """Classify a batch of onset timestamps using pre-extracted song MERT embeddings."""
        import torch

        if self.probe is None or len(onset_times_sec) == 0 or len(embeddings) == 0:
            return []

        feats = np.stack(
            [pool_mert_window_descriptor(embeddings, float(t)) for t in onset_times_sec],
            axis=0,
        )
        with torch.no_grad():
            x = torch.from_numpy(feats).to(self.device)
            logits = self.probe(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        out: List[Dict[str, float]] = []
        for row in probs:
            out.append({cls_name: float(row[i]) for i, cls_name in enumerate(self.classes)})
        return out

    def analyze_track_onsets(
        self,
        audio_mono: np.ndarray,
        sr: int,
        onset_times_sec: Sequence[float],
    ) -> List[Dict[str, float]]:
        if self.probe is None or len(onset_times_sec) == 0:
            return []
        emb = self.extract_embeddings(audio_mono, sr=sr)
        return self.predict_onsets_from_embeddings(emb, onset_times_sec)


def get_mert_technique_engine() -> Optional[MERTTechniqueEngine]:
    """Return cached MERT-v1-95M + Guitar Technique Probe singleton if cached & trained."""
    global _MERT_ENGINE, _MERT_FAILED
    if os.environ.get("STRUMCRAFT_DISABLE_MERT") == "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("STRUMCRAFT_ALLOW_MERT_IN_TEST") != "1":
        return None
    if _MERT_FAILED:
        return None
    if _MERT_ENGINE is not None:
        return _MERT_ENGINE
    if not is_mert_cached() or not PROBE_CHECKPOINT_PATH.exists():
        return None
    with _MERT_LOCK:
        if _MERT_ENGINE is not None:
            return _MERT_ENGINE
        try:
            _MERT_ENGINE = MERTTechniqueEngine()
            return _MERT_ENGINE
        except Exception as exc:
            _MERT_FAILED = True
            logger.warning("MERT guitar technique engine unavailable: %s", exc)
            return None
