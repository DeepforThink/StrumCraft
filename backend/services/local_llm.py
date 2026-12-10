from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM_ID = os.environ.get(
    "STRUMCRAFT_LOCAL_LLM",
    "mlx-community/Qwen2.5-3B-Instruct-4bit",
).strip()

_LLM_LOCK = threading.Lock()
_LOADED_MODEL_ID: Optional[str] = None
_LOADED_MODEL: Any = None
_LOADED_TOKENIZER: Any = None
_LOAD_ERROR: Optional[str] = None


def _short_model_label(model_id: str) -> str:
    tail = model_id.split("/")[-1]
    tail = tail.replace("-Instruct-4bit", "").replace("-4bit", "")
    return f"本地 {tail}"


def is_mlx_lm_installed() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("mlx_lm") is not None
    except Exception:
        return False


def is_local_llm_cached(model_id: str = DEFAULT_LOCAL_LLM_ID) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.exists():
        return False
    for snap in snapshots.iterdir():
        if snap.is_dir() and any(snap.glob("*.safetensors")):
            return True
    return False


def get_local_llm_status(model_id: str = DEFAULT_LOCAL_LLM_ID) -> Dict[str, Any]:
    installed = is_mlx_lm_installed()
    cached = is_local_llm_cached(model_id)
    loaded = _LOADED_MODEL is not None and _LOADED_MODEL_ID == model_id
    return {
        "installed": installed,
        "cached": cached,
        "loaded": loaded,
        "model_id": model_id,
        "display_name": _short_model_label(model_id),
        "error": _LOAD_ERROR,
    }


def _ensure_loaded(model_id: str = DEFAULT_LOCAL_LLM_ID):
    global _LOADED_MODEL_ID, _LOADED_MODEL, _LOADED_TOKENIZER, _LOAD_ERROR
    if _LOADED_MODEL is not None and _LOADED_MODEL_ID == model_id:
        return _LOADED_MODEL, _LOADED_TOKENIZER

    from mlx_lm import load  # type: ignore

    load_target = model_id
    if is_local_llm_cached(model_id):
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            load_target = snapshot_download(model_id, local_files_only=True)
        except Exception:
            load_target = model_id

    logger.info("Loading local MLX LLM: %s", load_target)
    try:
        model, tokenizer = load(load_target)
        _LOADED_MODEL_ID = model_id
        _LOADED_MODEL = model
        _LOADED_TOKENIZER = tokenizer
        _LOAD_ERROR = None
        return model, tokenizer
    except Exception as exc:
        _LOAD_ERROR = str(exc)
        logger.warning("Failed to load local MLX LLM (%s): %s", model_id, exc)
        raise


def generate_local_chat(
    messages: Sequence[Dict[str, str]],
    model_id: str = DEFAULT_LOCAL_LLM_ID,
    max_tokens: int = 768,
    temperature: float = 0.3,
) -> Optional[str]:
    """Run local Apple-Silicon MLX chat completion (zero API key, zero cloud cost)."""
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("STRUMCRAFT_ALLOW_LOCAL_LLM_IN_TEST") != "1":
        return None
    if os.environ.get("STRUMCRAFT_DISABLE_LOCAL_LLM") == "1":
        return None
    if not is_mlx_lm_installed():
        return None

    try:
        from mlx_lm import generate  # type: ignore
        from mlx_lm.sample_utils import make_sampler  # type: ignore

        with _LLM_LOCK:
            model, tokenizer = _ensure_loaded(model_id)
            prompt = tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
            sampler = make_sampler(temp=float(temperature), top_p=0.9)
            text = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=int(max_tokens),
                sampler=sampler,
                verbose=False,
            )
            return str(text).strip()
    except Exception as exc:
        logger.warning("Local MLX LLM generation failed: %s", exc)
        return None
