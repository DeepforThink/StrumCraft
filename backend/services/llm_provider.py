"""Unified LLM Provider & Account Manager for StrumCraft.

Supports seamless switching & persistence across:
  1. Google Gemini (`provider="google"`):
     - Works with Google AI Studio API Key (`x-goog-api-key`) OR Google OAuth 2.0 Bearer token
       (`Authorization: Bearer ...`) against `generativelanguage.googleapis.com/v1beta`.
     - Optional real Google OAuth 2.0 login flow when `GOOGLE_OAUTH_CLIENT_ID` is set in env.
  2. OpenAI-Compatible Cloud / Self-Hosted APIs (`provider="openai_compat"`):
     - DeepSeek, OpenAI, OpenRouter, SiliconFlow, Moonshot, local Ollama/vLLM, etc.
  3. Free Offline Local Model (`provider="local"`):
     - Apple Silicon MLX `Qwen2.5-3B-Instruct-4bit` (`backend/services/local_llm.py`).

Credentials are persisted ONLY locally in `data/ai_account.json` (mode `0600`) and NEVER
returned in plaintext by read/status APIs.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.services.local_llm import (
    DEFAULT_LOCAL_LLM_ID,
    generate_local_chat,
    get_local_llm_status,
)

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
AI_ACCOUNT_PATH = _ROOT / "data" / "ai_account.json"

GOOGLE_DEFAULT_MODEL = "gemini-2.5-flash"
GOOGLE_RECOMMENDED_MODELS = [
    {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro", "desc": "深度乐理与全曲编曲审修（最强）"},
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "desc": "高速均衡 · 含 Google 免费额度"},
    {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash", "desc": "轻量极速对话与改谱"},
]

_OAUTH_STATES: Dict[str, float] = {}


from backend.services.http_utils import build_ssl_context as _ssl_context


def _mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "•" * len(s)
    return f"{s[:4]}••••{s[-4:]}"


def _default_account() -> Dict[str, Any]:
    # Auto-detect env API keys only as a soft default if no saved account file exists
    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if env_gemini:
        return {
            "provider": "google",
            "auth_mode": "api_key",
            "model": os.environ.get("GEMINI_MODEL", GOOGLE_DEFAULT_MODEL).strip() or GOOGLE_DEFAULT_MODEL,
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "api_key": env_gemini,
            "oauth_access_token": "",
            "account_label": "Google (环境变量)",
            "account_email": "",
        }
    return {
        "provider": "local",
        "auth_mode": "offline",
        "model": DEFAULT_LOCAL_LLM_ID,
        "base_url": "",
        "api_key": "",
        "oauth_access_token": "",
        "account_label": "本地离线模型",
        "account_email": "",
    }


def load_ai_account() -> Dict[str, Any]:
    if AI_ACCOUNT_PATH.exists():
        try:
            raw = json.loads(AI_ACCOUNT_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                base = _default_account()
                base.update(raw)
                return base
        except Exception as exc:
            logger.warning("Failed reading %s: %s", AI_ACCOUNT_PATH, exc)
    return _default_account()


def save_ai_account(payload: Dict[str, Any]) -> Dict[str, Any]:
    current = load_ai_account()
    provider = str(payload.get("provider") or current.get("provider") or "local").strip().lower()
    if provider not in {"google", "openai_compat", "local"}:
        provider = "local"

    next_cfg = dict(current)
    next_cfg["provider"] = provider

    if provider == "google":
        next_cfg["model"] = str(payload.get("model") or current.get("model") or GOOGLE_DEFAULT_MODEL).strip() or GOOGLE_DEFAULT_MODEL
        next_cfg["base_url"] = "https://generativelanguage.googleapis.com/v1beta"
        if "api_key" in payload:
            key_in = str(payload.get("api_key") or "").strip()
            # Preserve existing key if user left input blank while changing model only
            if key_in and "•" not in key_in:
                next_cfg["api_key"] = key_in
                next_cfg["auth_mode"] = "api_key"
        if "oauth_access_token" in payload:
            tok = str(payload.get("oauth_access_token") or "").strip()
            if tok:
                next_cfg["oauth_access_token"] = tok
                next_cfg["auth_mode"] = "oauth"
        if "account_email" in payload:
            next_cfg["account_email"] = str(payload.get("account_email") or "").strip()
        lbl = str(payload.get("account_label") or "").strip()
        next_cfg["account_label"] = lbl or next_cfg.get("account_email") or "Google Gemini"
    elif provider == "openai_compat":
        next_cfg["base_url"] = str(payload.get("base_url") or current.get("base_url") or "").strip().rstrip("/")
        next_cfg["model"] = str(payload.get("model") or current.get("model") or "").strip()
        if "api_key" in payload:
            key_in = str(payload.get("api_key") or "").strip()
            if key_in and "•" not in key_in:
                next_cfg["api_key"] = key_in
        next_cfg["auth_mode"] = "api_key"
        lbl = str(payload.get("account_label") or "").strip()
        next_cfg["account_label"] = lbl or next_cfg["model"] or "自定义 API"
    else:
        next_cfg["provider"] = "local"
        next_cfg["auth_mode"] = "offline"
        next_cfg["model"] = DEFAULT_LOCAL_LLM_ID
        next_cfg["account_label"] = "本地离线模型"

    AI_ACCOUNT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AI_ACCOUNT_PATH.write_text(json.dumps(next_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(AI_ACCOUNT_PATH, 0o600)
    except Exception:
        pass
    return get_public_ai_account()


def clear_ai_account() -> Dict[str, Any]:
    try:
        if AI_ACCOUNT_PATH.exists():
            AI_ACCOUNT_PATH.unlink()
    except Exception:
        pass
    return get_public_ai_account()


def is_google_oauth_configured() -> bool:
    return bool(
        os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
        and os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
    )


def build_google_oauth_url(redirect_uri: str) -> Optional[str]:
    client_id = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    if not client_id:
        return None
    state = secrets.token_urlsafe(24)
    _OAUTH_STATES[state] = time.time()
    # Clean expired states (> 15 min)
    now = time.time()
    for k in [k for k, ts in _OAUTH_STATES.items() if now - ts > 900]:
        _OAUTH_STATES.pop(k, None)

    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile https://www.googleapis.com/auth/generative-language.retriever",
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    return f"https://accounts.google.com/o/oauth2/v2/auth?{params}"


def exchange_google_oauth_code(code: str, state: str, redirect_uri: str) -> Dict[str, Any]:
    ts = _OAUTH_STATES.pop(state, None)
    if ts is None or (time.time() - ts) > 900:
        raise ValueError("Google 登录状态已过期，请重新发起授权。")

    client_id = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("服务端尚未配置 GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET。")

    body = urllib.parse.urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15, context=_ssl_context()) as resp:
        tok_data = json.loads(resp.read().decode("utf-8"))
    access_token = str(tok_data.get("access_token") or "").strip()
    if not access_token:
        raise ValueError("Google 授权未返回有效的 access_token。")

    email = ""
    name = ""
    try:
        u_req = urllib.request.Request(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            method="GET",
        )
        with urllib.request.urlopen(u_req, timeout=10, context=_ssl_context()) as u_resp:
            uinfo = json.loads(u_resp.read().decode("utf-8"))
            email = str(uinfo.get("email") or "").strip()
            name = str(uinfo.get("name") or "").strip()
    except Exception:
        pass

    return save_ai_account(
        {
            "provider": "google",
            "oauth_access_token": access_token,
            "account_email": email,
            "account_label": name or email or "Google 账号",
            "model": GOOGLE_DEFAULT_MODEL,
        }
    )


def get_public_ai_account() -> Dict[str, Any]:
    """Return safe, masked AI account status for the frontend UI."""
    cfg = load_ai_account()
    local_st = get_local_llm_status()
    provider = cfg.get("provider", "local")
    has_google_cred = bool(cfg.get("api_key") or cfg.get("oauth_access_token"))
    has_compat_cred = bool(cfg.get("base_url") and cfg.get("model"))

    if provider == "google" and has_google_cred:
        display_name = f"Google · {cfg.get('model') or GOOGLE_DEFAULT_MODEL}"
        connected = True
    elif provider == "openai_compat" and has_compat_cred:
        display_name = str(cfg.get("model") or "自定义 API")
        connected = True
    else:
        provider = "local"
        display_name = local_st.get("display_name") or "本地 Qwen2.5"
        connected = bool(local_st.get("installed") and local_st.get("cached"))

    return {
        "provider": provider,
        "auth_mode": cfg.get("auth_mode", "offline"),
        "model": cfg.get("model", ""),
        "base_url": cfg.get("base_url", ""),
        "account_label": cfg.get("account_label", ""),
        "account_email": cfg.get("account_email", ""),
        "has_credentials": bool(has_google_cred if provider == "google" else (has_compat_cred if provider == "openai_compat" else connected)),
        "masked_key": _mask_secret(cfg.get("api_key", "")),
        "connected": connected,
        "display_name": display_name,
        "oauth_configured": is_google_oauth_configured(),
        "google_models": GOOGLE_RECOMMENDED_MODELS,
        "local": local_st,
    }


def _call_google_gemini(
    messages: Sequence[Dict[str, str]],
    model: str,
    api_key: str = "",
    bearer_token: str = "",
    max_tokens: int = 1024,
    temperature: float = 0.25,
    timeout: int = 35,
) -> Tuple[str, str]:
    """Call Google Gemini REST API (`generateContent`) via API Key or Google OAuth Bearer token."""
    clean_model = (model or GOOGLE_DEFAULT_MODEL).strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/") :]

    sys_parts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "user").strip().lower()
        text = str(m.get("content") or "")
        if not text:
            continue
        if role == "system":
            sys_parts.append(text)
        else:
            g_role = "model" if role == "assistant" else "user"
            contents.append({"role": g_role, "parts": [{"text": text}]})

    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Hello"}]}]

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        },
    }
    if sys_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(clean_model)}:generateContent"
    headers = {"Content-Type": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    elif api_key:
        headers["x-goog-api-key"] = api_key
    else:
        raise ValueError("未提供 Google Gemini API Key 或 Google 登录凭据")

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"Google Gemini HTTP {he.code}: {err_body}") from he

    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Google Gemini 未返回候选回复")
    parts = ((cands[0].get("content") or {}).get("parts")) or []
    text_out = "".join(str(p.get("text") or "") for p in parts).strip()
    return text_out, f"Google · {clean_model}"


def _call_openai_compat(
    messages: Sequence[Dict[str, str]],
    base_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    temperature: float = 0.25,
    timeout: int = 35,
) -> Tuple[str, str]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": list(messages),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"API HTTP {he.code}: {err_body}") from he

    content = str(data["choices"][0]["message"]["content"]).strip()
    return content, model


def chat_complete(
    messages: Sequence[Dict[str, str]],
    llm_config: Optional[Dict[str, str]] = None,
    max_tokens: int = 1024,
    temperature: float = 0.25,
    allow_local_fallback: bool = True,
) -> Tuple[Optional[str], str]:
    """Unified chat completion across Google Gemini, OpenAI-compat APIs, and local MLX.

    Priority:
      1. Explicit per-request `llm_config` override (if provided with credentials/model)
      2. Persisted user AI account (`data/ai_account.json` -> Google Gemini or OpenAI-compat)
      3. Free offline local Apple Silicon MLX model (`Qwen2.5-3B-Instruct-4bit`)
    """
    # Prevent accidental outbound network calls inside pytest unless explicitly allowed
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))

    # 1. Resolve effective config
    eff: Dict[str, Any] = load_ai_account()
    if llm_config and isinstance(llm_config, dict):
        ov_prov = str(llm_config.get("provider") or "").strip().lower()
        ov_url = str(llm_config.get("base_url") or "").strip()
        ov_model = str(llm_config.get("model") or "").strip()
        ov_key = str(llm_config.get("api_key") or "").strip()
        if ov_prov == "google" and (ov_key or eff.get("api_key") or eff.get("oauth_access_token")):
            eff["provider"] = "google"
            if ov_model:
                eff["model"] = ov_model
            if ov_key and "•" not in ov_key:
                eff["api_key"] = ov_key
        elif ov_url and ov_model:
            eff["provider"] = "openai_compat"
            eff["base_url"] = ov_url
            eff["model"] = ov_model
            if ov_key and "•" not in ov_key:
                eff["api_key"] = ov_key

    provider = str(eff.get("provider") or "local").lower()

    # 2. Try Google Gemini
    if provider == "google" and not in_pytest:
        api_key = str(eff.get("api_key") or "").strip()
        bearer = str(eff.get("oauth_access_token") or "").strip()
        model = str(eff.get("model") or GOOGLE_DEFAULT_MODEL).strip()
        if api_key or bearer:
            try:
                return _call_google_gemini(
                    messages=messages,
                    model=model,
                    api_key=api_key,
                    bearer_token=bearer if eff.get("auth_mode") == "oauth" else "",
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                logger.warning("Google Gemini call failed (%s), falling back if allowed", exc)

    # 3. Try OpenAI-compatible external API
    if provider == "openai_compat" and not in_pytest:
        base_url = str(eff.get("base_url") or "").strip()
        model = str(eff.get("model") or "").strip()
        api_key = str(eff.get("api_key") or "").strip()
        if base_url and model:
            try:
                return _call_openai_compat(
                    messages=messages,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                logger.warning("OpenAI-compat call failed (%s), falling back if allowed", exc)

    # 4. Local offline MLX fallback
    if allow_local_fallback:
        text = generate_local_chat(messages=messages, max_tokens=max_tokens, temperature=temperature)
        if text:
            st = get_local_llm_status()
            return text, str(st.get("display_name") or "本地 Qwen2.5")

    return None, "内置规则引擎"


def test_ai_connection(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run a live, lightweight handshake test against the requested (or saved) AI provider."""
    cfg = load_ai_account()
    if payload:
        merged = dict(cfg)
        for k in ("provider", "model", "base_url", "api_key", "oauth_access_token", "auth_mode"):
            v = payload.get(k)
            if v is not None:
                vs = str(v).strip()
                if k == "api_key" and ("•" in vs or not vs):
                    continue
                merged[k] = vs
        cfg = merged

    provider = str(cfg.get("provider") or "local").lower()
    t0 = time.perf_counter()
    probe_msgs = [
        {"role": "system", "content": "你是吉他编曲助手，请用不超过12个字回复OK确认连通。"},
        {"role": "user", "content": "测试连接"},
    ]

    try:
        if provider == "google":
            api_key = str(cfg.get("api_key") or "").strip()
            bearer = str(cfg.get("oauth_access_token") or "").strip()
            model = str(cfg.get("model") or GOOGLE_DEFAULT_MODEL).strip()
            reply, lbl = _call_google_gemini(
                probe_msgs,
                model=model,
                api_key=api_key,
                bearer_token=bearer if cfg.get("auth_mode") == "oauth" else "",
                max_tokens=32,
                temperature=0.0,
                timeout=15,
            )
            return {
                "ok": True,
                "provider": "google",
                "model_label": lbl,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "reply_preview": reply[:60],
            }
        if provider == "openai_compat":
            base_url = str(cfg.get("base_url") or "").strip()
            model = str(cfg.get("model") or "").strip()
            api_key = str(cfg.get("api_key") or "").strip()
            if not base_url or not model:
                raise ValueError("请填写完整的 API Base URL 和 Model 名称")
            reply, lbl = _call_openai_compat(
                probe_msgs,
                base_url=base_url,
                model=model,
                api_key=api_key,
                max_tokens=32,
                temperature=0.0,
                timeout=15,
            )
            return {
                "ok": True,
                "provider": "openai_compat",
                "model_label": lbl,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "reply_preview": reply[:60],
            }
        # Local MLX check
        st = get_local_llm_status()
        if not (st.get("installed") and st.get("cached")):
            return {
                "ok": False,
                "provider": "local",
                "error": "本地 MLX 模型尚未缓存，建议直接连接 Google Gemini 或外部 API。",
            }
        return {
            "ok": True,
            "provider": "local",
            "model_label": st.get("display_name") or "本地 Qwen2.5",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "reply_preview": "本地离线模型已就绪",
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": provider,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "error": str(exc),
        }
