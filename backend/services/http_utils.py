"""Shared HTTPS/TLS helpers (uses certifi bundle on macOS when available)."""

from __future__ import annotations

import ssl


def build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()
