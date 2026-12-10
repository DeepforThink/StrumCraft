from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Dict, List

from backend.services.http_utils import build_ssl_context as _ssl_context

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"


def search_lrclib(query: str, limit: int = 8, timeout: float = 8.0) -> List[Dict[str, Any]]:
    """Search the public open-source LRCLIB database for synced LRC / plain lyrics."""
    q = query.strip()
    if not q:
        return []

    url = f"{LRCLIB_SEARCH_URL}?{urllib.parse.urlencode({'q': q})}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "StrumCraft/0.1.0 (https://github.com/strumcraft/guitar-arranger)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        raw = resp.read().decode("utf-8")
        items = json.loads(raw)

    if not isinstance(items, list):
        return []

    results: List[Dict[str, Any]] = []
    for item in items:
        synced = (item.get("syncedLyrics") or "").strip()
        plain = (item.get("plainLyrics") or "").strip()
        if not synced and not plain:
            continue
        results.append(
            {
                "id": item.get("id"),
                "track_name": item.get("trackName") or item.get("name") or "",
                "artist_name": item.get("artistName") or "",
                "album_name": item.get("albumName") or "",
                "duration": item.get("duration") or 0,
                "has_synced": bool(synced),
                "synced_lyrics": synced,
                "plain_lyrics": plain,
            }
        )

    # Sort synced LRC entries first so the best-aligned candidates appear at the top
    results.sort(key=lambda r: (not r["has_synced"],))
    return results[:limit]
