"""Polite access to public web APIs, with a cache.

Every answer used in the notebooks is saved in `api_cache/`, so they run with no network. Pass `live=True` to ask the
service itself; the answer is then saved in `data/api_cache/` and reused.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

SHIPPED = Path(__file__).parent / "api_cache"
LOCAL = Path(os.environ.get("SEQLAB_DATA", Path(__file__).resolve().parents[2] / "data")) / "api_cache"
AGENT = "seqlab-teaching-notebooks/1.0 (learning; one request at a time)"
_last: dict[str, float] = {}


def full_url(url: str, params: dict | None = None) -> str:
    return url + ("?" + urllib.parse.urlencode(params, safe=",:[]+") if params else "")


def cache_name(url: str, params: dict | None = None) -> str:
    u = full_url(url, dict(sorted(params.items())) if params else None); host = urllib.parse.urlparse(u).netloc.replace(".", "_")
    return f"{host}_{hashlib.sha1(u.encode()).hexdigest()[:12]}.txt"


def cached(url: str, params: dict | None = None) -> Path | None:
    for folder in (SHIPPED, LOCAL):
        if (folder / cache_name(url, params)).exists(): return folder / cache_name(url, params)
    return None


def get(url: str, params: dict | None = None, live: bool = False, pause: float = 0.5, headers: dict | None = None) -> str:
    """Text of a GET request. Reads the cache first; asks the service only with live=True."""
    hit = cached(url, params)
    if hit and not live: return hit.read_text(encoding="utf-8")
    if not live:
        raise LookupError(f"No saved answer for {full_url(url, params)}. Call again with live=True to ask the service.")
    host = urllib.parse.urlparse(url).netloc
    time.sleep(max(0.0, _last.get(host, 0) + pause - time.time()))                 # never more than about two requests a second
    request = urllib.request.Request(full_url(url, params), headers={"User-Agent": AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=60) as r: text = r.read().decode("utf-8", "replace")
    finally:
        _last[host] = time.time()
    LOCAL.mkdir(parents=True, exist_ok=True); (LOCAL / cache_name(url, params)).write_text(text, encoding="utf-8")
    return text


def get_json(url: str, params: dict | None = None, live: bool = False, **kw):
    return json.loads(get(url, params, live, **kw))


def save(url: str, params: dict | None, text: str) -> Path:
    """Store an answer in the shipped cache (used when the notebooks are built)."""
    SHIPPED.mkdir(exist_ok=True); f = SHIPPED / cache_name(url, params); f.write_text(text, encoding="utf-8"); return f


def record(name: str) -> dict:
    """A saved archive record (PRIDE, MetaboLights), kept in the shipped cache as record_<name>.json."""
    return json.loads((SHIPPED / f"record_{name}.json").read_text(encoding="utf-8"))
