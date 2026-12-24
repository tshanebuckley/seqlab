"""Polite access to public web APIs, with a cache in the data folder.

The first time an answer is needed it is fetched from the service and saved in `data/api_cache/`; after that the saved copy is used and the
service is not asked again. Nothing is kept in the repository. Pass `live=True` to ask the service again and replace the saved copy.
Databases change, so numbers taken from these answers can differ a little from one download to the next.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LOCAL = Path(os.environ.get("SEQLAB_DATA", Path(__file__).resolve().parents[2] / "data")) / "api_cache"
AGENT = "seqlab-teaching-notebooks/1.0 (learning; one request at a time)"
RECORDS = {"pride_PXD000001": "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD000001", "metabolights_MTBLS79": "https://www.ebi.ac.uk/metabolights/ws/studies/MTBLS79"}
_last: dict[str, float] = {}


def full_url(url: str, params: dict | None = None) -> str:
    return url + ("?" + urllib.parse.urlencode(params, safe=",:[]+") if params else "")


def cache_name(url: str, params: dict | None = None) -> str:
    u = full_url(url, dict(sorted(params.items())) if params else None); host = urllib.parse.urlparse(u).netloc.replace(".", "_")
    return f"{host}_{hashlib.sha1(u.encode()).hexdigest()[:12]}.txt"


def cached(url: str, params: dict | None = None) -> Path | None:
    f = LOCAL / cache_name(url, params); return f if f.exists() else None


def _ask(url: str, params: dict | None, pause: float, headers: dict | None, limit: int | None = None) -> str:
    host = urllib.parse.urlparse(url).netloc
    time.sleep(max(0.0, _last.get(host, 0) + pause - time.time()))                 # never more than about two requests a second
    request = urllib.request.Request(full_url(url, params), headers={"User-Agent": AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=60) as r: return r.read(limit).decode("utf-8", "replace")
    finally:
        _last[host] = time.time()


def get(url: str, params: dict | None = None, live: bool = False, pause: float = 0.5, headers: dict | None = None) -> str:
    """Text of a GET request. Uses the copy in data/api_cache if there is one; otherwise asks the service once and saves the answer. live=True asks again."""
    hit = cached(url, params)
    if hit and not live: return hit.read_text(encoding="utf-8")
    try: text = _ask(url, params, pause, headers)
    except (urllib.error.URLError, OSError) as problem:
        raise LookupError(f"No saved answer for {full_url(url, params)}, and the service did not answer ({type(problem).__name__}: {str(problem)[:100]}).") from problem
    LOCAL.mkdir(parents=True, exist_ok=True); tmp = LOCAL / (cache_name(url, params) + ".part"); tmp.write_text(text, encoding="utf-8"); tmp.replace(LOCAL / cache_name(url, params))
    return text


def get_json(url: str, params: dict | None = None, live: bool = False, **kw):
    return json.loads(get(url, params, live, **kw))


def record(name: str, live: bool = False) -> dict:
    """An archive record (PRIDE project or MetaboLights study), reduced to a few plain fields."""
    raw = get_json(RECORDS[name], None, live, headers={"Accept": "application/json"})
    if name.startswith("pride"):
        return dict(accession=raw["accession"], title=raw["title"], organisms=[o["name"] for o in raw.get("organisms", [])], instruments=[i["name"] for i in raw.get("instruments", [])], publication_date=raw.get("publicationDate", ""))
    study = raw["isaInvestigation"]["studies"][0]
    return dict(accession=raw["isaInvestigation"]["identifier"], title=study["title"], release_year=str(study.get("publicReleaseDate", ""))[:4], assays=[dict(platform=a.get("technologyPlatform", "")) for a in study.get("assays", [])])


def requests_used() -> list[dict]:
    """Every request the course makes, as listed in api_requests.json: the list that `pixi run download` fetches in advance and `pixi run test-data` checks."""
    return json.loads((Path(__file__).parent / "api_requests.json").read_text(encoding="utf-8"))


def reachable(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    """Ask a service for the start of an answer, without saving it: 'ok', 'gone' (the service says the request no longer exists) or 'unreachable' (no answer from here)."""
    try: text = _ask(url, params, 0.5, headers, 2048)
    except urllib.error.HTTPError as e:
        return dict(state="gone" if e.code in (400, 404, 410) else "unreachable", reason=f"HTTP {e.code}")
    except (urllib.error.URLError, OSError) as e:
        return dict(state="unreachable", reason=f"{type(e).__name__}: {str(e)[:90]}")
    return dict(state="ok" if text.strip() else "gone", reason=f"{len(text)} characters read" if text.strip() else "empty answer")
