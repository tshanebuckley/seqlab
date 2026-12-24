"""Download and cache the small public datasets used by the notebooks.

Every file is pinned to an exact upstream commit and checked against a SHA-256
checksum, so you get byte-for-byte the data the notebooks were tested with.

    from seqlab import data
    path = data.fetch("airway_counts")

or from a terminal:  pixi run download
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
REPO = HERE.parents[1]
DATA_DIR = Path(os.environ.get("SEQLAB_DATA", REPO / "data"))

GEO_APEX = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116008/suppl/"
    "GSE116008_APEX_seq_counts_all_data_polyA_hek293t.txt.gz"
)


def registry() -> pd.DataFrame:
    """The table of datasets, indexed by short name."""
    return pd.read_csv(HERE / "datasets.csv").set_index("name")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, path: Path, sha256: str | None = None, timeout: int = 60) -> Path:
    """Stream `url` to `path`. The final name appears only once the file is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 18):
                    fh.write(chunk)
    except BaseException:
        tmp.unlink(missing_ok=True)                       # a cut download leaves nothing that could be mistaken for the file
        raise
    if sha256 and _sha256(tmp) != sha256:
        tmp.unlink()
        raise OSError(f"Checksum mismatch for {url}; the download was discarded. Try again.")
    tmp.replace(path)
    return path


def fetch(name: str) -> Path:
    """Return the local path of a dataset, downloading it the first time."""
    row = registry().loc[name]
    path = DATA_DIR / row.file
    if not path.exists():
        print(f"downloading {name} ({row.mb:.1f} MB) from {row.source}")
        try: download(row.url, path, row.sha256)
        except (OSError, requests.RequestException) as first:
            if not mirror(): raise
            print(f"  the source failed ({type(first).__name__}); trying the mirror {mirror()}")
            _from_mirror(row.file, path, row.sha256)
    return path


def mirror() -> str:
    """A second place to look for the files: a folder or a web address, set in the environment variable SEQLAB_MIRROR. Empty if none."""
    return os.environ.get("SEQLAB_MIRROR", "").rstrip("/")


def _from_mirror(file: str, path: Path, sha256: str) -> Path:
    """Fetch one file from the mirror. The checksum is the same one the source has to pass, so a mirror cannot change the data."""
    if mirror().startswith(("http://", "https://")): return download(f"{mirror()}/{file}", path, sha256)
    source = Path(mirror()).expanduser() / file
    if not source.exists(): raise OSError(f"{file} is not in the mirror folder {mirror()}")
    if _sha256(source) != sha256: raise OSError(f"Checksum mismatch for {source}; the mirror's copy was not used.")
    import shutil
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".part"); shutil.copyfile(source, tmp); tmp.replace(path); return path


def reachable(name: str, timeout: int = 30) -> dict:
    """Ask the source for the first kilobyte of a dataset, without saving anything. Returns `state` and a `reason`:
    'ok' (the file is there and has the expected size), 'gone' (the source says it does not exist), 'changed' (it exists with another size),
    or 'unreachable' (no answer from here: offline, a blocked host, or the server is down; this says nothing about the file)."""
    row = registry().loc[name]
    try:
        with requests.get(row.url, headers={"Range": "bytes=0-1023", "Accept-Encoding": "identity"}, stream=True, timeout=timeout) as r:
            code = r.status_code; total = r.headers.get("Content-Range", "").rpartition("/")[2] or (r.headers.get("Content-Length", "") if code == 200 else "")
    except requests.RequestException as e:
        return dict(name=name, state="unreachable", reason=f"{type(e).__name__}: {str(e)[:90]}")
    if code in (404, 410): return dict(name=name, state="gone", reason=f"HTTP {code} from {row.url}")
    if code not in (200, 206): return dict(name=name, state="unreachable", reason=f"HTTP {code}")
    if total.isdigit() and abs(int(total) / 1e6 - row.mb) > 0.011: return dict(name=name, state="changed", reason=f"{int(total) / 1e6:.2f} MB at the source, {row.mb:.2f} MB expected")
    return dict(name=name, state="ok", reason=f"{row.mb:.2f} MB")


def out_of_reach(text: str) -> list[str]:
    """The datasets named in a notebook's source (in quotes) that are neither in the data folder nor answering at their source from this machine.
    The tools that run every notebook skip a notebook with such a dataset and say so, instead of reporting a failure that is the network's."""
    reg = registry(); named = [n for n in reg.index if f'"{n}"' in text and not (DATA_DIR / reg.loc[n].file).exists()]
    return [n for n in named if reachable(n, 15)["state"] == "unreachable"]


def fetch_many(*names: str) -> dict[str, Path]:
    return {n: fetch(n) for n in names}


def describe(*names: str) -> pd.DataFrame:
    """A small provenance table to show at the top of a notebook."""
    d = registry().loc[list(names)].reset_index()
    d["cached"] = [(DATA_DIR / f).exists() for f in d.file]
    return d[["name", "description", "mb", "source", "cached"]]


def main() -> None:
    names = sys.argv[1:] or list(registry().index)
    for i, n in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {n}: {fetch(n)}")
    if not sys.argv[1:]:
        from . import api
        for i, r in enumerate(api.requests_used(), 1):
            api.get(r["url"], r["params"] or None, headers=r.get("headers")); print(f"[answer {i}/{len(api.requests_used())}] {api.full_url(r['url'], r['params'] or None)[:100]}")


if __name__ == "__main__":
    main()
