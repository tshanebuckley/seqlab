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
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 18):
                fh.write(chunk)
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


if __name__ == "__main__":
    main()
