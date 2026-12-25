"""Where data lives and where it comes from: nothing in the repository, nothing fetched twice, and every source still there."""
import subprocess
from pathlib import Path

import pytest

from seqlab import data

REPO = Path(__file__).resolve().parents[1]
DATA_ENDINGS = (".h5ad", ".h5", ".bam", ".bai", ".gz", ".bz2", ".zip", ".mzML", ".npz", ".npy", ".cool", ".pgen", ".pvar", ".psam", ".fa", ".fasta", ".fastq", ".vcf", ".loom", ".parquet", ".rds", ".pkl")


def _tracked():
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    if out.returncode != 0: pytest.skip("not a git checkout")
    return out.stdout.split("\n")[:-1]


def test_the_data_folder_holds_only_its_placeholder_in_git():
    tracked = _tracked(); assert [f for f in tracked if f.startswith("data/")] == ["data/.gitkeep"]
    rules = (REPO / ".gitignore").read_text().split(); assert "data/*" in rules and "!data/.gitkeep" in rules and rules.index("data/*") < rules.index("!data/.gitkeep")
    probe = REPO / "data" / "_probe_for_the_test.bin"; probe.write_bytes(b"x")
    try: assert subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=REPO).returncode == 0          # anything put there is ignored
    finally: probe.unlink()
    assert subprocess.run(["git", "check-ignore", "-q", "data/.gitkeep"], cwd=REPO).returncode == 1


def test_no_dataset_is_committed_anywhere():
    tracked = _tracked(); files = set(data.registry().file.map(lambda f: Path(f).name))
    assert not [f for f in tracked if Path(f).name in files], "a registered dataset is in git"
    assert not [f for f in tracked if f.endswith(DATA_ENDINGS)], "a data file is in git"
    assert not [f for f in tracked if (REPO / f).exists() and (REPO / f).stat().st_size > 1_000_000], "a file over 1 MB is in git"


def test_every_dataset_lands_in_the_data_folder_with_a_checksum():
    reg = data.registry(); assert reg.index.is_unique and reg.file.is_unique
    assert all(len(s) == 64 for s in reg.sha256) and all(u.startswith("https://") for u in reg.url)
    assert not any(Path(f).is_absolute() or ".." in Path(f).parts for f in reg.file)                           # nothing can be written outside the data folder


def test_a_file_that_is_already_there_is_not_fetched_again(tmp_path, monkeypatch):
    name = "na12878_bed"; row = data.registry().loc[name]; (tmp_path / row.file).parent.mkdir(parents=True, exist_ok=True); (tmp_path / row.file).write_bytes(b"already here")
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    def refuse(*a, **k): raise AssertionError("fetch tried to download a file that exists")
    monkeypatch.setattr(data, "download", refuse); monkeypatch.setattr(data.requests, "get", refuse)
    assert data.fetch(name) == tmp_path / row.file and data.fetch(name).read_bytes() == b"already here"
    (tmp_path / row.file).unlink()
    with pytest.raises(AssertionError): data.fetch(name)                                                       # and one that is missing is


def test_an_interrupted_download_leaves_no_file_behind(tmp_path, monkeypatch):
    class Cut:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, n): yield b"half"; raise OSError("connection lost")
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Cut())
    with pytest.raises(OSError): data.download("https://example.org/x", tmp_path / "x.bin", "0" * 64)
    assert not (tmp_path / "x.bin").exists() and not (tmp_path / "x.bin.part").exists()


@pytest.mark.network
@pytest.mark.parametrize("name", list(data.registry().index))
def test_the_source_of_each_dataset_is_still_there(name):
    """Fails when a source says the file is gone or has changed size: time to find a new source or a new dataset. Skipped when this machine gets no answer at all."""
    r = data.reachable(name)
    if r["state"] == "unreachable": pytest.skip(f"{name}: no answer from this machine ({r['reason']})")
    assert r["state"] == "ok", f"{name}: {r['state']} ({r['reason']}). Source: {data.registry().loc[name].url}"


def test_notebook_20_claims_on_the_real_raw_matrix():
    """Needs the 130 MB raw 10x matrix: skipped where it is neither in the data folder nor downloadable. The expected values were computed on the real file."""
    import numpy as np
    from seqlab.projects import p20
    if data.out_of_reach('"tenx_pbmc1k_raw" "tenx_pbmc1k_filtered"'): pytest.skip("the 10x file server does not answer from this machine")
    real = p20.load_raw_droplets(); total, called, counts, everything = real["total"], real["called"], real["counts"], real["all_totals"]
    assert real["n_barcodes"] == 6794880 and len(everything) == 234600 and called.sum() == 1222 and total[called].min() == 503
    assert 150 < len(everything) / called.sum() < 250 and abs(everything[everything <= 100].sum() / everything.sum() - 0.089) < 0.002
    cuts = [round(p20.split_threshold(everything[everything >= f])) for f in (1, 10, 50, 100)]; assert cuts == [2, 258, 1084, 1673] and (everything > 2).sum() == 105520
    mito = np.char.startswith(real["genes"].astype(str), "MT-"); r = np.random.default_rng(0); low = np.flatnonzero(total <= 100); half = r.random(len(low)) < 0.5
    soup = np.asarray(counts[low[half]].sum(0)).ravel().astype(float); soup /= soup.sum(); held = low[~half]
    def rejected(lo, hi):
        m = held[(total[held] >= lo) & (total[held] <= hi)][:3000]; d = np.asarray(counts[m].todense(), float); p = p20.ambient_test(d, soup); return (p < 0.05).mean(), np.median((d[:, mito].sum(1) / d.sum(1))[p < 0.05])
    small, large = rejected(5, 10), rejected(51, 100); assert small[0] < 0.07 and large[0] > 0.75 and large[1] > 0.8 and abs(soup[mito].sum() - 0.096) < 0.01
    between = (total > 100) & ~called; d = np.asarray(counts[between].todense(), float); assert between.sum() == 143 and np.median(d[:, mito].sum(1) / d.sum(1)) > 0.8


def test_web_answers_are_fetched_once_into_the_data_folder_and_none_is_in_the_repository(tmp_path, monkeypatch):
    from seqlab import api
    assert not [f for f in _tracked() if "api_cache" in f] and not (REPO / "src" / "seqlab" / "api_cache").exists()
    assert REPO / "data" in api.LOCAL.parents or "SEQLAB_DATA" in __import__("os").environ
    monkeypatch.setattr(api, "LOCAL", tmp_path / "api_cache"); asked = []
    def answer(url, params, pause, headers, limit=None): asked.append(url); return "first answer" if len(asked) == 1 else "second answer"
    monkeypatch.setattr(api, "_ask", answer)
    assert api.get("https://example.org/x", dict(a=1)) == "first answer" and api.get("https://example.org/x", dict(a=1)) == "first answer" and len(asked) == 1     # not asked again
    assert [f.name for f in (tmp_path / "api_cache").iterdir()] == [api.cache_name("https://example.org/x", dict(a=1))]
    assert api.get("https://example.org/x", dict(a=1), live=True) == "second answer" and api.get("https://example.org/x", dict(a=1)) == "second answer"               # live=True replaces the copy
    def down(*a, **k): raise OSError("no network")
    monkeypatch.setattr(api, "_ask", down)
    assert api.get("https://example.org/x", dict(a=1)) == "second answer"                                                                                           # a saved answer needs no network
    with pytest.raises(LookupError, match="did not answer"): api.get("https://example.org/never-seen")
    assert len(list((tmp_path / "api_cache").iterdir())) == 1                                                                                                       # a failed request saves nothing


def _requests():
    from seqlab import api
    return api.requests_used()


@pytest.mark.network
@pytest.mark.parametrize("request_", _requests(), ids=lambda r: r["url"].split("/")[2] + ":" + str(sorted(r["params"].items()))[:40])
def test_each_web_request_of_the_course_still_answers(request_):
    """Fails when a service says the request no longer exists; skipped when this machine gets no answer at all."""
    from seqlab import api
    r = api.reachable(request_["url"], request_["params"] or None, request_.get("headers"))
    if r["state"] == "unreachable": pytest.skip(f"no answer from this machine ({r['reason']})")
    assert r["state"] == "ok", f"{api.full_url(request_['url'], request_['params'] or None)}: {r['reason']}"


def test_the_documentation_names_only_commands_and_files_that_exist():
    """Every `pixi run X` written anywhere is a real task; the README links every notebook and lists every project; its count of analyses is the table's."""
    import re
    import sys
    import tomllib
    cfg = tomllib.loads((REPO / "pixi.toml").read_text()); tasks = set(cfg["tasks"]) | {t for f in cfg.get("feature", {}).values() for t in f.get("tasks", {})}
    texts = [REPO / "README.md", REPO / "TODO.md", *REPO.glob("notebooks/*.py"), *REPO.glob("src/seqlab/**/*.py"), *REPO.glob("tools/*.py"), *REPO.glob("workflows/*"), *REPO.glob("pipelines/*")]
    unknown = {(m.group(1), f.name) for f in texts for m in re.finditer(r"pixi run (?:-e \w+ )?([A-Za-z][\w-]*)", f.read_text(encoding="utf-8")) if m.group(1) not in tasks | {"python", "pytest", "marimo"}}
    assert not unknown, unknown
    readme = (REPO / "README.md").read_text(encoding="utf-8"); links = re.findall(r"\]\(((?:notebooks|docs|src|tools|tests|workflows|pipelines)/[^)#]+|LICENSE|TODO\.md)\)", readme)
    assert all((REPO / l).exists() for l in links) and {p.name for p in REPO.glob("notebooks/*.py")} <= {Path(l).name for l in links}
    from seqlab.projects import PROJECTS
    assert all(f"| {p} " in readme for p in PROJECTS) and f"the {len(PROJECTS)} graded projects" in readme
    sys.path.insert(0, str(REPO / "tools")); import build_analyses
    assert f"lists all {len(build_analyses.ROWS)} analyses" in readme
    assert (REPO / "LICENSE").read_text().startswith("MIT License")


def test_every_cross_reference_points_at_a_real_notebook():
    """A sentence that says "notebook 27" must mean a notebook that exists."""
    import re
    here = Path(__file__).resolve().parents[1] / "notebooks"
    have = {p.name.split("_")[0] for p in here.glob("*.py")}
    missing = sorted({(p.name, m.group(1)) for p in here.glob("*.py") for m in re.finditer(r"notebooks? (\d\d|A\d\d)", p.read_text()) if m.group(1) not in have})
    assert not missing, f"cross-references to notebooks that do not exist: {missing}"
