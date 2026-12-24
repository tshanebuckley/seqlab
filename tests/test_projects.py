"""The graded projects: every reference solution earns full marks, an empty or wrong one earns none, and the pieces they rest on work offline."""
import numpy as np
import pytest

from seqlab import api, data, io, omics
from seqlab.projects import PROJECTS, core


@pytest.mark.parametrize("pid", sorted(PROJECTS))
def test_reference_earns_full_marks(pid):
    for task in PROJECTS[pid].tasks:
        score, message = task.check(task.reference)
        assert score == 1.0, f"{pid}.{task.name}: {message}"


@pytest.mark.parametrize("pid", sorted(PROJECTS))
def test_stub_and_wrong_answers_earn_nothing(pid, tmp_path, monkeypatch):
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path))
    project = PROJECTS[pid]
    (tmp_path / f"{pid}.py").write_text(project.stub(), encoding="utf-8")
    result = core.grade(pid)
    assert "error" not in result and result["earned"] == 0 and result["total"] == project.total
    wrong = "\n".join(f"def {t.name}(*args, **kwargs):\n    return 0\n" for t in project.tasks)
    (tmp_path / f"{pid}.py").write_text(wrong, encoding="utf-8")
    result = core.grade(pid)
    assert "error" not in result and result["earned"] == 0, [(t["task"], t["earned"], t["message"]) for t in result["tasks"] if t["earned"]]


def test_grader_survives_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path))
    (tmp_path / "P21.py").write_text("def peptide_mass(sequence):\n    raise ValueError('boom')\n", encoding="utf-8")
    result = core.grade("P21")
    first = next(t for t in result["tasks"] if t["task"] == "peptide_mass")
    assert first["earned"] == 0 and "boom" in first["message"] and len(result["tasks"]) == len(PROJECTS["P21"].tasks)


def test_api_cache_is_offline_and_refuses_unknown_requests():
    text = api.get("https://files.rcsb.org/download/4HHB.pdb")
    assert text.startswith("HEADER") and "HEM" in text
    with pytest.raises(LookupError):
        api.get("https://example.org/not-cached", dict(a=1))
    a = api.cache_name("https://x.org/y", dict(b=2, a=1)); b = api.cache_name("https://x.org/y", dict(a=1, b=2))
    assert a == b


def test_mzml_reader_against_known_masses():
    spectra = list(io.read_mzml(data.fetch("bsa_mzml")))
    assert sum(s["level"] == 1 for s in spectra) == 564 and sum(s["level"] == 2 for s in spectra) == 1120
    s = next(s for s in spectra if s["level"] == 2)
    assert len(s["mz"]) == len(s["intensity"]) > 0 and np.all(np.diff(s["mz"]) >= 0) and s["precursor_mz"] > 0


def test_masses_against_textbook_values():
    from seqlab.projects import p21, p22
    assert abs(p21.peptide_mass("PEPTIDE") - 799.35997) < 1e-3                        # the standard example peptide
    assert abs(p22.adduct_mz(180.06339, "[M+H]+") - 181.07066) < 1e-4                # protonated glucose
    assert abs(p22.adduct_mz(180.06339, "[M+Na]+") - 203.05261) < 1e-4


def test_translation_matches_uniprot():
    import json
    from seqlab.projects import p19
    gene, _ = p19.load_hbb()
    protein = p19.translate(p19.coding_sequence(*p19.model(gene)))
    assert protein.rstrip("*") == json.loads(api.get("https://rest.uniprot.org/uniprotkb/P68871.json"))["sequence"]["value"]


def test_two_way_anova_against_statsmodels():
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from seqlab.projects import p23
    gene, _, mice = omics.load_nutrimouse()
    d = mice.assign(y=gene["CYP4A14"].to_numpy())
    table = sm.stats.anova_lm(ols("y ~ C(genotype) * C(diet)", d).fit(), typ=2)
    ours = p23.two_way_anova(d.y.to_numpy(), d.genotype.to_numpy(), d.diet.to_numpy())
    assert np.allclose(np.log10(ours), np.log10(table["PR(>F)"].to_numpy()[:3]), rtol=1e-6)


def test_rv_and_loaders():
    from seqlab.projects import p23
    r = np.random.default_rng(0); A = r.normal(size=(30, 6)); Q = np.linalg.qr(r.normal(size=(6, 6)))[0]
    assert abs(p23.rv_coefficient(A, 3 * A @ Q) - 1) < 1e-9                           # unchanged by rotation and scale
    X, meta = omics.load_mtbls79(); assert X.shape == (172, 2488) and meta.animal[meta.group != "QC"].nunique() == 20
    (blocks, sub), _ = omics.load_breast_tcga(); assert {k: v.shape for k, v in blocks.items()} == {"mirna": (150, 184), "mrna": (150, 200), "protein": (150, 142)}


def test_one_hanging_function_does_not_cost_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path))
    (tmp_path / "P22.py").write_text("import sys\ndef ppm_error(o, t):\n    return (o - t) / t * 1e6\ndef adduct_mz(m, a):\n    while True: pass\ndef carbon_count(a, b):\n    sys.exit(0)\n", encoding="utf-8")
    result = core.grade("P22", timeout=6)
    marks = {t["task"]: (t["earned"], t["message"]) for t in result["tasks"]}
    assert marks["ppm_error"][0] == 1 and marks["adduct_mz"][0] == 0 and "Stopped after" in marks["adduct_mz"][1] and marks["carbon_count"][0] == 0


def test_printing_and_syntax_errors_are_reported_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path))
    (tmp_path / "P22.py").write_text("print('debug \\x1e {}')\ndef ppm_error(o, t):\n    print('inside'); return (o - t) / t * 1e6\n", encoding="utf-8")
    assert core.grade("P22")["tasks"][0]["earned"] == 1
    (tmp_path / "P22.py").write_text("def ppm_error(o, t)\n    return 1\n", encoding="utf-8")
    assert "SyntaxError" in core.grade("P22")["error"]


def test_panel_never_overwrites_work_done_in_another_editor(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from seqlab.projects import panel
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path)); f = tmp_path / "P22.py"
    form, _ = panel.editor("P22"); shown = panel._LOADED["P22"]
    outside = "def ppm_error(o, t):\n    return (o - t) / t * 1e6\n"
    f.write_text(outside, encoding="utf-8")                                           # edited in another editor; the notebook still shows the old text
    panel.result("P22", SimpleNamespace(value=dict(code=shown, grade=True)))
    assert f.read_text(encoding="utf-8") == outside                                   # graded as it is, not overwritten
    typed = shown + "\n# typed in the notebook\n"
    panel.result("P22", SimpleNamespace(value=dict(code=typed, grade=True)))
    assert f.read_text(encoding="utf-8") == typed and (tmp_path / "P22.backup.py").read_text(encoding="utf-8") == outside


@pytest.mark.parametrize("pid", sorted(PROJECTS))
def test_reference_pasted_into_the_starter_file_earns_full_marks(pid, tmp_path, monkeypatch):
    """What a learner does after 'show the reference': paste it under the starter file's imports. It must run as it is."""
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path)); project = PROJECTS[pid]; stub = project.stub()
    assert "_" not in {n.strip()[0] for line in project.imports() for n in line.split(" import ")[-1].split(",")}     # no grader internals leak into the header
    body = "\n\n".join(t.source[t.source.index("def "):] for t in project.tasks)
    (tmp_path / f"{pid}.py").write_text(stub[:stub.index("\ndef ")] + "\n\n" + body + "\n", encoding="utf-8")
    result = core.grade(pid)
    assert result.get("earned") == project.total, result.get("error") or [(t["task"], t["message"]) for t in result["tasks"] if t["earned"] < t["points"]]


def test_mirror_is_used_when_the_source_fails_and_must_pass_the_checksum(tmp_path, monkeypatch):
    import shutil
    name = "na12878_bed"; row = data.registry().loc[name]; good = tmp_path / "mirror"; (good / row.file).parent.mkdir(parents=True); shutil.copyfile(data.fetch(name), good / row.file)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data"); calls = []

    def broken(url, path, sha256=None, timeout=60): calls.append(url); raise OSError("the source is gone")
    monkeypatch.setattr(data, "download", broken)
    with pytest.raises(OSError, match="gone"): data.fetch(name)                         # no mirror: the error is passed on
    monkeypatch.setenv("SEQLAB_MIRROR", str(good))
    assert data.fetch(name).read_bytes() == (good / row.file).read_bytes() and len(calls) == 2
    (tmp_path / "data" / row.file).unlink(); (good / row.file).write_bytes(b"tampered")
    with pytest.raises(OSError, match="Checksum"): data.fetch(name)
    assert not (tmp_path / "data" / row.file).exists()
