"""Cross-reference checks. Six rounds of renumbering silently broke things that every other test still passed:
a notebook's own title, the rows behind its Limits section, and which module its project came from. These catch that class of mistake."""
import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("notebooks/*.py"))
ANALYSIS = [p for p in NOTEBOOKS if p.name[:2].isdigit() and p.name[:2] != "00"]
IDS = {p.name.split("_")[0]: p for p in NOTEBOOKS}


@pytest.mark.parametrize("path", ANALYSIS, ids=lambda p: p.name.split("_")[0])
def test_a_notebook_agrees_with_its_own_number(path):
    """The title, the Limits rows and the project panel all name the notebook the file is."""
    nb = path.name.split("_")[0]
    text = path.read_text()
    header = re.search(r'ui\.header\("(A?\d\d) · ', text)
    assert header, f"{path.name} has no header"
    assert header.group(1) == nb, f"{path.name} is titled {header.group(1)}"
    assert set(re.findall(r'ui\.limitations\("(A?\d\d)"\)', text)) <= {nb}, f"{path.name} shows another notebook's limits"
    assert set(re.findall(r'panel\.(?:editor|result)\("(P[A-Z0-9]+)"', text)) <= {"P" + nb}, f"{path.name} opens another project"


@pytest.mark.parametrize("path", sorted(ROOT.glob("src/seqlab/projects/p[0-9A-Z]*.py")), ids=lambda p: p.stem)
def test_a_project_module_points_at_its_own_notebook(path):
    """Each pNN declares PNN and names a notebook file that starts with NN and exists."""
    pid = path.stem[1:]
    declared = re.search(r'project\(\s*"(P[A-Z0-9]+)"', path.read_text())
    assert declared and declared.group(1) == "P" + pid, f"{path.name} declares {declared and declared.group(1)}"
    stem = re.search(r'"([0-9A-Z]{2,3}_[a-z0-9_]+)"\)', path.read_text())
    assert stem, f"{path.name} names no notebook"
    assert stem.group(1).split("_")[0] == pid, f"{path.name} names notebook {stem.group(1)}"
    assert (ROOT / "notebooks" / f"{stem.group(1)}.py").exists(), f"{path.name} names a notebook that does not exist"


def test_every_limits_section_has_rows_behind_it():
    """ui.limitations(nb) is only called where the analyses table actually has rows for nb, or the section renders empty."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from seqlab import ui
    have = set(ui.analyses().notebook)
    for path in NOTEBOOKS:
        for nb in set(re.findall(r'ui\.limitations\("(A?\d\d)"\)', path.read_text())):
            assert nb in have, f"{path.name} shows a Limits section with no rows behind it"


def test_every_analyses_row_points_at_a_notebook_that_exists():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from seqlab import ui
    rows = ui.analyses()
    unknown = sorted(set(rows.notebook) - set(IDS))
    assert not unknown, f"analyses rows point at notebooks that do not exist: {unknown}"


def test_every_notebook_has_a_snapshot_and_the_other_way_round():
    pinned = {p.stem for p in ROOT.glob("tests/snapshots/*.json")}
    everything = set(IDS)
    assert not pinned - everything, f"snapshots with no notebook: {sorted(pinned - everything)}"
    analysis = {p.name.split("_")[0] for p in ANALYSIS}
    assert not analysis - pinned, f"notebooks with no snapshot: {sorted(analysis - pinned)}"


def test_the_readme_lists_every_notebook_once_and_its_links_work():
    readme = (ROOT / "README.md").read_text()
    for link in set(re.findall(r'\(notebooks/([A-Za-z0-9_]+\.py)\)', readme)):
        assert (ROOT / "notebooks" / link).exists(), f"dead link in the README: {link}"
    listed = re.findall(r'^\| (A?\d\d) \| \[', readme, re.M)
    assert len(listed) == len(set(listed)), f"duplicate README rows: {sorted({x for x in listed if listed.count(x) > 1})}"
    assert not set(IDS) - set(listed), f"notebooks missing from the README: {sorted(set(IDS) - set(listed))}"


def test_the_reading_map_is_consistent():
    """Every node's id matches its label, every analysis notebook appears, and no edge points at a node that was never defined."""
    text = (ROOT / "notebooks/00_start_here.py").read_text()
    for node, label in re.findall(r'N(\d\d)\[(\d\d) ', text):
        assert node == label, f"map node N{node} is labelled {label}"
    defined = {m.group(1) for m in re.finditer(r'N(\d\d)\[', text)}
    used = {m.group(1) for m in re.finditer(r'\bN(\d\d)\b', text)}
    assert not used - defined, f"map edges point at undefined nodes: {sorted(used - defined)}"
    expected = {p.name.split("_")[0] for p in ANALYSIS}
    assert not expected - defined, f"notebooks missing from the map: {sorted(expected - defined)}"


def test_every_registered_dataset_is_used_and_every_named_one_is_registered():
    """A dataset nobody fetches still costs a reachability check, and a header naming an unregistered dataset is a broken promise."""
    registry = {r["name"] for r in csv.DictReader(open(ROOT / "src/seqlab/datasets.csv"))}
    tree = "\n".join(p.read_text(errors="ignore") for p in
                     list(ROOT.glob("notebooks/*.py")) + list(ROOT.glob("src/seqlab/**/*.py")) +
                     list(ROOT.glob("tools/*.py")) + list(ROOT.glob("tests/*.py")))
    orphans = sorted(n for n in registry if n not in tree and not re.search(r'f"' + re.escape(n.split("_")[0]) + r'_\{', tree))
    assert not orphans, f"registered but never used: {orphans}"
    for path in ANALYSIS:
        block = re.search(r'ui\.header\(.*?\]\s*,\s*\[(.*?)\]\s*\)', path.read_text(), re.S)
        if not block: continue
        for name in re.findall(r'"([a-z][a-z0-9_]{4,})"', block.group(1)):
            if "_" in name and not re.search(rf'f"[a-z0-9_]*\{{', block.group(1)):
                assert name in registry, f"{path.name} names {name} as data, which is not registered"
