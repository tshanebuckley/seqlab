"""Renumber the analysis notebooks and everything that points at them.

    pixi run python tools/renumber.py tools/order.json --dry
    pixi run python tools/renumber.py tools/order.json

The mapping file is {"old": "new", ...} over the two-digit notebook numbers.
Projects, snapshots, tests, the analyses table, the README and the generator
sources in /tmp/s/src are renamed and rewritten in one pass, so that a pair of
numbers that swap places cannot collide.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = Path("/tmp/s/src")


def alt(keys):
    return "(?:" + "|".join(sorted(keys)) + ")"


def rules(m):
    """(name, compiled pattern, index of the group holding the old number, risky)."""
    o = alt(m)
    return [
        ("header title", re.compile(rf'(ui\.header\(")({o})( · )'), 2, False),
        ("limitations", re.compile(rf'(ui\.limitations\(")({o})(")'), 2, False),
        ("notebook stem", re.compile(rf'(["\'])({o})(_[a-z0-9_]+\.(?:py|txt)["\'])'), 2, False),
        ("notebook stem bare", re.compile(rf'(["\'])({o})(_[a-z0-9_]+["\'])'), 2, False),
        ("link", re.compile(rf'(notebooks/)({o})(_[a-z0-9_]+\.py)'), 2, False),
        ("project id", re.compile(rf'(\bP)({o})\b'), 2, True),
        ("form/view", re.compile(rf'\b(form|view)({o})\b'), 2, False),
        ("module import", re.compile(rf'(?<=[ ,.(])(p)({o})\b(?=[ ,)\n:])'), 2, True),
        ("module use", re.compile(rf'\b(p)({o})(\.[A-Za-z_])'), 2, True),
        ("test pair", re.compile(rf'(\(")({o})(", "[a-z_]+"\))'), 2, False),
        ("test helper", re.compile(rf'(\b(?:defs|notebook|source)\(")({o})("\))'), 2, False),
        ("test name", re.compile(rf'(test_notebook_)({o})(_)'), 2, False),
        ("analyses row", re.compile(rf'(, ")({o})(", ")'), 2, False),
        ("mermaid node", re.compile(rf'(\bN)({o})\b(?=\[| *-->|\s*$)', re.M), 2, False),
        ("mermaid label", re.compile(rf'(\[)({o})( [A-Z])'), 2, False),
        ("table cell", re.compile(rf'(^\| )({o})( \|)', re.M), 2, False),
    ]


PROSE = re.compile(r'(?i)(\bnotebooks?\s+)((?:A?\d\d)(?:\s*(?:,\s*|\s+and\s+)(?:A?\d\d))*)')


def rewrite(text, m, report=None, where=""):
    def one(rule):
        name, pattern, g, risky = rule
        def sub(match):
            groups = list(match.groups()); old = groups[g - 1]; groups[g - 1] = m[old]
            if report is not None and risky and m[old] != old:
                report.append((name, where, match.group(0), text[max(0, match.start() - 40):match.end() + 25].replace("\n", " ")))
            return "".join(groups)
        return sub
    for rule in rules(m):
        text = rule[1].sub(one(rule), text)

    def prose(match):
        numbers = re.sub(r'\b(\d\d)\b', lambda d: m.get(d.group(1), d.group(1)), match.group(2))
        return match.group(1) + numbers
    return PROSE.sub(prose, text)


def main():
    mapping = json.loads(Path(sys.argv[1]).read_text()); mapping.setdefault("00", "00")
    dry = "--dry" in sys.argv
    files = sorted({p for pattern in ("notebooks/*.py", "src/seqlab/**/*.py", "tests/*.py", "tools/*.py", "README.md", "TODO.md") for p in ROOT.glob(pattern)} - {Path(__file__)})
    files += sorted(SOURCES.glob("*.txt")) if SOURCES.is_dir() else []
    report = []; changed = []
    for f in files:
        text = f.read_text(); new = rewrite(text, mapping, report, f.name)
        if new != text:
            changed.append(f.name)
            if not dry: f.write_text(new)
    renames = []
    for pattern, number in ((ROOT / "notebooks").glob("*.py"), lambda p: p.name[:2]), ((ROOT / "tests/snapshots").glob("*.json"), lambda p: p.stem), (SOURCES.glob("*.txt") if SOURCES.is_dir() else [], lambda p: p.name[:2]), ((ROOT / "src/seqlab/projects").glob("p*.py"), lambda p: p.stem[1:]):
        for p in pattern:
            old = number(p)
            if old in mapping and mapping[old] != old: renames.append((p, p.with_name(p.name.replace(old, mapping[old], 1))))
    print(f"{len(changed)} files rewritten, {len(renames)} renamed")
    for name, where, hit, context in report: print(f"  check {name:14s} {where:34s} {hit:8s} …{context}")
    if dry: return
    for src, _ in renames: src.rename(src.with_name("tmp__" + src.name))
    for src, dst in renames: src.with_name("tmp__" + src.name).rename(dst)
    print("done")


if __name__ == "__main__":
    main()
