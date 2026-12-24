"""Build or check a mirror of the datasets: a second copy to fall back on when a source repository moves or disappears.

    pixi run mirror build DIR      download everything (about 560 MB) and copy it into DIR, with a list of checksums
    pixi run mirror check DIR      check that DIR holds every file with the right checksum

Use it by setting SEQLAB_MIRROR to the folder, or to a web address that serves the same files:

    SEQLAB_MIRROR=/media/usb/seqlab-data pixi run start

The sources are tried first; the mirror is used only when one fails, and every file must pass the same checksum.
"""
import shutil
import sys
from pathlib import Path

from seqlab import data


def build(target: Path) -> int:
    reg = data.registry(); target.mkdir(parents=True, exist_ok=True); lines = []
    for i, (name, row) in enumerate(reg.iterrows(), 1):
        to = target / row.file; to.parent.mkdir(parents=True, exist_ok=True)
        if not to.exists() or data._sha256(to) != row.sha256: shutil.copyfile(data.fetch(name), to)
        lines.append(f"{row.sha256}  {row.file}"); print(f"[{i}/{len(reg)}] {row.file}")
    (target / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sources = reg.reset_index()[["name", "file", "url", "source", "description"]]; sources.to_csv(target / "SOURCES.csv", index=False)
    (target / "README.txt").write_text(
        f"A copy of the {len(reg)} datasets used by the seqlab notebooks ({reg.mb.sum():.0f} MB).\n\n"
        "Check it:   sha256sum -c SHA256SUMS\n"
        "Use it:     set the environment variable SEQLAB_MIRROR to this folder, or to a web address that serves these files under the same names.\n\n"
        "SOURCES.csv lists where every file came from. The files belong to their authors and keep the licences of their sources:\n"
        "a copy on your own disk is fine; read those licences before putting a copy on a public server.\n", encoding="utf-8")
    print(f"\n{len(reg)} files in {target}. Set SEQLAB_MIRROR={target} to use it."); return 0


def check(target: Path) -> int:
    reg = data.registry(); bad = []
    for name, row in reg.iterrows():
        f = target / row.file
        if not f.exists(): bad.append(f"missing   {row.file}")
        elif data._sha256(f) != row.sha256: bad.append(f"changed   {row.file}")
    print("\n".join(bad) if bad else f"All {len(reg)} files are present and match their checksums."); return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("build", "check"): sys.exit(__doc__)
    sys.exit({"build": build, "check": check}[sys.argv[1]](Path(sys.argv[2]).expanduser()))
