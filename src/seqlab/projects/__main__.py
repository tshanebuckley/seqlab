import json
import sys

from . import PROJECTS, core


def main():
    mode, *rest = sys.argv[1:] or ["help"]; pid = rest[0].upper() if rest else ""
    if pid not in PROJECTS or mode not in ("_grade", "start", "grade"):
        sys.exit(core.__doc__ + "\nProjects: " + ", ".join(f"{p.id} ({p.title})" for p in PROJECTS.values()))
    if mode == "_grade": sys.stdout.reconfigure(encoding="utf-8"); print(core.MARK + json.dumps(core._grade(pid, rest[1] if len(rest) > 1 else None))); return
    if mode == "start":
        f = core.start(pid); p = PROJECTS[pid]; print(f"{f}\n\n{p.title}\n{p.brief}\n")
        for t in p.tasks: print(f"  {t.name} ({t.points} points): {t.ask}")
        return
    result = core.grade(pid); print(core.report(pid, result)); sys.exit(0 if result.get("earned") == result.get("total") else 1)


main()
