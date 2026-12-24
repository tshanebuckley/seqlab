"""Small graded projects. A project is a list of tasks; each task is one function to write and one check that marks it.

    pixi run project P19        write solutions/P19.py with empty functions, and list the tasks
    pixi run grade P19          mark it
"""
from __future__ import annotations

import inspect
import json
import os
import runpy
import subprocess
import sys
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..algo.core import close, plain, short

PROJECTS: dict[str, "Project"] = {}
MARK = "\x1e"


def solutions() -> Path:
    return Path(os.environ.get("SEQLAB_SOLUTIONS", Path(__file__).resolve().parents[3] / "solutions"))


@dataclass
class Task:
    name: str                      # the function the learner writes
    points: int
    ask: str                       # what to do, in a sentence or two
    hint: str
    reference: Callable            # one solution
    check: Callable                # check(fn) -> (fraction of the points, message)

    @property
    def stub(self) -> str:
        doc = textwrap.indent(textwrap.fill(self.ask, 96), "    ")
        return f"def {self.name}{inspect.signature(self.reference)}:\n    \"\"\"\n{doc}\n    \"\"\"\n    ...\n"

    @property
    def source(self) -> str: return inspect.getsource(self.reference)


@dataclass
class Project:
    id: str
    title: str
    brief: str                     # the scenario, a few sentences
    notebook: str
    tasks: list[Task] = field(default_factory=list)

    @property
    def total(self) -> int: return sum(t.points for t in self.tasks)

    def imports(self) -> list[str]:
        """Import lines for every outside name the reference solutions use, so that a reference pasted into the starter file runs as it is."""
        import ast
        import builtins
        import types
        if not self.tasks: return []
        module = sys.modules[self.tasks[0].reference.__module__]; own = {t.name for t in self.tasks}; lines, seen = [], set()
        for t in self.tasks:
            tree = ast.parse(textwrap.dedent(t.source)); tree.body[0].decorator_list = []; local = {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            local |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) and hasattr(n, "name")} | {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            for name in sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}):
                if name in seen or name in own or name in local or hasattr(builtins, name) or name in ("np", "pd") or not hasattr(module, name): continue
                seen.add(name); obj = getattr(module, name)
                if isinstance(obj, types.ModuleType) and "." not in obj.__name__:
                    subs = sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == name and isinstance(getattr(obj, n.attr, None), types.ModuleType)})
                    lines.extend([f"import {obj.__name__}.{s}" for s in subs] or [f"import {name}" if obj.__name__ == name else f"import {obj.__name__} as {name}"])
                elif isinstance(obj, types.ModuleType): lines.append(f"import {obj.__name__} as {name}" if "." in obj.__name__ or obj.__name__ != name else f"import {name}")
                elif getattr(obj, "__module__", module.__name__) != module.__name__ and getattr(obj, "__name__", None) and getattr(sys.modules.get(obj.__module__), obj.__name__, None) is obj:
                    lines.append(f"from {obj.__module__} import {obj.__name__}" + (f" as {name}" if obj.__name__ != name else ""))
                else: lines.append(f"from {module.__name__} import {name}")
        merged = {}
        for line in lines:
            if line.startswith("from ") and " as " not in line: where, what = line[5:].split(" import "); merged.setdefault(where, []).append(what)
        plain_lines = [l for l in lines if not (l.startswith("from ") and " as " not in l)] + [f"from {w} import {', '.join(sorted(n, key=str.lower))}" for w, n in merged.items()]
        return sorted(plain_lines, key=lambda s: (s.split()[1].startswith("seqlab"), s.split()[1]))

    def stub(self) -> str:
        head = (f'"""{self.id}: {self.title}\n\n{textwrap.fill(self.brief, 100)}\n\nFill in each function, then run:  pixi run grade {self.id}\n'
                f'The imports below are what the reference solutions use; you may import anything else in the environment, and add helper functions of your own.\n"""\nimport numpy as np\nimport pandas as pd\n')
        return head + "\n".join(self.imports()) + ("\n" if self.imports() else "") + "\n\n" + "\n\n".join(t.stub for t in self.tasks)

    def task(self, points, ask, hint, check):
        def add(f):
            self.tasks.append(Task(f.__name__, points, ask, hint, f, check)); return f
        return add


def project(id, title, brief, notebook):
    PROJECTS[id] = Project(id, title, brief, notebook); return PROJECTS[id]


# ------------------------------------------------------------------ building blocks for checks
def cases(reference, inputs, same=close, label=lambda args: short(args, 160)):
    """A check that runs the learner's function on each input and compares with the reference."""
    def check(fn):
        import copy
        inputs_ = inputs() if callable(inputs) else inputs
        passed, first = 0, None
        for i, args in enumerate(inputs_):
            want = reference(*copy.deepcopy(args)); got = fn(*copy.deepcopy(args))
            try: ok = bool(same(got, want))
            except Exception: ok = False
            passed += ok
            if not ok and first is None: first = f"Case {i + 1}: for {label(args)} expected {short(want, 200)}, got {short(got, 200)}"
        if first is None: return 1.0, f"All {len(inputs_)} cases agree."
        return 0.0, f"{passed} of {len(inputs_)} cases agree; all are needed. {first}"
    return check


def threshold(measure, full, half=None, text="{:.3g}", better="higher"):
    """A check on a number computed from the learner's function, with full marks beyond `full` and half beyond `half`."""
    def check(fn):
        value = measure(fn); good = (lambda a, b: a >= b) if better == "higher" else (lambda a, b: a <= b)
        if good(value, full): return 1.0, f"{text.format(value)}; the mark needed was {text.format(full)}."
        if half is not None and good(value, half): return 0.5, f"{text.format(value)}: half marks. Full marks need {text.format(full)}."
        return 0.0, f"{text.format(value)}, but {text.format(full)} is needed."
    return check


def both(*checks):
    def check(fn):
        results = [c(fn) for c in checks]; return min(r[0] for r in results), " ".join(r[1] for r in results)
    return check


# ------------------------------------------------------------------ grading in a separate process
def _grade(pid, only=None):
    p = PROJECTS[pid]; path = solutions() / f"{pid}.py"
    try: sys.path.insert(0, str(solutions())); ns = runpy.run_path(str(path))
    except Exception:
        kind, err, tb = sys.exc_info(); return dict(error="".join(traceback.format_exception_only(kind, err)))
    out = []
    for t in p.tasks:
        if only and t.name != only: continue
        row = dict(task=t.name, points=t.points, earned=0.0, message="", seconds=0.0); fn = ns.get(t.name); start = time.perf_counter()
        if fn is None: row["message"] = "No function with this name yet."
        else:
            try:
                frac, msg = t.check(fn); row.update(earned=round(float(frac) * t.points, 1), message=msg)
            except NotImplementedError: row["message"] = "Not written yet."
            except (Exception, SystemExit):
                kind, err, tb = sys.exc_info(); own = [f for f in traceback.extract_tb(tb) if Path(f.filename).parent == solutions()]
                row["message"] = "Your code raised: " + "".join(traceback.format_exception_only(kind, err)).strip() + (f" (line {own[-1].lineno})" if own else "")
            if fn is not None and row["earned"] == 0 and _empty(fn): row["message"] = "Not written yet."
        row["seconds"] = round(time.perf_counter() - start, 2); out.append(row)
    return dict(tasks=out)


def _empty(fn):
    try: src = inspect.getsource(fn)
    except (OSError, TypeError): return False
    body = [l.strip() for l in src.split('"""')[-1].splitlines() if l.strip()]
    return body in (["..."], ["pass"])


def grade(pid: str, timeout: float = 300) -> dict:
    """Run the learner's file in a new Python process and return the marks."""
    path = solutions() / f"{pid}.py"
    if not path.exists(): return dict(error=f"Nothing to grade yet. Start with: pixi run project {pid}")
    env = {**os.environ, "SEQLAB_SOLUTIONS": str(solutions()), "PYTHONIOENCODING": "utf-8"}
    def run(only=None, limit=timeout):
        try: r = subprocess.run([sys.executable, "-m", "seqlab.projects", "_grade", pid] + ([only] if only else []), capture_output=True, text=True, encoding="utf-8", timeout=limit, env=env)
        except subprocess.TimeoutExpired: return dict(error=f"Stopped after {limit:.0f} seconds. Is there an endless loop?", crashed=True)
        head, mark, tail = r.stdout.rpartition(MARK)
        return json.loads(tail) if mark else dict(error=(r.stderr or "The process ended without a result. Does your code call exit()?")[-1500:], crashed=True)
    result = run()
    if result.get("crashed"):
        rows = []                                                   # one function hung or crashed the process: grade each on its own, so that the others still count
        for t in PROJECTS[pid].tasks:
            one = run(t.name, min(timeout, 120))
            rows.append(one["tasks"][0] if one.get("tasks") else dict(task=t.name, points=t.points, earned=0.0, message=one.get("error", "No result.").strip()[-400:], seconds=0.0))
        result = dict(tasks=rows)
    if "tasks" in result:
        result["earned"] = sum(t["earned"] for t in result["tasks"]); result["total"] = PROJECTS[pid].total
        scores = solutions() / "projects.json"
        try: done = json.loads(scores.read_text()) if scores.exists() else {}
        except ValueError: done = {}
        done[pid] = dict(earned=result["earned"], total=result["total"]); scores.write_text(json.dumps(done, indent=1, sort_keys=True))
    return result


def start(pid: str) -> Path:
    solutions().mkdir(parents=True, exist_ok=True); f = solutions() / f"{pid}.py"
    if not f.exists(): f.write_text(PROJECTS[pid].stub(), encoding="utf-8")
    return f


def code_for(pid: str) -> str:
    f = solutions() / f"{pid}.py"; return f.read_text(encoding="utf-8") if f.exists() else PROJECTS[pid].stub()


def report(pid: str, result: dict) -> str:
    if "error" in result: return result["error"]
    lines = [f"{PROJECTS[pid].id}: {PROJECTS[pid].title}"]
    for t in result["tasks"]: lines.append(f"  {'✓' if t['earned'] == t['points'] else '·' if t['earned'] else '✗'} {t['task']:<28} {t['earned']:g}/{t['points']}  {t['message']}")
    return "\n".join(lines + [f"  Total: {result['earned']:g} of {result['total']}"])


__all__ = ["PROJECTS", "Project", "Task", "project", "cases", "threshold", "both", "grade", "start", "code_for", "report", "close", "plain", "np"]
