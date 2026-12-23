"""Run a learner's solution in its own process, so that an endless loop or a crash cannot take the notebook down.

    python -m seqlab.algo.run start BA1A                 write solutions/BA1A.py to fill in
    python -m seqlab.algo.run check BA1A                 test it on random cases
    python -m seqlab.algo.run solve BA1A rosalind_ba1a.txt    run it on a downloaded dataset
"""
from __future__ import annotations

import json
import os
import random
import runpy
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .core import fresh, lines_of, short

SOLUTIONS = Path(os.environ.get("SEQLAB_SOLUTIONS", Path(__file__).resolve().parents[3] / "solutions"))
MARK = "\x1e"                                            # separates our report from anything the solution prints
SIZES = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5)


def _load(pid):
    from . import PROBLEMS
    p = PROBLEMS[pid]; sys.path.insert(0, str(SOLUTIONS))                              # so that one solution can import another
    f = runpy.run_path(str(SOLUTIONS / f"{pid}.py")).get(p.solve.__name__)
    if f is None: raise NameError(f"Define a function called {p.solve.__name__}")
    return p, f


def _trace(pid):
    """Only the lines that belong to the learner."""
    kind, err, tb = sys.exc_info(); own = [f for f in traceback.extract_tb(tb) if Path(f.filename).parent == SOLUTIONS]
    if isinstance(err, SyntaxError): return "".join(traceback.format_exception_only(kind, err))
    return "".join(traceback.format_list(own) + traceback.format_exception_only(kind, err))


def _check(pid):
    try: p, f = _load(pid)
    except Exception: return dict(ok=False, passed=0, total=len(SIZES), error=_trace(pid))
    for i, n in enumerate(SIZES):
        data = p.make(random.Random(100 + i), n); args = p.read(data)
        out = dict(ok=False, passed=i, total=len(SIZES), data=data)
        try: got = f(*fresh(args))
        except Exception: return out | dict(error=_trace(pid))
        want = p.solve(*fresh(args))
        if not p.correct(args, got, want): return out | dict(got=short(got, 600), want=short(want, 600), any=p.valid is not None)
    return dict(ok=True, passed=len(SIZES), total=len(SIZES))


def _solve(pid, path):
    text = Path(path).read_text()
    try: p, f = _load(pid)
    except Exception: return dict(ok=False, error=_trace(pid))
    try: args = p.read(text)
    except Exception as e: return dict(ok=False, error=f"This file does not look like a {pid} dataset ({type(e).__name__}: {e}). First line: {(lines_of(text) or [''])[0][:80]!r}")
    t = time.perf_counter()
    try: got = f(*fresh(args)); took = time.perf_counter() - t
    except Exception: return dict(ok=False, error=_trace(pid))
    try: answer = p.text(got, args)
    except Exception as e: return dict(ok=False, error=f"The answer has the wrong shape for {pid} ({type(e).__name__}: {e}). It starts with {short(got, 200)}")
    return dict(ok=True, answer=answer, seconds=took, agrees=p.correct(args, got, p.solve(*fresh(args))))


def launch(mode: str, pid: str, *extra, timeout: float = 30) -> dict:
    """Start the solution in a new Python process and read its report."""
    env = {**os.environ, "SEQLAB_SOLUTIONS": str(SOLUTIONS), "PYTHONIOENCODING": "utf-8"}
    try: r = subprocess.run([sys.executable, "-m", "seqlab.algo.run", f"_{mode}", pid, *map(str, extra)], capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env)
    except subprocess.TimeoutExpired: return dict(ok=False, error=f"Stopped after {timeout:.0f} seconds. Is there an endless loop, or a much faster way?")
    head, mark, tail = r.stdout.rpartition(MARK)
    if not mark: return dict(ok=False, error=(r.stderr or "The process ended without a result.")[-1500:])
    return json.loads(tail) | dict(printed=head[-2000:])


def save(pid: str, code: str) -> Path:
    SOLUTIONS.mkdir(parents=True, exist_ok=True); f = SOLUTIONS / f"{pid}.py"; f.write_text(code, encoding="utf-8"); return f


def code_for(pid: str) -> str:
    from . import PROBLEMS
    f = SOLUTIONS / f"{pid}.py"; return f.read_text(encoding="utf-8") if f.exists() else PROBLEMS[pid].stub()


def progress() -> dict:
    """{problem: hash of the code that passed}. A changed file must be tested again."""
    f = SOLUTIONS / "progress.json"
    try: return json.loads(f.read_text()) if f.exists() else {}
    except ValueError: return {}


def _digest(pid): import hashlib; return hashlib.sha256((SOLUTIONS / f"{pid}.py").read_bytes()).hexdigest()[:16]
def solved() -> set[str]: return {p for p, h in progress().items() if (SOLUTIONS / f"{p}.py").exists() and _digest(p) == h}


def check(pid: str, timeout: float = 30) -> dict:
    r = launch("check", pid, timeout=timeout); done = progress()
    if r["ok"]: done[pid] = _digest(pid)
    else: done.pop(pid, None)
    (SOLUTIONS / "progress.json").write_text(json.dumps(done, indent=1, sort_keys=True)); return r


def main():
    mode, *rest = sys.argv[1:] or ["help"]; pid = rest[0].upper() if rest else ""
    if mode in ("_check", "_solve"): print(MARK + json.dumps(_check(pid) if mode == "_check" else _solve(pid, rest[1]))); return
    from . import PROBLEMS
    if pid not in PROBLEMS or (mode == "solve" and len(rest) < 2) or mode not in ("start", "check", "solve"): sys.exit(__doc__)
    path = SOLUTIONS / f"{pid}.py"
    if mode == "start":
        if not path.exists(): save(pid, PROBLEMS[pid].stub())
        print(f"{path}\n{PROBLEMS[pid].url}")
    elif not path.exists(): sys.exit(f"Nothing to run yet. First: pixi run start-problem {pid}")
    elif mode == "check":
        r = check(pid); print(f"{pid}: {r.get('passed', 0)} of {len(SIZES)} tests passed")
        for k, name in (("printed", "Printed"), ("error", "Error"), ("data", "Dataset"), ("got", "Your answer"), ("want", "Reference answer")):
            if r.get(k): print(f"\n{name}:\n{r[k]}")
        sys.exit(not r["ok"])
    else:
        r = launch("solve", pid, Path(rest[1]).resolve(), timeout=280)
        if not r["ok"]: sys.exit(r["error"])
        print(r["answer"]); print(f"[{r['seconds']:.2f} s. {'Agrees with' if r['agrees'] else 'DIFFERS from'} the reference solution.]", file=sys.stderr)


if __name__ == "__main__":
    main()
