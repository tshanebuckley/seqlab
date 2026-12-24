"""Pin what the notebooks compute.  pixi run snapshot [01 A05 ...]   |   pixi run snapshot --update [01 ...]

Every notebook is run from top to bottom and each number, table and array it defines is reduced to a few summary values.
`--update` stores them in tests/snapshots/ (running twice, and keeping only what is identical in both runs, so that timings
and anything unseeded are left out). Without it, the notebook is run again and compared: a difference means that data or
code changed what the notebook says, and its text may need to follow.

Summaries are compared with a relative tolerance (default 1e-5, --rtol to change). They were recorded on Linux; another
platform's linear algebra can differ in the last digits, or in the sign of an eigenvector.
"""
import importlib.util
import json
import math
import re
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from seqlab import data

root = Path(__file__).resolve().parents[1]
store = root / "tests" / "snapshots"


def num(x):
    x = float(x); return None if math.isnan(x) else ("inf" if x > 0 else "-inf") if math.isinf(x) else float(f"{x:.10g}")


def summarise(v):
    if isinstance(v, (bool, np.bool_)): return ["bool", bool(v)]
    if isinstance(v, (int, float, np.integer, np.floating)): return ["number", num(v)]
    if isinstance(v, str): return ["text", v] if len(v) <= 300 else None
    if isinstance(v, pd.DataFrame):
        n = v.select_dtypes("number")
        return ["table", list(v.shape), num(np.nansum(np.abs(n.to_numpy(float)))) if n.size else 0.0, [str(c) for c in v.columns[:12]]]
    if isinstance(v, pd.Series): v = v.to_numpy()
    if isinstance(v, (list, tuple)) and 0 < len(v) <= 100000 and all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v): v = np.asarray(v, float)
    if isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.size:
        a = v.astype(float); ok = np.isfinite(a)
        return ["array", list(v.shape), int(ok.sum()), num(np.abs(a[ok]).mean()) if ok.any() else None, num(a[ok].std()) if ok.any() else None]
    return None


def run_one(path):
    warnings.simplefilter("ignore"); import matplotlib; matplotlib.use("agg")
    spec = importlib.util.spec_from_file_location("nb", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    outputs, defs = m.app.run(); out = {}
    for k, v in defs.items():
        if k.startswith("_") or isinstance(v, (types.ModuleType, types.FunctionType, type)): continue
        try: s = summarise(v)
        except Exception: s = None
        if s is not None: out[k] = s
    seen = {}
    for o in outputs:                                                  # the numbers in every sentence the notebook shows, keyed by how the text begins
        t = getattr(o, "text", None)
        if not isinstance(t, str) or len(t) > 6000 or "<svg" in t or "<img" in t or "marimo-" in t: continue
        plain = re.sub(r"<[^>]+>", " ", t); plain = " ".join(plain.split()); numbers = re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*(?:e-?\d+)?%?", plain)
        if not numbers: continue
        key = plain[:40]; seen[key] = seen.get(key, 0) + 1
        out[f"text: {key}" + (f" ({seen[key]})" if seen[key] > 1 else "")] = ["numbers in text", numbers[:80]]
    return out


def same(a, b, rtol):
    if type(a) is not type(b): return False
    if isinstance(a, list): return len(a) == len(b) and all(same(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, float): return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-9)
    return a == b


def worker(path):
    r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--one", str(path)], capture_output=True, text=True, encoding="utf-8")
    if r.returncode: raise RuntimeError(r.stderr[-1500:])
    return json.loads(r.stdout.rpartition("\x1e")[2])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--one"]: print("\x1e" + json.dumps(run_one(args[1]))); sys.exit(0)
    update = "--update" in args; rtol = float(args[args.index("--rtol") + 1]) if "--rtol" in args else 1e-5
    want = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--rtol")]; bad = 0; store.mkdir(parents=True, exist_ok=True)
    for nb in sorted((root / "notebooks").glob("[0-9A][0-9]*_*.py")):
        key = nb.name.split("_")[0]
        if want and key not in want: continue
        f = store / f"{key}.json"; away = data.out_of_reach(nb.read_text(encoding="utf-8"))
        if away: print(f"skip {nb.name:48s} data not reachable from this machine: {', '.join(away)}"); continue
        try: now = worker(nb)
        except RuntimeError as e: print(f"FAIL {nb.name}: did not run\n{e}"); bad += 1; continue
        if update:
            again = worker(nb); stable = {k: v for k, v in now.items() if k in again and same(v, again[k], 1e-9)}
            f.write_text(json.dumps(stable, indent=0, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"); print(f"saved {nb.name:46s} {len(stable):4d} values pinned, {len(now) - len(stable)} left out as not repeatable", flush=True); continue
        if not f.exists(): print(f"FAIL {nb.name}: no snapshot yet. Run: pixi run snapshot --update {key}"); bad += 1; continue
        old = json.loads(f.read_text(encoding="utf-8")); diff = [k for k, v in old.items() if k not in now or not same(v, now[k], rtol)]
        drifts = bool(re.search(r"from seqlab import [^\n]*\bapi\b", nb.read_text(encoding="utf-8")))
        word = "ok  " if not diff else "note" if drifts else "FAIL"; bad += bool(diff) and not drifts
        print(f"{word} {nb.name:46s} {len(old) - len(diff)} of {len(old)} pinned values unchanged" + (" (this notebook reads web services whose databases are updated: check the differences, then --update)" if diff and drifts else ""), flush=True)
        for k in diff[:8]: print(f"       {k}: was {json.dumps(old[k], ensure_ascii=False)[:150]}\n       {' ' * len(k)}  now {json.dumps(now.get(k, 'missing'), ensure_ascii=False)[:150]}")
    sys.exit(bool(bad))
