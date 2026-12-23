"""Run notebooks with every slider, switch and menu pushed to an extreme.  pixi run stress [01 07 ...]

Static runs only see default values. This catches errors that a curious reader would meet.
"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def patch(mode):
    import marimo as mo

    def ends(cls):
        old = cls.__init__

        def init(self, start=None, stop=None, step=None, value=None, **k):
            if k.get("steps") is None and start is not None:
                n = int((stop - start) / (step or 1) + 1e-9)
                value = start if mode == "low" else start + n * (step or 1)
                value = min(value, stop)
            old(self, start, stop, step, value=value, **k)
        cls.__init__ = init
    ends(mo.ui.slider)

    for cls in (mo.ui.switch, mo.ui.checkbox):
        def make(cls=cls, old=cls.__init__):
            def init(self, *a, value=False, **k): old(self, *a, value=not value, **k)
            cls.__init__ = init
        make()
    for cls in (mo.ui.dropdown, mo.ui.radio):
        def make(cls=cls, old=cls.__init__):
            def init(self, options, value=None, **k):
                keys = list(options)
                pick = keys[0] if mode == "low" else keys[-1]
                old(self, options, value=value if "GEO" in str(pick) else pick, **k)
            cls.__init__ = init
        make()


if len(sys.argv) == 4 and sys.argv[1] == "--one":
    os.environ["MPLBACKEND"] = "agg"
    patch(sys.argv[3])
    runpy.run_path(sys.argv[2], run_name="__main__")
else:
    bad = 0
    for nb in sorted((root / "notebooks").glob("[0-9][0-9]_*.py")):
        if sys.argv[1:] and nb.name[:2] not in sys.argv[1:]:
            continue
        for mode in ("low", "high"):
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--one", str(nb), mode], capture_output=True, text=True, encoding="utf-8")
            # A deliberate mo.stop() is a friendly message, not a failure
            ok = r.returncode == 0 or "MarimoStopError" in r.stderr
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {nb.name:46s} {mode}", flush=True)
            if not ok:
                print(r.stderr[-900:])
    sys.exit(bool(bad))
