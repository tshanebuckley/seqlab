"""Run every notebook top to bottom and report errors.  pixi run test-notebooks [01 07 ...]

Outputs (HTML with figures) go to build/html so you can also read them without running anything.
"""
import subprocess
import sys
import time
from pathlib import Path
from seqlab import data

root = Path(__file__).resolve().parents[1]
want = sys.argv[1:]
out = root / "build/html"
out.mkdir(parents=True, exist_ok=True)
bad = 0
for nb in sorted((root / "notebooks").glob("[0-9A][0-9]*_*.py")):
    if want and nb.name.split("_")[0] not in want:
        continue
    away = data.out_of_reach(nb.read_text(encoding="utf-8"))
    if away: print(f"skip {nb.name:48s} data not reachable from this machine: {', '.join(away)}", flush=True); continue
    t = time.time()
    chk = subprocess.run([sys.executable, "-m", "marimo", "check", str(nb)], capture_output=True, text=True, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "marimo", "export", "html", str(nb), "-o", str(out / (nb.stem + ".html")), "--force"],
                       capture_output=True, text=True, encoding="utf-8")
    ok = r.returncode == 0 and chk.returncode == 0
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {nb.name:48s} {time.time() - t:6.1f} s", flush=True)
    if not ok:
        print((chk.stdout + chk.stderr)[-1500:], (r.stdout + r.stderr)[-3000:])
sys.exit(bool(bad))
