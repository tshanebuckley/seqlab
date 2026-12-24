"""Shared teaching UI: a self-contained quiz widget, plot style and reference tables."""
from __future__ import annotations

from pathlib import Path

import anywidget
import marimo as mo
import matplotlib.pyplot as plt
import pandas as pd
import traitlets

# Okabe-Ito colours: distinguishable with common colour-vision deficiencies.
C = dict(blue="#0072B2", orange="#D55E00", green="#009E73", purple="#9A4F80",
         gold="#B87A00", sky="#56B4E9", grey="#8A8A8A", light="#D0D0D0", black="#222222")
CYCLE = [C[k] for k in ("blue", "orange", "green", "purple", "gold", "sky", "grey")]


def set_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (7, 3.8), "figure.dpi": 110, "savefig.dpi": 160,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=CYCLE),
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "image.cmap": "viridis",
    })


class Quiz(anywidget.AnyWidget):
    """Multiple-choice question with instant feedback. `picked` syncs back to Python."""
    question = traitlets.Unicode().tag(sync=True)
    options = traitlets.List().tag(sync=True)
    answer = traitlets.Int().tag(sync=True)
    why = traitlets.Unicode().tag(sync=True)
    picked = traitlets.Int(-1).tag(sync=True)

    _esm = """
    function render({ model, el }) {
      el.classList.add("sl-quiz");
      const q = document.createElement("p"); q.className = "q"; q.textContent = model.get("question"); el.append(q);
      const fb = document.createElement("p"); fb.className = "fb"; fb.setAttribute("role", "status");
      const btns = model.get("options").map((t, i) => {
        const b = document.createElement("button"); b.type = "button"; b.textContent = t;
        b.onclick = () => { model.set("picked", i); model.save_changes(); paint(); };
        el.append(b); return b;
      });
      el.append(fb);
      function paint() {
        const p = model.get("picked"), a = model.get("answer");
        btns.forEach((b, i) => { b.className = i === p ? (i === a ? "ok" : "no") : ""; });
        fb.textContent = p < 0 ? "" : (p === a ? "\\u2713 Correct. " + model.get("why") : "\\u2717 Not quite. Try another option.");
      }
      paint(); model.on("change:picked", paint);
    }
    export default { render };
    """
    _css = """
    .sl-quiz{border:1px solid #8886;border-radius:8px;padding:12px 16px;margin:6px 0;max-width:720px;font-family:inherit}
    .sl-quiz .q{font-weight:600;margin:0 0 8px}
    .sl-quiz button{display:block;width:100%;text-align:left;margin:5px 0;padding:8px 12px;border-radius:6px;border:1px solid #8886;background:transparent;color:inherit;cursor:pointer;font:inherit}
    .sl-quiz button:hover,.sl-quiz button:focus-visible{border-color:#0072B2;outline:none;box-shadow:0 0 0 1px #0072B2}
    .sl-quiz button.ok{border-color:#009E73;background:#009E7326}
    .sl-quiz button.no{border-color:#D55E00;background:#D55E0026}
    .sl-quiz .fb{margin:8px 0 0;min-height:1.3em}
    """


def quiz(question: str, options: list[str], answer: int, why: str):
    """`answer` is the 0-based index of the correct option. The options are shown in a fixed shuffled order,
    so that the position of the right answer carries no information."""
    import hashlib
    import random
    order = list(range(len(options))); random.Random(int(hashlib.sha1(question.encode()).hexdigest()[:8], 16)).shuffle(order)
    return mo.ui.anywidget(Quiz(question=question, options=[options[i] for i in order], answer=order.index(answer), why=why))


def analyses() -> pd.DataFrame:
    """The full reference table of analyses, with limitations and the notebook that covers each."""
    return pd.read_csv(Path(__file__).parent / "analyses.csv", dtype=str).fillna("")


def limitations(notebook: str):
    """Reference rows covered by one notebook, for the end of that notebook."""
    d = analyses()
    d = d[d.notebook.str.startswith(notebook)][["analysis", "best_data", "limitations", "depth"]]
    return mo.ui.table(d, selection=None, pagination=False, show_column_summaries=False,
                       wrapped_columns=["analysis", "best_data", "limitations"], label="What each analysis can and cannot tell you")


def bh(p):
    """Benjamini-Hochberg adjusted p-values (derived step by step in notebook 01)."""
    import numpy as np
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * len(q) / np.arange(1, len(q) + 1)
    adj = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    tmp = np.empty_like(adj)
    tmp[order] = adj
    out[ok] = tmp
    return out


def header(title: str, minutes: int, goals: list[str], datasets: list[str] = ()):
    """Standard opening block of a notebook."""
    from . import data
    items = [mo.md(f"# {title}\n\n*About {minutes} minutes.* After this notebook you will be able to:\n\n"
                   + "\n".join(f"- {g}" for g in goals))]
    if datasets:
        items.append(mo.accordion({"Data used here (downloaded on first run)": mo.ui.table(
            data.describe(*datasets), selection=None, pagination=False, show_column_summaries=False)}))
    return mo.vstack(items)


# ------------------------------------------------------------- wigglystuff helpers
# https://github.com/koaning/wigglystuff. The formula widgets load KaTeX from a CDN, so each one
# comes with a plain version that marimo renders itself: it also works offline and in print.
def play(label: str, stop: int, value: int = 0, step: int = 1, ms: int = 350):
    """A slider with a play button. Returns (widget, thing to display); read `widget.value["value"]`."""
    from wigglystuff import PlaySlider
    w = mo.ui.anywidget(PlaySlider(value=value, min_value=0, max_value=stop, step=step, interval_ms=ms, width=360))
    return w, mo.hstack([mo.md(f"**{label}**"), w], justify="start", align="center", gap=1)


def derivation(title: str, steps: list[tuple[str, str]], height: int = 330):
    """Step through a derivation line by line. `steps` holds (LaTeX, plain-language reason) pairs."""
    from wigglystuff import FormulaAnimation
    w = FormulaAnimation(title=title, steps=[{"tex": t, "note": n} for t, n in steps], height=height)
    plain = "\n\n".join(f"{i}. {n}\n\n$$\n{t}\n$$" for i, (t, n) in enumerate(steps, 1))
    return mo.vstack([mo.ui.anywidget(w), mo.accordion({"All steps at once (also works offline)": mo.md(plain)})])


def formula_map(formulas: dict, parameters: dict, notes: dict | None = None):
    """Formulas joined by arrows, with draggable numbers. Returns (widget, thing to display)."""
    import re

    from wigglystuff import FormulaDAG
    w = mo.ui.anywidget(FormulaDAG(formulas, parameters=parameters, notes=notes or {}))
    tex = {k: v if isinstance(v, str) else v["tex"] for k, v in formulas.items()}
    sym = {k: v["symbol"] if isinstance(v, dict) and "symbol" in v else tex[k].split("=")[0].strip() for k, v in formulas.items()}
    lines = []
    for t in tex.values():
        t = re.sub(r"\\use\{(\w+)\}", lambda m: "{" + sym[m[1]] + "}", t)
        t = re.sub(r"\\tangle\{(\w+)\}", lambda m: "{" + parameters[m[1]].get("symbol", m[1]) + "}", t)
        lines.append("$$\n" + re.sub(r"\\note\{\w+\}", "", t) + "\n$$")
    return w, mo.vstack([w, mo.accordion({"The formulas as text (also works offline)": mo.md("\n\n".join(lines))})])


def num(value, lo, hi, step, symbol, label, digits=None):
    """One draggable number for `formula_map`."""
    d = dict(value=value, min_value=lo, max_value=hi, step=step, symbol=symbol, label=label)
    d["digits"] = digits if digits is not None else (0 if float(step).is_integer() else 1)
    return d
