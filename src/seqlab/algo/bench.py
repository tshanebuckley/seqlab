"""The practice bench shown in each chapter notebook. Three calls, one per notebook cell, because marimo reads widgets one cell later."""
from __future__ import annotations

import tempfile
from pathlib import Path

import marimo as mo
import pandas as pd

from . import CHAPTERS, NOTEBOOKS, PROBLEMS, run


def of(chapter: int): return [p for p in PROBLEMS.values() if p.chapter == chapter]


def picker(chapter: int):
    done = run.solved(); ps = of(chapter)
    pick = mo.ui.dropdown({f"{p.id}  {p.solve.__name__}{'  ✓' if p.id in done else ''}": p.id for p in ps}, value=next(f"{p.id}  {p.solve.__name__}{'  ✓' if p.id in done else ''}" for p in ps), label="Problem", searchable=True)
    return pick


def editor(pid: str):
    """Everything about one problem. Read `.value` one cell later and pass it to `result`."""
    p = PROBLEMS[pid]
    form = mo.ui.dictionary({
        "code": mo.ui.code_editor(run.code_for(pid), language="python", min_height=220, label=f"Your solution (saved as solutions/{pid}.py)"),
        "test": mo.ui.run_button(label="Save and test", kind="success"),
        "file": mo.ui.file(filetypes=[".txt"], label="Rosalind dataset"),
        "solve": mo.ui.run_button(label="Run my code on this file"),
    })
    return form, mo.vstack([
        mo.md(f"### [{pid} on Rosalind]({p.url})\n\n{p.ask}\n\n*Aim for* {p.cost}."), form["code"],
        mo.hstack([form["test"], form["file"], form["solve"]], justify="start", align="end", gap=2),
        mo.accordion({"Hint": mo.md(p.hint), "One reference solution (try yourself first)": mo.md(f"```python\n{p.source}```")}),
    ])


def result(pid: str, form):
    v = form.value; p = PROBLEMS[pid]
    if v["test"]:
        run.save(pid, v["code"])
        with mo.status.spinner("Testing …"): r = run.check(pid)
        if r["ok"]: return mo.callout(mo.md(f"**All {r['total']} tests passed.** Now download the dataset from [Rosalind]({p.url}), choose the file above, and run your code on it. Rosalind limits how long you have after downloading, so test first and download last."), kind="success")
        parts = [mo.md(f"**{r.get('passed', 0)} of {len(run.SIZES)} tests passed.**" + ("" if r.get("error") else " This one failed" + (" (other answers can be right too, but this is not one):" if r.get("any") else ":")))]
        for k, name in (("error", "Error"), ("data", "Dataset"), ("got", "Your answer"), ("want", "Reference answer"), ("printed", "Printed")):
            if r.get(k): parts.append(mo.md(f"{name}\n\n```text\n{r[k][:1500]}\n```"))
        return mo.callout(mo.vstack(parts), kind="warn")
    if v["solve"]:
        if not v["file"]: return mo.callout("Choose the downloaded file first.", kind="warn")
        run.save(pid, v["code"])
        with tempfile.TemporaryDirectory() as d, mo.status.spinner("Running …"):
            f = Path(d) / "dataset.txt"; f.write_bytes(v["file"][0].contents); r = run.launch("solve", pid, f, timeout=280)
        if not r["ok"]: return mo.callout(mo.md(f"```text\n{r['error'][:1500]}\n```"), kind="danger")
        note = "It agrees with the reference solution." if r["agrees"] else "**It differs from the reference solution.** Check it before you submit."
        return mo.callout(mo.vstack([mo.md(f"Finished in {r['seconds']:.2f} s. {note}"), mo.download(r["answer"].encode(), filename=f"{pid.lower()}_answer.txt", label="Download the answer"), mo.md(f"```text\n{r['answer'][:3000]}\n```")]), kind="success" if r["agrees"] else "warn")
    return mo.md("*Write your function, then press **Save and test**.*")


def overview(chapter: int | None = None):
    done = run.solved(); ps = of(chapter) if chapter else list(PROBLEMS.values())
    d = pd.DataFrame([dict(problem=p.id, solved="✓" if p.id in done else "", task=p.ask, cost=p.cost, notebook=NOTEBOOKS[p.chapter][:3]) for p in ps])
    return mo.vstack([mo.md(f"**{sum(p.id in done for p in ps)} of {len(ps)} solved.**"), mo.ui.table(d, selection=None, page_size=14, show_column_summaries=False, wrapped_columns=["task", "cost"])])


__all__ = ["CHAPTERS", "picker", "editor", "result", "overview"]
