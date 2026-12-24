"""The project panel at the end of a notebook: brief, tasks, an editor and a grade button."""
import marimo as mo
import pandas as pd

from . import PROJECTS, core


_LOADED: dict[str, str] = {}          # what each editor showed when it was opened


def editor(pid: str):
    p = PROJECTS[pid]; _LOADED[pid] = core.code_for(pid)
    form = mo.ui.dictionary({"code": mo.ui.code_editor(_LOADED[pid], language="python", min_height=320, label=f"solutions/{pid}.py (you can also edit this file in your own editor)"),
                             "grade": mo.ui.run_button(label="Save and grade", kind="success")})
    tasks = pd.DataFrame([{"function": t.name, "points": t.points, "task": t.ask} for t in p.tasks])
    return form, mo.vstack([
        mo.md(f"## Project {pid}: {p.title}\n\n{p.brief}\n\n**{p.total} points.** From a terminal: `pixi run project {pid}`, then `pixi run grade {pid}`."),
        mo.ui.table(tasks, selection=None, pagination=False, show_column_summaries=False, wrapped_columns=["task"]),
        form["code"], form["grade"],
        mo.accordion({f"Hint for {t.name}": mo.md(t.hint) for t in p.tasks}),
        mo.accordion({"Reference solutions (try first)": mo.md("\n\n".join(f"```python\n{t.source}```" for t in p.tasks))}),
    ])


def result(pid: str, form):
    v = form.value
    if not v["grade"]: return mo.md("*Write your functions, then press **Save and grade**.*")
    core.solutions().mkdir(parents=True, exist_ok=True); path = core.solutions() / f"{pid}.py"; note = ""
    on_disk = path.read_text(encoding="utf-8") if path.exists() else None; loaded = _LOADED.get(pid)
    if on_disk is not None and on_disk != loaded and v["code"] == loaded:
        note = f"*`solutions/{pid}.py` was changed outside this notebook, so that file was graded as it is. Rerun the cell above to load it into the editor.*"     # never overwrite work done in another editor
    else:
        if on_disk is not None and on_disk not in (loaded, v["code"]):
            path.with_suffix(".backup.py").write_text(on_disk, encoding="utf-8"); note = f"*The file was also changed outside this notebook. That version was kept as `solutions/{pid}.backup.py`.*"
        path.write_text(v["code"], encoding="utf-8"); _LOADED[pid] = v["code"]
    with mo.status.spinner("Grading …"): r = core.grade(pid)
    if "error" in r: return mo.callout(mo.md(f"```text\n{r['error'][:1500]}\n```"), kind="danger")
    table = pd.DataFrame([{"function": t["task"], "marks": f"{t['earned']:g} / {t['points']}", "feedback": t["message"]} for t in r["tasks"]])
    done = r["earned"] == r["total"]
    return mo.callout(mo.vstack([mo.md(f"**{r['earned']:g} of {r['total']} points.**" + (" Project complete." if done else "") + ("\n\n" + note if note else "")),
                                 mo.ui.table(table, selection=None, pagination=False, show_column_summaries=False, wrapped_columns=["feedback"])]), kind="success" if done else "warn")
