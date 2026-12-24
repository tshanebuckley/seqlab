import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="31 Reproducible workflows")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import stats

    from seqlab import data, io, ui
    from seqlab.ui import C

    ui.set_style()
    return C, data, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("31 · Reproducible workflows: getting the same answer again", 50, [
        "describe a pipeline as a graph of steps with inputs and outputs",
        "work out what has to be rerun when something changes, and what does not",
        "use checksums and lock files to know exactly what data and software produced a result",
        "name the things that make two runs differ, and control them",
        "read a real Snakemake workflow",
    ], [])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    An analysis that cannot be repeated is an anecdote. Repeating one takes four things: the same **data**, the same **software**, the same **steps in the same order**, and control of what is left to chance. This notebook is about the machinery for each, using this repository as the example: it pins its data by checksum, its software by a lock file, and its results by snapshots.

    ## 1. A pipeline is a graph

    Each step reads some files and writes others. Write down only that, for every step, and the order of execution follows: a step can run when its inputs exist. This is what Make (1976), Snakemake and Nextflow all do. Two small pipelines:
    """)


@app.cell
def _(mo):
    from seqlab.projects import p31
    import hashlib, re
    from pathlib import Path

    flow_ui = mo.ui.dictionary({"flow": mo.ui.dropdown({"RNA-seq (pipelines/rnaseq.sh)": "rnaseq", "Variant calling": "variants"}, value="RNA-seq (pipelines/rnaseq.sh)", label="Workflow")})
    flow_ui
    return Path, flow_ui, hashlib, p31, re


@app.cell
def _(flow_ui, mo, p31):
    rules = p31.RNASEQ if flow_ui.value["flow"] == "rnaseq" else p31.VARIANTS
    sources = sorted({n for needs in rules.values() for n in needs if n not in rules})
    changed_ui = mo.ui.multiselect(sources + list(rules), value=[sources[0]], label="What changed since the last run?")
    changed_ui
    return changed_ui, rules, sources


@app.cell(hide_code=True)
def _(C, changed_ui, mo, p31, plt, rules, sources):
    _order = p31.run_order(rules); _stale = p31.stale(rules, set(changed_ui.value)); _depth = {s: 0 for s in sources}
    for _n in _order: _depth[_n] = 1 + max(_depth[d] for d in rules[_n])
    _cols = {}
    for _n, _d in _depth.items(): _cols.setdefault(_d, []).append(_n)
    _pos = {n: (d * 2.6, -(i - (len(v) - 1) / 2) * 1.2) for d, v in _cols.items() for i, n in enumerate(sorted(v))}; _fig, _ax = plt.subplots(figsize=(11, 3.4))
    for _n, _needs in rules.items():
        for _d in _needs: _ax.annotate("", _pos[_n], _pos[_d], arrowprops=dict(arrowstyle="-|>", color=C["orange"] if (_d in _stale or _d in changed_ui.value) and _n in _stale else C["light"], lw=1.6, shrinkA=28, shrinkB=28))
    for _n, (_x, _y) in _pos.items(): _ax.text(_x, _y, _n.replace("_", "\n"), ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", facecolor=C["gold"] if _n in changed_ui.value else C["orange"] if _n in _stale else "white" if _n in rules else C["light"], edgecolor="k"))
    _ax.set(xlim=(-1, max(p[0] for p in _pos.values()) + 1), ylim=(min(p[1] for p in _pos.values()) - 0.8, max(p[1] for p in _pos.values()) + 0.8)); _ax.axis("off")
    mo.vstack([_fig, mo.md(f"Grey: source files. Gold: changed. Orange: must be made again (**{len(_stale)} of {len(rules)}** steps). White: still valid.\n\nA valid order for a full run: " + " → ".join(f"`{n}`" for n in _order) + "\n\nOrder for this change: " + (" → ".join(f"`{n}`" for n in _order if n in _stale) or "nothing to do"))])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two consequences that a shell script (which always runs everything, in the order written) does not give you:

    - **Only what is stale is rerun.** Change the transcripts in the RNA-seq workflow: the trimming of the reads is still valid and is not repeated.
    - **Independent steps can run at the same time.** Steps in the same column of the picture do not need each other.

    ## 2. How does the engine know that something changed?

    Make compares file modification times: an output older than one of its inputs is stale. That is fast and fragile: copying a file, checking out a repository or touching a file changes times without changing content. The sturdier test is a **checksum** of the content: a short fingerprint that changes if a single bit does.
    """)


@app.cell
def _(mo):
    check_ui = mo.ui.text("ACGTACGTAC", label="Content of a file")
    check_ui
    return (check_ui,)


@app.cell(hide_code=True)
def _(check_ui, hashlib, mo):
    _a = hashlib.sha256(check_ui.value.encode()).hexdigest(); _b = hashlib.sha256((check_ui.value[:-1] + ("A" if check_ui.value[-1:] != "A" else "C")).encode()).hexdigest()
    mo.md(f"SHA-256 of what you typed:\n\n`{_a}`\n\nwith the last letter changed:\n\n`{_b}`\n\n{sum(x != y for x, y in zip(_a, _b))} of 64 characters differ. A checksum says nothing about *what* changed, only whether anything did, and that is exactly what a cache needs.")


@app.cell(hide_code=True)
def _(mo, np, ui):
    hash_map, _view = ui.formula_map({
        "pairs": dict(tex=r"\text{pairs of files}=\frac{n(n-1)}{2},\qquad n=10^{\tangle{e}}", symbol=r"\log_{10}\text{pairs}", fn=lambda e: float(2 * e - np.log10(2)), label="log10 of the number of pairs"),
        "clash": dict(tex=r"\log_{10}P(\text{any two share a checksum})\approx \use{pairs}-\tangle{b}\cdot\log_{10}2", symbol=r"\log_{10}P", fn=lambda pairs, b: float(min(pairs - b * np.log10(2), 0)), label="0 means certain, −9 one in a billion"),
    }, dict(e=ui.num(6, 1, 18, 1, "e", "files, as a power of ten"), b=ui.num(256, 16, 256, 8, "b", "bits in the checksum")))
    mo.vstack([mo.md("**Can two different files share a checksum?** With b bits there are 2ᵇ possible values, and each pair of files matches by accident with probability 2⁻ᵇ. Set b to 32, the size of a CRC: among a million files a clash is all but certain. At 256 bits it never happens by accident. This counts accidents only: MD5 has 128 bits and is safe against chance, yet clashes can be built on purpose."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A step's result can be reused if nothing that determines it has changed: the content of its inputs, its parameters, and the version of the tool. Hash those together and you have a **cache key** (a task in the project). Nextflow's `-resume` and Snakemake's rerun triggers work this way.

    This repository does the same for data. Every dataset is listed with the checksum it had when the notebooks were written, and a download that does not match is refused:
    """)


@app.cell
def _(Path, data, mo, re):
    registry = data.registry()
    pinned = registry.url.str.extract(r"/([0-9a-f]{40})/")[0].notna()
    lock = (Path(data.__file__).resolve().parents[2] / "pixi.lock")
    lock_text = lock.read_text(encoding="utf-8") if lock.exists() else ""
    n_locked = len(set(re.findall(r"^\s*- (?:conda|pypi): (\S+)", lock_text, re.M)))
    mo.md(f"**Data:** {len(registry)} datasets, {registry.mb.sum():.0f} MB, each with a SHA-256 checksum; {pinned.sum()} of the download addresses name an exact commit of the source repository, so they cannot change silently.\n\n"
          f"**Software:** `pixi.toml` says what is wanted (`numpy >=2`); `pixi.lock` records what was installed: **{n_locked}** exact package files, each with its own checksum. Anyone who installs from the lock file gets the same files.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The difference between the two software files matters. A list of requirements such as "numpy 2 or later" installs something different next year. A **lock file** names every package, including the ones you never asked for, by exact version and build. Lock files pin packages for one operating system and processor; a **container** (Docker, Apptainer) goes further and freezes the whole system around them, which is what makes a pipeline run the same on a laptop and a cluster.

    ## 3. What still differs between two runs

    | Source | Example in this course | Control |
    |---|---|---|
    | Random numbers | simulations, k-means starts, permutation tests | a fixed seed, passed explicitly (`np.random.default_rng(0)`) |
    | Order of threads | sums of floating-point numbers in a different order differ in the last digits; some aligners output reads in thread order | one thread, or tools with deterministic output; compare with a tolerance |
    | Order of files or keys | `ls` order, dictionary order, sorting that depends on the language setting | sort explicitly |
    | Linear algebra library | the sign of an eigenvector, the last digits of an SVD | compare up to sign; pin the library |
    | The outside world | a database queried today and next year (notebook 18) | save the answer with its date and version |
    | The person | steps done by hand, in a different order | script everything, including the figures |

    Bit-for-bit identity is often not attainable and rarely needed. What is needed is that the **conclusions** are stable, and a way to notice when they are not. This repository's version of that is `pixi run snapshot`: it reruns every notebook and compares about a thousand computed values with those recorded, with a small tolerance.
    """)


@app.cell
def _(Path, data, mo):
    snap_dir = Path(data.__file__).resolve().parents[2] / "tests" / "snapshots"
    mo.md(f"`tests/snapshots/` holds one file of pinned values for each of **{len(list(snap_dir.glob('*.json'))) if snap_dir.exists() else 0}** notebooks. (How many values is not stated here on purpose: this notebook is itself pinned, and a number that changes whenever a snapshot is recorded could never match its own record.)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. A real workflow file

    `workflows/Snakefile` in this repository expresses the RNA-seq steps of `pipelines/rnaseq.sh` as rules. It needs the optional command-line environment: `pixi run -e cli workflow` (add `-n` for a dry run that only lists what would be done).
    """)


@app.cell(hide_code=True)
def _(Path, data, mo):
    _f = Path(data.__file__).resolve().parents[2] / "workflows" / "Snakefile"
    mo.md("```python\n" + (_f.read_text(encoding="utf-8") if _f.exists() else "# workflows/Snakefile not found") + "\n```")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What happened when it was run while this notebook was written:

    | Command | Result |
    |---|---|
    | first run | 5 jobs: `trim`, `index`, `quant`, `summary`, `all` |
    | run again | "Nothing to be done (all requested files are present and up to date)" |
    | after `touch` on the read file, dry run | 4 jobs: `trim`, `quant`, `summary`, `all`. The index is not rebuilt: it does not depend on the reads |

    That is section 1, on real tools. Three more things such a file gives you that a shell script does not: a log per step, a record of which version of each rule made each file, and a place (`conda:` or `container:` lines per rule) to pin the software of every step separately.

    ## 5. A short checklist

    | For someone else to repeat your analysis they need | Minimum |
    |---|---|
    | The data | accession numbers, or files with checksums |
    | The software | a lock file or container, not a list of names |
    | The steps | a workflow file or script that runs from raw data to figures without manual edits |
    | The parameters | in a configuration file under version control, not in someone's memory |
    | The randomness | seeds |
    | Evidence that it worked | the expected key numbers, so that a rerun can be checked |

    Reproducible is not the same as right. A pipeline that repeats exactly can repeat a mistake exactly. It is the precondition for finding the mistake.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("In the RNA-seq workflow, the transcript file is replaced by a new version. Which steps must run again?", ["All of them", "index, quant and summary, but not the trimming", "Only index", "Only summary"], 1, "Trimming depends on the reads alone."),
        ui.quiz("A requirements file says `pandas>=2`. Two people install it a year apart. They", ["Get the same software", "May get different versions of pandas and of everything it depends on", "Get an error", "Get the same results by definition"], 1, "A range is not a pin. A lock file is."),
        ui.quiz("Two runs of the same pipeline on the same data give p-values that differ in the eighth digit. The likely cause is", ["A bug", "Floating-point sums in a different order (threads, library); harmless if conclusions are compared with a tolerance", "Different data", "A wrong seed"], 1, "Floating-point addition is not associative."),
        ui.quiz("Why is a checksum a better test for 'has this input changed?' than the file's modification time?", ["It is faster", "Times change when files are copied or checked out even if the content is identical, and can stay the same when it is not", "It is shorter", "Times are not stored"], 1, "Content is what determines the result."),
        mo.md("## Limits"), ui.limitations("31"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Add a step `multiqc` to the RNA-seq rules that needs `trimmed` and `quant`. Where does it come in the run order? What makes it stale?
    2. Write a function that runs a rules dictionary for real: each rule has a Python function, results are cached under their cache key, and a second run does nothing.
    3. Change one byte of a dataset in `data/` and call `data.fetch` on it after deleting the file. What happens? (Then restore it.)
    4. Run `pixi run -e cli workflow --dag` and compare the graph with section 1.
    5. Find a step in one of the notebooks whose result depends on a random seed, change the seed, and run `pixi run snapshot` for that notebook. Which pinned values move, and do the conclusions?
    6. **Real tools:** Snakemake, Nextflow and nf-core, WDL/Cromwell, CWL; conda-lock, pixi, uv; Docker, Apptainer; DVC and git-annex for data; `pytest` and snapshot testing; Zenodo for archiving a release with a DOI.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form31, view31 = panel.editor("P31")
    view31
    return (form31,)


@app.cell(hide_code=True)
def _(form31, panel):
    panel.result("P31", form31)


if __name__ == "__main__":
    app.run()
