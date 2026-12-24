import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A06 Genome rearrangements")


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
    return C, data, io, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A06 · Are there fragile regions in genomes? Sorting by reversals", 50, [
        "count breakpoints, and see why they are a lower bound on the work needed",
        "compute a 2-break distance by counting cycles in a graph of two genomes",
        "find synteny blocks between two real sequences with shared k-mers",
    ], ["zika_genomes"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Genomes as permutations

    Over millions of years, chromosomes break and rejoin. Human and mouse share most of their genes, but in a different
    order and orientation. Hide the sequence and write each conserved block as a signed number: `(+1 −4 +3 +2)` means
    block 4 is present but flipped, and blocks 2 and 3 have swapped places.

    A **reversal** takes a stretch and turns it round, flipping the signs. The question is how few reversals turn one
    genome into the other.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch06 import alternating_cycles, breakpoints, colored_edges, greedy_sorting, shared_kmers, two_break_distance

    perm_in = mo.ui.text("+1 -7 +6 -10 +9 -8 +2 -11 -3 +5 +4", label="A signed permutation", full_width=True)
    perm_in
    return (
        alternating_cycles,
        breakpoints,
        colored_edges,
        greedy_sorting,
        perm_in,
        shared_kmers,
        two_break_distance,
    )


@app.cell
def _(breakpoints, greedy_sorting, mo, perm_in):
    P = [int(x) for x in perm_in.value.replace("(", "").replace(")", "").split()] or [1, -7, 6]
    steps = greedy_sorting(P)
    mo.vstack([mo.md(f"**{breakpoints(P)} breakpoints**, and greedy sorting needs **{len(steps)} reversals**:"),
               mo.md("```\n" + "\n".join("(" + " ".join(f"{x:+d}" for x in s) + ")" for s in [P] + steps[:14]) + ("\n…" if len(steps) > 14 else "") + "\n```")])
    return P, steps


@app.cell(hide_code=True)
def _(C, P, breakpoints, plt, steps):
    _fig, _ax = plt.subplots(figsize=(9, 2.6)); _b = [breakpoints(s) for s in [P] + steps]
    _ax.plot(_b, "o-", color=C["blue"], label="Breakpoints"); _ax.plot(range(len(_b)), [max(len(_b) - 1 - i, 0) for i in range(len(_b))], "--", color=C["grey"], label="Reversals still to come")
    _ax.set(xlabel="Reversals applied", ylabel="Count", title="A reversal removes at most two breakpoints, so breakpoints / 2 is a lower bound"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A permutation with no breakpoints is already sorted, and one reversal changes at most two of them. So you need at
    least half as many reversals as there are breakpoints. Greedy sorting (BA6A) stays well above that: it fixes one
    position at a time and does not look ahead.

    ## 2. Two genomes, one graph

    The clean way to measure the distance uses a different operation. A **2-break** cuts two connections and rejoins the
    four loose ends the other way. Reversals, translocations, fusions and fissions are all 2-breaks.

    Write each genome as coloured edges between block ends, lay the two sets on top of each other, and follow the edges,
    alternating colours. The result is a set of cycles. If the genomes were identical you would get one small cycle per
    block. Every 2-break can raise the number of cycles by at most one, so:
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The 2-break distance", [
        (r"\text{blocks}=n", "Both genomes are built from the same n blocks."),
        (r"\text{identical genomes}\Rightarrow \text{cycles}=n", "Each block's two ends form one short cycle of its own."),
        (r"\Delta\text{cycles}\le 1\ \text{per 2-break}", "Cutting and rejoining can split one cycle into two, and no more."),
        (r"d(P,Q)=n-\text{cycles}(P,Q)", "So the distance is exactly how far the graph is from being fully broken up."),
    ])


@app.cell
def _(mo):
    two = mo.ui.dictionary({"p": mo.ui.text("(+1 +2 +3 +4 +5 +6)", label="Genome P"), "q": mo.ui.text("(+1 -3 -6 -5)(+2 -4)", label="Genome Q")})
    mo.hstack(list(two.values()), justify="start", gap=2)
    return (two,)


@app.cell
def _(alternating_cycles, colored_edges, mo, two, two_break_distance):
    import re as _re

    _read = lambda s: [[int(x) for x in c.split()] for c in _re.findall(r"\(([^)]*)\)", s)] or [[1]]
    GP, GQ = _read(two["p"].value), _read(two["q"].value)
    _red, _blue = colored_edges(GP), colored_edges(GQ)
    _cycles = alternating_cycles(_red, _blue)
    cycle_sizes = sorted((len(c) // 2 for c in _cycles), reverse=True)
    mo.hstack([mo.stat(sum(map(len, GP)), label="Blocks"), mo.stat(len(_cycles), label="Cycles"),
               mo.stat(two_break_distance(GP, GQ), label="2-break distance", caption="blocks − cycles"),
               mo.stat(str(cycle_sizes), label="Cycle sizes")], justify="start", gap=1.5)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What the distance can and cannot tell you (simulation)

    Apply a known number of random reversals to a tidy genome and ask whether the distance recovers that number.
    """)


@app.cell
def _(mo):
    sim = mo.ui.dictionary({"blocks": mo.ui.slider(20, 200, step=10, value=60, label="Blocks", show_value=True),
                            "most": mo.ui.slider(10, 300, step=10, value=150, label="Reversals to try", show_value=True)})
    mo.hstack(list(sim.values()), justify="start", gap=2)
    return (sim,)


@app.cell
def _(C, breakpoints, np, pd, plt, sim, two_break_distance):
    _rng = np.random.default_rng(0); _n = sim.value["blocks"]; _g = [list(range(1, _n + 1))]; _rows = []
    for _k in range(1, sim.value["most"] + 1):
        _i, _j = sorted(_rng.choice(_n, 2, replace=False)); _c = _g[0]; _c[_i:_j + 1] = [-x for x in reversed(_c[_i:_j + 1])]
        if _k % max(sim.value["most"] // 40, 1) == 0: _rows.append({"reversals applied": _k, "2-break distance": two_break_distance([list(range(1, _n + 1))], [list(_c)]), "breakpoints": breakpoints(_c)})
    saturation = pd.DataFrame(_rows)
    _fig, _ax = plt.subplots(figsize=(8, 3.2)); _ax.plot(saturation["reversals applied"], saturation["2-break distance"], "o-", color=C["blue"], label="2-break distance")
    _ax.plot(saturation["reversals applied"], saturation["breakpoints"] / 2, "s--", color=C["orange"], label="Breakpoints / 2")
    _ax.plot([0, sim.value["most"]], [0, sim.value["most"]], "k:", label="If every reversal were visible")
    _ax.set(xlabel="Reversals actually applied", ylabel="Estimate", title=f"{_n} blocks"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The estimate tracks the truth while the genome is close to tidy, then flattens. Beyond roughly one reversal per block
    it cannot rise further, because the graph has run out of cycles to break. **Any distance between two shuffled genomes
    is a lower bound, and a badly biased one once they are far apart.** The same is true of every evolutionary distance
    in notebook A07, and it is why distant species are compared with trees built from many genes, not from gene order.

    ## 4. Real sequence: finding the blocks

    The chapter assumes the blocks are known. In practice you have to find them, and `shared_kmers` (BA6E) is how: every
    position where the same word occurs in both genomes, on either strand. Here are two Zika genomes from different
    continents.
    """)


@app.cell
def _(data, io, mo):
    zika = {k: v.upper() for k, v in io.read_fasta(data.fetch("zika_genomes")).items()}
    zika_names = list(zika)
    dot = mo.ui.dictionary({"a": mo.ui.dropdown(zika_names, value=zika_names[0], label="Genome on x"),
                            "b": mo.ui.dropdown(zika_names, value=zika_names[2], label="Genome on y"),
                            "k": mo.ui.slider(8, 24, step=2, value=16, label="k", show_value=True)})
    mo.hstack(list(dot.values()), justify="start", gap=1.5)
    return dot, zika


@app.cell
def _(C, dot, mo, np, plt, shared_kmers, zika):
    _a, _b = zika[dot["a"].value].replace("N", ""), zika[dot["b"].value].replace("N", "")
    shared = shared_kmers(dot["k"].value, _a, _b)
    _fig, _ax = plt.subplots(figsize=(5.4, 5)); _x = np.array([p[0] for p in shared]); _y = np.array([p[1] for p in shared])
    _diag = np.abs(_x - _y - np.median(_x - _y)) < 60
    _ax.scatter(_x[_diag] / 1e3, _y[_diag] / 1e3, s=1, color=C["blue"], rasterized=True); _ax.scatter(_x[~_diag] / 1e3, _y[~_diag] / 1e3, s=3, color=C["orange"], rasterized=True)
    _ax.set(xlabel=f"{dot['a'].value} (kb)", ylabel=f"{dot['b'].value} (kb)", title=f"{len(shared):,} shared {dot['k'].value}-mers")
    mo.vstack([_fig, mo.md(f"**{_diag.mean():.1%}** of the shared words lie on one diagonal. The scattered ones are short repeats, not rearrangements.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One unbroken diagonal means one synteny block: these genomes differ by substitutions, not by order. That is normal
    for a virus with a single short genome, and the method draws the same picture at any scale. Between two mammals the
    plot breaks into hundreds of diagonal segments, each one a block, and the chapter's algebra starts there.

    Pick two distant genomes above and the diagonal thins out as k rises: fewer exact words survive the substitutions.
    Real synteny finders (`MUMmer`, `LASTZ`, `SibeliaZ`) chain inexact matches for that reason.

    ## 5. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick06 = bench.picker(6)
    pick06
    return bench, pick06


@app.cell
def _(bench, pick06):
    form06, view06 = bench.editor(pick06.value)
    view06
    return (form06,)


@app.cell
def _(bench, form06, pick06):
    bench.result(pick06.value, form06)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two genomes of 300 blocks give 180 alternating cycles. The 2-break distance is",
                ["180", "120", "300", "480"], 1, "blocks − cycles = 300 − 180 = 120."),
        ui.quiz("The random breakage model says breakpoints fall uniformly along the genome. Comparative data disagree. What does that imply?",
                ["The distances are wrong", "Some regions break far more often than others: fragile regions", "Reversals are rare", "Blocks are too large"], 1,
                "That observation is the chapter's title question, and the reason the model was revised."),
        mo.md("## Limits"), ui.limitations("A06"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In the saturation plot, where does the curve leave the diagonal? Repeat with 200 blocks. How does the turning point scale?
    2. Make a dot plot of one Zika genome against its own reverse complement. What would an inverted repeat look like?
    3. Implement BA6D and check that each step of its output really is one 2-break away from the next.
    4. **Real tools:** MUMmer, minimap2 and D-GENIES for dot plots; SibeliaZ and progressiveCactus for blocks; GRIMM and UniMoG for distances.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A06

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A06.py` and marked with `pixi run grade A06`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA06, viewA06 = panel.editor("A06")
    viewA06
    return (formA06,)


@app.cell(hide_code=True)
def _(formA06, panel):
    panel.result("A06", formA06)


if __name__ == "__main__":
    app.run()
