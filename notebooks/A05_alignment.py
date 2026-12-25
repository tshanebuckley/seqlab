import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A05 Sequence alignment")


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
    return C, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A05 · How do we compare sequences? One table, many questions", 70, [
        "fill an alignment table by hand and read the path back",
        "get global, local, fitting and overlap alignment from one function by changing where a path may start and end",
        "explain affine gaps, and align two real proteins",
        "halve a problem the way linear-space alignment does",
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The table

    Every alignment in this chapter is the same calculation. Put one sequence along the top and one down the side. Each
    cell asks: how good is the best alignment of these two prefixes? Three ways to arrive:

    - diagonally, aligning two letters (score from the substitution matrix),
    - from above, a gap in the top sequence,
    - from the left, a gap in the side sequence.

    Take the best, remember which, and walk back from the end to read the alignment off.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch05 import BLOSUM62, affine_alignment, align, edit_distance, last_column, lcs, middle_edge, simple

    pair = mo.ui.dictionary({"v": mo.ui.text("GATTACA", label="v (rows)"), "w": mo.ui.text("GCATGCA", label="w (columns)"),
                             "mode": mo.ui.radio({"Global (end to end)": "global", "Local (best piece of each)": "local", "Fitting (all of w inside v)": "fitting", "Overlap (suffix of v, prefix of w)": "overlap"}, value="Global (end to end)", label="Mode")})
    mo.hstack([pair["v"], pair["w"], pair["mode"]], justify="start", gap=2)
    return (
        BLOSUM62,
        affine_alignment,
        align,
        last_column,
        middle_edge,
        pair,
        simple,
    )


@app.cell
def _(align, np, pair, simple):
    V, W = pair["v"].value.upper() or "GATTACA", pair["w"].value.upper() or "GCATGCA"
    best, row_v, row_w = align(V, W, simple(1, 1), 1, pair["mode"].value)
    n_rows, n_cols = len(V), len(W); _s = [[0] * (n_cols + 1) for _ in range(n_rows + 1)]
    for _i in range(n_rows + 1):
        for _j in range(n_cols + 1):
            _opt = ([_s[_i - 1][_j - 1] + (1 if V[_i - 1] == W[_j - 1] else -1)] if _i and _j else []) + ([_s[_i - 1][_j] - 1] if _i else []) + ([_s[_i][_j - 1] - 1] if _j else [])
            if (_i or _j): _s[_i][_j] = max(_opt + ([0] if pair["mode"].value == "local" or (pair["mode"].value in ("fitting", "overlap") and _j == 0) else []))
    table = np.array(_s)
    return V, W, best, n_cols, n_rows, row_v, row_w, table


@app.cell(hide_code=True)
def _(V, W, best, mo, n_cols, n_rows, np, plt, row_v, row_w, table):
    _fig, _ax = plt.subplots(figsize=(0.62 * (n_cols + 2), 0.52 * (n_rows + 2)))
    _ax.imshow(table, cmap="Blues", vmin=table.min() - 2, vmax=table.max() + 1)
    for (_i, _j), _v in np.ndenumerate(table): _ax.text(_j, _i, int(_v), ha="center", va="center", fontsize=8, color="white" if _v > table.max() * 0.6 else "black")
    _ax.set_xticks(range(n_cols + 1), ["-"] + list(W)); _ax.set_yticks(range(n_rows + 1), ["-"] + list(V)); _ax.set(title=f"Best score {best}"); _ax.tick_params(length=0)
    mo.vstack([_fig, mo.md(f"```\n{row_v}\n{''.join('|' if a == b else ' ' for a, b in zip(row_v, row_w))}\n{row_w}\n```")])


@app.cell(hide_code=True)
def _(mo, ui):
    nw_step, _view = ui.play("Cells filled", 77, value=77, step=1, ms=110)
    mo.vstack([mo.md("**Watch the table fill** (drag the slider to 0, then press play). Global alignment of MEANLY and PLEASANTLY with match +1, mismatch −1, gap −1. Each cell takes the best of three neighbours (orange arrows). When the table is full, the path back from the corner is the alignment."), _view])
    return (nw_step,)


@app.cell(hide_code=True)
def _(C, mo, np, nw_step, plt):
    _a, _b = "MEANLY", "PLEASANTLY"; _n = int(nw_step.value["value"]); _order = [(p, q) for p in range(len(_a) + 1) for q in range(len(_b) + 1)]; _full = np.zeros((len(_a) + 1, len(_b) + 1), int)
    for _i, _j in _order: _full[_i, _j] = -_j if _i == 0 else -_i if _j == 0 else max(_full[_i - 1, _j - 1] + (1 if _a[_i - 1] == _b[_j - 1] else -1), _full[_i - 1, _j] - 1, _full[_i, _j - 1] - 1)
    _show = np.full(_full.shape, np.nan)
    for _i, _j in _order[:_n]: _show[_i, _j] = _full[_i, _j]
    _fig, _ax = plt.subplots(figsize=(8.4, 4.6)); _ax.imshow(_show, cmap="Blues", vmin=-12, vmax=6)
    for _i, _j in _order[:_n]: _ax.text(_j, _i, int(_full[_i, _j]), ha="center", va="center", fontsize=9)
    if 0 < _n < len(_order):
        _ci, _cj = _order[_n - 1]; _ax.add_patch(plt.Rectangle((_cj - 0.5, _ci - 0.5), 1, 1, fill=False, edgecolor=C["orange"], lw=2.5))
        for _di, _dj in ((-1, -1), (-1, 0), (0, -1)):
            if _ci + _di >= 0 and _cj + _dj >= 0: _ax.annotate("", (_cj + 0.3 * _dj, _ci + 0.3 * _di), (_cj + 0.75 * _dj, _ci + 0.75 * _di), arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.5))
    _note = "The alignment appears when the table is full."
    if _n == len(_order):
        _i, _j = len(_a), len(_b); _top, _bot, _xs, _ys = "", "", [_j], [_i]
        while _i or _j:
            if _i and _j and _full[_i, _j] == _full[_i - 1, _j - 1] + (1 if _a[_i - 1] == _b[_j - 1] else -1): _top, _bot, _i, _j = _a[_i - 1] + _top, _b[_j - 1] + _bot, _i - 1, _j - 1
            elif _i and _full[_i, _j] == _full[_i - 1, _j] - 1: _top, _bot, _i = _a[_i - 1] + _top, "-" + _bot, _i - 1
            else: _top, _bot, _j = "-" + _top, _b[_j - 1] + _bot, _j - 1
            _xs.append(_j); _ys.append(_i)
        _ax.plot(_xs, _ys, color=C["green"], lw=3, alpha=0.6); _note = f"Score {_full[-1, -1]}:\n\n```text\n{_top}\n{_bot}\n```"
    _ax.set_xticks(range(len(_b) + 1), ["–"] + list(_b)); _ax.set_yticks(range(len(_a) + 1), ["–"] + list(_a)); _ax.xaxis.tick_top(); _ax.spines[["top", "right"]].set_visible(True)
    mo.vstack([_fig, mo.md(_note)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Four alignments, one difference

    Change the mode above and watch the alignment change while the table stays almost the same. The only difference
    between these problems is **where a path may begin and end for free**:

    | mode | may start | must end | used for |
    |---|---|---|---|
    | global (BA5E) | top left | bottom right | two whole genes |
    | local (BA5F) | anywhere | anywhere | a shared domain in otherwise unrelated proteins |
    | fitting (BA5H) | anywhere in v | after all of w | a read inside a genome |
    | overlap (BA5I) | anywhere in v | at the end of v | two reads that overlap at their ends |

    Local alignment gets a fourth option in every cell, the value 0: *start afresh here*. That one extra choice is the
    whole of Smith-Waterman, and it is why notebook 02 builds the same table for read alignment.

    ## 3. Affine gaps, and two real proteins

    A single mutation can delete ten letters at once, so one gap of ten should not cost ten times one gap of one. With
    **affine** gaps, opening costs σ and each further position costs ε. That needs three tables: alignments ending in a
    match, in a gap in one sequence, in a gap in the other.

    Here are the human α- and β-globin chains, which arose from one gene duplicated over 400 million years ago.
    """)


@app.cell
def _(mo):
    HBA = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    HBB = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
    gaps = mo.ui.dictionary({"open": mo.ui.slider(1, 20, value=11, label="Gap opening σ", show_value=True), "extend": mo.ui.slider(1, 10, value=1, label="Gap extension ε", show_value=True)})
    mo.hstack(list(gaps.values()), justify="start", gap=2)
    return HBA, HBB, gaps


@app.cell
def _(BLOSUM62, HBA, HBB, affine_alignment, gaps, mo):
    globin_score, globin_a, globin_b = affine_alignment(HBA, HBB, gaps["open"].value, gaps["extend"].value)
    _ident = sum(a == b for a, b in zip(globin_a, globin_b)) / len(globin_a)
    _runs = [len(r) for r in __import__("re").findall(r"-+", globin_a + " " + globin_b)]
    mo.vstack([mo.hstack([mo.stat(globin_score, label="Score", caption="BLOSUM62"), mo.stat(f"{_ident:.1%}", label="Identical positions"),
                          mo.stat(len(_runs), label="Gaps"), mo.stat(f"{max(_runs) if _runs else 0}", label="Longest gap")], justify="start", gap=2),
               mo.md("```\n" + "\n".join(f"{globin_a[i:i + 60]}\n{''.join('|' if a == b else ':' if a != '-' != b and BLOSUM62[a, b] > 0 else ' ' for a, b in zip(globin_a[i:i + 60], globin_b[i:i + 60]))}\n{globin_b[i:i + 60]}\n" for i in range(0, len(globin_a), 60)) + "```")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Around 44% of positions are identical, and the conserved blocks are the parts that hold the haem group. Set the
    extension cost equal to the opening cost and the long insertions break into many short ones: the alignment becomes
    biologically wrong while its score stays optimal for the rules you gave it. **The model is a choice, and it shows.**

    ## 4. Linear space: the trick worth knowing

    The table for two 10,000-letter proteins has $10^8$ cells. You cannot keep it, but you can keep one column: the score
    of every cell in column j needs only column j−1. That gives the score in O(n) memory, and loses the alignment, since
    backtracking needs the whole table.

    Hirschberg's answer: find one point the best path passes through, then solve the two halves the same way.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why the work only doubles", [
        (r"T(n,m)=nm", "The full table."),
        (r"T(n,m)=nm+T(i,\tfrac m2)+T(n-i,\tfrac m2)", "Find the middle column's crossing point, then recurse on both sides."),
        (r"\le nm+2\cdot\tfrac{nm}{4}+4\cdot\tfrac{nm}{8}+\dots", "Each level of recursion costs half of the one before."),
        (r"T(n,m)\le 2nm", "A sum that converges. Twice the time, and memory O(n + m) instead of nm."),
    ])


@app.cell
def _(mo):
    mid_v = mo.ui.text("PLEASANTLY", label="v"); mid_w = mo.ui.text("MEANLY", label="w")
    mo.hstack([mid_v, mid_w], justify="start", gap=2)
    return mid_v, mid_w


@app.cell
def _(C, last_column, mid_v, mid_w, middle_edge, np, plt):
    _v, _w = mid_v.value.upper() or "PLEASANTLY", mid_w.value.upper() or "MEANLY"
    _mid = len(_w) // 2
    from_start, to_end = last_column(_v, _w[:_mid]), last_column(_v[::-1], _w[_mid:][::-1])[::-1]
    edge = middle_edge(_v, _w)
    _fig, _ax = plt.subplots(figsize=(8, 3)); _r = np.arange(len(_v) + 1)
    _ax.plot(_r, from_start, "o-", color=C["blue"], label="Best score from the start to (i, middle)")
    _ax.plot(_r, to_end, "s--", color=C["orange"], label="Best score from (i, middle) to the end")
    _ax.plot(_r, from_start + to_end, "^-", color=C["purple"], label="Their sum: the best path through row i")
    _ax.axvline(edge[0][0], color=C["grey"], ls=":"); _ax.set(xlabel="Row i", ylabel="BLOSUM62 score", title=f"The best path crosses column {_mid} at row {edge[0][0]}; the middle edge is {edge[0]} → {edge[1]}")
    _ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.55)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The purple curve is flat near its top when several paths are nearly as good; its peak is the crossing point. One
    column from each side, added together, and the whole table has been replaced by two vectors.

    ## 5. The bench

    BA5A and BA5B are dynamic programming without biology. BA5E to BA5J are the alignments above. BA5K and BA5L are the
    linear-space pair, and are the hardest in the chapter.
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick05 = bench.picker(5)
    pick05
    return bench, pick05


@app.cell
def _(bench, pick05):
    form10, view10 = bench.editor(pick05.value)
    view10
    return (form10,)


@app.cell
def _(bench, form10, pick05):
    bench.result(pick05.value, form10)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Local alignment gives every cell a fourth option, the value 0. What does that mean?",
                ["The sequences are unrelated", "A path may start here, so a bad prefix is never carried forward", "The score is always positive", "Gaps are free"], 1,
                "That one option turns Needleman-Wunsch into Smith-Waterman."),
        ui.quiz("Why do affine gaps need three tables rather than one?",
                ["To go faster", "Because the cost of extending depends on whether you were already in a gap", "To allow negative scores", "To store the traceback"], 1,
                "The score of a cell is no longer enough: you also need to know how you arrived."),
        mo.md("## Limits"), ui.limitations("A05"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Align HBA against myoglobin (look it up) and compare the score with HBB. Which is the closer relative?
    2. Set σ = ε in the globin alignment and count the gaps. Then write down, in one sentence, what an affine penalty assumes about mutation.
    3. Implement BA5N (topological order) and use it for BA5D. Why does a longest path need the nodes in that order?
    4. **Real tools:** BLAST and DIAMOND (local, heuristic), EMBOSS `needle` and `water` (exact), MAFFT and MUSCLE (many sequences), parasail and WFA (fast exact).
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A05

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A05.py` and marked with `pixi run grade A05`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA05, viewA05 = panel.editor("A05")
    viewA05
    return (formA05,)


@app.cell(hide_code=True)
def _(formA05, panel):
    panel.result("A05", formA05)


if __name__ == "__main__":
    app.run()
