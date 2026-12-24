import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="27 Pseudotime")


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
    return C, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("27 · Pseudotime: ordering cells along a process", 60, [
        "say what a pseudotime is, and what it assumes",
        "compute one from a neighbour graph and a root cell",
        "check an ordering against known stages and marker genes",
        "see how the root, the graph and the cell cycle change the answer",
        "recognise what one axis cannot represent: branches",
    ], ["pancreas_velocity"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A tissue that is developing contains cells at every stage at once. If differentiation is gradual, cells at neighbouring stages look alike, and the cells form a path through expression space. **Pseudotime** is a cell's position along that path. It is computed from one snapshot, not from watching cells over time, and it rests on three assumptions:

    1. the process is continuous, and the snapshot holds cells from all of it;
    2. similarity in expression means closeness in the process;
    3. you know where it starts. Similarity has no direction.

    The data: 3,696 cells of the mouse pancreas at embryonic day 15.5 (Bastidas-Ponce and colleagues, 2019; the same file as in notebook 09). Ductal progenitors turn on Neurog3 (Ngn3), become endocrine progenitors, and end as hormone-producing alpha, beta, delta and epsilon cells. The published stage labels are our check.
    """)


@app.cell
def _(C, mo, np):
    from seqlab.projects import p27
    from scipy.stats import spearmanr

    counts, genes, stage, fine, s_score = p27.load_pancreas()
    E = p27.embedding(counts)
    stage_rank = np.array([p27.STAGES.index(s) for s in stage])
    STAGE_COL = dict(zip(p27.STAGES, [C["grey"], C["sky"], C["blue"], C["gold"], C["orange"]]))
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    mo.md(f"{counts.shape[0]:,} cells × {counts.shape[1]:,} genes, reduced to {E.shape[1]} principal components. Stages: " + ", ".join(f"{s} {(stage == s).sum()}" for s in p27.STAGES) + ".")
    return (
        E,
        STAGE_COL,
        fine,
        genes,
        logn,
        p27,
        s_score,
        spearmanr,
        stage,
        stage_rank,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Distance along the data, not through it

    The obvious measure, straight-line distance from a starting cell, cuts across bends in the path. Instead, connect each cell to its $k$ nearest neighbours and measure the shortest route **along the graph**:

    $$
    \text{pseudotime}(c)=\min_{\text{paths } r\to c}\ \sum_{\text{edges }(i,j)\text{ on the path}}\lVert x_i-x_j\rVert
    $$

    Dijkstra's algorithm finds these shortest paths for all cells at once. This is the simplest pseudotime; diffusion pseudotime (used in notebook 09's tools) averages over many random walks instead of taking the single shortest path, which makes it steadier against noise.
    """)


@app.cell
def _(mo, p27):
    graph_ui = mo.ui.dictionary({"k": mo.ui.slider(3, 50, value=15, label="Neighbours k", show_value=True), "root": mo.ui.dropdown(p27.STAGES, value="Ductal", label="Root: the cell of this stage furthest from the average endocrine cell")})
    mo.hstack(list(graph_ui.values()), justify="start", gap=2)
    return (graph_ui,)


@app.cell
def _(E, graph_ui, np, p27, spearmanr, stage, stage_rank):
    def root_in(stage_name):
        d = np.linalg.norm(E - E[stage == ("Endocrine" if stage_name != "Endocrine" else "Ductal")].mean(0), axis=1); d[stage != stage_name] = -1; return int(d.argmax())

    root = root_in(graph_ui.value["root"])
    pt = p27.pseudotime(E, root, graph_ui.value["k"])
    reachable = np.isfinite(pt)
    rho = spearmanr(pt[reachable], stage_rank[reachable]).statistic
    rho_straight = spearmanr(np.linalg.norm(E - E[root], axis=1), stage_rank).statistic
    rho_pc1 = abs(spearmanr(E[:, 0], stage_rank).statistic)
    return pt, reachable, rho, rho_pc1, rho_straight, root


@app.cell(hide_code=True)
def _(
    C,
    E,
    STAGE_COL,
    mo,
    p27,
    plt,
    pt,
    reachable,
    rho,
    rho_pc1,
    rho_straight,
    root,
    stage,
):
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.9))
    for _s in p27.STAGES: _ax[0].scatter(E[stage == _s, 0], E[stage == _s, 1], s=3, color=STAGE_COL[_s], label=_s)
    _ax[0].scatter(*E[root, :2], marker="*", s=220, color="k", zorder=5); _ax[0].set(xlabel="PC 1", ylabel="PC 2", title="Published stages (star: root)"); _ax[0].legend(fontsize=7, markerscale=3)
    _sc = _ax[1].scatter(E[reachable, 0], E[reachable, 1], s=3, c=pt[reachable], cmap="viridis"); _ax[1].scatter(E[~reachable, 0], E[~reachable, 1], s=3, color=C["orange"]); _ax[1].scatter(*E[root, :2], marker="*", s=220, color="k", zorder=5); plt.colorbar(_sc, ax=_ax[1], label="Pseudotime"); _ax[1].set(xlabel="PC 1", title="Graph distance from the root")
    _ax[2].boxplot([pt[reachable & (stage == s)] for s in p27.STAGES], tick_labels=[s.replace(" ", "\n") for s in p27.STAGES], patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k"), showfliers=False); _ax[2].set(ylabel="Pseudotime", title=f"Rank correlation with the stages: {rho:+.2f}"); _ax[2].tick_params(axis="x", labelsize=7)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{rho:+.2f}", label="Graph distance"), mo.stat(f"{rho_straight:+.2f}", label="Straight-line distance from the root"), mo.stat(f"{rho_pc1:.2f}", label="PC 1 alone (sign ignored)"), mo.stat(f"{(~reachable).sum()}", label="Cells not reachable", caption="orange in the middle panel")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With a ductal root and 15 neighbours the ordering follows the published stages, and graph distance beats straight-line distance. Now try three things.

    - **Move the root to the endocrine cells.** The correlation flips sign. Nothing in the data says which end is the start: that knowledge comes from biology (or from RNA velocity, notebook 09).
    - **Lower k to 3.** The graph falls apart and some cells become unreachable. **Raise it to 50** and shortcuts appear between parts of the path that should be far apart, which compresses the ordering.
    - **Look at PC 1 alone.** On this dataset it orders the stages at least as well as the graph. When one process dominates the variation, a principal component *is* a pseudotime, and the elaborate method adds little. It earns its keep when the path bends or branches.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From shortest paths to diffusion pseudotime", [
        (r"W_{ij}=\exp\!\left(-\frac{\lVert x_i-x_j\rVert^2}{\sigma_i\sigma_j}\right)\ \text{for neighbours}", "Give each edge a weight: close neighbours near 1, distant ones near 0. Each cell has its own width σ, the distance to its k-th neighbour."),
        (r"T=D^{-1}W,\qquad D_{ii}=\sum_j W_{ij}", "Normalise the rows: T is the transition matrix of a random walk from cell to cell."),
        (r"T^{t}", "t steps of the walk. Two cells are close if walks from them end up in the same places."),
        (r"\sum_{t=1}^{\infty}T^{t}\ \ \longrightarrow\ \ \sum_{t=1}^{\infty}\lambda_l^{t}=\frac{\lambda_l}{1-\lambda_l}", "Add up walks of every length. In the eigenvectors of T each term is a geometric series (the first, constant eigenvector is left out)."),
        (r"\text{dpt}(i,j)=\Big\lVert\sum_{l\ge2}\frac{\lambda_l}{1-\lambda_l}\left(\psi_l(i)-\psi_l(j)\right)\Big\rVert", "Diffusion pseudotime: a distance that uses all paths between two cells, not only the shortest."),
        (r"\text{pseudotime}(c)=\text{dpt}(\text{root},c)", "One noisy edge can create a shortcut for the shortest path. It hardly changes an average over all paths."),
    ])


@app.cell
def _(E, mo, p27, rho, root, spearmanr, stage_rank):
    pt_diffusion = p27.diffusion_pseudotime(E, root)
    rho_diffusion = spearmanr(pt_diffusion, stage_rank).statistic
    mo.hstack([mo.stat(f"{rho:+.2f}", label="Shortest path", caption="rank correlation with the stages"), mo.stat(f"{rho_diffusion:+.2f}", label="Diffusion pseudotime", caption="same root, 20 neighbours")], justify="start", gap=2)
    return pt_diffusion, rho_diffusion


@app.cell(hide_code=True)
def _(mo, rho, rho_diffusion):
    mo.md(f"On these cells the average over all paths follows the known stages {'more' if rho_diffusion > rho else 'less'} closely than the single shortest path ({rho_diffusion:.2f} against {rho:.2f}). That is one data set and one root, not a general ranking of the two methods. The project below grades either.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Genes along pseudotime

    The use of a pseudotime is to see genes switch on and off in order. Average each gene over groups of cells of equal size along the axis:
    """)


@app.cell
def _(mo):
    gene_ui = mo.ui.multiselect(["Sox9", "Neurog3", "Fev", "Ins1", "Gcg", "Top2a", "Pax4", "Arx"], value=["Sox9", "Neurog3", "Fev", "Ins1", "Top2a"], label="Genes")
    gene_ui
    return (gene_ui,)


@app.cell(hide_code=True)
def _(gene_ui, genes, logn, np, p27, plt, pt, reachable, ui):
    _fig, _ax = plt.subplots(figsize=(9.5, 3.5)); _ok = reachable
    for _g, _c in zip(gene_ui.value, ui.CYCLE):
        _j = np.flatnonzero(genes == _g)[0]; _y = p27.trend(pt[_ok], logn[_ok, _j], 20); _ax.plot(np.arange(20) * 5 + 2.5, _y / _y.max(), "o-", color=_c, ms=3, label=_g)
    _ax.set(xlabel="Cells ordered by pseudotime (%)", ylabel="Mean expression, scaled to each gene's maximum", title="Order of events"); _ax.legend(fontsize=8, ncols=3); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The order is the textbook one: the ductal marker Sox9 falls, Neurog3 rises and falls again within a narrow window, Fev follows, and the hormone gene Ins1 comes last. A transient gene such as Neurog3 is the kind of result pseudotime is good for: in a comparison of "early" against "late" cells it would be missed.

    Two cautions. The curve is an average over cells, not the history of any cell. And the genes that define the axis (they are among the variable genes that went into the principal components) will by construction change along it: finding that they do is not an independent discovery.

    ## 3. A confounder: the cell cycle

    Top2a, a gene of dividing cells, is highest at the very start. Is the beginning of our axis "early in differentiation", or "dividing"?
    """)


@app.cell
def _(pt, reachable, s_score, spearmanr, stage):
    ductal = (stage == "Ductal") & reachable
    rho_cycle = spearmanr(pt[ductal], s_score[ductal]).statistic
    return ductal, rho_cycle


@app.cell(hide_code=True)
def _(C, E, ductal, np, plt, pt, rho_cycle, root, s_score):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.4)); _ax[0].scatter(pt[ductal], s_score[ductal], s=4, color=C["grey"]); _ax[0].set(xlabel="Pseudotime (ductal cells only)", ylabel="S-phase score", title=f"Within one stage: rank correlation {rho_cycle:+.2f}")
    _sc = _ax[1].scatter(E[:, 0], E[:, 1], s=3, c=s_score, cmap="magma", vmax=np.quantile(s_score, 0.98)); plt.colorbar(_sc, ax=_ax[1], label="S-phase score"); _ax[1].scatter(*E[root, :2], marker="*", s=220, color=C["sky"], edgecolors="k", zorder=5); _ax[1].set(xlabel="PC 1", ylabel="PC 2", title="Dividing cells sit at one end of the ductal group"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Among ductal cells, which are all the same stage, pseudotime tracks the cell cycle. Our rule for the root ("the ductal cell furthest from the endocrine cells") picked a dividing cell, so the first stretch of the axis runs from dividing to resting ductal cells. That is a real process, but not the one we set out to order. Any strong source of variation, such as the cell cycle, stress from dissociation, or a batch, can become part of a pseudotime, and the method will not say so. Remedies: regress out or exclude cell-cycle genes before building the graph, and choose the root on biological grounds.

    ## 4. One axis cannot hold a branch
    """)


@app.cell(hide_code=True)
def _(C, E, fine, plt, pt, reachable):
    _types = ["Pre-endocrine", "Alpha", "Beta", "Delta", "Epsilon"]; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _cc = dict(zip(_types, [C["gold"], C["blue"], C["orange"], C["green"], C["purple"]]))
    for _t in _types: _m = fine == _t; _ax[0].scatter(E[_m, 1], E[_m, 2], s=4, color=_cc[_t], label=f"{_t} ({_m.sum()})")
    _ax[0].set(xlabel="PC 2", ylabel="PC 3", title="The endocrine end is four fates"); _ax[0].legend(fontsize=7, markerscale=3)
    _ax[1].boxplot([pt[reachable & (fine == t)] for t in _types], tick_labels=_types, patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k"), showfliers=False); _ax[1].set(ylabel="Pseudotime", title="Fates overlap the stage before them"); _ax[1].tick_params(axis="x", labelsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The published "Endocrine" stage is four cell types. On a single axis they are forced into a row: alpha cells come out "earlier" than pre-endocrine cells and delta cells "latest". That is not a statement about timing. It only says how far each group lies from the root along the graph. Alpha and beta cells are alternatives, not successive stages.

    Methods for branching processes fit a tree or a graph of lineages instead of a line, and give each cell a pseudotime **per lineage**. They need more cells per branch than a line does, and they add a new way to be wrong: a branch point found by the method may be a gap in sampling.

    **Fate probabilities.** One simple method of that kind: let a random walker step from cell to cell along the neighbour graph, only ever to a neighbour that is at least as late in pseudotime, until it reaches the end of one of the lineages. The share of walks from a cell that end in each lineage is that cell's **fate probability**. (This is the idea behind Palantir; the ends are given here as the 15 latest cells of each endocrine type.) The published cell types of the other endocrine cells are the check: does a walk from an alpha cell end among the alpha cells?
    """)


@app.cell
def _(mo):
    fate_ui = mo.ui.dictionary({"time": mo.ui.dropdown(["Shortest path", "Diffusion pseudotime"], value="Diffusion pseudotime", label="Pseudotime"), "k": mo.ui.slider(5, 40, step=5, value=10, label="Neighbours k", show_value=True)})
    mo.hstack(list(fate_ui.values()), justify="start", gap=2)
    return (fate_ui,)


@app.cell
def _(E, fate_ui, fine, np, p27, pd, pt_diffusion, root):
    fate_names = ["Alpha", "Beta", "Delta", "Epsilon"]; pt_shortest = p27.pseudotime(E, root)
    def fates_with(time, k):
        ends = {f: np.flatnonzero(fine == f)[np.argsort(-time[fine == f])[:15]] for f in fate_names}; prob = p27.fate_probabilities(E, time, ends, k)[1]; is_end = np.zeros(len(E), bool)
        for v in ends.values(): is_end[v] = True
        return prob, is_end, {f: float((np.array(fate_names)[prob[(fine == f) & ~is_end].argmax(1)] == f).mean()) for f in fate_names}
    fate_time = pt_shortest if fate_ui.value["time"] == "Shortest path" else pt_diffusion
    fate_prob, fate_end, fate_right = fates_with(fate_time, fate_ui.value["k"])
    fate_entropy = -(fate_prob * np.log(fate_prob + 1e-12)).sum(1) / np.log(len(fate_names))
    fate_grid = pd.DataFrame([dict(pseudotime=name, k=k, **{f: round(v, 2) for f, v in fates_with(tm, k)[2].items()}) for name, tm in (("Shortest path", pt_shortest), ("Diffusion pseudotime", pt_diffusion)) for k in (5, 10, 20, 40)])
    alpha_before = float(np.median(pt_shortest[fine == "Alpha"])) < float(np.median(pt_shortest[fine == "Pre-endocrine"]))
    return fate_end, fate_entropy, fate_grid, fate_names, fate_prob, fate_right


@app.cell(hide_code=True)
def _(
    C,
    E,
    fate_end,
    fate_entropy,
    fate_grid,
    fate_names,
    fate_prob,
    fate_right,
    fate_ui,
    mo,
    np,
    p27,
    plt,
    stage,
):
    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.8)); _cc = [C["blue"], C["orange"], C["green"], C["purple"]]; _late = np.isin(stage, ["Pre-endocrine", "Endocrine"])
    _ax[0].scatter(E[_late, 1], E[_late, 2], s=4, c=np.array(_cc)[fate_prob[_late].argmax(1)], alpha=np.clip(0.25 + 0.75 * (1 - fate_entropy[_late]), 0, 1)); _ax[0].scatter(E[fate_end, 1], E[fate_end, 2], s=18, marker="*", color="k")
    _ax[0].set(xlabel="PC 2", ylabel="PC 3", title="Most probable fate (pale: undecided; stars: the ends)")
    _ax[1].bar(fate_names, [fate_right[f] for f in fate_names], color=_cc); _ax[1].set(ylim=(0, 1), ylabel="Share of cells whose most probable fate is their own type", title="Checked against the published types")
    _ax[2].boxplot([fate_entropy[stage == s] for s in p27.STAGES], tick_labels=[s.replace(" ", "\n") for s in p27.STAGES], patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k"), showfliers=False); _ax[2].set(ylabel="Indecision (entropy, 0 to 1)", title="When is the fate settled?"); _ax[2].tick_params(axis="x", labelsize=7)
    mo.vstack([_fig, mo.md(f"With **{fate_ui.value['time'].lower()}** and k = {fate_ui.value['k']}: " + ", ".join(f"{f} {fate_right[f]:.0%}" for f in fate_names) + " of cells are sent to their own type."), mo.ui.table(fate_grid, selection=None, page_size=8)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The table holds every combination, and it is the result: **the answer depends on choices that have no obvious right value.**

    - **With the shortest-path pseudotime, one fate is largely lost at the larger k.** Section 4 showed why: by distance from the root, alpha cells lie *before* the pre-endocrine cells. A walker that may only move "later" then walks out of the alpha cells, and the "latest" alpha cells, chosen as the end of that lineage, sit next to pre-endocrine cells. A wrong ordering of branches becomes a wrong fate map.
    - **Diffusion pseudotime orders the branches better, and then epsilon cells are the ones that leak**, mostly towards alpha, more so as k grows. Epsilon cells are few and lie next to the alpha cells. Lineage tracing in mice has reported that ghrelin-producing epsilon cells give rise to alpha cells (Arnes and colleagues, 2012), so part of this may be biology and not error. These data cannot tell the two apart.
    - **A larger k** adds edges between branches, and every such edge is a path for walkers to change lineage.

    Fate probabilities look quantitative. They inherit every weakness of the pseudotime and of the graph, and they can only be checked where the fates are already known, as here.

    ## 5. What a pseudotime is not

    | Claim | Supported? |
    |---|---|
    | These cells are ordered by similarity along a path | Yes, that is the computation |
    | The order is the order of events in development | Only with a known root and a continuous, fully sampled process |
    | Equal distances in pseudotime are equal amounts of time | No. Fast transitions hold few cells and long plateaus many |
    | A cell at pseudotime 80 was once like a cell at 40 | Not shown: no cell was followed |
    | Genes that change along the axis drive the process | No: correlation along an axis built from those genes |
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("You compute pseudotime twice, from a root at either end of the path. The two orderings are", ["Identical", "Approximately reversed: the data alone do not give a direction", "Unrelated", "Both wrong"], 1, "Similarity is symmetric. Direction comes from outside knowledge or from velocity."),
        ui.quiz("A stage that cells pass through quickly will, in a snapshot, contain", ["Many cells", "Few cells, so it occupies a short stretch of the ordering by rank", "No cells", "The same number as other stages"], 1, "Cells are caught in proportion to the time they spend in a state."),
        ui.quiz("Within a group of otherwise identical progenitors, pseudotime correlates with an S-phase score. The best interpretation is", ["Early progenitors divide and late ones do not", "The cell cycle is contributing to the axis; the order within this group may reflect cycle phase", "The pseudotime is useless", "S-phase causes differentiation"], 1, "A strong second source of variation gets folded into the path."),
        ui.quiz("Two terminal cell types receive pseudotimes 115 and 140 from a linear method. This means", ["The first type forms earlier in development", "Only that the second lies further from the root along the graph; alternative fates cannot be ranked on one axis", "The second is more mature", "The method failed"], 1, "A branch needs one pseudotime per lineage."),
        mo.md("## Limits"), ui.limitations("27"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Remove the 200 genes most correlated with the S-phase score before computing the embedding (`p27.embedding(counts[:, keep])`). Does the correlation with the cell cycle within ductal cells fall? Does the agreement with the stages change?
    2. Delete all "Ngn3 low EP" cells and recompute. What happens to the path, and what would you conclude wrongly from the gap?
    3. Compute a pseudotime for the beta lineage only (ductal to beta, excluding alpha, delta and epsilon cells). Which genes separate late pre-endocrine from beta cells?
    4. Implement diffusion pseudotime: from the neighbour graph build a transition matrix, take its leading eigenvectors, and use the distance to the root in that space. Is it steadier than graph distance when you vary k?
    5. Use the number of genes detected per cell as a "pseudotime". How well does it order the stages? What does that warn you about?
    6. **Real tools:** scanpy `tl.dpt` and `tl.paga`; Slingshot; Monocle 3; Palantir; CellRank and scVelo to give the direction; tradeSeq for testing genes along lineages.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form27, view27 = panel.editor("P27")
    view27
    return (form27,)


@app.cell(hide_code=True)
def _(form27, panel):
    panel.result("P27", form27)


if __name__ == "__main__":
    app.run()
