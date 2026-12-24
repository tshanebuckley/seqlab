import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A08 Clustering")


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
    return C, data, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A08 · How did yeast become a wine maker? Clustering", 50, [
        "run k-means by hand and watch it converge, or get stuck",
        "see what soft assignment changes, and what the stiffness parameter does",
        "cluster real single cells and compare the result with marker genes",
    ], ["pbmc3k"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The problem

    A clustering algorithm is given points and a number k, and asked to split the points into k groups. Nothing tells it
    what a group means. Everything it produces comes from the distance you chose and the k you asked for.

    **Lloyd's algorithm** (k-means, BA8C) alternates two steps that each lower the same quantity, the **distortion**:
    the mean squared distance from a point to its own centre.

    1. Each point joins its nearest centre.
    2. Each centre moves to the mean of its points.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch08 import distortion, farthest_first, hierarchical_clustering, lloyd, soft_kmeans

    toy = mo.ui.dictionary({"k": mo.ui.slider(2, 6, value=3, label="k", show_value=True),
                            "spread": mo.ui.slider(0.5, 5.0, step=0.5, value=1.5, label="Spread of each true group", show_value=True),
                            "start": mo.ui.radio({"First k points (as in the book)": "first", "Farthest first": "far"}, value="First k points (as in the book)", label="Starting centres", inline=True)})
    mo.hstack(list(toy.values()), justify="start", gap=1.5)
    return distortion, farthest_first, lloyd, soft_kmeans, toy


@app.cell
def _(farthest_first, np, toy):
    _rng = np.random.default_rng(3); true_centres = _rng.uniform(0, 20, (3, 2))
    points = np.vstack([c + _rng.normal(0, toy.value["spread"], (40, 2)) for c in true_centres])
    n_groups = toy.value["k"]
    start = points[:n_groups].copy() if toy.value["start"] == "first" else farthest_first(n_groups, 2, points.tolist())
    steps = [np.array(start, float)]
    for _ in range(12):
        _near = ((points[:, None] - steps[-1]) ** 2).sum(2).argmin(1)
        _new = np.array([points[_near == j].mean(0) if (_near == j).any() else steps[-1][j] for j in range(n_groups)])
        steps.append(_new)
        if np.allclose(_new, steps[-2]): break
    assign = ((points[:, None] - steps[-1]) ** 2).sum(2).argmin(1)
    return assign, n_groups, points, steps, true_centres


@app.cell(hide_code=True)
def _(
    C,
    assign,
    distortion,
    n_groups,
    np,
    plt,
    points,
    steps,
    true_centres,
    ui,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for _j in range(n_groups): _ax[0].scatter(*points[assign == _j].T, s=16, color=ui.CYCLE[_j % 7], alpha=0.7)
    for _s in steps: _ax[0].plot(*np.array(_s).T, "k.", ms=3)
    for _j in range(n_groups): _ax[0].plot([s[_j][0] for s in steps], [s[_j][1] for s in steps], "-o", color=ui.CYCLE[_j % 7], ms=4, mec="k", lw=1)
    _ax[0].scatter(*true_centres.T, marker="*", s=200, color="k", label="True centres"); _ax[0].legend(fontsize=8); _ax[0].set(title=f"Centres move for {len(steps) - 1} steps", xlabel="x", ylabel="y")
    _d = [distortion(s.tolist(), points.tolist()) for s in steps]; _ax[1].plot(_d, "o-", color=C["purple"]); _ax[1].set(xlabel="Step", ylabel="Distortion", title=f"Final distortion {_d[-1]:.2f}", ylim=(0, max(_d) * 1.1)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The distortion falls at every step and never rises: both halves of the loop minimise it, one by moving points between
    groups and one by moving centres. That guarantees it stops. It does **not** guarantee the result is the best split.
    Set the spread to 4 and switch the starting centres between the two options: the same data, the same k, two answers.

    `farthest_first` (BA8A) is one cheap fix: spread the starting centres out. k-means++ is the modern version of the same
    idea, and real software runs the whole thing ten times and keeps the best.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why Lloyd's algorithm always stops", [
        (r"D=\frac1n\sum_{i=1}^{n}\min_{c}\lVert x_i-c\rVert^2", "Distortion: the mean squared distance from each point to its nearest centre."),
        (r"\text{centres fixed:}\quad \text{label}_i=\arg\min_c\lVert x_i-c\rVert^2", "Assignment step. Giving each point its nearest centre makes every term as small as it can be."),
        (r"\text{labels fixed:}\quad \frac{\partial}{\partial c}\sum_{i\in\text{cluster}}\lVert x_i-c\rVert^2=2\sum_i(c-x_i)=0\ \Rightarrow\ c=\bar x", "Update step. The mean is the point with the smallest summed squared distance."),
        (r"D_{\text{after}}\le D_{\text{before}}", "Neither step can raise D."),
        (r"\text{finitely many labellings}\ \Rightarrow\ \text{it stops}", "D falls or stays, and there are only finitely many ways to label the points."),
        (r"\text{but only at a local minimum}", "Where it stops depends on where it starts. Hence several restarts, or a careful first choice of centres."),
    ])


@app.cell(hide_code=True)
def _(mo, ui):
    km_step, _view = ui.play("Iteration", 10, value=0, step=1, ms=700)
    mo.vstack([mo.md("**Watch the centres move** (simulated points, three groups). The start is deliberately bad: all three centres in one group."), _view])
    return (km_step,)


@app.cell(hide_code=True)
def _(C, km_step, np, plt, ui):
    _rng = np.random.default_rng(4); _pts = np.vstack([_rng.normal(m, 0.55, (40, 2)) for m in ((0, 0), (3, 0.5), (1.5, 2.8))]); _cs = [_pts[:3].copy()]
    for _ in range(10):
        _lab = ((_pts[:, None] - _cs[-1][None]) ** 2).sum(2).argmin(1); _cs.append(np.array([_pts[_lab == k].mean(0) if (_lab == k).any() else _cs[-1][k] for k in range(3)]))
    _dist = [((_pts[:, None] - c[None]) ** 2).sum(2).min(1).mean() for c in _cs]; _s = int(km_step.value["value"]); _lab = ((_pts[:, None] - _cs[_s][None]) ** 2).sum(2).argmin(1)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for _k in range(3):
        _ax[0].scatter(*_pts[_lab == _k].T, s=14, color=ui.CYCLE[_k]); _tr = np.array([c[_k] for c in _cs[:_s + 1]]); _ax[0].plot(*_tr.T, "-", color="k", lw=1); _ax[0].scatter(*_cs[_s][_k], marker="X", s=150, color=ui.CYCLE[_k], edgecolors="k", zorder=5)
    _ax[0].set(title=f"Iteration {_s}: points take the colour of their nearest centre", xticks=[], yticks=[]); _ax[1].plot(_dist, "o-", color=C["grey"]); _ax[1].plot(_s, _dist[_s], "o", color=C["orange"], ms=11); _ax[1].set(xlabel="Iteration", ylabel="Distortion", title="It never goes up", ylim=(0, None)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Soft assignment

    Lloyd's algorithm makes a point belong entirely to one centre. If two centres are nearly equidistant, that is a
    coin flip that the next step treats as certain. **Soft k-means** (BA8D) gives each point a responsibility for each
    centre, proportional to $e^{-\beta\,d}$, and moves centres to weighted means.
    """)


@app.cell
def _(mo):
    beta = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="Stiffness β", show_value=True)
    beta
    return (beta,)


@app.cell
def _(C, beta, mo, np, plt, points, soft_kmeans):
    _C = soft_kmeans(3, 2, beta.value, points.tolist())
    _e = -beta.value * np.sqrt(((points[:, None] - _C) ** 2).sum(2)); _R = np.exp(_e - _e.max(1, keepdims=True)); _R /= _R.sum(1, keepdims=True)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    _ax[0].scatter(*points.T, s=30, c=_R[:, :3] if _R.shape[1] >= 3 else None, edgecolors="none"); _ax[0].plot(*_C.T, "k*", ms=16)
    _ax[0].set(title="Colour mixes the three responsibilities", xlabel="x", ylabel="y")
    _ax[1].hist(_R.max(1), bins=np.linspace(1 / 3, 1, 25), color=C["blue"]); _ax[1].set(xlabel="Largest responsibility of a point", ylabel="Points", title=f"β = {beta.value}: {'nearly hard assignment' if _R.max(1).mean() > 0.9 else 'many points are shared'}")
    mo.vstack([_fig, mo.md(f"Mean largest responsibility **{_R.max(1).mean():.2f}**. As β grows this goes to 1 and soft k-means becomes Lloyd's algorithm; as β goes to 0 every point belongs to everything equally.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is a Gaussian mixture with all variances held equal, fitted by EM. The same EM appears in notebook 03 for
    clonality, in notebook 08 for isoform quantification and in notebook 10 for motifs: responsibilities, then a weighted
    update.

    ## 3. Real cells

    Single-cell RNA-seq is where biologists meet clustering. Here are 2,700 immune cells from one donor (10x Genomics
    PBMC 3k), reduced to their first principal components, as notebook 09 does before Leiden clustering.
    """)


@app.cell
def _(data, np):
    import anndata as ad

    _a = ad.read_h5ad(data.fetch("pbmc3k"))
    _umi = np.rint(np.expm1(_a.raw.X.toarray()))                                   # the raw layer holds log1p of UMI counts
    lognorm = np.log1p(_umi / _umi.sum(1, keepdims=True) * 1e4)
    gene_names = list(_a.raw.var_names)
    _keep = np.argsort(-lognorm.var(0))[:1000]
    _X = lognorm[:, _keep]; _X = (_X - _X.mean(0)) / (_X.std(0) + 1e-9)
    _u, _s, _vt = np.linalg.svd(_X, full_matrices=False)
    pcs = _u[:, :10] * _s[:10]
    f"{_umi.shape[0]:,} cells × {_umi.shape[1]:,} genes, reduced to 10 components. The first two explain {(_s[:2] ** 2).sum() / (_s ** 2).sum():.1%} of the variance."
    return gene_names, lognorm, pcs


@app.cell
def _(mo):
    cells_k = mo.ui.slider(2, 10, value=5, label="k", show_value=True)
    cells_k
    return (cells_k,)


@app.cell
def _(cells_k, gene_names, lloyd, lognorm, pcs, pd):
    cell_centres = lloyd(cells_k.value, pcs.shape[1], pcs.tolist())
    cell_groups = ((pcs[:, None] - cell_centres) ** 2).sum(2).argmin(1)
    MARKERS = {"T cells": "CD3D", "Monocytes": "LYZ", "B cells": "MS4A1", "NK cells": "NKG7", "Platelets": "PPBP", "Dendritic": "FCER1A"}
    _marks = {n: lognorm[:, gene_names.index(g)] for n, g in MARKERS.items() if g in gene_names}
    marker_table = pd.DataFrame({n: [v[cell_groups == j].mean() for j in range(cells_k.value)] for n, v in _marks.items()},
                                index=[f"cluster {j} (n={int((cell_groups == j).sum())})" for j in range(cells_k.value)]).round(2)
    return MARKERS, cell_centres, cell_groups, marker_table


@app.cell(hide_code=True)
def _(
    MARKERS,
    cell_centres,
    cell_groups,
    cells_k,
    marker_table,
    np,
    pcs,
    plt,
    ui,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1, 1.15])
    for _j in range(cells_k.value): _ax[0].scatter(*pcs[cell_groups == _j, :2].T, s=4, color=ui.CYCLE[_j % 7], label=f"{_j}", rasterized=True)
    _ax[0].plot(*np.array(cell_centres)[:, :2].T, "k*", ms=14); _ax[0].set(xlabel="PC1", ylabel="PC2", title=f"k-means with k = {cells_k.value}"); _ax[0].legend(fontsize=7, markerscale=2, title="cluster")
    _im = _ax[1].imshow(marker_table.to_numpy(), cmap="Blues", aspect="auto"); _ax[1].set_xticks(range(marker_table.shape[1]), [f"{n}\n{MARKERS[n]}" for n in marker_table.columns], fontsize=7)
    _ax[1].set_yticks(range(marker_table.shape[0]), marker_table.index, fontsize=7); _ax[1].set_title("Mean expression of known markers")
    for (_i, _j), _v in np.ndenumerate(marker_table.to_numpy()): _ax[1].text(_j, _i, f"{_v:.1f}", ha="center", va="center", fontsize=7, color="white" if _v > marker_table.to_numpy().max() * 0.6 else "black")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At k = 5 three clusters match known cell types at once: one high in *LYZ* (monocytes), one in *MS4A1* (B cells),
    one in *NKG7* (NK cells). The remaining two are both high in *CD3D*: the T cells have been split in half, because
    five groups were asked for and only four obvious ones exist. The algorithm was never told that cell types exist, and
    it was never told how many.

    Push k to 9 and the splitting goes further: clusters appear that no marker separates. **k-means always returns k
    clusters**, whether or not the data contain them, and the distortion always falls as k rises, so it cannot choose k
    for you. Notebook 09 uses graph-based clustering instead, which finds its own number of groups, and the same
    question comes back there as the resolution parameter.
    """)


@app.cell
def _(C, distortion, lloyd, mo, pcs, plt):
    _ks = range(1, 11)
    _dist = [distortion(lloyd(_j, pcs.shape[1], pcs.tolist()).tolist(), pcs.tolist()) for _j in _ks]
    _fig, _ax = plt.subplots(figsize=(6.5, 3)); _ax.plot(list(_ks), _dist, "o-", color=C["blue"]); _ax.set(xlabel="k", ylabel="Distortion", title="No kink tells you the answer")
    mo.vstack([_fig, mo.md("The 'elbow method' asks you to find the bend in this curve. On real data there usually is not one.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Hierarchical clustering

    Sometimes you want the whole family tree rather than a cut of it. Join the two closest clusters again and again
    (BA8E). With average linkage this is UPGMA from A07, used on data instead of distances, and it is what the dendrogram
    beside a heatmap of gene expression always is.

    ## 5. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick08 = bench.picker(8)
    pick08
    return bench, pick08


@app.cell
def _(bench, pick08):
    form08, view08 = bench.editor(pick08.value)
    view08
    return (form08,)


@app.cell
def _(bench, form08, pick08):
    bench.result(pick08.value, form08)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Distortion falls every time you raise k. What does that say about using it to choose k?",
                ["Use the largest k", "It cannot choose k on its own; it only compares runs at the same k", "It means k-means works", "Use the smallest k"], 1,
                "At k = number of points the distortion is zero. The measure rewards complexity, so it needs a penalty, a gap statistic or outside knowledge."),
        ui.quiz("Two runs of k-means on the same data give different clusters. The reason is",
                ["A bug", "Different starting centres lead to different local optima", "The distance is wrong", "k is too small"], 1,
                "This is why k-means++ initialisation and multiple restarts are standard."),
        mo.md("## Limits"), ui.limitations("A08"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Run k-means on the cells ten times from random starts. How often do the four main cell types come out separated?
    2. Cluster the cells on the first two components only, then on ten. Which markers stop separating, and why?
    3. Implement BA8E and draw a dendrogram of the five cluster centres. Which cell types join first?
    4. **Real tools:** scikit-learn (`KMeans`, `GaussianMixture`), scanpy's Leiden clustering, `scipy.cluster.hierarchy`.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A08

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A08.py` and marked with `pixi run grade A08`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA08, viewA08 = panel.editor("A08")
    viewA08
    return (formA08,)


@app.cell(hide_code=True)
def _(formA08, panel):
    panel.result("A08", formA08)


if __name__ == "__main__":
    app.run()
