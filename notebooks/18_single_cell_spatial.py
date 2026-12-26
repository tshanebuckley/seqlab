import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="18 Single-cell, velocity and spatial",
)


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
    return C, data, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("18 · Single-cell RNA-seq, RNA velocity and spatial data", 75, [
        "normalise droplet counts, pick variable genes and build a cell graph",
        "see how a resolution setting decides how many 'cell types' you find",
        "select cells on a UMAP and get their marker genes",
        "derive RNA velocity, and test spatial patterns with Moran's I",
    ], ["pbmc3k", "pancreas_velocity"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Counts from droplets

    2,638 blood cells sequenced with a 10x 3' kit. The file stores $y=\log(1+x)$, so $x=e^y-1$ gives back the integer UMI counts. Always check such a guess: the recovered totals must match the totals recorded in the file.
    """)


@app.cell
def _(data, np):
    import warnings
    import anndata as ad

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata = ad.read_h5ad(data.fetch("pbmc3k"))
    genes = adata.raw.var_names.to_numpy()
    umi = np.rint(np.expm1(adata.raw.X.toarray()))
    assert np.allclose(umi.sum(1), adata.obs.n_counts)              # our totals agree with the file
    known_type = adata.obs.louvain.astype(str).to_numpy()
    f"{umi.shape[0]:,} cells × {umi.shape[1]:,} genes, {np.mean(umi == 0):.0%} zeros, median {np.median(umi.sum(1)):,.0f} UMIs per cell"
    return ad, adata, genes, known_type, umi, warnings


@app.cell(hide_code=True)
def _(C, adata, np, plt, umi):
    _tot, _ng, _mt = umi.sum(1), (umi > 0).sum(1), adata.obs.percent_mito.to_numpy() * 100; _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4)); _sc = _ax[0].scatter(_tot, _ng, s=4, c=_mt, cmap="viridis", rasterized=True); _fig.colorbar(_sc, ax=_ax[0], label="Mitochondrial reads (%)"); _ax[0].set(xscale="log", yscale="log", xlabel="UMIs per cell", ylabel="Genes per cell", title="Quality control")
    _mu = umi.mean(0); _z = (umi == 0).mean(0); _o = np.argsort(_mu); _ax[1].semilogx(_mu, _z, ".", ms=2, color=C["light"], rasterized=True); _ax[1].semilogx(_mu[_o], np.exp(-_mu[_o]), color=C["orange"], label="Poisson: exp(-μ)"); _ax[1].set(xlabel="Mean UMIs per cell μ", ylabel="Fraction of cells with zero", title="Most zeros are plain sampling"); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These cells were already filtered: in raw data you would remove cells with few genes, high mitochondrial content, or signs of being doublets. On the right, most genes follow the Poisson curve. So UMI data are mostly **not** "zero-inflated"; genes above the curve vary between cell types, and those are the ones we want.

    ## 2. From counts to a graph

    1. **Normalise** each cell to the same total, then take logs.
    2. **Select variable genes**: those with more variance than their mean predicts.
    3. **PCA** to compress and denoise.
    4. **k-nearest-neighbour graph**: link each cell to the $k$ most similar cells in PC space.
    5. **Leiden clustering** finds groups with more internal edges than chance expects, by maximising the modularity $\ Q=\sum_c\left[\dfrac{e_c}{m}-\gamma\left(\dfrac{d_c}{2m}\right)^2\right]$, where $\gamma$ is the **resolution**.

    There is no true $\gamma$. Move the slider and see.
    """)


@app.cell
def _(mo):
    sc_par = mo.ui.dictionary({"hvg": mo.ui.slider(100, 4000, step=100, value=1500, label="Variable genes", show_value=True), "pcs": mo.ui.slider(2, 50, value=15, label="PCs", show_value=True), "k": mo.ui.slider(3, 60, value=15, label="Neighbours k", show_value=True), "res": mo.ui.slider(0.05, 3, step=0.05, value=0.6, label="Resolution γ", show_value=True)})
    mo.hstack([mo.vstack([sc_par["hvg"], sc_par["pcs"]]), mo.vstack([sc_par["k"], sc_par["res"]])], justify="start", gap=3)
    return (sc_par,)


@app.cell
def _(np, umi):
    lognorm = np.log1p(umi / umi.sum(1, keepdims=True) * 1e4)
    _m = (umi / umi.sum(1, keepdims=True) * np.median(umi.sum(1)))
    gene_mean, gene_var = _m.mean(0), _m.var(0)
    excess = np.where((umi > 0).sum(0) >= 5, gene_var / np.maximum(gene_mean, 1e-9), 0)       # Poisson noise gives a ratio of 1
    return excess, lognorm


@app.cell
def _(excess, lognorm, np, sc_par):
    import igraph as ig
    import leidenalg
    from sklearn.neighbors import NearestNeighbors

    _hv = np.argsort(-excess)[:sc_par["hvg"].value]
    _Z = lognorm[:, _hv]; _Z = np.clip((_Z - _Z.mean(0)) / (_Z.std(0) + 1e-9), -10, 10)
    _U, _S, _ = np.linalg.svd(_Z, full_matrices=False)
    pc = _U[:, :sc_par["pcs"].value] * _S[:sc_par["pcs"].value]
    _nn = NearestNeighbors(n_neighbors=sc_par["k"].value + 1).fit(pc).kneighbors(pc, return_distance=False)[:, 1:]
    _edges = {(min(i, j), max(i, j)) for i, row in enumerate(_nn) for j in row}
    knn_graph = ig.Graph(n=len(pc), edges=list(_edges))
    return NearestNeighbors, knn_graph, leidenalg


@app.cell
def _(knn_graph, leidenalg, np, sc_par):
    clusters = np.array(leidenalg.find_partition(knn_graph, leidenalg.RBConfigurationVertexPartition, resolution_parameter=sc_par["res"].value, seed=0).membership)
    return (clusters,)


@app.cell(hide_code=True)
def _(adata, clusters, known_type, np, plt):
    from sklearn.metrics import adjusted_rand_score
    _xy = adata.obsm["X_umap"]; _cm = plt.get_cmap("tab20"); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4.4)); _u = sorted(set(clusters))
    for _c in _u: _m = clusters == _c; _ax[0].scatter(*_xy[_m].T, s=4, color=_cm(_c % 20), rasterized=True); _ax[0].text(*np.median(_xy[_m], 0), str(_c), fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    for _i, _t in enumerate(sorted(set(known_type))): _m = known_type == _t; _ax[1].scatter(*_xy[_m].T, s=4, color=_cm(_i), rasterized=True); _ax[1].text(*np.median(_xy[_m], 0), _t, fontsize=8, ha="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    _ax[0].set_title(f"Your {len(_u)} clusters"); _ax[1].set_title(f"Published labels (agreement, adjusted Rand index: {adjusted_rand_score(known_type, clusters):.2f})")
    for _a in _ax: _a.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The UMAP layout is precomputed, only the clustering reacts. UMAP preserves neighbourhoods, not distances: the gap between two islands, and the size of an island, mean very little.

    ## 3. Select cells, get markers

    **Drag a box** around any group of cells. The table ranks genes by a Wilcoxon rank-sum test against all other cells. Its effect size is the AUC: the chance that a random selected cell expresses the gene more than a random other cell.
    """)


@app.cell
def _(adata, known_type, mo, np, pd):
    import altair as alt

    _d = pd.DataFrame({"UMAP1": adata.obsm["X_umap"][:, 0], "UMAP2": adata.obsm["X_umap"][:, 1], "type": known_type, "cell": np.arange(len(known_type))})
    umap_chart = mo.ui.altair_chart(alt.Chart(_d).mark_circle(size=14).encode(x="UMAP1", y="UMAP2", color=alt.Color("type", scale=alt.Scale(scheme="tableau10"), title="Published label"), tooltip=["type"]).properties(width=460, height=340))
    umap_chart
    return (umap_chart,)


@app.cell(hide_code=True)
def _(excess, genes, known_type, lognorm, mo, np, pd, stats, umap_chart, umi):
    _v = umap_chart.value; _sel = np.zeros(len(umi), bool)
    if len(_v) and len(_v) < len(umi): _sel[_v.cell.to_numpy().astype(int)] = True; _lab = f"{_sel.sum()} selected cells"
    else: _sel = known_type == "B cells"; _lab = "B cells (default, nothing selected yet)"
    mo.stop(_sel.sum() < 5, mo.callout("Select at least five cells.", kind="warn"))
    _pct = (umi[_sel] > 0).mean(0); _keep = np.flatnonzero((_pct > 0.2) & (excess > 0)); _r = stats.rankdata(lognorm[:, _keep], axis=0); _n1, _n2 = _sel.sum(), (~_sel).sum(); _U = _r[_sel].sum(0) - _n1 * (_n1 + 1) / 2; _auc = _U / (_n1 * _n2)
    _mk = pd.DataFrame({"gene": genes[_keep], "AUC": _auc, "log2 FC": np.log2((np.expm1(lognorm[_sel][:, _keep]).mean(0) + 0.1) / (np.expm1(lognorm[~_sel][:, _keep]).mean(0) + 0.1)), "% in": _pct[_keep] * 100, "% out": (umi[~_sel][:, _keep] > 0).mean(0) * 100}).astype({"log2 FC": float}).sort_values("AUC", ascending=False).head(30).round(2).reset_index(drop=True)
    mo.vstack([mo.md(f"**Markers of {_lab}**"), mo.ui.table(_mk, selection=None, page_size=8, show_column_summaries=False)])


@app.cell
def _(genes, mo):
    marker_genes = mo.ui.multiselect(sorted(genes), value=["MS4A1", "CD79A", "CD3D", "IL7R", "CD8A", "NKG7", "GNLY", "LYZ", "CD14", "FCGR3A", "FCER1A", "PPBP"], label="Genes in the dot plot")
    marker_genes
    return (marker_genes,)


@app.cell(hide_code=True)
def _(C, genes, known_type, lognorm, marker_genes, mo, np, plt, umi):
    mo.stop(not marker_genes.value, mo.callout("Pick at least one gene.", kind="warn"))
    _g = marker_genes.value; _ix = [int(np.flatnonzero(genes == x)[0]) for x in _g]; _ty = sorted(set(known_type)); _mn = np.array([lognorm[known_type == t][:, _ix].mean(0) for t in _ty]); _fr = np.array([(umi[known_type == t][:, _ix] > 0).mean(0) for t in _ty]); _sc = _mn / np.maximum(_mn.max(0), 1e-9)
    _fig, _ax = plt.subplots(figsize=(max(5, 0.55 * len(_g) + 3), 3.8)); _x, _y = np.meshgrid(range(len(_g)), range(len(_ty))); _s = _ax.scatter(_x, _y, s=_fr * 220 + 2, c=_sc, cmap="Blues", vmin=0, vmax=1, edgecolor=C["grey"], lw=0.4); _ax.set_xticks(range(len(_g)), _g, rotation=60, ha="right", style="italic"); _ax.set_yticks(range(len(_ty)), _ty); _ax.margins(0.08, 0.1); _fig.colorbar(_s, ax=_ax, label="Mean expression\n(scaled per gene)"); _ax.set_title("Dot size: fraction of cells expressing the gene"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **A warning about these p-values.** Clusters were *defined* by gene expression, then tested on the same genes. The test is circular: split one uniform population in two and you will find "significant" markers. Use marker statistics for ranking, not as evidence that a cluster is real.

    ## 4. Comparing conditions: cells are not replicates

    Suppose 3 treated and 3 control people, and **no true effect**. People differ from each other, so all cells of a person shift together. Testing cells as independent samples mistakes person-to-person variation for a treatment effect. Summing counts per person (**pseudobulk**) and testing 3 against 3 is correct.
    """)


@app.cell
def _(mo):
    pb = mo.ui.dictionary({"cells": mo.ui.slider(10, 1000, step=10, value=200, label="Cells per person", show_value=True), "sd": mo.ui.slider(0, 0.8, step=0.05, value=0.3, label="Person-to-person sd (log scale)", show_value=True), "people": mo.ui.slider(2, 12, value=3, label="People per group", show_value=True)})
    mo.hstack([pb["cells"], pb["sd"], pb["people"]], justify="start", gap=2)
    return (pb,)


@app.cell
def _(np, pb, stats):
    def null_pvalues(cells, sd, people, genes=1000, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.normal(-0.5, 1, genes)
        mu = np.exp(base + rng.normal(0, sd, (2 * people, genes)))                 # one level per person and gene
        x = rng.poisson(mu[:, None, :], (2 * people, cells, genes)).astype(np.float32)
        g = np.repeat([0, 1], people)
        as_cells = stats.ttest_ind(x[g == 0].reshape(-1, genes), x[g == 1].reshape(-1, genes)).pvalue
        pseudobulk = stats.ttest_ind(np.log(x[g == 0].sum(1) + 1), np.log(x[g == 1].sum(1) + 1)).pvalue
        return as_cells, pseudobulk

    p_cells, p_pseudo = null_pvalues(**pb.value)
    return p_cells, p_pseudo


@app.cell(hide_code=True)
def _(C, np, p_cells, p_pseudo, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
    for _a, _p, _t, _c in [(_ax[0], p_cells, "Cells as replicates", C["orange"]), (_ax[1], p_pseudo, "Pseudobulk", C["green"])]: _a.hist(_p, bins=20, range=(0, 1), color=_c); _a.axhline(50, color="k", ls="--", lw=1); _a.set(xlabel="p-value (nothing truly changed)", title=f"{_t}: {np.nanmean(_p < 0.05):.0%} false positives at 0.05")
    _ax[0].set_ylabel("Genes"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    More cells make the first method *worse*. Only more people help.

    ## 5. RNA velocity

    Genes being switched on have extra unspliced RNA, and genes being switched off have too little. With transcription $\alpha(t)$, splicing rate $\beta$ and decay rate $\gamma$:

    $$\frac{du}{dt}=\alpha(t)-\beta u,\qquad\frac{ds}{dt}=\beta u-\gamma s$$

    At steady state $u=\frac{\gamma}{\beta}s$: a straight line. The **velocity** is the distance from that line, $v=\beta u-\gamma s$: above it the gene is rising, below it falling. Switch the gene off at different times.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why steady state is a straight line", [
        (r"\frac{du}{dt}=\alpha-\beta u,\qquad\frac{ds}{dt}=\beta u-\gamma s", "Unspliced RNA is made and spliced; spliced RNA appears and decays."),
        (r"\frac{ds}{dt}=0\ \Rightarrow\ \beta u=\gamma s", "At steady state the spliced amount no longer changes."),
        (r"u=\frac{\gamma}{\beta}\,s", "A line through the origin with slope γ/β."),
        (r"v=\frac{ds}{dt}=\beta u-\gamma s=\beta\left(u-\frac\gamma\beta s\right)", "Velocity is the height above that line, times β."),
    ])


@app.cell
def _(mo):
    from wigglystuff import Slider2D

    rates = mo.ui.anywidget(Slider2D(x=1.0, y=0.5, x_bounds=(0.2, 3.0), y_bounds=(0.1, 2.0), width=230, height=230))
    vel_off = mo.ui.slider(0.5, 15, step=0.5, value=8, label="Switch-off time", show_value=True)
    mo.hstack([rates, mo.vstack([mo.md("**Drag the dot.** Right: faster splicing β. Up: faster decay γ. Moving it along a diagonal through the origin keeps the slope γ/β, but changes how far the curves bulge."), vel_off])], justify="start", gap=2, widths=[1, 2])
    return rates, vel_off


@app.cell(hide_code=True)
def _(C, np, plt, rates, vel_off):
    _be, _ga, _off = rates.value["x"], rates.value["y"], vel_off.value
    _t = np.linspace(0, 24, 2400); _dt = _t[1]; _u, _s = np.zeros(2400), np.zeros(2400)
    for _i in range(1, 2400): _al = 5.0 if _t[_i] < _off else 0; _u[_i] = _u[_i - 1] + _dt * (_al - _be * _u[_i - 1]); _s[_i] = _s[_i - 1] + _dt * (_be * _u[_i - 1] - _ga * _s[_i - 1])
    _on = _t < _off; _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.5)); _ax[0].plot(_t, _u, color=C["purple"], ls="--", label="Unspliced u"); _ax[0].plot(_t, _s, color=C["blue"], label="Spliced s"); _ax[0].axvline(_off, color=C["grey"], ls=":"); _ax[0].set(xlabel="Time", ylabel="Amount"); _ax[0].legend()
    _ax[1].plot(_s[_on], _u[_on], color=C["orange"], lw=2.5, label="Switched on"); _ax[1].plot(_s[~_on], _u[~_on], color=C["blue"], lw=2.5, ls="--", label="Switched off"); _x = np.linspace(0, _s.max(), 2); _ax[1].plot(_x, _ga / _be * _x, color=C["black"], lw=1, label="Steady state"); _ax[1].set(xlabel="Spliced s", ylabel="Unspliced u", title=f"Phase portrait (β = {_be:.1f}, γ = {_ga:.1f})"); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now real data: developing mouse pancreas (embryonic day 15.5). We smooth counts over neighbours, fit the steady-state line through the extreme cells of each gene, and compute velocities. Then we ask, for each cell, which neighbours lie in the direction of its velocity.
    """)


@app.cell
def _(NearestNeighbors, ad, data, np, warnings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _a = ad.read_h5ad(data.fetch("pancreas_velocity"))
    _S0, _U0 = _a.layers["spliced"].tocsc(), _a.layers["unspliced"].tocsc()
    _ok = np.asarray((_S0 > 0).sum(0)).ravel() > 150; _ok &= np.asarray((_U0 > 0).sum(0)).ravel() > 80
    _S0, _U0 = _S0[:, _ok].toarray().astype(np.float32), _U0[:, _ok].toarray().astype(np.float32); vgenes = _a.var_names[_ok].to_numpy()
    _S1, _U1 = [x / np.maximum(x.sum(1, keepdims=True), 1) * np.median(x.sum(1)) for x in (_S0, _U0)]
    _h = np.argsort(-(_S1.var(0) / _S1.mean(0)))[:1500]; _S1, _U1, vgenes = _S1[:, _h], _U1[:, _h], vgenes[_h]
    vel_nn = NearestNeighbors(n_neighbors=30).fit(_a.obsm["X_pca"][:, :30]).kneighbors(return_distance=False)
    Ms, Mu = _S1[vel_nn].mean(1), _U1[vel_nn].mean(1)                     # average over 30 neighbours

    def steady_slope(s, u):
        x = s / max(s.max(), 1e-9) + u / max(u.max(), 1e-9)
        e = (x >= np.quantile(x, 0.95)) | (x <= np.quantile(x, 0.05))       # extremes are closest to steady state
        return (u[e] @ s[e]) / max(s[e] @ s[e], 1e-9)
    slopes = np.array([steady_slope(Ms[:, i], Mu[:, i]) for i in range(Ms.shape[1])])
    r2_vel = 1 - ((Mu - slopes * Ms) ** 2).sum(0) / ((Mu - Mu.mean(0)) ** 2).sum(0)
    V_cells = np.where((r2_vel > 0.05) & (slopes > 0.01), Mu - slopes * Ms, 0)
    panc_xy, panc_type = _a.obsm["X_umap"], _a.obs.clusters.astype(str).to_numpy()
    f"{(np.abs(V_cells).sum(0) > 0).sum()} genes used"
    return Ms, Mu, V_cells, panc_type, panc_xy, r2_vel, slopes, vel_nn, vgenes


@app.cell
def _(Ms, V_cells, mo, np, panc_xy, r2_vel, vel_nn, vgenes):
    _x = Ms[vel_nn] - Ms[:, None, :]                                        # displacement to each neighbour
    _num = np.einsum("cng,cg->cn", _x, V_cells); _den = np.linalg.norm(_x, axis=2) * np.linalg.norm(V_cells, axis=1)[:, None] + 1e-9
    _w = np.exp(_num / _den / 0.1); _w /= _w.sum(1, keepdims=True)         # neighbours that lie "ahead" get more weight
    _dxy = panc_xy[vel_nn] - panc_xy[:, None, :]; _dxy /= np.linalg.norm(_dxy, axis=2, keepdims=True) + 1e-9
    arrow = (_w[:, :, None] * _dxy).sum(1) - _dxy.mean(1)
    vel_gene = mo.ui.dropdown(sorted(vgenes[(r2_vel > 0.05)]), value="Ghrl" if "Ghrl" in vgenes else None, label="Gene for the phase portrait", searchable=True)
    vel_gene
    return arrow, vel_gene


@app.cell(hide_code=True)
def _(Ms, Mu, arrow, np, panc_type, panc_xy, plt, slopes, vel_gene, vgenes):
    _ty = sorted(set(panc_type)); _cm = plt.get_cmap("tab10"); _fig, _ax = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.4, 1])
    _i = int(np.flatnonzero(vgenes == vel_gene.value)[0]) if vel_gene.value else 0
    for _k, _t in enumerate(_ty): _m = panc_type == _t; _ax[0].scatter(*panc_xy[_m].T, s=5, color=_cm(_k), alpha=0.35, rasterized=True); _ax[0].text(*np.median(panc_xy[_m], 0), _t, fontsize=8, ha="center", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75)); _ax[1].scatter(Ms[_m, _i], Mu[_m, _i], s=5, color=_cm(_k), rasterized=True)
    _g = [np.linspace(panc_xy[:, d].min(), panc_xy[:, d].max(), 26) for d in (0, 1)]; _P, _Q = [], []
    for _x in _g[0]:
        for _y in _g[1]:
            _d = np.linalg.norm(panc_xy - [_x, _y], axis=1); _n = _d < 0.6 * (_g[0][1] - _g[0][0])
            if _n.sum() > 5: _P.append((_x, _y)); _Q.append(arrow[_n].mean(0))
    _P, _Q = np.array(_P), np.array(_Q); _ax[0].quiver(*_P.T, *_Q.T, color="k", width=0.003, zorder=5); _ax[0].set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", title="Arrows: predicted direction of change"); _x = np.linspace(0, Ms[:, _i].max(), 2); _ax[1].plot(_x, slopes[_i] * _x, color="k", lw=1); _ax[1].set(xlabel="Spliced (smoothed)", ylabel="Unspliced (smoothed)", title=f"{vgenes[_i]}: above the line is rising"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The flow from endocrine progenitors toward hormone-producing cells agrees with known biology. But it would look just as smooth if a few genes broke the assumptions, so treat velocity as a hypothesis. A library prep note: velocity needs intronic reads. In 3' kits these come mostly from internal priming at A-rich stretches, so many genes have too few.

    ## 6. Composition, clonotypes, cell-cell communication (simulated)

    **Composition.** Proportions sum to one, so one expanding type drags the others down (same trap as in notebook 10).
    **Clonotypes.** V(D)J sequencing counts T cell clones. How many clones did you *not* see? The Chao1 estimate uses clones seen once ($f_1$) and twice ($f_2$): $\hat S=S_{obs}+f_1^2/(2f_2)$. It is a *lower bound*, as the plot shows.
    **Communication.** Tools score ligand mean × receptor mean for each pair of clusters and compare with shuffled labels.
    """)


@app.cell
def _(mo):
    vdj = mo.ui.dictionary({"cells": mo.ui.slider(100, 10000, step=100, value=2000, label="T cells sequenced", show_value=True), "skew": mo.ui.slider(0, 1.5, step=0.1, value=0.8, label="Clonal expansion (power-law exponent)", show_value=True)})
    mo.hstack([vdj["cells"], vdj["skew"]], justify="start", gap=2)
    return (vdj,)


@app.cell(hide_code=True)
def _(C, np, plt, vdj):
    _rng = np.random.default_rng(0); _S = 5000; _p = np.arange(1, _S + 1.0) ** -vdj["skew"].value; _p /= _p.sum(); _xs = np.unique(np.linspace(100, vdj["cells"].value, 12).astype(int)); _ob, _ch = [], []
    for _n in _xs: _k = _rng.multinomial(_n, _p); _f1, _f2 = (_k == 1).sum(), max((_k == 2).sum(), 1); _ob.append((_k > 0).sum()); _ch.append((_k > 0).sum() + _f1**2 / (2 * _f2))
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.2)); _ax[0].plot(_xs, _ob, "o-", color=C["blue"], label="Clones seen"); _ax[0].plot(_xs, _ch, "s--", color=C["orange"], label="Chao1 estimate"); _ax[0].axhline(_S, color="k", lw=1, ls=":", label="Truth"); _ax[0].set(xlabel="Cells sequenced", ylabel="Clonotypes", ylim=(0, _S * 1.4)); _ax[0].legend(fontsize=8); _ks = np.sort(_k[_k > 0])[::-1]; _ax[1].loglog(np.arange(1, len(_ks) + 1), _ks, color=C["green"]); _ax[1].set(xlabel="Clone rank", ylabel="Cells in clone", title="Clone sizes"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Spatial patterns: Moran's I

    Is a gene's expression clustered in space, or scattered? Moran's $I$ is a correlation between each spot and its neighbours ($w_{ij}=1$ for neighbours):

    $$I=\frac{n}{\sum_{ij}w_{ij}}\cdot\frac{\sum_{ij}w_{ij}(x_i-\bar x)(x_j-\bar x)}{\sum_i(x_i-\bar x)^2}$$

    It is near 0 for random patterns, near 1 for smooth domains, and negative for checkerboards. Shuffling the spots gives the null distribution. Below, simulated tissue with adjustable diffusion between spots.
    """)


@app.cell
def _(mo):
    sp = mo.ui.dictionary({"signal": mo.ui.slider(0, 3, step=0.1, value=1, label="Domain contrast (log)", show_value=True), "depth": mo.ui.slider(0.2, 20, step=0.2, value=3, label="Mean count per spot", show_value=True), "diff": mo.ui.slider(0, 3, step=0.25, value=0.5, label="RNA diffusion (spots)", show_value=True)})
    mo.hstack([sp["signal"], sp["depth"], sp["diff"]], justify="start", gap=2)
    return (sp,)


@app.cell
def _(np, sp):
    from scipy.ndimage import gaussian_filter

    def morans_i(x):
        z = x - x.mean()
        pairs = (z[1:] * z[:-1]).sum() + (z[:, 1:] * z[:, :-1]).sum()        # each neighbour pair once
        n_pairs = z[1:].size + z[:, 1:].size
        return x.size / n_pairs * pairs / (z**2).sum()

    _rng = np.random.default_rng(1); _yy, _xx = np.mgrid[:40, :40]
    _dom = ((_xx - 15) ** 2 + (_yy - 22) ** 2 < 90) | ((_xx - 31) ** 2 + (_yy - 9) ** 2 < 30)
    _mu = np.exp(sp["signal"].value * _dom); _mu = gaussian_filter(_mu, sp["diff"].value) if sp["diff"].value else _mu
    spots = _rng.poisson(_mu / _mu.mean() * sp["depth"].value).astype(float)
    moran_obs = morans_i(spots); moran_null = np.array([morans_i(_rng.permutation(spots.ravel()).reshape(40, 40)) for _ in range(500)])
    return moran_null, moran_obs, spots


@app.cell(hide_code=True)
def _(C, moran_null, moran_obs, plt, spots):
    _fig, _ax = plt.subplots(1, 2, figsize=(9.5, 3.6)); _im = _ax[0].imshow(spots, cmap="viridis"); _ax[0].set(xticks=[], yticks=[], title="Counts per spot"); _fig.colorbar(_im, ax=_ax[0]); _ax[1].hist(moran_null, bins=30, color=C["light"], label="500 shuffles"); _ax[1].axvline(moran_obs, color=C["orange"], lw=2, label="Observed"); _ax[1].set(xlabel="Moran's I", ylabel="Shuffles", title=f"I = {moran_obs:.2f}, p {'<' if (moran_null >= moran_obs).sum() == 0 else '='} {((moran_null >= moran_obs).sum() + 1) / 501:.3f}"); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("You have 10,000 cells from 2 patients and 2 controls. What is your sample size for a treatment effect?", ["10,000", "5,000 per group", "2 per group", "The number of clusters"], 2, "People were treated, not cells. Everything that varies between people must be estimated from two of them."),
        ui.quiz("Two clusters are far apart on a UMAP. You can conclude", ["They are biologically more different than close clusters", "Little: UMAP does not preserve long distances", "They come from different samples", "They are doublets"], 1, "Compare them in PC space or by gene expression instead."),
        mo.md("## Limits"), ui.limitations("18"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Rerun the clustering with 2 PCs, then 50. Which cell types merge or split?
    2. Take only CD14+ monocytes, split them with Leiden at high resolution, and test for markers. Are any "significant"? What does that tell you?
    3. Give the simulated spots a gradient instead of domains. Does Moran's $I$ distinguish the two?
    4. **Real tools:** Scanpy, Seurat; Scrublet; scVI; scVelo; Milo and scCODA for composition; CellPhoneDB; Scirpy; Squidpy.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form18, view18 = panel.editor("P18")
    view18
    return (form18,)


@app.cell(hide_code=True)
def _(form18, panel):
    panel.result("P18", form18)


if __name__ == "__main__":
    app.run()
