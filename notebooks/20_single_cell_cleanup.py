import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="20 Single-cell clean-up")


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
    ui.header("20 · Single-cell clean-up: doublets and ambient RNA", 70, [
        "predict how many droplets hold two cells, and how many of those can be detected at all",
        "find doublets by simulating them from your own data",
        "understand ambient RNA as a mixture, and estimate its share from genes a cell cannot make",
        "remove the soup, and know what the correction cannot restore",
        "say how cells are told from empty droplets, and which cells that step loses",
        "order the cleaning steps and see what each one changes downstream",
    ], ["pbmc3k", "tenx_pbmc1k_raw", "tenx_pbmc1k_filtered"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 09 filtered cells by counts and mitochondrial share and went straight to clustering. Two artefacts pass those filters and then create structure that looks like biology:

    - **Doublets.** A droplet that caught two cells looks like one cell expressing both programmes: a "new intermediate cell type".
    - **Ambient RNA.** Burst cells release RNA into the suspension. Every droplet carries a little of this soup, so every cell seems to express a little of everything, most visibly the strongest genes of the commonest cells.

    The data are the 2,638 blood cells of notebook 09 (10x Genomics, processed by the scanpy authors), with their published cell-type labels.
    """)


@app.cell
def _(mo, np, pd):
    from seqlab.projects import p20

    counts, genes, label = p20.load_pbmc()
    gene_at = {g: i for i, g in enumerate(genes)}
    types = pd.Series(label).value_counts()
    mo.md(f"{counts.shape[0]:,} cells × {counts.shape[1]:,} genes, median {int(np.median(counts.sum(1))):,} molecules per cell. Cell types: " + ", ".join(f"{k} {v}" for k, v in types.items()) + ".")
    return counts, gene_at, label, p20, types


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. How many doublets to expect

    Cells arrive in droplets at random. If the average droplet receives $\lambda$ cells, the number in one droplet is Poisson:

    $$
    P(k)=\frac{\lambda^k e^{-\lambda}}{k!},\qquad
    \frac{P(k\ge2)}{P(k\ge1)}=\frac{1-e^{-\lambda}-\lambda e^{-\lambda}}{1-e^{-\lambda}}\approx\frac{\lambda}{2}\quad\text{for small }\lambda
    $$

    Loading more cells raises $\lambda$ and the doublet share almost in proportion. That is the origin of the rule of thumb for 10x instruments, "about 0.8% doublets per thousand cells recovered".

    Only **heterotypic** doublets (two different cell types) look unusual. Two T cells in one droplet look like one large T cell. If type $i$ makes up a share $p_i$ of the cells, the share of doublets that are heterotypic is $1-\sum_i p_i^2$.
    """)


@app.cell
def _(mo):
    load = mo.ui.slider(500, 20000, step=500, value=3000, label="Cells recovered", show_value=True)
    load
    return (load,)


@app.cell(hide_code=True)
def _(C, load, mo, np, p20, plt, types):
    _n = load.value; _lam = _n * 0.008 / 1000 * 2; _rate = (1 - np.exp(-_lam) - _lam * np.exp(-_lam)) / (1 - np.exp(-_lam)); _p = (types / types.sum()).to_numpy(); _het = p20.heterotypic_fraction(_p)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.3)); _x = np.arange(500, 20001, 500); _l = _x * 0.016 / 1000; _r = (1 - np.exp(-_l) - _l * np.exp(-_l)) / (1 - np.exp(-_l))
    _ax[0].plot(_x, _r * 100, color=C["blue"], label="All doublets"); _ax[0].plot(_x, _r * _het * 100, color=C["orange"], label="Detectable (heterotypic)"); _ax[0].plot(_n, _rate * 100, "o", color=C["blue"]); _ax[0].set(xlabel="Cells recovered", ylabel="Share of droplets with cells (%)", title="More cells, more doublets"); _ax[0].legend(fontsize=8)
    _ax[1].barh(types.index[::-1], _p[::-1] * 100, color=C["sky"]); _ax[1].set(xlabel="Share of cells (%)", title=f"This sample: {_het:.0%} of doublets are heterotypic")
    mo.vstack([_fig, mo.md(f"At **{_n:,}** cells: about **{_rate:.1%}** doublets, {_rate * _n:.0f} droplets, of which about {_rate * _het * _n:.0f} mix two types. (The Poisson rate is set so that small loads match 0.8% per thousand cells; real rates depend on the instrument and protocol.)")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For this dataset (about 2,700 cells) expect roughly 2%, nearly 60 doublets, three quarters of them detectable in principle. A sample dominated by one cell type has few detectable doublets, and no method can do anything about the rest.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("How many doublets, and how many can be seen", [
        (r"k\sim\text{Poisson}(\lambda)", "Cells fall into droplets independently, so the number in one droplet is Poisson."),
        (r"P(0)=e^{-\lambda},\qquad P(1)=\lambda e^{-\lambda}", "Most droplets are empty, by design."),
        (r"\frac{P(k\ge2)}{P(k\ge1)}=\frac{1-e^{-\lambda}-\lambda e^{-\lambda}}{1-e^{-\lambda}}", "Among droplets that contain cells, the share with more than one."),
        (r"e^{-\lambda}\approx1-\lambda+\tfrac{\lambda^2}{2}\ \Rightarrow\ \frac{\lambda^2/2}{\lambda}=\frac{\lambda}{2}", "For small λ this is half of λ: doublets rise in proportion to the cells loaded."),
        (r"P(\text{two different types})=1-\sum_i p_i^2", "Two cells drawn at random are of the same type with probability Σ pᵢ²."),
        (r"\text{detectable doublets}\approx\frac{\lambda}{2}\left(1-\sum_i p_i^2\right)", "Only these look unusual. The rest are invisible to any method based on expression."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Finding doublets by making them

    We do not know what a doublet looks like, but we can make some: add the counts of two random cells. Then ask of every real cell: **are your neighbours real cells or artificial doublets?** A real singlet lives among other singlets. A real doublet lives where the artificial ones fall.

    1. Simulate as many doublets as there are cells.
    2. Normalise, take logs, select variable genes, reduce to 20 principal components — real and simulated cells together.
    3. For each real cell, the score is the share of simulated doublets among its $k$ nearest neighbours.
    """)


@app.cell
def _(counts, label, np, p20):
    rng = np.random.default_rng(0)
    simulated, pairs = p20.simulate_doublets(counts, len(counts), rng)
    is_sim = np.r_[np.zeros(len(counts), bool), np.ones(len(simulated), bool)]
    embedding = p20.embed(np.vstack([counts, simulated]))
    score_all = p20.knn_score(embedding, is_sim, 30)
    score, score_sim = score_all[:len(counts)], score_all[len(counts):]
    hetero_sim = label[pairs[:, 0]] != label[pairs[:, 1]]
    f"median score: real cells {np.median(score):.2f}, simulated doublets {np.median(score_sim):.2f} (two types {np.median(score_sim[hetero_sim]):.2f}, same type {np.median(score_sim[~hetero_sim]):.2f})"
    return embedding, hetero_sim, score, score_sim


@app.cell
def _(mo):
    flag_pct = mo.ui.slider(0.5, 10, step=0.5, value=3, label="Flag the top … % of real cells", show_value=True)
    flag_pct
    return (flag_pct,)


@app.cell(hide_code=True)
def _(
    C,
    counts,
    embedding,
    flag_pct,
    gene_at,
    hetero_sim,
    label,
    mo,
    np,
    pd,
    plt,
    score,
    score_sim,
):
    _cut = np.quantile(score, 1 - flag_pct.value / 100); flagged = score >= _cut; _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.8)); _b = np.linspace(0, 1, 31)
    _ax[0].hist([score, score_sim[hetero_sim], score_sim[~hetero_sim]], bins=_b, density=True, histtype="step", lw=1.6, color=[C["blue"], C["orange"], C["gold"]], label=["Real cells", "Simulated, two types", "Simulated, same type"]); _ax[0].axvline(_cut, color="k", ls="--", lw=1); _ax[0].set(xlabel="Doublet score", ylabel="Density", yscale="log", title="Scores"); _ax[0].legend(fontsize=7)
    _e = embedding[:len(counts)]; _ax[1].scatter(_e[:, 0], _e[:, 1], s=4, color=C["light"]); _ax[1].scatter(_e[flagged, 0], _e[flagged, 1], s=12, color=C["orange"], label=f"Flagged ({flagged.sum()})"); _ax[1].set(xlabel="PC 1", ylabel="PC 2", title="Flagged cells lie between clusters"); _ax[1].legend(fontsize=8)
    _tot = counts.sum(1); _ax[2].boxplot([_tot[~flagged], _tot[flagged]], tick_labels=["Not flagged", "Flagged"], patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k")); _ax[2].set(ylabel="Molecules per cell", yscale="log", title=f"Median {np.median(_tot[~flagged]):,.0f} vs {np.median(_tot[flagged]):,.0f}")
    _cd3, _lyz = counts[:, gene_at["CD3D"]] > 0, counts[:, gene_at["LYZ"]] > 1
    mo.vstack([_fig, mo.md(f"Independent checks on the flagged cells: they hold **{np.median(_tot[flagged]) / np.median(_tot[~flagged]):.1f}×** the molecules, and **{(_cd3 & _lyz)[flagged].mean():.0%}** of them express both a T-cell gene (CD3D) and a monocyte gene (LYZ, at least 2 molecules), against {(_cd3 & _lyz)[~flagged].mean():.0%} of the others. Published types of the flagged cells: " + ", ".join(f"{k} {v}" for k, v in pd.Series(label[flagged]).value_counts().items()) + ".")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Neither check was used by the method, and both agree with it: flagged cells are larger and co-express markers of two lineages.

    **How good is it?** With real data we do not know the true doublets. But we can plant some: add 150 known doublets to the data, run the whole procedure (which simulates its *own* doublets, independent of ours), and see where the planted ones rank.
    """)


@app.cell
def _(mo, np, p20, pd):
    planted_counts, is_planted, planted_hetero = p20.planted(seed=0, n=150)
    planted_score = p20.doublet_scores(planted_counts)
    auc_all = p20.auc(planted_score, is_planted)
    top = planted_score >= np.quantile(planted_score, 0.92)
    recall = pd.DataFrame({"planted": [planted_hetero.sum(), (~planted_hetero).sum()], "found in the top 8%": [top[is_planted][planted_hetero].sum(), top[is_planted][~planted_hetero].sum()]}, index=["two different types", "same type"])
    recall["recall"] = (recall["found in the top 8%"] / recall.planted).round(2)
    mo.vstack([mo.md(f"**AUC {auc_all:.3f}** for planted against real cells."), mo.ui.table(recall.rename_axis("planted doublet").reset_index(), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Doublets of two types are found almost always, doublets of one type much less often, as section 1 predicted. Three more limits:

    - **The threshold is a choice.** The score is not a probability. Use the expected rate from section 1 to decide how many to remove, and look at what you remove.
    - **Simulated doublets are sums.** Real doublets may have lost RNA from one of the cells, and cells differ in size, so real doublets are harder than planted ones. This benchmark is optimistic.
    - **Real intermediate states look like doublets.** A cell that truly expresses two programmes (a differentiating progenitor, an activated cell) is scored high. Check that flagged cells have more molecules; true intermediates need not.

    Run doublet detection **per sample, before** merging samples: a doublet forms within one lane. Cell hashing or genotypes (cells from two donors in one droplet) detect doublets independently of expression, and catch same-type doublets as well.

    ## 3. Ambient RNA: every droplet contains some soup

    Model each droplet's counts as a mixture. A share $\rho$ of its molecules comes from the soup, whose composition $s_g$ is roughly the average of all cells; the rest comes from the cell itself, with profile $c_g$:

    $$
    E[x_g]=N\left[(1-\rho)\,c_g+\rho\,s_g\right]
    $$

    For a gene the cell does not make at all ($c_g=0$), every molecule seen is soup, and $\rho$ can be read off:

    $$
    \hat\rho=\frac{\sum_{\text{cells}}\sum_{g\in\text{markers}}x_g}{\sum_{\text{cells}}N\sum_{g\in\text{markers}}s_g}
    $$

    T, B and NK cells do not make lysozyme (LYZ) or the S100A8/9 proteins of monocytes, nor platelet factors or haemoglobin. Molecules of those genes in lymphocytes are a soup thermometer.

    **What is real and what is simulated here.** The empty droplets of this experiment, from which the soup is normally measured, are not in the public processed file. So the soup profile is taken as the average of all cells, and to test the estimator we *add* soup of known size to the real cells. The cells are real; the added contamination is simulated.
    """)


@app.cell
def _(mo):
    rho_true = mo.ui.slider(0, 0.3, step=0.02, value=0.10, label="Soup added (share of each cell's final molecules, simulated)", show_value=True)
    rho_true
    return (rho_true,)


@app.cell
def _(counts, gene_at, label, np, p20, rho_true):
    dirty, soup = p20.contaminate(counts, rho_true.value, seed=1)
    markers = np.array([gene_at[g] for g in ("LYZ", "S100A8", "S100A9", "PPBP", "PF4", "HBB", "HBA1") if g in gene_at])
    lymphocytes = np.isin(label, ["CD4 T cells", "CD8 T cells", "B cells", "NK cells"])
    rho_before = p20.ambient_fraction(counts, soup, markers, lymphocytes)
    rho_after = p20.ambient_fraction(dirty, soup, markers, lymphocytes)
    rho_added = (rho_after - rho_before) / (1 - rho_before)          # the baseline is itself diluted by what was added
    cleaned = p20.remove_ambient(dirty, soup, rho_added)
    return (
        cleaned,
        dirty,
        lymphocytes,
        markers,
        rho_added,
        rho_after,
        rho_before,
        soup,
    )


@app.cell(hide_code=True)
def _(
    C,
    cleaned,
    counts,
    dirty,
    gene_at,
    label,
    lymphocytes,
    markers,
    mo,
    np,
    p20,
    plt,
    rho_added,
    rho_after,
    rho_before,
    rho_true,
    soup,
):
    _lyz = gene_at["LYZ"]; _per = lambda M: M[:, _lyz] / M.sum(1) * 1e4; _groups = ["CD14+ Monocytes", "CD4 T cells", "B cells", "NK cells"]; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.6)); _w = 0.27
    for _j, (_M, _n, _c) in enumerate(((counts, "As published", C["blue"]), (dirty, "Soup added", C["orange"]), (cleaned, "Corrected", C["green"]))):
        _ax[0].bar(np.arange(4) + (_j - 1) * _w, [_per(_M)[label == g].mean() for g in _groups], _w, color=_c, label=_n)
    _ax[0].set_xticks(range(4), _groups, fontsize=8); _ax[0].set(yscale="log", ylabel="LYZ per 10,000 molecules (mean)", title="A monocyte gene in cells that do not make it"); _ax[0].legend(fontsize=8)
    _grid = np.arange(0, 0.31, 0.02); _est = [p20.ambient_fraction(p20.contaminate(counts, r, 1)[0], soup, markers, lymphocytes) for r in _grid]
    _ax[1].plot(_grid, _est, "o-", color=C["blue"], label="Estimate"); _ax[1].plot(_grid, _grid + (1 - _grid) * rho_before, "--", color=C["grey"], label="Added + diluted baseline"); _ax[1].plot(_grid, _grid, ":", color="k", label="Added"); _ax[1].set(xlabel="Soup added (simulated)", ylabel="Estimated ambient share", title="The estimator tracks what was added"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{rho_before:.3f}", label="Estimate, data as published"), mo.stat(f"{rho_after:.3f}", label="Estimate after adding soup"), mo.stat(f"{rho_added:.3f}", label="Recovered added share", caption=f"truly added: {rho_true.value:.2f}")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two findings. The estimator recovers what we added: the estimate follows the dashed line, which is the added share plus the baseline diluted by it, $\rho+(1-\rho)\rho_0$. And the published data are not clean: before we add anything, the marker genes in lymphocytes already amount to about 6% soup-equivalent. Part of that is real ambient RNA in the original experiment, part is the few doublets and mislabelled cells in the "clean" group, and part is our assumption that the soup equals the cell average. With empty droplets one could tell these apart; here we cannot.

    **Correcting.** Subtract the expected soup, $\rho N s_g$, from each cell and stop at zero. The left panel shows the LYZ signal in lymphocytes returning towards its starting level, while monocytes, which truly make LYZ, hardly change.

    What the correction cannot do:

    - It removes the **expected** soup, not the actual molecules. A cell that by chance got three soup molecules of a gene where 0.5 were expected keeps a false signal; a cell that got none loses real counts of other genes. The noise stays.
    - Corrected values are no longer counts. Methods that assume counts (notebooks 07 and 09) need care, or a method that models the mixture instead of subtracting.
    - One $\rho$ for all cells is crude. Small cells have a larger share of soup, because the soup per droplet is roughly constant while the cell's own RNA is not.
    - The soup is dominated by the genes of fragile, abundant cells. In tissue, that is often not the average.

    ### Why it matters: a marker test before and after
    """)


@app.cell
def _(cleaned, counts, dirty, gene_at, label, mo, np, pd):
    def marker_test(M, group, rest):
        """Share of the cells in `group` and in `rest` with at least one molecule of LYZ, and the odds ratio."""
        a, b = (M[group, gene_at["LYZ"]] >= 1).mean(), (M[rest, gene_at["LYZ"]] >= 1).mean()
        return a, b

    t_cells = np.isin(label, ["CD4 T cells", "CD8 T cells"]); mono = label == "CD14+ Monocytes"
    detect = pd.DataFrame({name: marker_test(M, t_cells, mono) for name, M in (("as published", counts), ("soup added", dirty), ("corrected (rounded)", np.rint(cleaned)))}, index=["T cells with LYZ detected", "monocytes with LYZ detected"]).T
    mo.ui.table((detect * 100).round(1).rename_axis("data").reset_index(), selection=None, show_column_summaries=False, label="Cells with at least one LYZ molecule (%)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Even in the data as published, about half of the T cells show at least one LYZ molecule: LYZ is so abundant in monocytes that the real soup of this experiment is full of it. With 10% soup added it is four T cells in five. A marker list computed on such data reports LYZ in every cluster, and a careless reader finds a "myeloid-like T cell".

    ## 4. Before all of this: which droplets hold a cell?

    Everything above started from a matrix of cells. The instrument delivers something else: counts for every barcode it saw, several hundred thousand of them, and most belong to **empty droplets** that contain only soup. Someone, usually a default setting, decided which barcodes are cells.

    **What is simulated here.** The public file holds only the barcodes that were called cells. So this section builds a raw matrix: the 2,638 real cells, plus 6,000 simulated empty droplets drawn from the soup profile, plus 300 simulated **small cells** (real cells thinned to 100 to 300 molecules, like platelets or damaged cells).
    """)


@app.cell
def _(p20, ui):
    drops, drop_kind, drop_soup, drop_type = p20.simulate_droplets(0)
    drop_total = drops.sum(1)
    cut = p20.split_threshold(drop_total)
    below = drop_total <= cut
    p_ambient = p20.ambient_test(drops[below], drop_soup)
    q_ambient = ui.bh(p_ambient); rescued = q_ambient < 0.01; kind_below = drop_kind[below]
    return (
        below,
        cut,
        drop_kind,
        drop_total,
        drop_type,
        kind_below,
        p_ambient,
        rescued,
    )


@app.cell(hide_code=True)
def _(
    C,
    below,
    cut,
    drop_kind,
    drop_total,
    drop_type,
    kind_below,
    mo,
    np,
    p_ambient,
    plt,
    rescued,
    types,
):
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.6)); _o = np.argsort(-drop_total); _cc = {"cell": C["blue"], "small cell": C["orange"], "empty": C["light"]}
    _ax[0].scatter(np.arange(1, len(_o) + 1), drop_total[_o], s=3, c=[_cc[k] for k in drop_kind[_o]]); _ax[0].axhline(cut, color="k", ls="--", lw=0.8); _ax[0].set(xscale="log", yscale="log", xlabel="Droplets, ranked by total", ylabel="Molecules", title=f"Barcode-rank plot: threshold {cut:.0f}")
    _ax[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in _cc.items()], fontsize=8)
    _b = np.linspace(0, 1, 21); _ax[1].hist([p_ambient[kind_below == "empty"], p_ambient[kind_below == "small cell"]], bins=_b, density=True, color=[C["light"], C["orange"]], label=["Empty (should be flat)", "Small cells"]); _ax[1].set(xlabel="p-value: is this profile unlike the soup?", ylabel="Density", yscale="log", title="Below the threshold"); _ax[1].legend(fontsize=8)
    _types = [t for t in types.index if ((kind_below == "small cell") & (drop_type[below] == t)).sum() >= 5]; _rec = [rescued[(kind_below == "small cell") & (drop_type[below] == t)].mean() for t in _types]
    _ax[2].barh(_types[::-1], np.array(_rec[::-1]) * 100, color=C["orange"]); _ax[2].set(xlabel="Small cells recovered at 1% FDR (%)", xlim=(0, 100), title="Which small cells can be told from soup")
    mo.vstack([_fig, mo.md(f"A threshold on the total calls **{(drop_total[drop_kind == 'cell'] > cut).mean():.0%}** of the ordinary cells and {(drop_total[drop_kind == 'empty'] > cut).mean():.1%} of the empty droplets, but only {(drop_total[drop_kind == 'small cell'] > cut).mean():.0%} of the small cells: "
                     f"they have no more molecules than a well-filled empty droplet. Testing each low-count droplet's **profile** against the soup recovers **{rescued[kind_below == 'small cell'].mean():.0%}** of them at a false discovery rate of 1%, with {rescued[kind_below == 'empty'].sum()} empty droplets called by mistake.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two lessons. The total alone cannot separate small cells from empty droplets, so a threshold silently removes whole cell types that are small: platelets, some immune cells, damaged nuclei. A test on the profile (the idea of EmptyDrops) asks a better question, "does this droplet look like the soup?", and the right panel shows its limit: a cell is recovered only if it looks **different** from the soup. Monocytes often do: nearly half of the small monocytes are recovered. T cells, which make up most of the soup in this sample, almost never do, and stay invisible. With 100 to 300 molecules per droplet there is simply little evidence to test.

    The test also assumes that the soup profile is known. It is estimated from the smallest droplets, which works unless those include small cells.

    ## 5. The same questions on a real raw matrix

    Section 4 built its droplets from a model. Here is what an instrument delivers: the **raw** matrix of a 10x run of about a thousand blood cells, every barcode included, together with the list of barcodes that the vendor's software (Cell Ranger) called cells. The file is 130 MB and is downloaded on first use. Nothing below is simulated.
    """)


@app.cell
def _(np, p20):
    real = p20.load_raw_droplets(); real_total, real_called, real_counts = real["total"], real["called"], real["counts"]
    all_totals = real["all_totals"]; mito = np.char.startswith(real["genes"].astype(str), "MT-")
    floors = [1, 10, 50, 100]; floor_cut = {f: p20.split_threshold(all_totals[all_totals >= f]) for f in floors}
    return (
        all_totals,
        floor_cut,
        floors,
        mito,
        real,
        real_called,
        real_counts,
        real_total,
    )


@app.cell(hide_code=True)
def _(
    C,
    all_totals,
    floor_cut,
    floors,
    mo,
    np,
    pd,
    plt,
    real,
    real_called,
    real_total,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.8)); _s = np.sort(all_totals)[::-1]; _ax[0].plot(np.arange(1, len(_s) + 1), _s, color=C["blue"]); _ax[0].axhline(real_total[real_called].min(), color=C["orange"], ls="--", label=f"Smallest cell called by Cell Ranger ({int(real_total[real_called].min())})")
    for _f in floors: _ax[0].axhline(floor_cut[_f], color=C["grey"], ls=":", lw=0.8)
    _ax[0].set(xscale="log", yscale="log", xlabel="Barcodes, ranked by total", ylabel="Counts", title="Barcode-rank plot of a real run (dotted: the cuts of the table)"); _ax[0].legend(fontsize=8)
    _ax[1].hist(np.log10(all_totals), bins=80, color=C["sky"]); _ax[1].set(yscale="log", xlabel="Counts per barcode (log10)", ylabel="Barcodes (log scale)", title="Almost every barcode is nearly empty")
    cut_table = pd.DataFrame([dict(barcodes_considered=f"at least {f} count{'s' if f > 1 else ''}", cut=round(floor_cut[f]), called=int((all_totals > floor_cut[f]).sum()),
                                   of_cell_rangers_cells=int((real_total[real_called] > floor_cut[f]).sum())) for f in floors])
    mo.vstack([_fig, mo.md(f"The barcode list has **{real['n_barcodes']:,}** entries. **{len(all_totals):,}** received at least one count, and Cell Ranger called **{int(real_called.sum()):,}** of them cells. "
                           f"The barcodes with at most 100 counts hold {all_totals[all_totals <= 100].sum() / all_totals.sum():.0%} of all counts in the run: that is the soup, measured.\n\n"
                           "**The cut of section 4, applied here.** It splits the totals into two groups. Which barcodes go into the split has to be chosen first:"), mo.ui.table(cut_table, selection=None)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With every barcode included, the method splits the empty droplets from the slightly less empty ones and calls a hundred thousand "cells". The answer then moves with the floor, which is a choice nobody can defend from the data. In section 4 the same method worked, because the simulated droplets came in two tidy groups of similar size. This run has about two hundred near-empty barcodes for every cell.

    **The test against the soup, on droplets that should be empty.** Estimate the soup from half of the barcodes with 5 to 100 counts, and test the other half. If these droplets hold nothing but soup, about 5% should have p below 0.05, whatever their size.
    """)


@app.cell
def _(mito, np, p20, pd, real_counts, real_total):
    _r = np.random.default_rng(0); low_idx = np.flatnonzero(real_total <= 100); in_half = _r.random(len(low_idx)) < 0.5
    real_soup = np.asarray(real_counts[low_idx[in_half]].sum(0)).ravel().astype(float); real_soup /= real_soup.sum(); held_out = low_idx[~in_half]
    calibration = []
    for _lo, _hi in ((5, 10), (11, 20), (21, 30), (31, 50), (51, 100)):
        _m = held_out[(real_total[held_out] >= _lo) & (real_total[held_out] <= _hi)][:3000]; _dense = np.asarray(real_counts[_m].todense(), float); _p = p20.ambient_test(_dense, real_soup); _mt = _dense[:, mito].sum(1) / _dense.sum(1)
        calibration.append(dict(counts=f"{_lo} to {_hi}", droplets=len(_m), p_below_0_05=round(float((_p < 0.05).mean()), 3), mito_share_if_rejected=round(float(np.median(_mt[_p < 0.05])), 2) if (_p < 0.05).any() else np.nan, mito_share_if_not=round(float(np.median(_mt[_p >= 0.05])), 2)))
    calibration = pd.DataFrame(calibration); soup_mito = float(real_soup[mito].sum())
    return calibration, real_soup, soup_mito


@app.cell(hide_code=True)
def _(calibration, mo, soup_mito):
    mo.vstack([mo.ui.table(calibration, selection=None),
               mo.md(f"For the smallest droplets the test behaves: **{calibration.p_below_0_05.iloc[0]:.1%}** are rejected at 0.05. Among droplets of 51 to 100 counts it rejects **{calibration.p_below_0_05.iloc[-1]:.0%}**. "
                     f"Those droplets are not cells. Look at the last two columns: the rejected ones are made of mitochondrial transcripts (a median share of {calibration.mito_share_if_rejected.iloc[-1]:.0%}, against {soup_mito:.0%} in the soup). "
                     "They are debris: mitochondria and fragments of cells that broke, each in its own droplet.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is what the simulation could not show, because it had only two kinds of droplet. A real run has at least three: cells, soup, and **debris**. The test asks "is this profile unlike the soup?", and debris is very unlike the soup. *Unlike the soup* does not mean *a cell*. That is why real pipelines follow the empty-droplet test with the mitochondrial filter of notebook 09, and why the order of the two matters.
    """)


@app.cell
def _(mito, np, p20, real_called, real_counts, real_soup, real_total):
    between = (real_total > 100) & ~real_called; between_dense = np.asarray(real_counts[between].todense(), float)
    between_p = p20.ambient_test(between_dense, real_soup); between_mito = between_dense[:, mito].sum(1) / between_dense.sum(1)
    called_mito = np.asarray(real_counts[real_called][:, mito].sum(1)).ravel() / real_total[real_called]
    return between, between_mito, between_p, called_mito


@app.cell(hide_code=True)
def _(
    C,
    between,
    between_mito,
    between_p,
    called_mito,
    mo,
    np,
    plt,
    real_called,
):
    _fig, _ax = plt.subplots(figsize=(8, 3.2)); _b = np.linspace(0, 1, 41); _ax.hist(called_mito, bins=_b, color=C["blue"], alpha=0.7, label=f"Called cells ({int(real_called.sum()):,})", weights=np.full(len(called_mito), 1 / len(called_mito)))
    _ax.hist(between_mito, bins=_b, color=C["orange"], alpha=0.7, label=f"Not called, more than 100 counts ({int(between.sum())})", weights=np.full(len(between_mito), 1 / max(len(between_mito), 1))); _ax.set(xlabel="Share of counts from mitochondrial genes", ylabel="Share of barcodes", title="What the uncalled barcodes above 100 counts are"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"**{int(between.sum())}** barcodes have more than 100 counts and were not called cells. The test finds **{(between_p < 0.05).mean():.0%}** of them unlike the soup. "
                           f"Their median mitochondrial share is **{np.median(between_mito):.0%}**, against {np.median(called_mito):.0%} in the called cells; {(between_mito < 0.2).sum()} of them are below 20% and could be small intact cells. "
                           "A profile test alone would have added most of these barcodes to the analysis as cells.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three things to take from the real run:

    - A cut on totals needs a decision about which barcodes count, and the result follows that decision.
    - The test against the soup is calibrated where droplets really are soup, and it flags everything else, cells and debris alike.
    - Section 4's numbers were right for its model. The model was too tidy. Simulations test a method under its own assumptions; only real data test the assumptions.

    ## 6. An order of operations

    | Step | Why here |
    |---|---|
    | 1. Call cells against empty droplets | Needs the raw matrix, which also defines the soup |
    | 2. Estimate and remove ambient RNA, per sample | The soup differs between samples |
    | 3. Filter low-quality cells (few genes, high mitochondrial share) | After soup removal, since soup inflates gene counts of poor cells |
    | 4. Detect doublets, per sample | Doublets form within a lane; needs reasonably clean profiles |
    | 5. Merge samples, normalise, cluster | As in notebook 09 |
    | 6. Look again | A small cluster with markers of two types and high counts is a doublet cluster the scores missed |

    Nothing here replaces looking: each step has a threshold someone chose.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A sample is 90% T cells and 10% B cells. What share of its doublets can expression-based methods hope to find?", ["About 100%", "About 50%", "About 18%", "None"], 2, "Heterotypic share = 1 − (0.81 + 0.01) = 0.18. The rest are two cells of one type."),
        ui.quiz("A small cluster expresses both T-cell and monocyte markers and its cells have twice the usual molecule count. Most likely it is", ["A new cell type", "Doublets", "Dying cells", "Ambient RNA"], 1, "Two programmes plus twice the RNA is the signature of two cells."),
        ui.quiz("After ambient correction by subtraction, a T cell still shows one LYZ molecule. Why?", ["The correction failed", "Subtraction removes the expected amount, not the actual molecules, so chance excess remains", "T cells make LYZ", "The soup had no LYZ"], 1, "Counts are noisy around their expectation."),
        ui.quiz("Why run doublet detection per sample and not on the merged dataset?", ["It is faster", "Doublets form within one lane, and simulated doublets across samples mix batch effects into the reference", "Merged data have no doublets", "It makes no difference"], 1, "A doublet of cells from two different lanes cannot exist."),
        mo.md("## Limits"), ui.limitations("20"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Change `k` from 30 to 5 and to 200 in `knn_score`. What happens to the AUC for planted doublets, and why in each direction?
    2. Simulate doublets as a weighted sum (70% of one cell, 30% of the other). Are they harder to find?
    3. Remove B cells from the data and repeat section 2. Which planted doublets are lost?
    4. Estimate the ambient share separately for cells below and above the median molecule count. Is it the same?
    5. Use only HBB and HBA1 as markers. Why is the estimate noisier, and what does that say about choosing markers?
    6. **Real tools:** `emptyDrops` and CellBender (cell calling and soup removal from raw droplets), SoupX, DecontX; scDblFinder, Scrublet, DoubletFinder; `hashedDrops`, demuxlet and souporcell for doublets by hashing or genotype.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form20, view20 = panel.editor("P20")
    view20
    return (form20,)


@app.cell(hide_code=True)
def _(form20, panel):
    panel.result("P20", form20)


if __name__ == "__main__":
    app.run()
