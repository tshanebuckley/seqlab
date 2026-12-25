import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="07 Differential expression and pathways",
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
    return C, data, io, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("07 · Differential expression, pathways, networks, deconvolution", 75, [
        "derive median-of-ratios size factors and the negative binomial GLM behind DESeq2",
        "explain why dispersions and fold changes are shrunk",
        "explore a volcano plot by selecting points",
        "run GSEA by hand, and see how the wrong background breaks GO enrichment",
    ], ["airway_counts", "airway_meta", "gene_annotation", "hallmark_gmt", "geuvadis_expr", "pbmc3k"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The experiment

    Airway smooth muscle cells from four donors, each with and without dexamethasone, an anti-inflammatory steroid (GSE52778). Every donor has both conditions, so the design is **paired**.
    """)


@app.cell
def _(data, mo, pd):
    files = data.fetch_many("airway_counts", "airway_meta", "gene_annotation", "hallmark_gmt")
    raw = pd.read_csv(files["airway_counts"], index_col=0)
    meta = pd.read_csv(files["airway_meta"], index_col=0).loc[raw.columns]
    anno = pd.read_csv(files["gene_annotation"]).drop_duplicates("ensgene").set_index("ensgene")
    symbol = anno.symbol.reindex(raw.index).fillna("").where(lambda s: s != "", raw.index.to_series())
    min_count = mo.ui.slider(0, 50, value=10, label="Keep genes with at least this count...", show_value=True)
    min_samples = mo.ui.slider(1, 8, value=4, label="...in at least this many samples", show_value=True)
    mo.vstack([mo.ui.table(meta.reset_index(), selection=None, show_column_summaries=False), mo.hstack([min_count, min_samples], justify="start", gap=2)])
    return anno, files, meta, min_count, min_samples, raw, symbol


@app.cell
def _(min_count, min_samples, raw):
    counts = raw[(raw >= min_count.value).sum(axis=1) >= min_samples.value]
    f"{len(counts):,} of {len(raw):,} genes kept"
    return (counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Size factors: median of ratios

    Total reads are a poor yardstick, because a few huge genes can dominate them. DESeq2 builds a reference sample from geometric means and asks what the *typical* gene did:

    $$s_j=\operatorname*{median}_g\ \frac{X_{gj}}{\left(\prod_{v=1}^n X_{gv}\right)^{1/n}}$$

    It assumes most genes do not change. The histogram shows the ratios for one sample; its median is the size factor.
    """)


@app.cell
def _(counts, mo, np):
    log_counts = np.log(counts.where(counts > 0))
    log_ratio = log_counts.sub(log_counts.mean(axis=1, skipna=False), axis=0).dropna()
    size_factors = np.exp(log_ratio.median())
    norm = counts / size_factors
    sample_pick = mo.ui.dropdown(list(counts.columns), value=counts.columns[2], label="Sample")
    sample_pick
    return log_ratio, norm, sample_pick, size_factors


@app.cell(hide_code=True)
def _(C, counts, log_ratio, meta, np, plt, sample_pick, size_factors):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.3)); _s = sample_pick.value; _ax[0].hist(log_ratio[_s] / np.log(2), bins=np.linspace(-2.5, 2.5, 80), color=C["light"]); _ax[0].axvline(np.log2(size_factors[_s]), color=C["orange"], lw=2, label=f"Median: s = {size_factors[_s]:.2f}")
    _lib = counts.sum() / counts.sum().mean(); _ax[0].axvline(np.log2(_lib[_s]), color=C["blue"], ls="--", label=f"From total reads: {_lib[_s]:.2f}"); _ax[0].set(xlabel="log2 ratio to the reference", ylabel="Genes", title=_s); _ax[0].legend(fontsize=8)
    _o = np.argsort(meta.celltype.to_numpy(), kind="stable"); _ax[1].bar(range(8), size_factors.iloc[_o], color=[C["orange"] if d == "treated" else C["blue"] for d in meta.dex.iloc[_o]], hatch=None); _ax[1].set_xticks(range(8), [f"{c[-4:]}\n{'dex' if d == 'treated' else 'ctrl'}" for c, d in zip(meta.celltype.iloc[_o], meta.dex.iloc[_o])], fontsize=7); _ax[1].set(ylabel="Size factor", title="All samples"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Look before you test: PCA

    Raw counts would let the largest genes decide everything, since variance grows with the mean. We take logs of normalised counts (with a pseudocount), keep the most variable genes, centre them, and use the SVD $X=U\Sigma V^\top$. Sample coordinates are $U\Sigma$, and PC $k$ explains $\sigma_k^2/\sum\sigma^2$ of the variance.
    """)


@app.cell
def _(mo):
    n_top = mo.ui.slider(50, 5000, step=50, value=500, label="Most variable genes used", show_value=True)
    pseudo = mo.ui.slider(0, 100, step=1, value=8, label="Pseudocount", show_value=True)
    mo.hstack([n_top, pseudo], justify="start", gap=2)
    return n_top, pseudo


@app.cell
def _(n_top, norm, np, pseudo):
    logn = np.log2(norm + max(pseudo.value, 0.1))
    _v = logn.loc[logn.var(axis=1).nlargest(n_top.value).index].T
    _U, _S, _Vt = np.linalg.svd(_v - _v.mean(), full_matrices=False)
    pcs = _U * _S; pc_var = _S**2 / (_S**2).sum()
    return logn, pc_var, pcs


@app.cell(hide_code=True)
def _(C, logn, meta, pc_var, pcs, plt):
    from scipy.cluster.hierarchy import dendrogram, linkage
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); _mk = dict(zip(sorted(set(meta.celltype)), "os^D"))
    for _i, _r in enumerate(meta.itertuples()): _ax[0].scatter(pcs[_i, 0], pcs[_i, 1], s=70, marker=_mk[_r.celltype], color=C["orange"] if _r.dex == "treated" else C["blue"])
    for _c, _m in _mk.items(): _ax[0].scatter([], [], marker=_m, color=C["grey"], label=f"Donor {_c}")
    _ax[0].scatter([], [], marker="s", color=C["orange"], label="Dexamethasone"); _ax[0].scatter([], [], marker="s", color=C["blue"], label="Control")
    _ax[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5)); _ax[0].set(xlabel=f"PC1 ({pc_var[0]:.0%})", ylabel=f"PC2 ({pc_var[1]:.0%})", title="Colour: treatment, shape: donor")
    dendrogram(linkage(logn.T, "average"), labels=[f"{c[-4:]} {'dex' if d == 'treated' else 'ctrl'}" for c, d in zip(meta.celltype, meta.dex)], ax=_ax[1], color_threshold=0, above_threshold_color=C["black"], leaf_rotation=60); _ax[1].set(title="Hierarchical clustering", ylabel="Distance"); _fig
    return dendrogram, linkage


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Treatment and donor are both strong. So we include **donor** in the model: it soaks up donor differences and leaves a sharper test for the drug.

    ## 4. The negative binomial GLM, one gene at a time

    $$X_{gj}\sim\text{NB}(\mu_{gj},\alpha_g),\qquad \log\mu_{gj}=\log s_j+\underbrace{\beta_0+\beta_{\text{donor}}}_{\text{paired design}}+\beta_{\text{dex}}\,z_j$$

    $\beta_{\text{dex}}/\ln2$ is the log2 fold change. There is no closed form, so we iterate **reweighted least squares** (IRLS): linearise around the current fit, solve a weighted regression with weights $w=\mu/(1+\alpha\mu)$, repeat.
    The Wald statistic is $\hat\beta/\text{SE}$, with $\text{SE}^2$ taken from $(X^\top WX)^{-1}$.
    """)


@app.cell
def _(meta, np, pd):
    def design(paired=True):
        cols = {"intercept": np.ones(len(meta))}
        if paired:
            for c in sorted(set(meta.celltype))[1:]: cols[f"donor {c}"] = (meta.celltype == c).astype(float).to_numpy()
        cols["dex"] = (meta.dex == "treated").astype(float).to_numpy()
        return pd.DataFrame(cols, index=meta.index)

    def fit_nb(y, X, offset, alpha, iters=25):
        """NB regression by IRLS. Returns coefficients, standard errors, fitted means and the path of the last coefficient."""
        X = np.asarray(X); mu = np.maximum(y, 0.5); path = []
        for _ in range(iters):
            eta = np.log(mu)
            w = mu / (1 + alpha * mu)
            z = eta - offset + (y - mu) / mu                        # working response
            XtW = X.T * w
            beta = np.linalg.solve(XtW @ X + 1e-8 * np.eye(X.shape[1]), XtW @ z)
            mu = np.exp(np.clip(X @ beta + offset, -30, 30)); path.append(beta[-1] / np.log(2))
        w = mu / (1 + alpha * mu)
        return beta, np.sqrt(np.diag(np.linalg.inv((X.T * w) @ X))), mu, path

    return design, fit_nb


@app.cell
def _(counts, mo, symbol):
    _known = [g for g in ["FKBP5", "TSC22D3", "PER1", "KLF15", "DUSP1", "CRISPLD2", "ACTB", "GAPDH"] if g in set(symbol[counts.index])]
    gene_pick = mo.ui.dropdown(_known, value="FKBP5", label="Gene")
    gene_alpha = mo.ui.slider(-3, 0.5, step=0.1, value=-1.5, label="log10 dispersion α", show_value=True)
    paired = mo.ui.switch(value=True, label="Include donor")
    mo.hstack([gene_pick, gene_alpha, paired], justify="start", gap=2)
    return gene_alpha, gene_pick, paired


@app.cell(hide_code=True)
def _(
    C,
    counts,
    design,
    fit_nb,
    gene_alpha,
    gene_pick,
    meta,
    mo,
    np,
    paired,
    plt,
    size_factors,
    stats,
    symbol,
    ui,
):
    _id = next(i for i in counts.index if symbol[i] == gene_pick.value); _y = counts.loc[_id].to_numpy(float); _a = 10**gene_alpha.value
    _X = design(paired.value); _b, _se, _mu, _path = fit_nb(_y, _X, np.log(size_factors.to_numpy()), _a); _zv = _b[-1] / _se[-1]
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1.5, 1])
    for _i, _c in enumerate(sorted(set(meta.celltype))):
        _m = (meta.celltype == _c).to_numpy(); _d = (meta.dex[_m] == "treated").astype(int).to_numpy(); _k = np.argsort(_d); _ax[0].plot(_d[_k] + (_i - 1.5) * 0.04, (_y / size_factors.to_numpy())[_m][_k], "o-", color=ui.CYCLE[_i], label=_c); _ax[0].plot(_d[_k] + (_i - 1.5) * 0.04, (_mu / size_factors.to_numpy())[_m][_k], "_", color=ui.CYCLE[_i], ms=16, mew=2)
    _ax[0].set(yscale="log", xticks=[0, 1], xticklabels=["Control", "Dexamethasone"], xlim=(-0.4, 1.4), ylabel="Normalised count", title=f"{gene_pick.value}: points are data, dashes are the fit"); _ax[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    _ax[1].plot(range(1, 11), _path[:10], "o-", color=C["purple"]); _ax[1].set(xlabel="IRLS iteration", ylabel="log2 fold change", title="Converges in a few steps"); _ax[1].ticklabel_format(useOffset=False)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{_b[-1] / np.log(2):+.2f}", label="log2 fold change"), mo.stat(f"{_se[-1] / np.log(2):.2f}", label="Standard error"), mo.stat(f"{_zv:.1f}", label="Wald z"), mo.stat(f"{2 * stats.norm.sf(abs(_zv)):.1e}", label="p-value")], justify="start", gap=1)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **From counts to z-score, as a map.** Drag the dispersion, the mean, or the number of replicates, and watch which link in the chain it changes. (Two groups, no donor effect, large-sample approximation.)
    """)


@app.cell(hide_code=True)
def _(ui):
    nb_map, _view = ui.formula_map({
        "m1": dict(tex=r"\mu_1=\tangle{mu}\cdot2^{\tangle{lfc}}", fn=lambda mu, lfc: mu * 2**lfc, label="mean in treated"),
        "v0": dict(tex=r"\sigma_0^2=\frac{1}{\tangle{mu}}+\tangle{alpha}", fn=lambda mu, alpha: 1 / mu + alpha, label="log-scale variance, control"),
        "v1": dict(tex=r"\sigma_1^2=\frac{1}{\use{m1}}+\tangle{alpha}", fn=lambda m1, alpha: 1 / m1 + alpha, label="log-scale variance, treated"),
        "se": dict(tex=r"\text{SE}=\sqrt{\frac{\use{v0}+\use{v1}}{\tangle{n}}}", fn=lambda v0, v1, n: ((v0 + v1) / n) ** 0.5, label="standard error of the log ratio"),
        "z": dict(tex=r"z=\frac{\tangle{lfc}\,\ln2}{\use{se}}", fn=lambda lfc, se: lfc * 0.6931 / se, label="Wald z"),
    }, dict(mu=ui.num(100, 1, 1000, 1, r"\mu_0", "mean count in control"), lfc=ui.num(1, -3, 3, 0.1, r"\beta", "log2 fold change", 1), alpha=ui.num(0.1, 0.01, 1, 0.01, r"\alpha", "dispersion", 2), n=ui.num(4, 2, 20, 1, "n", "replicates per group")))
    _view


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Raise the dispersion: the fold change hardly moves, but its standard error grows and the p-value weakens. **The dispersion decides significance.** And with 8 samples and 5 coefficients, each gene leaves only 3 degrees of freedom to estimate it.

    ## 5. Sharing information: dispersion shrinkage

    A dispersion from 3 degrees of freedom is very noisy. DESeq2 borrows strength across genes in three steps: estimate each gene alone; fit a trend $\alpha_{tr}(\mu)=a_1/\mu+a_0$; then pull each gene toward the trend, using the trend as a **prior**:

    $$\log\alpha_g\sim\mathcal N\left(\log\alpha_{tr}(\mu_g),\ \sigma_d^2\right)$$

    The less information a gene has, the harder it is pulled. This is empirical Bayes. We now run pyDESeq2, which implements the full method.
    """)


@app.cell
def _(counts, meta, np, symbol):
    import warnings
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _m = meta.rename(columns={"celltype": "donor"})[["donor", "dex"]]
        dds = DeseqDataSet(counts=counts.T, metadata=_m, design="~donor + dex", quiet=True)
        dds.deseq2()
        _ds = DeseqStats(dds, contrast=["dex", "treated", "control"], quiet=True)
        _ds.summary()
        res = _ds.results_df.copy()
        _coef = next(c for c in dds.varm["LFC"].columns if c.startswith("dex"))
        _ds.lfc_shrink(coeff=_coef)
        res["lfc_shrunk"] = _ds.results_df["log2FoldChange"]
    res["symbol"] = symbol.reindex(res.index)
    res["neglog10p"] = -np.log10(res.padj.clip(lower=1e-300))
    return dds, res, warnings


@app.cell(hide_code=True)
def _(C, dds, norm, np, plt, res):
    _c = {k.lower(): k for k in dds.var.columns}; _gw = dds.var[_c.get("genewise_dispersions", "genewise_dispersions")]; _ft = dds.var[_c.get("fitted_dispersions", "fitted_dispersions")]; _mp = dds.var[_c.get("dispersions", "dispersions")]; _mn = norm.mean(axis=1)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); _ax[0].loglog(_mn, _gw.clip(lower=1e-4), ".", ms=2, color=C["light"], label="Gene alone", rasterized=True); _ax[0].loglog(_mn, _mp, ".", ms=2, color=C["blue"], label="After shrinkage", rasterized=True); _o = np.argsort(_mn.to_numpy()); _ax[0].loglog(_mn.iloc[_o], _ft.iloc[_o], color=C["orange"], lw=2, label="Trend"); _ax[0].set(xlabel="Mean normalised count", ylabel="Dispersion α", ylim=(5e-5, 20), title="Dispersions are pulled to the trend"); _ax[0].legend(markerscale=5)
    _ax[1].semilogx(res.baseMean, res.log2FoldChange, ".", ms=2, color=C["light"], label="Maximum likelihood", rasterized=True); _ax[1].semilogx(res.baseMean, res.lfc_shrunk, ".", ms=2, color=C["blue"], label="Shrunk", rasterized=True); _ax[1].axhline(0, color="k", lw=0.8); _ax[1].set(xlabel="Mean normalised count", ylabel="log2 fold change", title="Low-count fold changes shrink most"); _ax[1].legend(markerscale=5); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Volcano plot, with brushing

    Set the cut-offs, then **drag a box over points** in the plot. The table below shows the genes you selected.
    """)


@app.cell
def _(mo):
    fdr_cut = mo.ui.slider(0.01, 0.2, step=0.01, value=0.05, label="FDR", show_value=True)
    lfc_cut = mo.ui.slider(0, 3, step=0.25, value=1, label="Minimum |log2 FC|", show_value=True)
    mo.hstack([fdr_cut, lfc_cut], justify="start", gap=2)
    return fdr_cut, lfc_cut


@app.cell
def _(C, fdr_cut, lfc_cut, mo, np, pd, res):
    import altair as alt

    _d = res.dropna(subset=["padj"]).reset_index(names="gene_id")
    _d["class"] = np.where((_d.padj < fdr_cut.value) & (_d.log2FoldChange > lfc_cut.value), "up", np.where((_d.padj < fdr_cut.value) & (_d.log2FoldChange < -lfc_cut.value), "down", "not significant"))
    n_up, n_down = (_d["class"] == "up").sum(), (_d["class"] == "down").sum()
    _plot = pd.concat([_d[_d["class"] != "not significant"], _d[_d["class"] == "not significant"].sample(min(3000, (_d["class"] == "not significant").sum()), random_state=0)])
    _plot = _plot[["gene_id", "symbol", "baseMean", "log2FoldChange", "padj", "neglog10p", "class"]]
    volcano = mo.ui.altair_chart(alt.Chart(_plot).mark_circle(size=22, opacity=0.6).encode(
        x=alt.X("log2FoldChange", title="log2 fold change (dexamethasone / control)"), y=alt.Y("neglog10p", title="-log10 adjusted p"),
        color=alt.Color("class", scale=alt.Scale(domain=["down", "not significant", "up"], range=[C["blue"], "#bbbbbb", C["orange"]]), title=None),
        tooltip=["symbol", "log2FoldChange", "padj", "baseMean"]).properties(width=560, height=330))
    mo.vstack([mo.md(f"**{n_up:,} up, {n_down:,} down.** The grey cloud is a sample of 3,000 unchanged genes to keep the plot fast."), volcano])
    return (volcano,)


@app.cell(hide_code=True)
def _(mo, res, volcano):
    _v = volcano.value; _sel = _v if len(_v) else res.reset_index(names="gene_id").sort_values("pvalue").head(50)[["gene_id", "symbol", "baseMean", "log2FoldChange", "padj"]]
    mo.vstack([mo.md(f"**{len(_v)} genes selected**" if len(_v) else "Nothing selected yet: showing the 50 strongest genes"), mo.ui.table(_sel, selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(linkage, logn, meta, np, plt, res, symbol):
    _top = res.sort_values("pvalue").index[:30]; _z = logn.loc[_top]; _z = _z.sub(_z.mean(axis=1), axis=0).div(_z.std(axis=1), axis=0); _rl = linkage(_z, "average"); from scipy.cluster.hierarchy import leaves_list
    _z = _z.iloc[leaves_list(_rl)]; _o = np.lexsort((meta.celltype, meta.dex)); _fig, _ax = plt.subplots(figsize=(6.4, 6.6)); _im = _ax.imshow(_z.iloc[:, _o], cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    _ax.set_yticks(range(30), symbol[_z.index], fontsize=8); _ax.set_xticks(range(8), [f"{meta.celltype.iloc[i][-4:]} {'dex' if meta.dex.iloc[i] == 'treated' else 'ctrl'}" for i in _o], rotation=60, ha="right", fontsize=8); _fig.colorbar(_im, ax=_ax, label="Row z-score", shrink=0.5); _ax.set_title("30 most significant genes"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. How many replicates?

    For one gene, the standard error of the log fold change with $n$ replicates per group is roughly $\sqrt{\tfrac2n\left(\tfrac1\mu+\alpha\right)}$. That gives power directly. Depth only touches the $1/\mu$ part.
    """)


@app.cell
def _(mo):
    power = mo.ui.dictionary({"mu": mo.ui.slider(1, 4, step=0.25, value=2, label="log10 mean count", show_value=True), "alpha": mo.ui.slider(0.01, 0.6, step=0.01, value=0.1, label="Dispersion α", show_value=True), "p": mo.ui.slider(-6, -1.3, step=0.1, value=-3, label="log10 p cut-off", show_value=True)})
    mo.hstack([power["mu"], power["alpha"], power["p"]], justify="start", gap=2)
    return (power,)


@app.cell(hide_code=True)
def _(C, np, plt, power, stats):
    _fig, _ax = plt.subplots(figsize=(7, 3.3)); _n = np.arange(2, 21); _zc = stats.norm.isf(10 ** power["p"].value / 2)
    for _fc, _c, _ls in [(1.5, C["blue"], ":"), (2, C["orange"], "-"), (4, C["green"], "--")]:
        _s = np.sqrt(2 / _n * (10 ** -power["mu"].value + power["alpha"].value)); _ax.plot(_n, stats.norm.sf(_zc - np.log(_fc) / _s), color=_c, ls=_ls, label=f"{_fc}-fold")
    _ax.axhline(0.8, color=C["grey"], lw=1); _ax.set(xlabel="Replicates per group", ylabel="Power", ylim=(0, 1.02), xticks=[2, 4, 6, 8, 10, 15, 20]); _ax.legend(title="True change"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Pathways: GSEA by hand

    Rank all genes by their test statistic. Walk down the list: step **up** when a gene is in the set, **down** when it is not. The enrichment score is the largest distance from zero:

    $$ES=\max_i\left|\sum_{j\le i,\ j\in S}\frac{|r_j|}{N_R}-\sum_{j\le i,\ j\notin S}\frac{1}{N-N_S}\right|\ \text{(signed)}$$

    If the set is scattered at random, the walk hovers around zero. Significance comes from comparing with random sets of the same size, and NES divides by the mean score of those.
    """)


@app.cell
def _(files, io, np, pd, res, ui):
    hallmark = io.read_gmt(files["hallmark_gmt"])
    ranked = res.dropna(subset=["stat"]).sort_values("stat", ascending=False).drop_duplicates("symbol")
    rank_sym, rank_stat = ranked.symbol.to_numpy(), ranked.stat.to_numpy()

    def running_sum(hit, stat):
        up = np.where(hit, np.abs(stat), 0.0)
        walk = np.cumsum(up / up.sum() - (~hit) / (~hit).sum())
        return walk, walk[np.abs(walk).argmax()]

    def gsea(hit, stat, n_perm=300, seed=0):
        rng = np.random.default_rng(seed); walk, es = running_sum(hit, stat); k, n = hit.sum(), len(hit); null = np.empty(n_perm)
        for i in range(n_perm):
            h = np.zeros(n, bool); h[rng.choice(n, k, replace=False)] = True; null[i] = running_sum(h, stat)[1]
        same = null[np.sign(null) == np.sign(es)]
        if not len(same): return es, np.nan, 1 / n_perm
        return es, es / np.abs(same.mean()), max((np.abs(same) >= abs(es)).mean(), 1 / len(same))

    _rows = []
    for _name, _genes in hallmark.items():
        _h = np.isin(rank_sym, _genes)
        if _h.sum() >= 15: _rows.append((_name.replace("HALLMARK_", ""), int(_h.sum()), *gsea(_h, rank_stat)))
    gsea_res = pd.DataFrame(_rows, columns=["pathway", "genes", "ES", "NES", "p"]); gsea_res["FDR"] = ui.bh(gsea_res.p); gsea_res = gsea_res.sort_values("NES", key=np.abs, ascending=False)
    return gsea_res, hallmark, rank_stat, rank_sym, running_sum


@app.cell
def _(gsea_res, mo):
    pathway = mo.ui.dropdown(gsea_res.pathway.tolist(), value=gsea_res.pathway.iloc[0], label="Pathway", searchable=True)
    pathway
    return (pathway,)


@app.cell(hide_code=True)
def _(
    C,
    gsea_res,
    hallmark,
    mo,
    np,
    pathway,
    plt,
    rank_stat,
    rank_sym,
    running_sum,
):
    _h = np.isin(rank_sym, hallmark["HALLMARK_" + pathway.value]); _w, _es = running_sum(_h, rank_stat); _fig, _ax = plt.subplots(3, 1, figsize=(8, 4.6), sharex=True, height_ratios=[3, 0.5, 1]); _ax[0].plot(_w, color=C["green"], lw=2); _i = np.abs(_w).argmax(); _ax[0].plot([_i, _i], [0, _es], "--", color=C["orange"]); _ax[0].axhline(0, color="k", lw=0.8)
    _r = gsea_res.set_index("pathway").loc[pathway.value]; _ax[0].set(ylabel="Running sum", title=f"{pathway.value}: NES {_r.NES:.2f}, FDR {_r.FDR:.3f}"); _ax[1].vlines(np.flatnonzero(_h), 0, 1, color=C["black"], lw=0.5); _ax[1].set(yticks=[], ylabel="Hits"); _ax[2].fill_between(range(len(rank_stat)), np.clip(rank_stat, -15, 15), color=C["light"]); _ax[2].set(xlabel="Gene rank (up with dexamethasone on the left)", ylabel="Wald z"); mo.vstack([_fig, mo.ui.table(gsea_res.round(3), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Over-representation, and the background trap

    A GO-style test asks whether $k$ of your $n$ significant genes fall in a set of size $K$, out of $N$ genes: $P(X\ge k)$ under the hypergeometric distribution. The choice of $N$ matters. Only genes you could have detected belong in the background.
    Toggle it, using a set that has nothing to do with dexamethasone: genes simply expressed in this tissue.
    """)


@app.cell
def _(mo):
    background = mo.ui.radio(["Detected genes", "All annotated genes"], value="Detected genes", label="Background", inline=True)
    background
    return (background,)


@app.cell
def _(background, mo, np, raw, res, stats):
    _sig = set(res.index[(res.padj < 0.05)]); _rng = np.random.default_rng(0)
    _expressed_set = set(_rng.choice(np.array(res.index), 300, replace=False))        # random *expressed* genes: no real biology
    _N = len(res) if background.value == "Detected genes" else len(raw)
    _k, _K, _n = len(_sig & _expressed_set), len(_expressed_set), len(_sig)
    _p = stats.hypergeom.sf(_k - 1, _N, _K, _n)
    mo.md(f"The random set has **{_k}** significant genes; **{_n * _K / _N:.0f}** expected by chance from {_N:,} genes. Enrichment **{_k / (_n * _K / _N):.1f}x**, p = **{_p:.2g}**")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With all annotated genes as background, a meaningless set becomes hugely "enriched". It only shows that the genes are expressed at all.

    ## 9. Co-expression networks

    Networks need many samples, so we switch to 445 lymphoblastoid cell lines (GEUVADIS). WGCNA raises the correlation to a power, $a_{ij}=|r_{ij}|^\beta$, which fades weak links smoothly instead of using a hard cut. Genes are then clustered on $1-a_{ij}$ into modules.
    """)


@app.cell
def _(data, mo, pd):
    geu = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t", index_col=3).iloc[:, 3:]
    geu.index = geu.index.str.split(".").str[0]
    beta_soft = mo.ui.slider(1, 12, value=6, label="Soft-threshold power β", show_value=True)
    n_mod = mo.ui.slider(2, 12, value=6, label="Number of modules", show_value=True)
    mo.hstack([beta_soft, n_mod], justify="start", gap=2)
    return beta_soft, geu, n_mod


@app.cell
def _(beta_soft, dendrogram, geu, linkage, n_mod, np):
    from scipy.cluster.hierarchy import fcluster
    from scipy.spatial.distance import squareform

    # 600 genes with the strongest average correlation in a random pool of 3,000
    _E = geu.sample(min(3000, len(geu)), random_state=1); _R = np.corrcoef(_E.to_numpy()); np.fill_diagonal(_R, 0)
    _keep = np.argsort(-(np.abs(_R) ** 6).sum(1))[:600]
    net_genes = _E.index[_keep]; R_net = np.corrcoef(_E.to_numpy()[_keep]); adj = np.abs(R_net) ** beta_soft.value
    _D = 1 - adj; np.fill_diagonal(_D, 0); _L = linkage(squareform(_D, checks=False), "average")
    module = fcluster(_L, n_mod.value, "maxclust"); net_order = dendrogram(_L, no_plot=True)["leaves"]
    return R_net, adj, module, net_genes, net_order


@app.cell(hide_code=True)
def _(C, R_net, adj, anno, mo, module, net_genes, net_order, np, pd, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4.2)); _im = _ax[0].imshow(R_net[np.ix_(net_order, net_order)], cmap="RdBu_r", vmin=-1, vmax=1); _fig.colorbar(_im, ax=_ax[0], label="Correlation"); _ax[0].set(title="Genes ordered by module", xlabel="Gene", ylabel="Gene"); _k = adj.sum(1) - 1; _ax[1].hist(_k, bins=40, color=C["blue"]); _ax[1].set(xlabel="Connectivity k = Σ a", ylabel="Genes", title="Higher β leaves few highly connected genes")
    _hub = [{"module": m, "genes": int((module == m).sum()), "top hubs": ", ".join(anno.symbol.reindex(net_genes[(module == m)][np.argsort(-_k[module == m])[:6]]).fillna("?"))} for m in sorted(set(module))]
    mo.vstack([_fig, mo.ui.table(pd.DataFrame(_hub), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Cell-type deconvolution

    A bulk sample is a weighted sum of its cell types: $b\approx S\,w$ with $w\ge0$ and $\sum w=1$. $S$ holds the average expression per type, here from single-cell PBMC data. We mix cells in known proportions and solve for $w$ with non-negative least squares. Then remove a cell type from the reference and see where its share goes.
    """)


@app.cell
def _(data, mo, np, warnings):
    import anndata as ad
    from scipy.optimize import nnls

    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); pbmc = ad.read_h5ad(data.fetch("pbmc3k"))
    cell_types = sorted(set(pbmc.obs.louvain)); expr_lin = np.expm1(pbmc.raw.X.toarray()); expr_lin = expr_lin / expr_lin.sum(1, keepdims=True) * 1e4   # counts per 10,000
    drop_type = mo.ui.dropdown(["(none)"] + cell_types, value="(none)", label="Missing from the reference")
    decon_noise = mo.ui.slider(0, 1.5, step=0.1, value=0.1, label="Technical noise (sd of log)", show_value=True)
    mo.hstack([drop_type, decon_noise], justify="start", gap=2)
    return cell_types, decon_noise, drop_type, expr_lin, nnls, pbmc


@app.cell
def _(cell_types, decon_noise, drop_type, expr_lin, nnls, np, pbmc, pd):
    _rng = np.random.default_rng(2); _half = _rng.random(pbmc.n_obs) < 0.5; _lab = pbmc.obs.louvain.to_numpy()
    _ref_types = [c for c in cell_types if c != drop_type.value]
    _sig = np.column_stack([expr_lin[_half & (_lab == c)].mean(0) for c in _ref_types])           # reference half
    _spec = np.argsort(-(_sig.max(1) / (np.median(_sig, 1) + 0.1)))[:800]                           # informative genes
    _Tr = _rng.dirichlet(np.ones(len(cell_types)), 40); _full = np.column_stack([expr_lin[~_half & (_lab == c)].mean(0) for c in cell_types])
    _bulk = (_Tr @ _full.T) * np.exp(_rng.normal(0, decon_noise.value, (1, _full.shape[0])))       # one platform effect per gene
    _W = np.array([nnls(_sig[_spec], b[_spec])[0] for b in _bulk]); _W /= _W.sum(1, keepdims=True)
    decon = pd.concat([pd.DataFrame({"type": c, "true": _Tr[:, cell_types.index(c)], "estimate": _W[:, i]}) for i, c in enumerate(_ref_types)])
    return (decon,)


@app.cell(hide_code=True)
def _(C, cell_types, decon, plt, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.9)); _mk = "os^Dv<>P"
    for _i, _c in enumerate(_ref_types := [c for c in cell_types if c in set(decon.type)]): _x = decon[decon.type == _c]; _ax[0].scatter(_x.true, _x.estimate, s=14, marker=_mk[_i], color=(ui.CYCLE + [C["black"]])[_i], label=_c); _ax[1].barh(_i, (_x.estimate - _x.true).mean(), color=(ui.CYCLE + [C["black"]])[_i])
    _ax[0].plot([0, 0.8], [0, 0.8], color="k", lw=0.8); _ax[0].set(xlabel="True fraction", ylabel="Estimated fraction", title=f"Correlation {decon[['true', 'estimate']].corr().iloc[0, 1]:.2f}"); _ax[1].set_yticks(range(len(_ref_types)), _ref_types); _ax[1].axvline(0, color="k", lw=0.8); _ax[1].set(xlabel="Mean error (estimate - truth)", title="Which types absorb the error?"); _fig


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why does DESeq2 shrink dispersion estimates?", ["To make more genes significant", "Because a few replicates give very noisy per-gene estimates", "To correct for sequencing depth", "To remove batch effects"], 1, "Sharing information across genes gives more stable estimates, which protects against both false positives and lost power."),
        ui.quiz("You have 3 samples per group and budget for either 2x depth or 3 more samples per group. Most genes have over 100 counts. Choose:", ["2x depth", "More samples", "Either, same effect", "Neither"], 1, "At μ = 100 and α = 0.1, biology (0.1) already outweighs counting noise (0.01)."),
        mo.md("## Limits"), ui.limitations("16"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Refit with `design="~dex"`. How many genes are lost without donor in the model?
    2. Shuffle the `dex` labels within donors and rerun. How many genes pass FDR 5%?
    3. GSEA here permutes genes, which ignores correlation between genes. Why does that make p-values too optimistic?
    4. **Real tools:** DESeq2, edgeR, limma-voom; fgsea, clusterProfiler; WGCNA; CIBERSORTx, MuSiC, BisqueRNA.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form16, view16 = panel.editor("P16")
    view16
    return (form16,)


@app.cell(hide_code=True)
def _(form16, panel):
    panel.result("P16", form16)


if __name__ == "__main__":
    app.run()
