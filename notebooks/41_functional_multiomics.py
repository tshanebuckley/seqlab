import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="16 Screens, eQTLs, multi-omics")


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
    ui.header("16 · Functional genomics and multi-omics", 60, [
        "analyse a real genome-wide CRISPR screen and score it with known essential genes",
        "map eQTLs in 445 people, with a permutation threshold",
        "test allelic imbalance without being fooled by reference bias",
        "plan Perturb-seq and MPRA experiments from their power",
    ], ["crispr_counts", "essential_genes", "nonessential_genes", "geuvadis_pgen", "geuvadis_pvar", "geuvadis_expr", "geuvadis_cov"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A pooled CRISPR knockout screen

    Each cell receives one guide RNA. After 18 days of growth, guides that hit essential genes are gone. We count guides before and after. The data: HAP1 cells, TKOv3 library, about 70,000 guides, 4 per gene.
    """)


@app.cell
def _(data, mo, pd):
    files = data.fetch_many("crispr_counts", "essential_genes", "nonessential_genes")
    screen = pd.read_csv(files["crispr_counts"], sep="\t")
    ess = set(pd.read_csv(files["essential_genes"], sep="\t").iloc[:, 0]); non = set(pd.read_csv(files["nonessential_genes"], sep="\t").iloc[:, 0])
    t0_col, end_cols = "T0_-", ["T18_A", "T18_B", "T18_C"]
    min_t0 = mo.ui.slider(0, 200, step=10, value=30, label="Minimum count at T0", show_value=True)
    f"{len(screen):,} guides, {screen.GENE.nunique():,} genes"
    return end_cols, ess, min_t0, non, screen, t0_col


@app.cell
def _(min_t0):
    min_t0


@app.cell
def _(end_cols, min_t0, non, np, screen, t0_col):
    _keep = screen[t0_col] >= min_t0.value; _cnt = screen.loc[_keep, [t0_col] + end_cols]; _norm = _cnt / _cnt.sum() * 1e7
    lfc_all = np.log2((_norm[end_cols] + 5).div(_norm[t0_col] + 5, axis=0)); lfc_all["GENE"] = screen.GENE[_keep]
    lfc_all = lfc_all[lfc_all.GENE.map(lfc_all.GENE.value_counts()) <= 10]            # drop control "genes" (EGFP, LacZ...) with many guides
    lfc = lfc_all.assign(mean=lfc_all[end_cols].mean(axis=1) - lfc_all.loc[lfc_all.GENE.isin(non), end_cols].mean(axis=1).median())       # centre on genes known to do nothing
    return (lfc,)


@app.cell(hide_code=True)
def _(C, ess, lfc, non, np, plt, screen, t0_col):
    _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.4)); _b = np.linspace(-8, 4, 70); _ax[0].hist(lfc["mean"][lfc.GENE.isin(non)], bins=_b, density=True, color=C["blue"], alpha=0.6, label="Non-essential"); _ax[0].hist(lfc["mean"][lfc.GENE.isin(ess)], bins=_b, density=True, color=C["orange"], alpha=0.6, label="Essential"); _ax[0].set(xlabel="log2 fold change of guides", ylabel="Density", title="Known genes separate"); _ax[0].legend(fontsize=8)
    _ax[1].hexbin(lfc.T18_A, lfc.T18_B, gridsize=60, bins="log", cmap="Blues", mincnt=1); _ax[1].set(xlabel="Replicate A", ylabel="Replicate B", title=f"Replicates: r = {np.corrcoef(lfc.T18_A, lfc.T18_B)[0, 1]:.2f}"); _s = np.sort(screen[t0_col].to_numpy())[::-1]; _ax[2].plot(np.linspace(0, 100, len(_s)), np.cumsum(_s) / _s.sum() * 100, color=C["green"]); _ax[2].plot([0, 100], [0, 100], "k--", lw=0.8); _g = 1 - 2 * np.trapezoid(np.cumsum(_s[::-1]) / _s.sum(), dx=1 / len(_s)); _ax[2].set(xlabel="Guides, most abundant first (%)", ylabel="Share of reads (%)", title=f"Library evenness at T0: Gini {_g:.2f}"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From guides to genes: a Bayes factor

    BAGEL compares two explanations for each guide's fold change $x$: it comes from the distribution of known essential genes, or from that of non-essential ones. Guides are treated as independent, so evidence adds up on the log scale:

    $$BF_g=\sum_{i\in g}\log_2\frac{P(x_i\mid\text{essential})}{P(x_i\mid\text{non-essential})}$$

    The reference genes train the densities, so we score them by cross-validation: a gene never helps to judge itself.
    """)


@app.cell
def _(ess, lfc, mo, non, np, pd, stats):
    def bagel(values, gene, folds=5, seed=0):
        rng = np.random.default_rng(seed); ug = np.array(sorted(set(gene))); fold = dict(zip(ug, rng.integers(0, folds, len(ug)))); f = np.array([fold[g] for g in gene]); score = np.zeros(len(values))
        is_e, is_n = np.isin(gene, list(ess)), np.isin(gene, list(non)); x = np.linspace(values.min(), values.max(), 400)
        for k in range(folds):
            de, dn = stats.gaussian_kde(values[is_e & (f != k)])(x), stats.gaussian_kde(values[is_n & (f != k)])(x)
            r = np.log2((de + 1e-6) / (dn + 1e-6))
            r = np.minimum.accumulate(r)                                      # more depletion can never be less evidence
            score[f == k] = np.interp(values[f == k], x, r)
        return pd.DataFrame({"gene": gene, "bf": score, "lfc": values}).groupby("gene").agg(BF=("bf", "sum"), lfc=("lfc", "mean"), guides=("bf", "size"))

    hits = bagel(lfc["mean"].to_numpy(), lfc.GENE.to_numpy()).sort_values("BF", ascending=False)
    bf_cut = mo.ui.slider(-20, 60, value=6, label="Bayes factor cut-off", show_value=True)
    bf_cut
    return bf_cut, hits


@app.cell(hide_code=True)
def _(C, bf_cut, ess, hits, mo, non, np, plt):
    _h = hits.copy(); _h["set"] = np.where(_h.index.isin(ess), "essential", np.where(_h.index.isin(non), "non-essential", "")); _r = _h[_h.set != ""]; _tp = (_r.set == "essential").cumsum(); _rec, _pre = _tp / (_r.set == "essential").sum(), _tp / np.arange(1, len(_r) + 1); _c = _h.BF > bf_cut.value; _cr = _r.BF > bf_cut.value; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); _ax[0].plot(_rec, _pre, color=C["blue"]); _i = max(_cr.sum() - 1, 0); _ax[0].plot(_rec.iloc[_i], _pre.iloc[_i], "o", ms=9, color=C["orange"]); _ax[0].set(xlabel="Recall of essential genes", ylabel="Precision", ylim=(0.4, 1.02), title=f"Precision {_pre.iloc[_i]:.1%}, recall {_rec.iloc[_i]:.1%}")
    _ax[1].scatter(_h.lfc, _h.BF, s=4, color=C["light"]); _m = _h.set == "essential"; _ax[1].scatter(_h.lfc[_m], _h.BF[_m], s=5, color=C["orange"], label="Essential"); _m = _h.set == "non-essential"; _ax[1].scatter(_h.lfc[_m], _h.BF[_m], s=5, color=C["blue"], label="Non-essential"); _ax[1].axhline(bf_cut.value, color="k", ls="--", lw=1); _ax[1].set(xlabel="Mean log2 fold change", ylabel="Bayes factor"); _ax[1].legend(markerscale=3)
    mo.vstack([mo.hstack([mo.stat(f"{_c.sum():,}", label="Genes called essential")], justify="start"), _fig, mo.ui.table(_h.reset_index().round(2), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why coverage matters: a bottleneck

    Every time you split the cells, each guide survives by chance. With $c$ cells per guide per passage and $P$ passages, drift alone gives $\operatorname{Var}(\ln f)\approx P/c$. Below about 200 cells per guide this noise swamps weak effects, and **deeper sequencing cannot undo it**.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Drift from repeated bottlenecks", [
        (r"n_{p+1}\mid n_p\sim\text{Poisson}(n_p)", "Each passage keeps a random sample of the cells that carry a guide."),
        (r"\operatorname{Var}\left(\ln\frac{n_{p+1}}{n_p}\right)\approx\frac{1}{n_p}\approx\frac1c", "Relative noise of a Poisson count with mean c."),
        (r"\operatorname{Var}(\ln f)\approx\sum_{p=1}^{P}\frac1c=\frac Pc", "Passages are independent, so the variances add."),
        (r"\operatorname{sd}(\log_2 f)\approx\frac{1}{\ln2}\sqrt{\frac Pc}", "Convert to log2 fold change."),
    ])


@app.cell
def _(mo):
    cov = mo.ui.dictionary({"cells": mo.ui.slider(1, 3.3, step=0.1, value=2.3, label="log10 cells per guide", show_value=True), "pas": mo.ui.slider(1, 12, value=6, label="Passages", show_value=True)})
    mo.hstack([cov["cells"], cov["pas"]], justify="start", gap=2)
    return (cov,)


@app.cell(hide_code=True)
def _(C, cov, np, plt):
    _c = 10 ** cov["cells"].value; _rng = np.random.default_rng(0); _x = np.full(8000, _c)
    for _ in range(cov["pas"].value): _x = _rng.poisson(_x / max(_x.mean(), 1e-9) * _c).astype(float)
    _l = np.log2((_x + 0.5) / _c); _fig, _ax = plt.subplots(figsize=(7, 2.9)); _ax.hist(_l.clip(-6, 4), bins=np.linspace(-6, 4, 80), color=C["purple"]); _ax.set(xlabel="log2 fold change of guides with no effect", ylabel="Guides", title=f"{_c:.0f} cells per guide: sd {_l.std():.2f} (theory {np.sqrt(cov['pas'].value / _c) / np.log(2):.2f}), {np.mean(_x == 0):.1%} lost"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. eQTL mapping: genotypes meet expression

    For each gene, test every variant within 1 Mb of its start site: $y=\beta g+\text{covariates}+\varepsilon$. We remove known and hidden confounders first (genotype PCs, sex, and inferred expression factors) from **both** sides.
    """)


@app.cell
def _(data, io, np, pd):
    _f = data.fetch_many("geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar", "geuvadis_expr", "geuvadis_cov")
    _people = pd.read_csv(_f["geuvadis_psam"], sep="\t")["#IID"].tolist()
    _expr = pd.read_csv(_f["geuvadis_expr"], sep="\t"); _expr = _expr[_expr["#chr"] == "chr18"].set_index("gene_id"); gene_tss = _expr["end"].to_numpy(); Y = _expr[_people].to_numpy(float); eqtl_genes = _expr.index.str.split(".").str[0].to_numpy()
    eq_var = pd.read_csv(_f["geuvadis_pvar"], sep="\t", comment="#", header=None, usecols=[1, 2, 3, 4], names=["pos", "id", "ref", "alt"])
    _cov = pd.read_csv(_f["geuvadis_cov"], sep="\t", index_col=0)[_people].to_numpy(float).T
    _Q, _ = np.linalg.qr(np.column_stack([np.ones(len(_people)), _cov])); eq_Q = _Q; eq_df = len(_people) - _Q.shape[1] - 1
    _anno = pd.read_csv(data.fetch("gene_annotation")).drop_duplicates("ensgene").set_index("ensgene").symbol; eq_sym = np.array([_anno.get(g) if isinstance(_anno.get(g), str) else g for g in eqtl_genes])
    _all = io.Pgen(_f["geuvadis_pgen"]).read(range(len(eq_var)))                    # all 368,000 variants: takes some seconds
    _af = np.where(_all < 0, 0, _all).mean(1) / 2; _common = (_af > 0.05) & (_af < 0.95)
    eq_geno = _all[_common]; eq_var = eq_var[_common].reset_index(drop=True)            # keep common variants only
    residual = lambda A: A - (A @ eq_Q) @ eq_Q.T
    def cis_genotypes(i, window=1_000_000):
        lo, hi = np.searchsorted(eq_var.pos.to_numpy(), [gene_tss[i] - window, gene_tss[i] + window]); g = eq_geno[lo:hi].astype(np.float32); g[g < 0] = np.nan
        return np.arange(lo, hi), np.where(np.isnan(g), np.nanmean(g, 1)[:, None], g)

    return Y, cis_genotypes, eq_df, eq_sym, eq_var, gene_tss, residual


@app.cell
def _(Y, cis_genotypes, eq_df, eq_sym, eq_var, np, pd, residual, stats, ui):
    def corr_scan(G, y):
        """Correlation of each genotype row with y, after covariates were removed from both."""
        return (G @ y) / np.sqrt((G**2).sum(1) * (y @ y))
    _rng = np.random.default_rng(0); _rows = []; _yr = residual(Y); _perm = np.array([_rng.permutation(Y.shape[1]) for _ in range(100)])
    for _i in range(len(Y)):
        _id, _G = cis_genotypes(_i); _G = residual(_G); _G /= np.linalg.norm(_G, axis=1)[:, None] + 1e-9; _y = _yr[_i]; _r = _G @ (_y / np.linalg.norm(_y)); _b = np.abs(_r).argmax()
        _null = np.abs(_G @ (_y[_perm] / np.linalg.norm(_y)).T).max(0)                             # best hit after shuffling people
        # Fit a beta distribution to the permuted best p-values (the FastQTL trick) to resolve small p-values
        _t = lambda r: 2 * stats.t.sf(np.abs(r) * np.sqrt(eq_df / (1 - r**2)), eq_df); _pn = _t(_null); _mn, _vr = _pn.mean(), _pn.var(); _k = _mn * (1 - _mn) / _vr - 1; _p = _t(_r[_b])
        _rows.append((eq_sym[_i], eq_var.id[_id[_b]], len(_id), _r[_b], _p, stats.beta.cdf(_p, max(_mn * _k, 1e-3), max((1 - _mn) * _k, 1e-3)), _i, _id[_b]))
    eqtl = pd.DataFrame(_rows, columns=["gene", "top variant", "variants tested", "r", "nominal p", "gene p", "idx", "vidx"]); eqtl["FDR"] = ui.bh(eqtl["gene p"]); eqtl = eqtl.sort_values("nominal p").reset_index(drop=True)
    f"{(eqtl.FDR < 0.05).sum()} of {len(eqtl)} chr18 genes have an eQTL at FDR 5%"
    return corr_scan, eqtl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Why the permutations? Each gene is tested against thousands of correlated variants. Shuffling people keeps the correlation among variants but breaks the link to expression, so it shows how good the *best* p-value gets by luck.
    """)


@app.cell
def _(eqtl, mo):
    eq_pick = mo.ui.dropdown({f"{r.gene} (p = {r._5:.0e})": i for i, r in enumerate(eqtl.head(60).itertuples())}, value=f"{eqtl.gene[0]} (p = {eqtl['nominal p'][0]:.0e})", label="Gene")
    eq_pick
    return (eq_pick,)


@app.cell(hide_code=True)
def _(
    C,
    Y,
    cis_genotypes,
    corr_scan,
    eq_df,
    eq_pick,
    eq_var,
    eqtl,
    gene_tss,
    np,
    plt,
    residual,
    stats,
):
    _e = eqtl.iloc[eq_pick.value]; _id, _G0 = cis_genotypes(int(_e.idx)); _G = residual(_G0); _y = residual(Y[int(_e.idx)][None])[0]; _r = corr_scan(_G, _y); _p = 2 * stats.t.sf(np.abs(_r) * np.sqrt(eq_df / (1 - _r**2)), eq_df); _b = _p.argmin(); _ld = np.corrcoef(_G0)[_b] ** 2 if len(_G0) < 6000 else np.array([np.corrcoef(g, _G0[_b])[0, 1] for g in _G0]) ** 2; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.8), width_ratios=[2, 1])
    _o = np.argsort(_ld); _s = _ax[0].scatter(eq_var.pos.to_numpy()[_id][_o] / 1e6, -np.log10(np.maximum(_p[_o], 1e-300)), c=_ld[_o], s=8, cmap="viridis", vmin=0, vmax=1, rasterized=True); _fig.colorbar(_s, ax=_ax[0], label="r² with the top variant"); _ax[0].axvline(gene_tss[int(_e.idx)] / 1e6, color=C["orange"], ls="--", label="Gene start"); _ax[0].set(xlabel="chr18 position (Mb, GRCh38)", ylabel="-log10 p", title=f"{_e.gene}: {(_ld > 0.8).sum()} variants are nearly interchangeable (r² > 0.8)"); _ax[0].legend()
    _g = np.rint(_G0[_b]).astype(int); _v = eq_var.iloc[_id[_b]]; _rng = np.random.default_rng(0); _yy = Y[int(_e.idx)]
    for _k in range(3): _m = _g == _k; _ax[1].scatter(_k + _rng.uniform(-0.15, 0.15, _m.sum()), _yy[_m], s=6, color=C["light"]); _ax[1].plot([_k - 0.25, _k + 0.25], [np.median(_yy[_m])] * 2 if _m.any() else [np.nan] * 2, color=C["blue"], lw=2.5)
    _ax[1].set_xticks(range(3), [f"{_v.ref[:3]}/{_v.ref[:3]}\nn={(_g == 0).sum()}", f"{_v.ref[:3]}/{_v.alt[:3]}\nn={(_g == 1).sum()}", f"{_v.alt[:3]}/{_v.alt[:3]}\nn={(_g == 2).sum()}"]); _ax[1].set(ylabel="Expression (normalised rank)", title="Top variant"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The colours show the central weakness: many variants in strong LD give nearly equal p-values. Statistics alone cannot name the causal one. **Fine-mapping** gives each a posterior probability, and MPRA or genome editing tests them.

    If a GWAS peak and an eQTL overlap, ask whether they share *one* causal variant (**colocalisation**), since in strong LD two separate causes can look alike.

    ## 3. Allele-specific expression, and RNA editing

    In a heterozygote the two alleles share the same cell, so comparing them controls for everything that acts on both. Test whether the reference fraction differs from ½, with two corrections. Reads carrying the alternative allele map a little worse (**reference bias**), so the null is slightly above ½. And counts are overdispersed, hence a beta-binomial.
    """)


@app.cell
def _(mo):
    ase = mo.ui.dictionary({"bias": mo.ui.slider(0.5, 0.6, step=0.005, value=0.53, label="Null reference fraction (mapping bias)", show_value=True), "rho": mo.ui.slider(0, 0.1, step=0.005, value=0.02, label="Overdispersion ρ", show_value=True), "n": mo.ui.slider(10, 1000, step=10, value=200, label="Reads per site", show_value=True)})
    mo.hstack([ase["bias"], ase["rho"], ase["n"]], justify="start", gap=2)
    return (ase,)


@app.cell(hide_code=True)
def _(C, ase, np, plt, stats):
    _rng = np.random.default_rng(3); _v = ase.value; _th = max(_v["rho"], 1e-6); _a = _v["bias"] * (1 / _th - 1); _b = (1 - _v["bias"]) * (1 / _th - 1); _k = _rng.binomial(_v["n"], _rng.beta(_a, _b, 5000)); _p1 = np.minimum(1, 2 * np.minimum(stats.binom.cdf(_k, _v["n"], 0.5), stats.binom.sf(_k - 1, _v["n"], 0.5))); _p2 = np.minimum(1, 2 * np.minimum(stats.betabinom.cdf(_k, _v["n"], _a, _b), stats.betabinom.sf(_k - 1, _v["n"], _a, _b))); _fig, _ax = plt.subplots(1, 2, figsize=(9.5, 3)); _ax[0].hist(_k / _v["n"], bins=40, color=C["light"]); _ax[0].axvline(0.5, color=C["orange"], ls="--"); _ax[0].axvline(_v["bias"], color=C["blue"]); _ax[0].set(xlabel="Reference fraction", ylabel="Sites", title="5,000 sites with no true imbalance"); _ax[1].bar(["Binomial\nagainst 0.5", "Beta-binomial\nagainst the bias"], [np.mean(_p1 < 0.05) * 100, np.mean(_p2 < 0.05) * 100], color=[C["orange"], C["green"]]); _ax[1].axhline(5, color="k", ls="--", lw=1); _ax[1].set(ylabel="False positives (%)", title="Dashed: the promised 5%"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **RNA editing** (A-to-I, read as G) uses the same counts. An A>G mismatch in RNA is an edit only if the *DNA* is homozygous A. Strand matters too: on the opposite strand an edit appears as T>C, so use stranded libraries.

    ## 4. Perturb-seq: how many cells per perturbation?

    Perturb-seq reads the whole transcriptome of each perturbed cell. A fraction $\epsilon$ of cells with a guide escape editing and dilute the effect. For log fold change $\delta$, per-cell variance $\sigma^2$ on the log scale, and $n$ cells against a large control pool:
    $z\approx\delta(1-\epsilon)\sqrt n/\sigma$. Testing 100 perturbations × 5,000 genes needs a much stricter cut-off than 0.05.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    pseq_map, _view = ui.formula_map({
        "eff": dict(tex=r"\delta_{obs}=\tangle{delta}\,\ln2\,(1-\tangle{eps})", fn=lambda delta, eps: delta * 0.6931 * (1 - eps), label="diluted effect"),
        "sd": dict(tex=r"\sigma=\sqrt{\frac{1}{\tangle{mu}}+0.3}", fn=lambda mu: (1 / mu + 0.3) ** 0.5, label="noise per cell"),
        "z": dict(tex=r"z=\frac{\use{eff}\sqrt{\tangle{n}}}{\use{sd}}", fn=lambda eff, sd, n: eff * n**0.5 / sd, label="expected z-score"),
    }, dict(delta=ui.num(0.5, 0.1, 2, 0.1, r"\delta", "true log2 change", 1), eps=ui.num(0.3, 0, 0.8, 0.05, r"\epsilon", "escaping cells", 2), mu=ui.num(1, 0.05, 30, 0.05, r"\mu", "UMIs per cell", 2), n=ui.num(200, 10, 3000, 10, "n", "cells")))
    mo.vstack([mo.md("**Drag the numbers.** You need z above about 5 to survive half a million tests. Cells enter only as a square root, but escape hits the effect directly."), _view])


@app.cell
def _(mo):
    ps = mo.ui.dictionary({"delta": mo.ui.slider(0.1, 2, step=0.1, value=0.5, label="True log2 change", show_value=True), "esc": mo.ui.slider(0, 0.8, step=0.05, value=0.3, label="Escaping cells ε", show_value=True), "mu": mo.ui.slider(-1.5, 1.5, step=0.1, value=0, label="log10 mean UMIs per cell", show_value=True)})
    mo.hstack([ps["delta"], ps["esc"], ps["mu"]], justify="start", gap=2)
    return (ps,)


@app.cell(hide_code=True)
def _(C, np, plt, ps, stats):
    _n = np.logspace(1, 3.5, 100); _v = ps.value; _s = np.sqrt(1 / 10 ** _v["mu"] + 0.3); _z = _v["delta"] * np.log(2) * (1 - _v["esc"]) * np.sqrt(_n) / _s; _fig, _ax = plt.subplots(figsize=(7, 3))
    for _p, _c, _l, _ls in [(0.05, C["grey"], "One test, p < 0.05", "--"), (0.05 / 5e5, C["orange"], "500,000 tests, Bonferroni", "-")]: _ax.semilogx(_n, stats.norm.sf(stats.norm.isf(_p / 2) - _z), color=_c, ls=_ls, label=_l)
    _ax.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "39", "100", "300", "1,000", "3,000"]); _ax.axhline(0.8, color="k", lw=0.6); _ax.set(xlabel="Cells with this perturbation", ylabel="Power", ylim=(0, 1.02)); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. MPRA: activity as a slope

    Thousands of candidate sequences each drive a reporter with unique barcodes. Activity is RNA per DNA copy. Compare two estimators: the ratio of sums, and the average of per-barcode ratios (with a pseudocount to avoid dividing by zero). With plenty of DNA per barcode they agree. Lower the DNA count to 4 and look again: the pseudocount pulls the averaged ratios toward zero effect, while the ratio of sums stays centred on the truth.
    """)


@app.cell
def _(mo):
    mp = mo.ui.dictionary({"bc": mo.ui.slider(3, 200, value=20, label="Barcodes per allele", show_value=True), "eff": mo.ui.slider(0, 1.5, step=0.1, value=0.5, label="True allelic effect (log2)", show_value=True), "dna": mo.ui.slider(2, 200, step=2, value=20, label="Mean DNA count", show_value=True)})
    mo.hstack([mp["bc"], mp["eff"], mp["dna"]], justify="start", gap=2)
    return (mp,)


@app.cell(hide_code=True)
def _(C, mp, np, plt):
    _rng = np.random.default_rng(1); _v = mp.value
    def _sim(e, reps=1): d = _rng.gamma(1.5, _v["dna"] / 1.5, (reps, _v["bc"])); return _rng.poisson(d), _rng.poisson(d * 1.5 * 2**e * np.exp(_rng.normal(0, 0.4, d.shape)))
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for _e, _c, _l, _m in [(0, C["blue"], "Reference allele", "o"), (_v["eff"], C["orange"], "Alternative allele", "s")]: _d, _r = _sim(_e); _ax[0].scatter(_d, _r, s=16, color=_c, marker=_m, label=_l); _x = np.array([0, _d.max()]); _ax[0].plot(_x, _x * _r.sum() / max(_d.sum(), 1), color=_c)
    _ax[0].set(xlabel="DNA count of a barcode", ylabel="RNA count", title="Slope = activity"); _ax[0].legend(fontsize=8); (_d0, _r0), (_d1, _r1) = _sim(0, 2000), _sim(_v["eff"], 2000); _q = lambda r, d: np.log2(r.sum(1) + 1) - np.log2(d.sum(1) + 1); _w = lambda r, d: np.log2(((r + 1) / (d + 1)).mean(1)); _A, _B = _q(_r1, _d1) - _q(_r0, _d0), _w(_r1, _d1) - _w(_r0, _d0); _b = np.linspace(_v["eff"] - 2, _v["eff"] + 2, 70); _ax[1].hist(_A, bins=_b, histtype="step", lw=2, color=C["green"], label=f"Ratio of sums: {_A.mean():.2f} ± {_A.std():.2f}"); _ax[1].hist(_B, bins=_b, histtype="step", lw=2, ls="--", color=C["grey"], label=f"Mean of ratios: {_B.mean():.2f} ± {_B.std():.2f}"); _ax[1].axvline(_v["eff"], color="k", ls=":"); _ax[1].set(xlabel="Estimated allelic effect (log2)", ylabel="Simulated experiments"); _ax[1].legend(fontsize=8, loc="upper left"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Putting layers together

    - **RNA + ATAC in the same cell (multiome).** Link a peak to a gene if accessibility and expression correlate across cells, and compare with peaks of matched GC content and accessibility on *other* chromosomes. That background tells you how large a correlation arises from cell type alone.
    - **RNA + protein (CITE-seq).** Antibody counts have an ambient background. Fit two components (background, signal) per protein, the mixture idea of notebooks 06 and 20.
    - **RNA + ChIP.** Ask whether genes near a factor's peaks change more than genes matched for expression. Weight peaks by distance, for example $e^{-d/10\text{kb}}$, instead of taking the nearest gene.
    - **Many layers at once.** Factor models such as MOFA write each data type as $Y^{(m)}\approx ZW^{(m)\top}$ with *shared* sample factors $Z$. This is PCA (notebook 10) and NMF (notebook 07) generalised.

    One rule holds throughout: two layers measured on different batches of samples can agree or disagree for technical reasons only.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("In a knockout screen, every guide in one amplified region is depleted, whatever gene it hits. Why?", ["All those genes are essential", "Many cuts at once damage DNA and slow growth", "The guides are inefficient", "Sequencing bias"], 1, "Cutting a region present in ten copies makes ten breaks. CRISPRcleanR and Chronos correct for copy number. CRISPRi avoids the problem."),
        ui.quiz("An eQTL's top variant has p = 1e-40. What is the chance that this very variant is causal?", ["Almost 100%", "It depends on how many variants are in strong LD with it", "1e-40", "50%"], 1, "The p-value says that the region matters. Fine-mapping divides the credit among linked variants."),
        ui.quiz("An MPRA shows strong activity for an element. In the genome it may still be inactive because", ["MPRA measures protein", "Its native chromatin may be closed", "Barcodes are random", "RNA is unstable"], 1, "Reporter assays test potential outside the native context."),
        mo.md("## Limits"), ui.limitations("41"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Compare the *starved* T18 arms with the normal ones in the screen. Which genes differ, and is the difference reproducible across replicates?
    2. Run the eQTL scan without covariates. How many genes are lost?
    3. Plot the distance from the gene start to the top variant for significant and non-significant genes. Where do the real ones cluster?
    4. **Real tools:** MAGeCK, BAGEL2, Chronos; tensorQTL, SuSiE, coloc; GATK ASEReadCounter, WASP; SCEPTRE; MPRAnalyze; MOFA+, Signac, muon.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form41, view41 = panel.editor("P41")
    view41
    return (form41,)


@app.cell(hide_code=True)
def _(form41, panel):
    panel.result("P41", form41)


if __name__ == "__main__":
    app.run()
