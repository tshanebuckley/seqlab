import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="40 Linking peaks to genes")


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
    return C, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("40 · Accessible chromatin and expression together: linking regulatory elements to genes", 50, [
        "compare what chromatin accessibility and RNA say about how cell types relate",
        "correlate a promoter's accessibility with its gene's expression, and a distant element's with nearby genes",
        "see why the textbook p-value for a correlation fails when the samples are related, and build a null that does not",
        "estimate how many peak-gene links at a threshold are false, and how that changes with distance",
    ], ["heme_atac_counts", "heme_atac_peaks", "heme_rna_counts", "heme_tss"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 11 took ATAC-seq from reads to peaks. An accessible region is a candidate regulatory element, but a peak does not say **which gene** it regulates. The usual answer, in bulk atlases and in single-cell multiome data alike, is correlation: measure accessibility and expression in the same set of samples, and link a peak to a gene when the two rise and fall together.

    The data: sixteen cell populations sorted from human blood and bone marrow, from stem cells to mature lymphocytes, each profiled by ATAC-seq and by RNA-seq (Corces et al. 2016, as prepared by Ulirsch et al. 2019). These are sorted bulk populations, not single cells. The course has no single-cell ATAC data yet, because none small enough is hosted where this notebook can fetch it; the reasoning below is the same one a multiome analysis uses, and the main trap is the same.
    """)


@app.cell
def _(np):
    from seqlab.projects import p40

    blood = p40.load_blood(); types = list(blood["types"]); atac = blood["atac"]; rna = blood["rna"]; peaks = blood["peaks"]; genes = blood["genes"]
    usable = (rna.max(1) >= np.log2(11)) & (rna.std(1) > 0.5); promoter = (peaks.distance <= 1000).to_numpy(); has_gene = (peaks.gene_row >= 0).to_numpy(); has_gene[has_gene] = usable[peaks.gene_row[has_gene]]
    return (
        atac,
        blood,
        genes,
        has_gene,
        p40,
        peaks,
        promoter,
        rna,
        types,
        usable,
    )


@app.cell(hide_code=True)
def _(genes, mo, peaks, promoter, types, usable):
    mo.md(f"**{len(peaks):,} peaks** and {len(genes):,} genes in {len(types)} cell types ({', '.join(types)}). Counts are scaled to counts per million and logged. "
          f"{int(usable.sum()):,} genes are expressed in at least one type (10 per million) and vary between types; only those are used. "
          f"{int(promoter.sum()):,} peaks lie within 1 kb of a transcription start site (**promoter** peaks); {int((peaks.distance > 10000).sum()):,} lie more than 10 kb from any (**distal**).")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Two views of the same cells

    If accessibility and expression describe the same biology, cell types that are close in one should be close in the other.
    """)


@app.cell
def _(atac, np, pd, rna, stats, types, usable):
    variable_peaks = atac.std(1) > 1; corr_atac = np.corrcoef(atac[variable_peaks].T); corr_rna = np.corrcoef(rna[usable].T); upper = np.triu_indices(len(types), 1); view_agreement = stats.spearmanr(corr_atac[upper], corr_rna[upper]).statistic
    closest = pd.DataFrame({"closest by accessibility": [types[np.argsort(-corr_atac[i])[1]] for i in range(len(types))], "closest by expression": [types[np.argsort(-corr_rna[i])[1]] for i in range(len(types))]}, index=types)
    return closest, corr_atac, corr_rna, upper, view_agreement


@app.cell(hide_code=True)
def _(closest, corr_atac, corr_rna, mo, plt, types, upper, view_agreement):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for _a, _m, _t in ((_ax[0], corr_atac, "Accessibility"), (_ax[1], corr_rna, "Expression")):
        _im = _a.imshow(_m, cmap="viridis", vmin=0, vmax=1); _a.set_xticks(range(len(types)), types, rotation=90, fontsize=7); _a.set_yticks(range(len(types)), types, fontsize=7); _a.set_title(f"{_t}: correlation between cell types", fontsize=10)
    _fig.colorbar(_im, ax=_ax, shrink=0.7)
    mo.vstack([_fig, mo.md(f"The two maps agree (rank correlation of the {len(upper[0])} pairwise similarities: **{view_agreement:.2f}**). For {int((closest.iloc[:, 0] == closest.iloc[:, 1]).sum())} of the {len(types)} cell types, the most similar other type is the same in both. "
                           "Both show the blocks of the blood lineage tree: stem and early progenitor cells, the myeloid progenitors, and the lymphocytes. **Keep these blocks in mind.** They mean that the sixteen samples are not sixteen independent observations.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A promoter and its gene

    Start with the easy case, where the target gene is known: a peak at a gene's own start site.
    """)


@app.cell
def _(atac, genes, has_gene, mo, np, p40, pd, peaks, promoter, rna):
    at_promoter = np.flatnonzero(promoter & has_gene & (atac.std(1) > 0)); promoter_gene = peaks.gene_row.to_numpy()[at_promoter]; r_promoter = p40.row_correlation(atac[at_promoter], rna[promoter_gene])
    menu = [g for g in ["GATA1", "CD79A", "CD3E", "MPO", "SPI1", "CEBPA", "PAX5", "KLF1", "CD34", "GZMB"] if g in set(genes[promoter_gene])]
    def best_promoter(g): k = np.flatnonzero(genes[promoter_gene] == g); return k[np.argmax(atac[at_promoter[k]].std(1))]
    menu_r = pd.Series({g: r_promoter[best_promoter(g)] for g in menu}); gene_ui = mo.ui.dropdown(menu, value=menu[0], label="Gene")
    gene_ui
    return (
        at_promoter,
        best_promoter,
        gene_ui,
        menu,
        menu_r,
        promoter_gene,
        r_promoter,
    )


@app.cell(hide_code=True)
def _(
    C,
    at_promoter,
    atac,
    best_promoter,
    gene_ui,
    menu,
    menu_r,
    mo,
    np,
    plt,
    promoter_gene,
    r_promoter,
    rna,
    types,
):
    _g = gene_ui.value; _k = best_promoter(_g); _x = atac[at_promoter[_k]]; _y = rna[promoter_gene[_k]]
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); _ax[0].scatter(_x, _y, color=C["blue"], s=28)
    for _i, _t in enumerate(types): _ax[0].annotate(_t, (_x[_i], _y[_i]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    _ax[0].set(xlabel="Promoter accessibility (log2 CPM)", ylabel="Expression (log2 CPM)", title=f"{_g}: r = {r_promoter[_k]:.2f}")
    _ax[1].hist(r_promoter, bins=40, color=C["blue"]); _ax[1].axvline(np.median(r_promoter), color="k", ls="--", lw=0.8); _ax[1].set(xlabel="Correlation of promoter accessibility with the gene's expression", ylabel="Promoter peaks", title=f"All {len(r_promoter):,} promoter peaks (median {np.median(r_promoter):.2f})")
    mo.vstack([_fig, mo.md(f"The menu holds {len(menu)} well-known lineage genes. For {int((menu_r > 0.5).sum())} of them the promoter is most open where the gene is most expressed (r above 0.5; the range is {menu_r.min():.2f} to {menu_r.max():.2f}). Over all promoters the relation is real but loose: the median correlation is **{np.median(r_promoter):.2f}**, and {(r_promoter < 0).mean():.0%} of promoters correlate negatively with their own gene. "
                           "Many promoters are open in every cell type whether or not the gene is transcribed; an open promoter permits transcription and does not set its level.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How large is a large correlation?

    Is r = 0.7 from sixteen samples convincing? The textbook says yes: for independent samples, a correlation that large arises by chance about once in a thousand tries. The assumption can be tested. Pair each promoter with a **randomly chosen gene** from somewhere else in the genome. These pairs have no regulatory relation, so their correlations show what chance produces in these data.
    """)


@app.cell
def _(
    at_promoter,
    atac,
    np,
    p40,
    pd,
    promoter_gene,
    r_promoter,
    rna,
    stats,
    types,
):
    _rng = np.random.default_rng(0); r_random = np.concatenate([p40.row_correlation(atac[at_promoter], rna[_rng.permutation(promoter_gene)]) for _ in range(5)])
    n_types = len(types); tail = pd.DataFrame([dict(threshold=t, textbook=stats.t.sf(t * np.sqrt((n_types - 2) / (1 - t * t)), n_types - 2), random_pairs=(r_random >= t).mean(), promoters=(r_promoter >= t).mean()) for t in (0.5, 0.6, 0.7, 0.8, 0.9)]); tail["excess"] = tail.random_pairs / tail.textbook
    effective_n = 1 + 1 / r_random.var()
    return effective_n, n_types, r_random, tail


@app.cell(hide_code=True)
def _(C, effective_n, mo, n_types, np, plt, r_promoter, r_random, stats, tail):
    _fig, _ax = plt.subplots(figsize=(6, 3.6)); _b = np.linspace(-1, 1, 61); _x = np.linspace(-0.99, 0.99, 400)
    _ax.hist(r_random, bins=_b, density=True, color=C["grey"], alpha=0.8, label="Random promoter-gene pairs"); _ax.hist(r_promoter, bins=_b, density=True, color=C["blue"], alpha=0.5, label="Promoter with its own gene")
    _ax.plot(_x, stats.beta.pdf((_x + 1) / 2, n_types / 2 - 1, n_types / 2 - 1) / 2, color=C["orange"], lw=1.5, label=f"Textbook null, {n_types} independent samples"); _ax.set(xlabel="Correlation", ylabel="Density", title="Chance correlations are far wider than the formula says"); _ax.legend(fontsize=7)
    mo.hstack([_fig, mo.vstack([mo.ui.table(tail.assign(textbook=tail.textbook.map("{:.2%}".format), random_pairs=tail.random_pairs.map("{:.2%}".format), promoters=tail.promoters.map("{:.1%}".format), excess=tail.excess.map("{:.0f}×".format)).rename(columns=dict(threshold="r at least")), selection=None),
               mo.md(f"Random pairs reach r ≥ 0.7 in **{tail.random_pairs[2]:.1%}** of cases; the formula promises {tail.textbook[2]:.2%}. That is {tail.excess[2]:.0f} times more, and the gap widens further out. "
                     f"The reason is section 1. Stem cells resemble each other, lymphocytes resemble each other; a peak that is open in the lymphocytes and a gene that is on in the lymphocytes correlate strongly whether or not they have anything to do with each other. "
                     f"The spread of the random correlations is what about **{effective_n:.0f}** independent samples would give, not {n_types}.")])], widths=[1.1, 1])


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why related samples shrink the sample size", [
        (r"r = \frac{\sum_k (x_k-\bar x)(y_k-\bar y)}{\sqrt{\sum_k (x_k-\bar x)^2\sum_k (y_k-\bar y)^2}}", "The correlation over the K cell types."),
        (r"\operatorname{Var}(r) \approx \frac{1}{K-1} \quad\text{if the } K \text{ samples are independent}", "The textbook result behind every p-value for a correlation."),
        (r"x_k = \text{lineage}_k + \text{noise}", "Here most of the variation follows the lineage: a few blocks of near-identical cell types."),
        (r"\operatorname{Var}(r) \approx \frac{1}{K_\text{eff}-1},\qquad K_\text{eff} \ll K", "Two profiles that each follow the blocks agree or disagree as a block. The number of independent pieces of evidence is closer to the number of blocks."),
        (r"p = \frac{1 + \#\{\text{random pairs with } r \ge r_\text{obs}\}}{1 + \#\{\text{random pairs}\}}", "The repair: take the null from the data. Pairs that cannot be related (other chromosomes) show what chance does here."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Distant elements

    Now the real question: peaks far from any start site. Take each distal peak with its **nearest gene**, and compare with the random pairs.
    """)


@app.cell
def _(mo):
    threshold_ui = mo.ui.slider(0.5, 0.95, 0.05, value=0.7, label="Link a peak to a gene when r is at least", show_value=True)
    threshold_ui
    return (threshold_ui,)


@app.cell
def _(atac, has_gene, np, p40, pd, peaks, promoter, rna, threshold_ui):
    far = np.flatnonzero(~promoter & has_gene & (atac.std(1) > 0.3)); far_gene = peaks.gene_row.to_numpy()[far]; far_distance = peaks.distance.to_numpy()[far]; r_far = p40.row_correlation(atac[far], rna[far_gene])
    r_far_random = p40.row_correlation(atac[far], rna[np.random.default_rng(1).permutation(far_gene)])
    bins = [(1_000, 10_000, "1 to 10 kb"), (10_000, 50_000, "10 to 50 kb"), (50_000, 200_000, "50 to 200 kb"), (200_000, 10**9, "over 200 kb")]
    by_distance = pd.DataFrame([dict(distance=name, pairs=int(((far_distance > lo) & (far_distance <= hi)).sum()), median_r=np.median(r_far[(far_distance > lo) & (far_distance <= hi)]), linked=(r_far[(far_distance > lo) & (far_distance <= hi)] >= threshold_ui.value).mean(),
                                     false_share=p40.false_share(r_far[(far_distance > lo) & (far_distance <= hi)], r_far_random, threshold_ui.value)) for lo, hi, name in bins])
    by_distance["links"] = (by_distance.pairs * by_distance.linked).round().astype(int); chance_rate = (r_far_random >= threshold_ui.value).mean()
    return by_distance, chance_rate


@app.cell(hide_code=True)
def _(C, by_distance, chance_rate, mo, np, plt, threshold_ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _x = np.arange(len(by_distance))
    _ax[0].bar(_x, by_distance.linked, color=C["blue"]); _ax[0].axhline(chance_rate, color=C["orange"], ls="--", label="random pairs"); _ax[0].set_xticks(_x, by_distance.distance, fontsize=8); _ax[0].set(ylabel=f"Share of pairs with r ≥ {threshold_ui.value:.2f}", title="Links thin out with distance"); _ax[0].legend(fontsize=8)
    _ax[1].bar(_x, by_distance.false_share, color=C["orange"]); _ax[1].set_xticks(_x, by_distance.distance, fontsize=8); _ax[1].set(ylabel="Estimated share of false links", ylim=(0, 1), title="and more of them are chance")
    mo.vstack([_fig, mo.ui.table(by_distance.assign(median_r=by_distance.median_r.round(2), linked=by_distance.linked.map("{:.1%}".format), false_share=by_distance.false_share.map("{:.0%}".format))[["distance", "pairs", "median_r", "links", "linked", "false_share"]], selection=None),
               mo.md(f"At r ≥ {threshold_ui.value:.2f}, {by_distance.linked[0]:.1%} of peaks within 10 kb of their nearest gene are linked to it, against {by_distance.linked[3]:.1%} beyond 200 kb; random pairs pass in {chance_rate:.1%} of cases. "
                     f"Dividing the chance rate by the observed rate estimates the share of links that are false: **{by_distance.false_share[0]:.0%}** close to the gene and **{by_distance.false_share[3]:.0%}** far from it. "
                     "Raising the threshold buys cleaner links at the price of far fewer. Any list of peak-gene links should come with this number, by distance.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Is the nearest gene the right one?

    Linking each peak to its nearest gene is the common shortcut. Among the genes within 500 kb of a distal peak, how often is the nearest one also the best correlated?
    """)


@app.cell
def _(atac, blood, genes, np, p40, pd, peaks, rna, usable):
    _usable_rows = np.flatnonzero(usable); _tss = blood["tss"][blood["tss"].gene.isin(set(genes[_usable_rows]))].drop_duplicates("gene"); _row_of = {g: i for i, g in enumerate(genes)}
    _by_chr = {c: (g.sort_values("pos").pos.to_numpy(), np.array([_row_of[x] for x in g.sort_values("pos").gene])) for c, g in _tss.groupby("chr")}
    _cand = np.flatnonzero((peaks.distance.to_numpy() > 10_000) & (atac.std(1) > 1)); _pick = np.random.default_rng(2).choice(_cand, 20_000, replace=False); neighbourhood = []
    for _i in _pick:
        _pos, _rows = _by_chr.get(peaks.chr[_i], (np.array([]), np.array([], int))); _lo, _hi = np.searchsorted(_pos, [peaks.mid[_i] - 500_000, peaks.mid[_i] + 500_000])
        if _hi - _lo < 2: continue
        _r = p40.row_correlation(np.repeat(atac[_i][None], _hi - _lo, 0), rna[_rows[_lo:_hi]]); _near = np.argmin(np.abs(_pos[_lo:_hi] - peaks.mid[_i]))
        neighbourhood.append(dict(genes=_hi - _lo, nearest_is_best=_near == np.argmax(_r), best_r=_r.max(), nearest_r=_r[_near]))
    neighbourhood = pd.DataFrame(neighbourhood); strong = neighbourhood[neighbourhood.best_r >= 0.8]
    return neighbourhood, strong


@app.cell(hide_code=True)
def _(mo, neighbourhood, strong):
    mo.md(f"For {len(neighbourhood):,} variable distal peaks with at least two candidate genes (a median of {neighbourhood.genes.median():.0f} usable genes within 500 kb), the nearest gene is the best-correlated one in **{neighbourhood.nearest_is_best.mean():.0%}** of cases; "
          f"picking a candidate at random would be right in {(1 / neighbourhood.genes).mean():.0%}. Among the {len(strong):,} peaks whose best candidate reaches r ≥ 0.8, the nearest gene is that candidate in {strong.nearest_is_best.mean():.0%}. "
          "So proximity carries information, and most of the time the best-correlated gene is still a different one. Two cautions against reading that as 'enhancers usually skip their neighbour': "
          "with several candidates and a null as wide as in section 3, the maximum of the correlations is often a chance winner; and experiments that perturb enhancers directly (CRISPR interference screens, the high-multiplicity relatives of notebook 39) find that most confirmed targets are close by.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. From sorted populations to single cells

    A single-cell multiome experiment measures accessibility and RNA in the same cell, for thousands of cells, and peak-gene links are computed the same way with cells in place of cell types. Three things change, and one does not.

    - **Sparsity.** A cell has zero, one or two reads in a peak. Correlations between raw single-cell values are weak, so cells are pooled into small groups of neighbours (metacells) first.
    - **Numbers.** Thousands of observations make every p-value from the textbook formula minute.
    - **Resolution.** Variation within a cell type becomes visible, which sorted populations cannot show.
    - **Dependence stays.** Ten thousand cells from eight cell types are not ten thousand independent samples, for the reason seen in section 3, and pooled neighbours share cells. A null built from unrelated pairs, as here, is still the honest yardstick.

    A correlation, however well calibrated, is evidence of co-variation across cell types. Whether the element regulates the gene is settled by removing or silencing the element.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A peak and a gene correlate with r = 0.75 across 16 sorted cell types. The textbook p-value is below 0.001. Why is that p-value not to be trusted?",
                ["Pearson correlation needs at least 30 samples", "The cell types are related through the lineage, so there are far fewer than 16 independent observations", "ATAC-seq counts are integers", "The gene might be on another chromosome"], 1,
                "Random pairs reach such correlations many times more often than the formula predicts, because both profiles follow the same lineage blocks."),
        ui.quiz("What is a sound null distribution for peak-gene correlations?",
                ["The t-distribution with n − 2 degrees of freedom", "Correlations of the same peaks with genes that cannot be their targets, such as genes on other chromosomes", "Correlations after sorting both vectors", "A normal distribution with variance 1/n"], 1,
                "Unrelated pairs carry the same lineage structure as real ones and nothing else, which is exactly the null needed."),
        ui.quiz("At a fixed threshold, the estimated share of false links is higher for peaks 300 kb from a gene than for peaks 5 kb away. Why?",
                ["Distant peaks are noisier", "The chance rate is the same at every distance, while true links become rarer with distance", "The threshold is lower for distant peaks", "Distant peaks are shorter"], 1,
                "False links arrive at a constant rate; real ones concentrate near the gene. The ratio therefore worsens with distance."),
        ui.quiz("A promoter peak is open in all 16 cell types, and its gene is expressed in two. This shows that",
                ["the peak call is wrong", "an accessible promoter permits transcription without setting its level", "the gene is misannotated", "ATAC-seq failed in 14 samples"], 1,
                "Many promoters are constitutively open. The median promoter-gene correlation in these data is modest for that reason."),
        mo.md("## Limits"), ui.limitations("40"),
        mo.accordion({"Exercises": mo.md("""
    1. Build the null from genes on a different chromosome than the peak, instead of a plain shuffle. Does the tail change?
    2. Remove the lineage structure crudely: subtract from every peak and every gene its mean within three blocks (progenitors, myeloid, lymphoid), then repeat section 3. How close does the random-pair distribution come to the textbook curve?
    3. Use Spearman instead of Pearson correlation. Is the excess of large chance correlations smaller?
    4. For the gene chosen in section 2, list all peaks within 200 kb with r ≥ 0.8 and their empirical p-values. How many survive a 10% false-link share?
    5. Leave out the three GMP populations, which are near-replicates. What happens to the effective number of samples?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form40, view40 = panel.editor("P40")
    view40
    return (form40,)


@app.cell(hide_code=True)
def _(form40, panel):
    panel.result("P40", form40)


if __name__ == "__main__":
    app.run()
