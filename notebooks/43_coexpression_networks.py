import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="43 Co-expression networks")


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
    ui.header("43 · Co-expression networks: from correlations to modules", 50, [
        "compute gene-gene correlations and compare them with what chance produces",
        "use known protein complexes as a yardstick for a network",
        "see what removing broad components of variation gains and what it destroys",
        "build a weighted network with soft thresholds and topological overlap, and cut it into modules",
        "check how much of a network repeats in an independent half of the samples",
    ], ["geuvadis_expr", "gene_symbols"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Genes that work together tend to be switched on together. Measured across many samples, their expression rises and falls in step, and a **co-expression network** records that: genes are nodes, and two genes are joined when their expression correlates. Groups of tightly joined genes (**modules**) are read as pathways or complexes, and a gene of unknown function is assigned the function of its module ("guilt by association").

    The data: 445 lymphoblastoid cell lines from the GEUVADIS project, the same samples as the eQTL notebook. One cell type and no treatment, so all variation is between people and between preparations. To keep things fast the notebook uses the genes of eight well-known complexes and pathways plus a random 15% of the other genes.
    """)


@app.cell
def _(np):
    from seqlab.projects import p43

    lcl = p43.load_lcl(); expr = lcl["X"]; symbols = lcl["symbols"]; family = lcl["family"]; families = sorted(set(family) - {""}); n_genes, n_samples = expr.shape
    upper = np.triu_indices(n_genes, 1); same_family = ((family[:, None] == family[None, :]) & (family[:, None] != ""))[upper]; both_known = ((family[:, None] != "") & (family[None, :] != ""))[upper]
    R_raw = p43.correlation_matrix(expr); r_raw = R_raw[upper]; _rng = np.random.default_rng(0); r_shuffled = p43.correlation_matrix(np.array([_rng.permutation(row) for row in expr[:600]]))[np.triu_indices(600, 1)]
    return (
        R_raw,
        both_known,
        expr,
        families,
        family,
        n_genes,
        n_samples,
        p43,
        r_raw,
        r_shuffled,
        same_family,
        symbols,
        upper,
    )


@app.cell(hide_code=True)
def _(C, family, mo, n_genes, n_samples, np, plt, r_raw, r_shuffled):
    _fig, _ax = plt.subplots(figsize=(6.2, 3.4)); _b = np.linspace(-1, 1, 81)
    _ax.hist(r_raw, bins=_b, density=True, color=C["blue"], alpha=0.75, label=f"Observed (SD {r_raw.std():.2f})"); _ax.hist(r_shuffled, bins=_b, density=True, color=C["grey"], alpha=0.75, label=f"Samples shuffled within each gene (SD {r_shuffled.std():.3f})")
    _ax.set(xlabel="Correlation between two genes", ylabel="Density", title=f"{len(r_raw):,} gene pairs"); _ax.legend(fontsize=8)
    mo.vstack([mo.md(f"**{n_genes:,} genes × {n_samples} samples**, of which {int((family != '').sum())} genes belong to the eight known groups."),
               _fig, mo.md(f"With {n_samples} samples, unrelated genes should correlate with a spread of 1/√{n_samples - 1} = {1 / np.sqrt(n_samples - 1):.3f}, and shuffling confirms it. The observed spread is **{r_raw.std() / r_shuffled.std():.1f} times** wider: "
                           f"{(np.abs(r_raw) > 0.3).mean():.0%} of all pairs have |r| above 0.3, which chance would essentially never produce. Almost every gene pair is 'significantly' correlated. Significance is therefore useless for deciding which pairs to join; the question is which correlations mean something.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A yardstick

    To judge a network, take genes whose relation is known. The subunits of a protein complex have to be made in matching amounts, so they should be co-expressed. The eight groups are picked by gene name: cytosolic and mitochondrial ribosomal proteins, the proteasome, respiratory complex I, the MCM helicase, histones, MHC class II and interferon-response genes.

    Score a network by the **AUROC**: the probability that a pair from the same group has a higher correlation than a pair that is not (0.5 is chance, 1 is perfect).
    """)


@app.cell
def _(R_raw, both_known, families, family, np, p43, pd, same_family, upper):
    def family_means(R): return pd.DataFrame([[R[np.ix_(family == a, family == b)][(np.triu_indices((family == a).sum(), 1) if a == b else np.ones(((family == a).sum(), (family == b).sum()), bool).nonzero())].mean() for b in families] for a in families], index=families, columns=families)
    def scores(R): v = R[upper]; return dict(overall=p43.auroc(v, same_family), among_known=p43.auroc(v[both_known], same_family[both_known]))
    means_raw = family_means(R_raw); score_raw = scores(R_raw); off_raw = means_raw.to_numpy()[~np.eye(len(families), dtype=bool)]
    machinery = ["Cytosolic ribosome", "Mitochondrial ribosome", "Proteasome", "Respiratory complex I"]; machinery_between = np.mean([means_raw.loc[a, b] for a in machinery for b in machinery if a != b])
    return family_means, machinery_between, means_raw, score_raw, scores


@app.cell(hide_code=True)
def _(
    R_raw,
    families,
    family,
    machinery_between,
    means_raw,
    mo,
    np,
    plt,
    score_raw,
):
    def family_heatmap(M, title):
        fig, ax = plt.subplots(figsize=(5.4, 4.4)); im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8); ax.set_xticks(range(len(families)), families, rotation=90, fontsize=7); ax.set_yticks(range(len(families)), [f"{f} ({int((family == f).sum())})" for f in families], fontsize=7)
        for i in range(len(families)):
            for j in range(len(families)): ax.text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if abs(M.iloc[i, j]) > 0.45 else "k")
        ax.set_title(title, fontsize=9); fig.colorbar(im, ax=ax, shrink=0.7); return fig
    mo.hstack([family_heatmap(means_raw, "Mean correlation within and between groups"),
               mo.md(f"Every group is co-expressed: the mean correlation within a group runs from {np.diag(means_raw).min():.2f} to {np.diag(means_raw).max():.2f}, against {R_raw[np.ix_(family != '', family == '')].mean():.2f} between a group gene and a background gene. "
                     f"The AUROC is **{score_raw['overall']:.2f}**. The network clearly knows these genes from the rest.\n\nLook at the off-diagonal cells, though. The four 'machinery' groups (the two ribosomes, the proteasome, complex I) correlate with **each other** at {machinery_between:.2f} on average. "
                     f"Restricted to pairs of known genes, asking only whether the network tells one complex from another, the AUROC falls to **{score_raw['among_known']:.2f}**. Much of the signal is one broad axis along which all the cell's housekeeping machinery moves together.")], widths=[1, 1])
    return (family_heatmap,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Broad components: remove them or not?

    A few components account for a large part of the variation in any expression dataset. Some of it is technical (RNA quality, the laboratory, the sequencing batch) and some is biological (how fast the cells were growing). eQTL studies remove dozens of such components before testing, because they are noise for that purpose. For a network the choice is less clear. Remove the first *k* principal components and watch three numbers.
    """)


@app.cell
def _(mo):
    k_ui = mo.ui.slider(steps=[0, 1, 2, 3, 5, 10, 20], value=2, label="Principal components removed", show_value=True)
    k_ui
    return (k_ui,)


@app.cell
def _(expr, family_means, k_ui, n_samples, np, p43, pd, scores, upper):
    _centred = expr - expr.mean(1, keepdims=True); _sv = np.linalg.svd(_centred, compute_uv=False); variance_share = _sv ** 2 / (_sv ** 2).sum(); _half = np.random.default_rng(1).permutation(n_samples); half_a, half_b = _half[: n_samples // 2], _half[n_samples // 2:]
    def repeatability(k): return float(np.corrcoef(p43.correlation_matrix(p43.remove_components(expr[:, half_a], k))[upper], p43.correlation_matrix(p43.remove_components(expr[:, half_b], k))[upper])[0, 1])
    ladder = pd.DataFrame([dict(removed=k, **scores(p43.correlation_matrix(p43.remove_components(expr, k))), repeatability=repeatability(k)) for k in (0, 1, 2, 5, 10, 20)])
    R_k = p43.correlation_matrix(p43.remove_components(expr, k_ui.value)); means_k = family_means(R_k); score_k = scores(R_k)
    return R_k, half_a, half_b, ladder, means_k, variance_share


@app.cell(hide_code=True)
def _(
    expr,
    family_heatmap,
    family_means,
    k_ui,
    ladder,
    means_k,
    means_raw,
    mo,
    p43,
    variance_share,
):
    mo.vstack([mo.hstack([family_heatmap(means_k, f"{k_ui.value} components removed"), mo.vstack([mo.ui.table(ladder.round(2).rename(columns=dict(removed="components removed", overall="AUROC, all pairs", among_known="AUROC, known genes only", repeatability="agreement between halves")), selection=None),
        mo.md(f"The first component alone holds {variance_share[0]:.0%} of the variance and the first three {variance_share[:3].sum():.0%}. 'Agreement between halves' is the correlation between the full set of gene-gene correlations computed in two random halves of the samples.")])], widths=[1, 1.2]),
        mo.md(f"Removing components **sharpens some groups and erases others**. With two removed, the correlation between different machinery groups is gone, while histones, interferon genes, MHC class II and the MCM helicase keep their within-group correlation. "
              f"But the mitochondrial ribosome falls from {means_raw.loc['Mitochondrial ribosome', 'Mitochondrial ribosome']:.2f} to {family_means(p43.correlation_matrix(p43.remove_components(expr, 2))).loc['Mitochondrial ribosome', 'Mitochondrial ribosome']:.2f} within itself: its co-expression *was* the broad axis. "
              f"The overall AUROC drops from {ladder.overall[0]:.2f} to {ladder.overall[2]:.2f}, and the correlations become less repeatable ({ladder.repeatability[0]:.2f} with none removed, {ladder.repeatability[4]:.2f} with ten), because what is left is closer to noise. "
              "Nothing in the expression data says whether the first component is cell growth or RNA quality; both move ribosomal and mitochondrial genes. There is no correct setting, only a choice that should be stated, and conclusions that hold across settings are the ones to trust.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. From correlations to a network

    A hard cut-off (join two genes if r > 0.5) throws away the difference between 0.51 and 0.95 and makes the result hinge on the cut-off. The weighted approach (WGCNA) keeps every pair and raises the correlation to a power β, which pushes weak correlations towards zero smoothly. A gene's **connectivity** is the sum of its weights.

    Direct correlation is noisy for any single pair. **Topological overlap** adds a second line of evidence: two genes overlap strongly if they are connected to each other *and* to the same third genes.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Weights, connectivity and topological overlap", [
        (r"a_{ij} = |r_{ij}|^{\beta}", "Soft threshold. With β = 6, a correlation of 0.9 keeps a weight of 0.53 and one of 0.3 drops to 0.0007."),
        (r"k_i = \sum_{j \ne i} a_{ij}", "Connectivity: how strongly gene i is tied to all others. Genes with large k are called hubs."),
        (r"\ell_{ij} = \sum_{u} a_{iu}\,a_{uj}", "Shared neighbours: large if many genes u are strongly connected to both i and j."),
        (r"\mathrm{TOM}_{ij} = \frac{\ell_{ij} + a_{ij}}{\min(k_i, k_j) + 1 - a_{ij}}", "Topological overlap, between 0 and 1. The denominator is the largest value the numerator could take for the less connected of the two genes."),
        (r"d_{ij} = 1 - \mathrm{TOM}_{ij}", "Used as the distance for clustering genes into modules."),
    ])


@app.cell
def _(mo):
    beta_ui = mo.ui.slider(steps=[1, 2, 4, 6, 8, 12], value=6, label="Power β", show_value=True)
    beta_ui
    return (beta_ui,)


@app.cell
def _(R_k, beta_ui, family, n_genes, np, p43, pd, same_family, symbols, upper):
    adjacency, connectivity = p43.soft_network(np.clip(R_k, 0, None), beta_ui.value); overlap = p43.topological_overlap(adjacency); auroc_direct = p43.auroc(R_k[upper], same_family); auroc_overlap = p43.auroc(overlap[upper], same_family)
    hubs = pd.DataFrame(dict(gene=symbols, group=family, connectivity=connectivity)).sort_values("connectivity", ascending=False).head(10).reset_index(drop=True); top_share = np.sort(connectivity)[::-1][: n_genes // 10].sum() / connectivity.sum()
    return auroc_direct, auroc_overlap, connectivity, hubs, top_share


@app.cell(hide_code=True)
def _(
    C,
    auroc_direct,
    auroc_overlap,
    beta_ui,
    connectivity,
    hubs,
    k_ui,
    mo,
    np,
    plt,
    top_share,
):
    _fig, _ax = plt.subplots(figsize=(5.4, 3.5)); _ax.hist(np.log10(connectivity + 1e-3), bins=40, color=C["blue"]); _ax.set(xlabel="log10 connectivity", ylabel="Genes", title=f"β = {beta_ui.value}, {k_ui.value} components removed")
    mo.hstack([_fig, mo.vstack([mo.ui.table(hubs.assign(connectivity=hubs.connectivity.round(1)), selection=None, page_size=10),
        mo.md(f"Only positive correlations are kept (a 'signed' network). The best-connected tenth of the genes holds {top_share:.0%} of all connectivity, and {int((hubs.group != '').sum())} of the ten most connected genes belong to the known groups. "
              f"Does topological overlap help? Scored against the known groups, direct correlation gives an AUROC of {auroc_direct:.3f} and topological overlap **{auroc_overlap:.3f}**: {'a real gain' if auroc_overlap - auroc_direct > 0.01 else 'about the same' if abs(auroc_overlap - auroc_direct) <= 0.01 else 'a loss'} at these settings, "
              "from borrowing strength across neighbours. A caution about hubs: a gene can have high connectivity because it is central to a process, or because it is highly expressed and so measured with little noise. The network cannot tell these apart.")])], widths=[1, 1.3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Modules

    Cluster the genes on their correlations (average linkage, cut into 25 groups) and see where the known groups land. The module's **eigengene**, the first principal component of its genes, serves as a one-number summary per sample.
    """)


@app.cell
def _(R_k, expr, families, family, half_a, half_b, k_ui, p43, pd):
    from sklearn.metrics import adjusted_rand_score

    module = p43.modules(R_k, 25); module_sizes = pd.Series(module).value_counts(); placement = pd.crosstab(pd.Series(family[family != ""], name="group"), pd.Series(module[family != ""], name="module")); placement = placement.loc[:, placement.sum() >= 4]
    together = pd.Series({f: placement.loc[f].max() / (family == f).sum() for f in families}); home = {f: placement.loc[f].idxmax() for f in families}; shared_home = len(families) - len(set(home.values()))
    stability = adjusted_rand_score(p43.modules(p43.correlation_matrix(p43.remove_components(expr[:, half_a], k_ui.value)), 25), p43.modules(p43.correlation_matrix(p43.remove_components(expr[:, half_b], k_ui.value)), 25))
    eigen = {f: p43.eigengene(p43.remove_components(expr, k_ui.value)[family == f]) for f in families}; eigen_r = pd.DataFrame(eigen).corr()
    return module_sizes, placement, shared_home, stability, together


@app.cell(hide_code=True)
def _(k_ui, mo, module_sizes, placement, shared_home, stability, together):
    mo.vstack([mo.md(f"**{k_ui.value} components removed.** The 25 modules hold between {module_sizes.min()} and {module_sizes.max()} genes. Rows are the known groups, columns the modules that contain at least four of their genes:"),
               mo.ui.table(placement.reset_index(), selection=None, page_size=8),
               mo.md(f"The share of each group that lands in a single module runs from {together.min():.0%} ({together.idxmin()}) to {together.max():.0%} ({together.idxmax()}). {shared_home} of the eight groups share their main module with another group. "
                     f"Move the slider in section 2 between 0 and 2 and watch this table: with nothing removed the machinery groups pile into one large module; with two removed several groups get a module of their own while others scatter.\n\n"
                     f"**Stability.** Building the modules separately in two halves of the samples gives an adjusted Rand index of **{stability:.2f}** (1 is identical, 0 is chance). {'The two sets of modules agree in outline and differ in detail.' if stability >= 0.3 else 'Beyond a few tight groups, the two sets of modules have little in common.'} A module's membership list is an estimate with error, like any other statistic, and it is rarely reported with one.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What a module does and does not show

    - **Co-expression is not regulation.** Two genes can correlate because one controls the other, because a third controls both, or because both respond to how fast the cells grow. The network has no arrows.
    - **In tissues, the main source of co-expression is cell-type composition.** Genes specific to one cell type correlate across samples because the proportion of that cell type varies. Such a module is a marker list for a cell type, and says nothing about regulation inside any cell. (These cell lines avoid the problem; most data do not.)
    - **Guilt by association is weak evidence for a single gene.** A module enriched for ribosomal proteins contains many genes that are not ribosomal. Section 1's yardstick measures the average, not the reliability of one assignment.
    - **Choices pile up.** Which genes, how many components removed, signed or unsigned, the power, the clustering method, the number of modules. Each is defensible and each changes the answer.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("In 445 samples, 16% of all gene pairs have |r| > 0.3, far beyond chance. What follows?",
                ["16% of gene pairs interact", "Statistical significance cannot be used to choose edges; broad shared variation makes nearly everything correlated", "The data are faulty", "A stricter p-value threshold is needed"], 1,
                "A few broad components move thousands of genes together. Which correlations are meaningful has to be judged by other means, such as known complexes."),
        ui.quiz("After removing two principal components, the mitochondrial ribosome's genes no longer correlate with each other. The right reading is that",
                ["they were never co-expressed", "their co-expression lay along the removed components, and whether those were biology or technical variation cannot be decided from these data", "the removal was a mistake", "mitochondrial genes are noisy"], 1,
                "Component removal cannot distinguish a real growth programme from RNA quality. It removes both."),
        ui.quiz("Why can topological overlap rank true partners better than direct correlation?",
                ["It uses a larger power", "It adds evidence from shared neighbours, which averages out the noise in any single pairwise correlation", "It removes batch effects", "It is always between 0 and 1"], 1,
                "Two subunits of a complex correlate with each other and with the complex's other subunits. That shared pattern is more stable than one correlation."),
        ui.quiz("A co-expression module from bulk tissue samples contains mostly genes specific to immune cells. The most likely explanation is",
                ["immune genes regulate each other", "the samples differ in how many immune cells they contain", "a batch effect", "the module is noise"], 1,
                "Varying cell-type proportions create strong co-expression among cell-type markers without any regulatory link inside a cell."),
        mo.md("## Limits"), ui.limitations("43"),
        mo.accordion({"Exercises": mo.md("""
    1. Use Spearman instead of Pearson correlation (rank each gene first). Do the AUROC values change?
    2. Build an unsigned network (|r| instead of clipping negative values). Which groups merge?
    3. Choose the number of removed components that maximises the AUROC among known genes only. Is it the same as for all pairs?
    4. Take the genes in the same module as the histones that are not histones. What do their names suggest?
    5. Repeat the stability check with 100 samples per half instead of 222. How fast does the adjusted Rand index fall?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form43, view43 = panel.editor("P43")
    view43
    return (form43,)


@app.cell(hide_code=True)
def _(form43, panel):
    panel.result("P43", form43)


if __name__ == "__main__":
    app.run()
