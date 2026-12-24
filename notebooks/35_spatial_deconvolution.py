import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="35 Spatial deconvolution")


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
    ui.header("35 · Spatial deconvolution: what is in each spot, and what if the reference is wrong?", 55, [
        "write down the mixture model that links a spatial spot to a single-cell reference",
        "fit it by least squares and by a Poisson model, and measure both where the truth is known",
        "see how accuracy depends on the number of counts per spot",
        "recognise a reference that lacks the cell types of the tissue, from the data alone",
    ], ["slideseq_cerebellum", "hippocampus_reference"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Spatial transcriptomics measures RNA at known positions. The positions are spots or beads, not cells: a bead lies under part of one cell, or under pieces of two or three. **Deconvolution** estimates, for each bead, the mixture of cell types on it, using a single-cell experiment of the same tissue as a reference.

    Two real data sets:

    - **Beads:** a Slide-seq section of mouse brain (Rodriques and colleagues, 2019): beads of 10 µm, each with a position.
    - **Reference:** 15,051 single cells of mouse **hippocampus** with 16 annotated types (Saunders and colleagues, 2018; up to 1,000 cells per type).

    One fact has to be stated at the start, because it shapes the notebook. The file with the beads carries no label of the brain region, and its marker genes show that it is **cerebellum**, not hippocampus. The only small public reference this course could download is of the hippocampus. So section 2 measures the methods on mixtures of real reference cells, where the truth is known, and section 3 runs them on the real beads with a reference from the wrong region, and asks how you would notice. That situation is common in practice and rarely this visible.
    """)


@app.cell
def _(np):
    from seqlab.projects import p35

    sp = p35.load_spatial(); beads, xy, cells, types, genes = sp["beads"], sp["xy"], sp["cells"], sp["types"], sp["genes"]
    type_names = np.unique(types); profiles = p35.type_profiles(cells, types); bead_total = beads.sum(1)
    return (
        bead_total,
        beads,
        cells,
        genes,
        p35,
        profiles,
        sp,
        type_names,
        types,
        xy,
    )


@app.cell(hide_code=True)
def _(bead_total, beads, cells, genes, mo, np, type_names):
    mo.md(f"**{len(beads):,}** beads and **{len(cells):,}** reference cells of {len(type_names)} types. {len(genes):,} genes are used: for each type, the genes that mark it best. "
          f"On these genes the median bead has **{int(np.median(bead_total))}** counts and the median reference cell {int(np.median(cells.sum(1))):,}. A bead holds very little.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The model

    Let $\mu_k$ be the expression profile of cell type $k$: the share of its RNA that each gene takes, from the reference. A bead with $N$ counts and type weights $w$ is modelled as

    $$y_g \sim \text{Poisson}\Big(N \sum_k w_k\,\mu_{kg}\Big),\qquad w_k\ge 0,\quad \sum_k w_k = 1.$$

    Two ways to estimate $w$:

    - **Least squares**: make $y/N$ as close as possible to $\sum_k w_k\mu_k$, with $w \ge 0$. It treats a difference of 0.01 the same for a rare gene and an abundant one.
    - **Maximum likelihood** under the Poisson model. The algorithm is one you have met: each count is assigned to the types in proportion to how well they explain it, and the weights are the totals. It is the expectation-maximisation of notebook 08, with cell types in place of transcripts.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The Poisson fit, one round", [
        (r"\lambda_g = \sum_k w_k\,\mu_{kg}", "What the current weights predict for gene g (as a share of the bead's counts)."),
        (r"r_{kg} = \frac{w_k\,\mu_{kg}}{\lambda_g}", "The share of gene g's counts that type k is responsible for."),
        (r"n_k = \sum_g y_g\,r_{kg}", "Hand out the counts: type k gets this many of the bead's counts."),
        (r"w_k \leftarrow \frac{n_k}{N}", "The new weight is the share of counts handed to type k. Repeat until the weights stop moving."),
        (r"\log L(w) = \sum_g y_g \log\lambda_g + \text{const}", "Each round raises this likelihood. A gene with zero counts constrains w only through the sum to 1; a gene with counts and no type that expresses it has no explanation at all."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Where the truth is known

    Make beads of known content from the reference itself: one cell, or two cells of different types in random proportion, thinned to a chosen number of counts. *The cells are real; the mixing is ours.* The error reported is the share of a bead assigned to the wrong types (0 is perfect; 1 is entirely wrong).
    """)


@app.cell
def _(mo):
    depth_ui = mo.ui.slider(steps=[10, 15, 30, 60, 150, 500], value=60, label="Counts per simulated bead", show_value=True)
    depth_ui
    return (depth_ui,)


@app.cell
def _(cells, depth_ui, np, p35, pd, profiles, types):
    mix_counts, mix_truth = p35.mixtures(cells, types, profiles, 300, depth_ui.value, 1)
    w_poisson = p35.fit_all(mix_counts, profiles); w_nnls = np.array([p35.nnls_weights(y.astype(float), profiles) for y in mix_counts])
    wrong = lambda w: np.abs(w - mix_truth).sum(1) / 2
    depth_rows = []
    for _depth in (10, 15, 30, 60, 150, 500):
        _y, _t = p35.mixtures(cells, types, profiles, 200, _depth, 2); _p = p35.fit_all(_y, profiles); _n = np.array([p35.nnls_weights(v.astype(float), profiles) for v in _y])
        depth_rows.append(dict(depth=_depth, poisson=float(np.abs(_p - _t).sum(1).mean() / 2), least_squares=float(np.abs(_n - _t).sum(1).mean() / 2), top_type_right=float((_p.argmax(1) == _t.argmax(1)).mean())))
    depth_table = pd.DataFrame(depth_rows)
    return depth_table, mix_truth, w_nnls, w_poisson, wrong


@app.cell(hide_code=True)
def _(
    C,
    bead_total,
    depth_table,
    depth_ui,
    mix_truth,
    mo,
    np,
    plt,
    w_nnls,
    w_poisson,
    wrong,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.5)); _pure = (mix_truth > 0).sum(1) == 1
    _ax[0].plot(depth_table.depth, depth_table.poisson, "o-", color=C["blue"], label="Poisson"); _ax[0].plot(depth_table.depth, depth_table.least_squares, "s-", color=C["orange"], label="Least squares"); _ax[0].axvline(depth_ui.value, color="k", ls=":", lw=0.8); _ax[0].axvline(np.median(bead_total), color=C["grey"], ls="--", label="Median real bead")
    _ax[0].set(xscale="log", xlabel="Counts per bead", ylabel="Share of the bead misassigned", ylim=(0, 0.7), title="Accuracy against depth"); _ax[0].legend(fontsize=8)
    _ax[1].hist([wrong(w_poisson)[_pure], wrong(w_poisson)[~_pure]], bins=np.linspace(0, 1, 21), color=[C["blue"], C["sky"]], label=["one cell", "two cells"], stacked=True); _ax[1].set(xlabel="Share misassigned (Poisson fit)", ylabel="Beads", title=f"At {depth_ui.value} counts"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"At **{depth_ui.value}** counts the Poisson fit misassigns **{wrong(w_poisson).mean():.0%}** of a bead on average and least squares **{wrong(w_nnls).mean():.0%}**; the Poisson fit names the main type correctly for {(w_poisson.argmax(1) == mix_truth.argmax(1)).mean():.0%} of beads. "
                           f"At the median depth of the real beads ({int(np.median(bead_total))} counts) expect about {depth_table.poisson[depth_table.depth == 15].iloc[0]:.0%} misassigned.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **The Poisson fit is better at every depth.** Least squares gives the many genes with zero counts the same say as the few with counts, and does not know that a count of 3 is noisier than a count of 30.
    - **Depth sets the limit.** Slide the depth down to that of a real bead: the weights are then rough guesses, and no method rescues them. Spatial methods are judged at the depth of their beads, not of the reference.
    - **More counts do not drive the error to zero.** Cells of one type differ from their type's average profile, and some types resemble each other. That floor comes from biology, not from counting.

    ## 3. The real beads, and a reference from the wrong region

    Fit the beads that have at least 30 counts.
    """)


@app.cell
def _(bead_total, beads, np, p35, pd, profiles, type_names, xy):
    enough = bead_total >= 30; w_beads = p35.fit_all(beads[enough], profiles); xy_fit = xy[enough]; top_type = type_names[w_beads.argmax(1)]
    type_share = pd.Series(top_type).value_counts(normalize=True)
    coherence = pd.DataFrame([dict(cell_type=t, share_of_all_RNA=float(w_beads[:, k].mean()), neighbour_correlation=p35.neighbour_correlation(xy_fit, w_beads[:, k]), shuffled=p35.neighbour_correlation(xy_fit, np.random.default_rng(k).permutation(w_beads[:, k])))
                              for k, t in enumerate(type_names)]).sort_values("neighbour_correlation", ascending=False).reset_index(drop=True)
    return coherence, enough, type_share, w_beads, xy_fit


@app.cell
def _(mo, type_names):
    map_ui = mo.ui.dropdown(list(type_names), value="Oligodendrocyte", label="Cell type of the reference")
    map_ui
    return (map_ui,)


@app.cell(hide_code=True)
def _(
    C,
    coherence,
    enough,
    map_ui,
    mo,
    plt,
    type_names,
    type_share,
    w_beads,
    xy,
    xy_fit,
):
    _k = list(type_names).index(map_ui.value); _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 5)); _ax[0].scatter(xy[:, 0], xy[:, 1], s=0.3, color=C["light"]); _sc = _ax[0].scatter(xy_fit[:, 0], xy_fit[:, 1], s=2, c=w_beads[:, _k], cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(_sc, ax=_ax[0], label="Estimated weight", shrink=0.7); _ax[0].set(title=f"{map_ui.value}: weight on each bead (grey: beads with too few counts)", xlabel="µm", ylabel="µm"); _ax[0].set_aspect("equal")
    _ax[1].barh(type_share.index[::-1], type_share.values[::-1], color=[C["orange"] if t == map_ui.value else C["blue"] for t in type_share.index[::-1]]); _ax[1].set(xlabel="Share of beads with this as the main type", title="What the fit says the tissue is made of")
    _row = coherence[coherence.cell_type == map_ui.value].iloc[0]
    mo.vstack([_fig, mo.md(f"**{enough.sum():,}** beads fitted. **{map_ui.value}**: neighbouring beads' weights correlate with r = **{_row.neighbour_correlation:.2f}** (shuffled positions: {_row.shuffled:.2f}).")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Start with **oligodendrocytes**, the cells that make myelin. Their weight is high along the branching core of the tissue: the white matter, where the fibres run. Oligodendrocytes are much the same cells in every brain region, so a hippocampal reference describes them well, and the map is believable.

    Now look at the bar chart. According to the fit, the commonest cell in this tissue is a hippocampal **interneuron**, and there are CA1 and CA3 cells and dentate granule cells in it. None of that can be true: the folded outline is that of the cerebellum, whose neurons (granule cells, Purkinje cells) are not in the reference at all. The model has no way to say "none of these". It hands every bead's counts to the least bad types on offer, and returns weights that sum to 1 with no sign of trouble.

    **How would you notice without knowing the anatomy?** Ask what the beads contain that no reference type can explain.
    """)


@app.cell
def _(np, pd, sp):
    unexplained = pd.DataFrame(dict(gene=sp["all_genes"], on_beads_per_10k=sp["bead_level"].round(1), highest_reference_type_per_10k=sp["reference_level"].round(1)))
    unexplained["log2_excess"] = np.log2((unexplained.on_beads_per_10k + 0.5) / (unexplained.highest_reference_type_per_10k + 0.5)).round(1)
    technical = unexplained.gene.str.startswith(("mt-", "Rn18", "Mir", "Gm", "Rpl", "Rps")) | unexplained.gene.isin(["Xist", "Malat1"])
    unexplained = unexplained[~technical & (unexplained.on_beads_per_10k >= 2)].sort_values("log2_excess", ascending=False).head(15).reset_index(drop=True)
    cerebellar = ["Pcp2", "Car8", "Ppp1r17", "Cbln1", "Cbln3", "Gabra6", "Gng13", "Pvalb", "Calb1", "Pcp4"]
    return cerebellar, unexplained


@app.cell(hide_code=True)
def _(cerebellar, mo, unexplained):
    mo.vstack([mo.ui.table(unexplained, selection=None, page_size=15),
               mo.md(f"The 15 genes most over-represented on the beads compared with the best reference type (mitochondrial, ribosomal and unnamed genes left out, and *Xist*, which only says the animals differed in sex). "
                     f"**{unexplained.gene.isin(cerebellar).sum()}** of them are textbook markers of cerebellar Purkinje or granule cells ({', '.join(g for g in unexplained.gene if g in cerebellar)}). "
                     "The beads are full of RNA from cells the reference does not contain. *Ttr*, if it is in the list, makes the same point on a small scale: it marks the choroid plexus, a type that was dropped from the reference when it was prepared for this notebook because it had only 44 cells.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That is the check to run on any deconvolution: list the abundant genes that the fitted mixture cannot produce. A handful of platform artefacts is normal; a coherent set of markers of a known cell type means a type is missing from the reference, and the weights of whatever absorbed it are wrong.
    """)


@app.cell(hide_code=True)
def _(coherence, mo):
    mo.vstack([mo.md("**Which maps hang together?** A real cell type forms regions; a type that is merely soaking up unexplained counts may too, so this number says a map is structured, not that it is right."), mo.ui.table(coherence.round(3), selection=None, page_size=16)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two more differences between a reference and a spatial experiment matter even when the region is right, and neither is corrected here:

    - **Platform effects.** The two technologies capture genes with different efficiencies. Published methods estimate a factor per gene before fitting.
    - **Cell size.** Weights are shares of *RNA*. A large neuron and a small glial cell on one bead do not contribute equally, so RNA shares are not cell counts.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A bead has 20 counts. Its estimated weights are 0.6 astrocyte, 0.4 oligodendrocyte. How should that be read?",
                ["As exact", "As a rough indication: at this depth a large part of a bead is typically misassigned", "As two cells", "As an error"], 1,
                "Section 2 measures the error at each depth on beads of known content."),
        ui.quiz("Why does the Poisson fit beat least squares on sparse beads?",
                ["It uses more genes", "It weighs each gene by how informative its count is, and zero counts are not treated as precise measurements", "It is faster", "It ignores the reference"], 1,
                "Least squares gives equal say to every gene's difference, whatever its expected size."),
        ui.quiz("The reference lacks a cell type that is common in the tissue. What does the deconvolution return for beads of that type?",
                ["Weights of zero", "An error message", "Confident-looking weights for other types that sum to 1", "Missing values"], 2,
                "The model can only choose among the types it is given. Here it calls cerebellar neurons hippocampal interneurons."),
        ui.quiz("Which check would reveal a missing cell type?",
                ["The weights sum to 1", "The maps look smooth", "Abundant genes on the spots that no reference type expresses, forming a recognisable marker set", "The number of beads"], 2,
                "Smooth maps and proper weights are produced either way."),
        mo.md("## Limits"), ui.limitations("35"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Add the unexplained cerebellar genes to the gene set and fit again. Do the weights change? Why does adding genes that no type expresses not repair the fit?
    2. Build a seventeenth "type" whose profile is the average of the beads with the highest *Pcp2* counts, and refit. Where does it land, and what happens to the interneuron weights?
    3. Estimate a platform factor per gene: fit the sum of all beads, then divide the observed gene shares by the fitted ones. How large are the factors? Refit with profiles multiplied by them.
    4. In section 2, make mixtures of two *similar* types only (CA1 and CA3). How does the error compare with mixtures of dissimilar types?
    5. Pool each bead with its six neighbours before fitting. What is gained in depth and lost in resolution?
    6. **Real tools:** RCTD (spacexr), cell2location, Stereoscope, DestVI, SPOTlight, Tangram, CARD; for imaging-based data, cell segmentation (Cellpose, Baysor) replaces deconvolution.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form35, view35 = panel.editor("P35")
    view35
    return (form35,)


@app.cell(hide_code=True)
def _(form35, panel):
    panel.result("P35", form35)


if __name__ == "__main__":
    app.run()
