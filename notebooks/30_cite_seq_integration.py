import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="33 CITE-seq and the integration of batches",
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
    return C, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("33 · Proteins and RNA in the same cells, and making two runs comparable", 70, [
        "say what an antibody tag count measures and normalise it",
        "compare a protein with its own messenger RNA cell by cell, and explain the difference",
        "name cell types from surface proteins, as a flow cytometer would",
        "measure a batch effect, and judge a correction by two numbers that pull in opposite directions",
        "correct one run onto another with mutual nearest neighbours, and see where simpler corrections go wrong",
    ], ["cite_pbmc5k", "cite_pbmc10k"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **CITE-seq** adds antibodies to a single-cell RNA experiment. Each antibody carries a short DNA tag; tags are captured and counted with the cell's RNA. One library then gives, for every cell, the RNA of thousands of genes and the amount of a few dozen **surface proteins**.

    That matters for two reasons. Proteins are what immunologists have defined cell types by for decades. And they give this notebook something rare: **labels that do not come from the RNA**, with which a correction of the RNA can be judged.

    The data are two public 10x Genomics runs of blood cells from healthy donors, one of about 5,000 and one of about 10,000 cells, with 14 antibodies in common. They differ in donor, in day and in run: a real batch effect. Everything in this notebook is measured; nothing is simulated.
    """)


@app.cell
def _(np):
    from seqlab.projects import p30

    cite = p30.load_cite(); rna, genes, protein, proteins, batch = cite["rna"], list(cite["genes"]), cite["protein"], list(cite["proteins"]), cite["batch"]
    adt = p30.clr(protein); cell_type = p30.gate(adt, proteins, batch); run_name = np.array(["5k run", "10k run"])
    log_rna = np.log1p(rna / cite["total"][:, None] * 1e4)
    return (
        adt,
        batch,
        cell_type,
        cite,
        genes,
        p30,
        protein,
        proteins,
        rna,
        run_name,
    )


@app.cell(hide_code=True)
def _(batch, cite, genes, mo, np, protein, proteins):
    mo.md(f"**{(batch == 0).sum():,}** cells in the 5k run and **{(batch == 1).sum():,}** in the 10k run; {len(genes):,} genes kept (the most variable ones and a few markers); {len(proteins)} proteins: {', '.join(proteins)}. "
          f"The median cell has {int(np.median(cite['total'])):,} RNA counts and {int(np.median(protein.sum(1))):,} antibody tag counts.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A protein and its own RNA

    Take a protein and the gene that encodes it, in the same cells.
    """)


@app.cell
def _(genes, mo, p30, proteins):
    pair_ui = mo.ui.dropdown({f"{p} protein and {g} RNA": p for p, g in p30.RNA_OF.items() if p in proteins and g in genes}, value="CD4 protein and CD4 RNA", label="Pair")
    pair_ui
    return (pair_ui,)


@app.cell(hide_code=True)
def _(C, adt, genes, mo, np, p30, pair_ui, plt, protein, proteins, rna, stats):
    _p = pair_ui.value; _g = p30.RNA_OF[_p]; _pc = protein[:, proteins.index(_p)]; _rc = rna[:, genes.index(_g)]; _on = adt[:, proteins.index(_p)] > p30.otsu(adt[:, proteins.index(_p)])
    _fig, _ax = plt.subplots(1, 3, figsize=(12.5, 3.4)); _r = np.random.default_rng(0)
    _ax[0].scatter(_rc + _r.uniform(-0.3, 0.3, len(_rc)), np.log10(_pc + 1), s=2, alpha=0.3, color=C["blue"]); _ax[0].set(xlabel=f"{_g} RNA count (jittered)", ylabel=f"{_p} tag count (log10, +1)", xlim=(-0.6, np.percentile(_rc, 99.5) + 1.5), title="Cell by cell")
    _ax[1].hist(np.log10(_pc + 1), bins=60, color=C["sky"]); _ax[1].set(xlabel=f"{_p} tag count (log10, +1)", ylabel="Cells", title="Protein: two groups, neither at zero")
    _ax[2].bar(["protein high", "protein low"], [(_rc[_on] > 0).mean(), (_rc[~_on] > 0).mean()], color=[C["blue"], C["grey"]]); _ax[2].set(ylabel=f"Share of cells with any {_g} RNA", ylim=(0, 1), title="RNA detected at all")
    plt.tight_layout()
    mo.vstack([_fig, mo.md(f"**{_p}:** {_on.mean():.0%} of cells are in the high group. Of those, only **{(_rc[_on] > 0).mean():.0%}** have even one {_g} RNA count; the median tag count among them is {int(np.median(_pc[_on])):,}. "
                           f"Cells in the low group still have a median of {int(np.median(_pc[~_on]))} tags. The rank correlation between RNA and protein over all cells is {stats.spearmanr(_rc, _pc).statistic:.2f}.")])


@app.cell
def _(adt, genes, np, p30, pd, protein, proteins, rna):
    pair_rows = []
    for _p, _g in p30.RNA_OF.items():
        if _p in proteins and _g in genes:
            _a = adt[:, proteins.index(_p)]; _on = _a > p30.otsu(_a); _r = rna[:, genes.index(_g)]
            pair_rows.append(dict(protein=_p, gene=_g, cells_with_protein=f"{_on.mean():.0%}", of_those_with_any_RNA=round(float((_r[_on] > 0).mean()), 2), median_tags_with=int(np.median(protein[_on, proteins.index(_p)])), median_tags_without=int(np.median(protein[~_on, proteins.index(_p)]))))
    pair_table = pd.DataFrame(pair_rows).sort_values("of_those_with_any_RNA").reset_index(drop=True)
    return (pair_table,)


@app.cell(hide_code=True)
def _(mo, pair_table):
    mo.vstack([mo.ui.table(pair_table, selection=None, page_size=15),
               mo.md(f"All {len(pair_table)} pairs. In **{(pair_table.of_those_with_any_RNA < 0.5).sum()}** of them, fewer than half of the cells that carry the protein show a single count of its RNA; for the most abundant messages ({', '.join(pair_table.gene[pair_table.of_those_with_any_RNA > 0.9])}) nearly all do. "
                     f"In every pair the cells *without* the protein still have tags: the median is between {pair_table.median_tags_without.min()} and {pair_table.median_tags_without.max()}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two things are in the figure and the table.

    - **The RNA is often zero in cells that plainly carry the protein**, and how often depends on how abundant the message is. A cell holds a handful of copies of a messenger such as *CD4* or *NCAM1*, the library captures a fraction of them, and a surface protein made last week is still on the membrane. The protein count is hundreds to thousands. For naming a cell, one antibody is often worth more than its gene.
    - **The low group is not at zero.** Antibodies stick weakly to everything and float free in the droplet, so every cell has a background. A tag count has to be read against that background, never against zero.

    **Normalising tags.** Tag counts are not sampled from thousands of features, so the library-size logic of RNA does not carry over. The usual transform is the **centred log-ratio**: take logs, and subtract each cell's own average over the proteins. It removes the cell's overall tag yield and leaves the protein's share.

    $$\text{clr}(x_j) = \log(x_j + 1) - \frac{1}{m}\sum_{k=1}^{m}\log(x_k + 1)$$

    With 14 proteins that average is itself made of a few abundant ones, so the transform is cruder than it looks: a cell with a great deal of one protein gets all its other proteins pushed down.

    ## 2. Cell types by gating

    A flow cytometer names cells by thresholds on proteins: T cells have CD3, helper T cells CD3 and CD4, B cells CD19, classical monocytes CD14. Do the same here, with a threshold per protein and per run placed between its two groups (Otsu's method, as in notebook 28).
    """)


@app.cell
def _(mo, proteins):
    gate_ui = mo.ui.dictionary({"x": mo.ui.dropdown(proteins, value="CD4", label="Horizontal"), "y": mo.ui.dropdown(proteins, value="CD8a", label="Vertical"), "run": mo.ui.dropdown({"5k run": 0, "10k run": 1}, value="5k run", label="Run")})
    mo.hstack(list(gate_ui.values()), justify="start", gap=2)
    return (gate_ui,)


@app.cell(hide_code=True)
def _(C, adt, batch, cell_type, gate_ui, p30, pd, plt, proteins, run_name, ui):
    _b = batch == gate_ui.value["run"]; _x, _y = adt[_b, proteins.index(gate_ui.value["x"])], adt[_b, proteins.index(gate_ui.value["y"])]; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 4)); type_names = ["CD4 T", "CD8 T", "B", "CD14 monocyte", "NK or CD16 monocyte", "other"]
    for _k, _t in enumerate(type_names): _m = cell_type[_b] == _t; _ax[0].scatter(_x[_m], _y[_m], s=3, alpha=0.5, color=C["light"] if _t == "other" else ui.CYCLE[_k % len(ui.CYCLE)], label=f"{_t} ({_m.sum():,})")
    _ax[0].axvline(p30.otsu(_x), color="k", ls=":", lw=0.8); _ax[0].axhline(p30.otsu(_y), color="k", ls=":", lw=0.8); _ax[0].set(xlabel=f"{gate_ui.value['x']} (centred log-ratio)", ylabel=f"{gate_ui.value['y']} (centred log-ratio)", title="Dotted: the thresholds"); _ax[0].legend(fontsize=7, markerscale=3)
    shares = pd.DataFrame({run_name[b]: pd.Series(cell_type[batch == b]).value_counts(normalize=True) for b in (0, 1)}).reindex(type_names)
    shares.plot.bar(ax=_ax[1], color=[C["blue"], C["orange"]]); _ax[1].set(ylabel="Share of the run's cells", title="Composition of the two runs"); _ax[1].tick_params(axis="x", rotation=30); plt.tight_layout(); _fig
    return shares, type_names


@app.cell(hide_code=True)
def _(cell_type, mo, shares):
    mo.md(f"**{(cell_type != 'other').mean():.0%}** of cells fall in one of five gates. The rest are left as 'other': double positives (often two cells in one droplet), cells between the groups, and types these antibodies do not define. "
          f"The two donors differ: CD8 T cells are {shares.loc['CD8 T', '5k run']:.0%} of the 5k run and {shares.loc['CD8 T', '10k run']:.0%} of the 10k run. A correct integration must not erase that.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The gates are crude on purpose. They use five thresholds and no RNA at all, which is what makes them useful as a referee in the next section.

    ## 3. Two runs, one embedding

    Put the RNA of both runs through the usual steps (normalise, log, scale, principal components) as if they were one experiment.
    """)


@app.cell
def _(batch, cell_type, p30, pd, rna):
    E_raw = p30.embed(rna); E_centred = p30.embed(rna, batch=batch)
    E_mnn = E_raw.copy(); E_mnn[batch == 1] = p30.mnn_correct(E_raw[batch == 0], E_raw[batch == 1], 20)
    n_pairs = len(p30.mutual_neighbours(E_raw[batch == 0], E_raw[batch == 1], 20))
    embeddings = {"No correction": E_raw, "Centre and scale each run": E_centred, "Mutual nearest neighbours": E_mnn}
    quality = pd.DataFrame([dict(method=k, mixing=p30.mixing(v, batch), purity=p30.purity(v, cell_type)) for k, v in embeddings.items()]).set_index("method")
    return embeddings, n_pairs, quality


@app.cell
def _(embeddings, mo):
    view_ui = mo.ui.dropdown(list(embeddings), value="No correction", label="Embedding")
    view_ui
    return (view_ui,)


@app.cell(hide_code=True)
def _(
    C,
    batch,
    cell_type,
    embeddings,
    np,
    plt,
    quality,
    type_names,
    ui,
    view_ui,
):
    _E = embeddings[view_ui.value]; _c = _E - _E.mean(0); _v = np.linalg.svd(_c[::5], full_matrices=False)[2][:2]; _xy = _c @ _v.T; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 4.2)); _o = np.random.default_rng(0).permutation(len(_xy))
    _ax[0].scatter(_xy[_o, 0], _xy[_o, 1], s=2, alpha=0.4, c=np.where(batch[_o] == 0, C["blue"], C["orange"])); _ax[0].set(title=f"By run (blue 5k, orange 10k): mixing {quality.loc[view_ui.value, 'mixing']:.2f}", xlabel="Direction 1", ylabel="Direction 2")
    for _k, _t in enumerate(type_names): _m = cell_type == _t; _ax[1].scatter(_xy[_m, 0], _xy[_m, 1], s=2, alpha=0.4, color=C["light"] if _t == "other" else ui.CYCLE[_k % len(ui.CYCLE)], label=_t)
    _ax[1].set(title=f"By protein gate: purity {quality.loc[view_ui.value, 'purity']:.2f}", xlabel="Direction 1"); _ax[1].legend(fontsize=7, markerscale=4); plt.tight_layout(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The picture shows two of twenty dimensions, so trust the two numbers more than the picture. Both are computed from each cell's 30 nearest neighbours in all twenty dimensions:

    - **Mixing**: the share of a cell's neighbours that come from the *other* run, divided by the share expected if run made no difference. 1 is perfect mixing, 0 is complete separation.
    - **Purity**: the share of a gated cell's neighbours that have the *same* protein gate.

    A correction should raise the first without lowering the second. Either number alone is easy to win: shuffle the cells and mixing is perfect; do nothing and purity is untouched.
    """)


@app.cell(hide_code=True)
def _(mo, n_pairs, quality):
    mo.vstack([mo.ui.table(quality.round(3).reset_index(), selection=None),
               mo.md(f"**Uncorrected**, the runs barely touch: mixing is {quality.mixing.iloc[0]:.2f}. A cell's neighbours are of its own type *and* its own run, so cells would cluster by run within each type. "
                     f"Centring and scaling every gene within each run brings mixing to {quality.mixing.iloc[1]:.2f}; mutual nearest neighbours ({n_pairs:,} pairs) to {quality.mixing.iloc[2]:.2f}, with purity at {quality.purity.iloc[2]:.2f} against {quality.purity.iloc[0]:.2f} before. "
                     "Mixing does not reach 1, and should not: the donors have different proportions of cell types, and some real differences between two people remain.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How mutual nearest neighbours works** (Haghverdi and colleagues, 2018). A pair of cells, one from each run, are *mutual* nearest neighbours if each is among the other's k nearest cells in the other run. Such a pair is probably the same kind of cell seen twice, so the vector between them is an estimate of the batch effect at that place.

    The method rests on one assumption: **the batch effect points in a direction along which the cells of one type do not vary much.** Then a cell's partners in the other run sit across the gap, and the vector between them measures the gap. A shift *within* the spread of a cell type goes unseen, because each cell finds partners all around it and their vectors cancel. The tests of this repository check both cases.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From pairs to a correction", [
        (r"(i,j)\ \text{is a pair if}\ \ j\in N_k^{B}(a_i)\ \text{and}\ i\in N_k^{A}(b_j)", "Mutual: each is among the other's k nearest in the other run. A cell type present in one run only finds no partners, because nothing in the other run points back."),
        (r"v_j=\frac{1}{|P_j|}\sum_{i\in P_j}(a_i-b_j)", "For every paired cell of run B: the average vector to its partners in A. This is the batch effect measured at that cell."),
        (r"w_{cj}=\exp\!\left(-\frac{\lVert b_c-b_j\rVert^2}{2\sigma^2}\right)", "Every cell c of run B listens to the paired cells near it. σ sets how local the correction is."),
        (r"b_c' = b_c+\frac{\sum_j w_{cj}\,v_j}{\sum_j w_{cj}}", "Move each cell by the weighted average of the vectors around it. The correction can differ between cell types, which a single shift per gene cannot."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Where the simple correction goes wrong.** Centring each gene within each run assumes that the two runs contain the same cells in the same proportions. Then any difference in a gene's mean is technical. Test that assumption by breaking it: take cell types away from the 5k run and correct again. *The cells are real; only the composition of one run is changed.*
    """)


@app.cell
def _(mo, type_names):
    drop_ui = mo.ui.multiselect(type_names[:5], value=["CD14 monocyte", "B"], label="Remove from the 5k run (up to three)", max_selections=3)
    drop_ui
    return (drop_ui,)


@app.cell
def _(batch, cell_type, drop_ui, np, p30, pd, rna):
    from sklearn.neighbors import NearestNeighbors
    keep = ~((batch == 0) & np.isin(cell_type, drop_ui.value)); rna_k, batch_k, type_k = rna[keep], batch[keep], cell_type[keep]
    Ek_raw = p30.embed(rna_k); Ek_centred = p30.embed(rna_k, batch=batch_k); Ek_mnn = Ek_raw.copy(); Ek_mnn[batch_k == 1] = p30.mnn_correct(Ek_raw[batch_k == 0], Ek_raw[batch_k == 1], 20)
    orphan = (batch_k == 1) & np.isin(type_k, drop_ui.value)                         # cells of the 10k run whose type no longer exists in the 5k run
    def neighbours_from_other_run(E):
        """For every cell: the share of its 30 neighbours from the other run, divided by the share expected under perfect mixing."""
        idx = NearestNeighbors(n_neighbors=31).fit(E).kneighbors(E)[1][:, 1:]; other = (batch_k[idx] != batch_k[:, None]).mean(1)
        return other / (np.array([(batch_k != b).sum() for b in batch_k]) / (len(batch_k) - 1)), other
    broken = []
    for _name, _E in {"No correction": Ek_raw, "Centre and scale each run": Ek_centred, "Mutual nearest neighbours": Ek_mnn}.items():
        _ratio, _share = neighbours_from_other_run(_E)
        broken.append(dict(method=_name, mixing_of_shared_types=float(_ratio[~orphan].mean()), purity=p30.purity(_E, type_k), wrong_neighbours_of_orphans=float(_share[orphan].mean()) if orphan.any() else float("nan")))
    broken = pd.DataFrame(broken).set_index("method")
    return broken, orphan


@app.cell(hide_code=True)
def _(broken, mo, orphan, quality):
    mo.vstack([mo.ui.table(broken.round(3).reset_index(), selection=None),
               mo.md((f"{orphan.sum():,} cells of the 10k run now have no counterpart in the 5k run. " if orphan.any() else "Nothing removed: both runs hold all five types. ") +
                     f"**Mixing of the shared types** (cells whose type is in both runs): centring reaches **{broken.mixing_of_shared_types.iloc[1]:.2f}**, against {quality.mixing.iloc[1]:.2f} when both runs were complete; "
                     f"mutual nearest neighbours reaches **{broken.mixing_of_shared_types.iloc[2]:.2f}**, against {quality.mixing.iloc[2]:.2f}. " +
                     (f"**Wrong neighbours of the orphaned cells** (the share of their neighbours from the 5k run, all of them cells of another type): {broken.wrong_neighbours_of_orphans.iloc[1]:.1%} after centring, {broken.wrong_neighbours_of_orphans.iloc[2]:.1%} after mutual nearest neighbours." if orphan.any() else ""))])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table for the default (monocytes and B cells removed from the 5k run), then try other removals.

    - **Centring stops working.** With different cells in the two runs, a gene's mean differs between runs for a biological reason: monocyte genes are high on average in one run and low in the other. Subtracting each run's mean then shifts the *shared* cell types apart instead of together.
    - **Mutual nearest neighbours still aligns the shared types**, because it measures the batch effect locally, between cells that found each other, and orphaned cells find few partners.
    - **Neither is free of side effects.** Look at the wrong neighbours of the orphaned cells under each method. A small share of them is drawn towards cells of another type, and which method does that more is read from the table, not assumed.

    In practice you rarely have protein gates to referee with. Then the same two questions are asked with weaker tools: marker genes that should stay together, and cell types that are known to be in one sample only and should stay apart.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A helper T cell has 900 CD4 antibody tags and no CD4 RNA count. The most likely explanation is",
                ["The antibody is unspecific", "The gene is transcribed at a few copies per cell and none was captured, while the protein persists on the surface", "The cell is not a T cell", "A doublet"], 1,
                "For CD4, fewer than half of the protein-positive cells show any count of the RNA: see the table in section 1."),
        ui.quiz("Why is a tag count of 15 not evidence that a cell carries the protein?",
                ["Because 15 is an odd number", "Every cell has a background of unbound and weakly bound antibody; counts are read against that, not against zero", "Because tags are not sequenced", "Because of PCR duplicates only"], 1,
                "The low group of every protein sits well above zero."),
        ui.quiz("After a correction, cells from two runs are perfectly mixed. What else must you check?",
                ["Nothing", "That cells of different types have not been merged: mixing alone is maximised by shuffling", "That the number of genes is unchanged", "That the first principal component is larger"], 1,
                "Mixing and purity pull in opposite directions; report both."),
        ui.quiz("Two runs hold different mixtures of cell types. Each gene is centred within each run. What happens to the cell types that both runs share?",
                ["They align perfectly", "They are shifted apart, because each run's mean now reflects its composition, not only the batch", "Nothing: centring cannot move cells", "They are deleted"], 1,
                "The table in section 3 shows the mixing of shared types falling when cell types are removed from one run."),
        mo.md("## Limits"), ui.limitations("30"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Replace the per-cell centred log-ratio by the other common choice: centre each protein across cells. Do the gates change? Which is more sensitive to a run with few antibodies?
    2. Cluster the RNA (k-means on the corrected embedding, as in project A08) and compare the clusters with the protein gates. Which gate does RNA split, and which two gates does it merge?
    3. Among CD4 T cells, CD45RA and CD45RO separate naive from memory cells. Find the genes whose RNA differs most between the two groups.
    4. Apply `mnn_correct` twice, or with k = 5 and k = 100. How do mixing and purity move? What does a very large k assume?
    5. Swap the roles: correct the 5k run onto the 10k run. Is the result the same? Which run should be the reference when one is larger?
    6. **Real tools:** Seurat (weighted nearest neighbours, anchors), totalVI and scVI, Harmony, fastMNN (batchelor), Scanorama, BBKNN; dsb for tag background with empty droplets; scIB for benchmarking integrations.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form30, view30 = panel.editor("P30")
    view30
    return (form30,)


@app.cell(hide_code=True)
def _(form30, panel):
    panel.result("P30", form30)


if __name__ == "__main__":
    app.run()
