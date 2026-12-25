import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="38 Cell-cell communication")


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
    ui.header("38 · Cell-cell communication: ligand-receptor scores, and what their p-values mean", 50, [
        "score a ligand-receptor pair between two cell types and test it by shuffling cell labels",
        "say exactly which hypothesis that test rejects, using random gene pairs as a control",
        "measure how well the calls repeat in a second donor",
        "compare a receptor's RNA with its measured surface protein",
    ], ["cite_pbmc10k", "cite_pbmc5k", "cpdb_interactions", "cpdb_genes", "cpdb_complexes"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cells signal to each other with ligands that bind receptors on other cells. Single-cell RNA data show which cell types make the RNA for which ligand and which receptor, so it is tempting to read a map of communication from them. Tools such as CellPhoneDB, CellChat and NicheNet do this, and their output (a grid of dots, or a web of arrows between cell types) is in a large share of single-cell papers.

    Notebook 18 sketched the idea on simulated cells. This notebook runs the standard method on real data and then asks what its result is evidence of.

    - **Cells:** the two blood runs of notebook 30 (different donors), with antibody tags. Cell types are set from the surface proteins, so the labels do not depend on the RNA being analysed.
    - **Pairs:** the curated ligand-receptor table of CellPhoneDB, version 5.
    """)


@app.cell
def _(pd):
    from seqlab.projects import p33

    pairs_all = p33.load_pairs(); run_a = p33.load_run("cite_pbmc10k", pairs_all); pairs, lig, rec = p33.members(pairs_all, run_a["genes"]); types = run_a["types"]
    n_complex = int((pairs_all.ligand.map(len) > 1).sum() + (pairs_all.receptor.map(len) > 1).sum()); type_sizes = pd.Series(run_a["labels"]).value_counts()
    return lig, p33, pairs, pairs_all, rec, run_a, type_sizes, types


@app.cell(hide_code=True)
def _(mo, pairs, pairs_all, run_a, type_sizes, types):
    mo.md(f"The table holds **{len(pairs_all):,}** ligand-receptor pairs; in {int(((pairs_all.ligand.map(len) > 1) | (pairs_all.receptor.map(len) > 1)).sum()):,} of them one side is a complex of several proteins. "
          f"For **{len(pairs)}** pairs every gene was measured in this run. The rest involve genes with no reads in blood (the largest classes of the table are glutamate, WNT and GABA signalling). "
          f"The run has {len(run_a['labels']):,} gated cells in {len(types)} types: {', '.join(f'{t} ({type_sizes[t]:,})' for t in types)}.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The score and the test

    For a ligand L, a receptor R, a sending type A and a receiving type B, the CellPhoneDB score is the mean of two averages: the expression of L over the cells of A, and of R over the cells of B. A complex counts as its least expressed subunit, since it cannot form without all of them.

    Is a score large? The method compares it with scores obtained after **shuffling the type labels over the cells**, and calls the pair significant if few shuffles reach it. Pairs whose genes are detected in fewer than 10% of the cells of a type are dropped.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From counts to a p-value", [
        (r"m_{g,A} = \frac{1}{|A|}\sum_{c\in A} x_{c,g}", "Mean log-normalised expression of gene g over the cells of type A."),
        (r"\ell_{A} = \min_{g\in L} m_{g,A},\qquad r_{B} = \min_{g\in R} m_{g,B}", "A ligand or receptor made of several subunits is as abundant as its scarcest part."),
        (r"s_{L,R}(A\to B) = \tfrac12\,(\ell_A + r_B)", "The score: ligand in the sender, receptor in the receiver."),
        (r"s^{(k)} = s \text{ after permuting the labels of the cells},\quad k = 1,\dots,K", "Every shuffle keeps the size of each type and destroys its identity."),
        (r"p = \frac{1 + \#\{k : s^{(k)} \ge s\}}{1 + K}", "The share of shuffles that do as well. Note what was shuffled: cell labels, not gene pairs."),
    ])


@app.cell
def _(lig, mo, np, p33, rec, run_a, types):
    S_a, p_a = p33.shuffle_test(run_a["E"], run_a["labels"], types, lig, rec, 200, np.random.default_rng(0)); shown_a = p33.expressed(run_a["E"], run_a["labels"], types, lig, rec); call_a = (p_a < 0.05) & shown_a
    sender_ui = mo.ui.dropdown(list(types), value="CD14 monocyte", label="Sender"); receiver_ui = mo.ui.dropdown(list(types), value="CD4 T", label="Receiver")
    mo.hstack([sender_ui, receiver_ui], justify="start", gap=2)
    return S_a, call_a, p_a, receiver_ui, sender_ui, shown_a


@app.cell(hide_code=True)
def _(S_a, call_a, mo, p_a, pairs, plt, receiver_ui, sender_ui, types):
    _i, _j = list(types).index(sender_ui.value), list(types).index(receiver_ui.value); _t = pairs.assign(score=S_a[:, _i, _j].round(2), p=p_a[:, _i, _j].round(3))[call_a[:, _i, _j]].sort_values("score", ascending=False)
    _fig, _ax = plt.subplots(figsize=(4.6, 3.6)); _n = call_a.sum(0); _im = _ax.imshow(_n, cmap="viridis"); _ax.set_xticks(range(len(types)), types, rotation=40, ha="right", fontsize=8); _ax.set_yticks(range(len(types)), types, fontsize=8)
    for _a in range(len(types)):
        for _b in range(len(types)): _ax.text(_b, _a, int(_n[_a, _b]), ha="center", va="center", color="w" if _n[_a, _b] < _n.max() * 0.6 else "k", fontsize=8)
    _ax.set(xlabel="Receiver", ylabel="Sender", title="Significant pairs"); _fig.colorbar(_im, ax=_ax, shrink=0.8)
    mo.hstack([_fig, mo.vstack([mo.md(f"**{sender_ui.value} → {receiver_ui.value}: {len(_t)} significant pairs**"), mo.ui.table(_t[["interaction", "classification", "score", "p"]].fillna("").head(12).reset_index(drop=True), selection=None, page_size=12)])], widths=[1, 1.4])


@app.cell(hide_code=True)
def _(S_a, call_a, mo, pairs, shown_a, types):
    mo.md(f"Of {S_a.size:,} tests ({len(pairs)} pairs × {len(types)} senders × {len(types)} receivers), {int(shown_a.sum()):,} pass the detection filter and **{int(call_a.sum())}** are called significant: {call_a.sum() / shown_a.sum():.0%} of those tested. "
          "This grid is the figure that papers show. The lists contain sensible entries: monocytes → CD4 T cells includes CD86 with CD28, the textbook co-stimulation signal. The next three sections ask how much weight such lists can carry.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What does the test reject?

    The shuffle moves labels between cells. Its null hypothesis is therefore: *the expression of these two genes has nothing to do with cell type*. A small p-value rejects that, and says that the ligand gene is enriched in type A or the receptor gene in type B. It contains no statement about the two proteins binding, or about the two cells ever meeting.

    A direct check: keep the ligands, and give each a **randomly chosen receptor** from the table, so that the pairs are not known interactions. Run the identical analysis.
    """)


@app.cell
def _(S_a, call_a, lig, np, p33, pairs, pd, rec, run_a, shown_a, types):
    _r = np.random.default_rng(1); _order = _r.permutation(len(pairs)); _real = set(zip(pairs.ligand, pairs.receptor)); _keep = [i for i, j in enumerate(_order) if (pairs.ligand[i], pairs.receptor[j]) not in _real]
    lig_random = [lig[i] for i in _keep]; rec_random = [rec[_order[i]] for i in _keep]
    S_random, p_random = p33.shuffle_test(run_a["E"], run_a["labels"], types, lig_random, rec_random, 200, np.random.default_rng(0)); shown_random = p33.expressed(run_a["E"], run_a["labels"], types, lig_random, rec_random); call_random = (p_random < 0.05) & shown_random
    control = pd.DataFrame({"Curated ligand-receptor pairs": dict(pairs=len(pairs), tests=S_a.size, pass_filter=int(shown_a.sum()), significant=int(call_a.sum()), share_of_tested=call_a.sum() / shown_a.sum()),
                            "Random ligand with random receptor": dict(pairs=len(_keep), tests=S_random.size, pass_filter=int(shown_random.sum()), significant=int(call_random.sum()), share_of_tested=call_random.sum() / shown_random.sum())}).T
    return control, p_random, shown_random


@app.cell(hide_code=True)
def _(C, control, mo, np, p_a, p_random, plt, shown_a, shown_random):
    _fig, _ax = plt.subplots(figsize=(6.4, 3.3)); _b = np.linspace(0, 1, 21)
    _ax.hist(p_a[shown_a], bins=_b, density=True, color=C["blue"], alpha=0.7, label="Curated pairs"); _ax.hist(p_random[shown_random], bins=_b, density=True, color=C["orange"], alpha=0.6, label="Random pairs"); _ax.set(xlabel="p-value from shuffling cell labels", ylabel="Density", title="The test cannot tell known pairs from random ones"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.ui.table(control.assign(share_of_tested=control.share_of_tested.map("{:.0%}".format)).astype({"pairs": int, "tests": int, "pass_filter": int, "significant": int}).reset_index(names="pairs tested"), selection=None),
               mo.md(f"Random pairs are called significant nearly as often as curated ones: **{control.share_of_tested.iloc[1]:.0%}** against **{control.share_of_tested.iloc[0]:.0%}** of the tests that pass the filter. "
                     f"The p-value does not carry the knowledge that two proteins interact. All of that knowledge is in the table. Where the curated pairs do differ is before the test: {shown_a.mean():.1%} of their tests pass the detection filter against {shown_random.mean():.1%} for random pairs, "
                     "so true partners are somewhat more often expressed together in this tissue. "
                     "A significant pair therefore means: *this known ligand is marked for one cell type and this known receptor for another*. That is a reasonable way to draw up a list of candidates. It is not a measurement of signalling.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Does it repeat in another donor?

    The second run is blood from a different person, processed separately. Cell types are gated the same way, and the same analysis is run from scratch.
    """)


@app.cell
def _(S_a, call_a, np, p33, pairs, pairs_all, shown_a):
    run_b = p33.load_run("cite_pbmc5k", pairs_all); pairs_b, lig_b, rec_b = p33.members(pairs_all, run_b["genes"])
    S_b, p_b = p33.shuffle_test(run_b["E"], run_b["labels"], run_b["types"], lig_b, rec_b, 200, np.random.default_rng(0)); shown_b = p33.expressed(run_b["E"], run_b["labels"], run_b["types"], lig_b, rec_b); call_b = (p_b < 0.05) & shown_b
    _at_a = {k: i for i, k in enumerate(pairs.interaction)}; _at_b = {k: i for i, k in enumerate(pairs_b.interaction)}; common = [k for k in pairs.interaction if k in _at_b]; ia = [_at_a[k] for k in common]; ib = [_at_b[k] for k in common]
    both_shown = shown_a[ia] & shown_b[ib]; repeat = p33.jaccard(call_a[ia], call_b[ib]); repeat_filter = p33.jaccard(shown_a[ia], shown_b[ib]); score_r = np.corrcoef(S_a[ia][both_shown], S_b[ib][both_shown])[0, 1]
    only_a, only_b, in_both = int((call_a[ia] & ~call_b[ib]).sum()), int((call_b[ib] & ~call_a[ia]).sum()), int((call_a[ia] & call_b[ib]).sum())
    return (
        S_b,
        both_shown,
        call_b,
        common,
        ia,
        ib,
        in_both,
        only_a,
        only_b,
        repeat,
        repeat_filter,
        run_b,
        score_r,
    )


@app.cell(hide_code=True)
def _(
    C,
    S_a,
    S_b,
    both_shown,
    call_a,
    call_b,
    common,
    ia,
    ib,
    in_both,
    mo,
    np,
    only_a,
    only_b,
    plt,
    repeat,
    repeat_filter,
    score_r,
):
    _fig, _ax = plt.subplots(figsize=(4.4, 3.8)); _c = np.where(call_a[ia][both_shown] & call_b[ib][both_shown], C["blue"], np.where(call_a[ia][both_shown] | call_b[ib][both_shown], C["orange"], C["light"]))
    _ax.scatter(S_a[ia][both_shown], S_b[ib][both_shown], s=8, color=_c); _ax.set(xlabel="Score, donor 1", ylabel="Score, donor 2", title=f"Scores agree (r = {score_r:.2f})")
    _ax.scatter([], [], color=C["blue"], s=12, label="significant in both"); _ax.scatter([], [], color=C["orange"], s=12, label="in one only"); _ax.scatter([], [], color=C["light"], s=12, label="in neither"); _ax.legend(fontsize=7)
    mo.hstack([_fig, mo.md(f"Over the {len(common)} pairs measured in both runs, {in_both} tests are significant in both donors, {only_a} only in the first and {only_b} only in the second: a Jaccard index of **{repeat:.2f}**. "
                           f"The scores themselves agree well where both runs pass the filter (correlation {score_r:.2f}). The calls agree less, for two reasons that have nothing to do with biology. "
                           f"The 10% detection filter sits in the middle of many genes' range, so a gene passes in one run and fails in the other (the filter alone has a Jaccard index of {repeat_filter:.2f}). "
                           "And a p-value near 0.05 falls on either side by chance. A list of significant interactions from one sample is a draft.")], widths=[1, 1.3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. RNA is not the receptor

    A receptor signals as a protein on the cell surface. The scores use its RNA. The second run measured both for several receptors and ligands of the table, with antibody tags.
    """)


@app.cell
def _(np, p33, pd, run_b):
    tag_rows = []
    for _tag, _gene in p33.TAG_GENE.items():
        if _tag not in run_b["proteins"] or _gene not in run_b["tag_rna"]: continue
        _prot = np.array([run_b["protein"][run_b["labels"] == t, list(run_b["proteins"]).index(_tag)].mean() for t in run_b["types"]]); _det = np.array([(run_b["tag_rna"][_gene].to_numpy()[run_b["labels"] == t] > 0).mean() for t in run_b["types"]])
        tag_rows.append(dict(protein=_tag, gene=_gene, most_protein_on=run_b["types"][_prot.argmax()], contrast=_prot.max() - _prot.min(), rna_most_detected_in=run_b["types"][_det.argmax()], rna_detected_there=_det[_prot.argmax()], passes_filter=bool(_det[_prot.argmax()] >= 0.1)))
    tag_table = pd.DataFrame(tag_rows).sort_values("contrast", ascending=False).reset_index(drop=True); clear = tag_table[tag_table.contrast > 1]; lowest = clear.loc[clear.rna_detected_there.idxmin()]; pd1 = tag_table[tag_table.gene == "PDCD1"].iloc[0]
    return clear, lowest, pd1, tag_table


@app.cell(hide_code=True)
def _(clear, lowest, mo, pd1, tag_table):
    mo.vstack([mo.ui.table(tag_table.assign(contrast=tag_table.contrast.round(2), rna_detected_there=tag_table.rna_detected_there.map("{:.0%}".format)), selection=None, page_size=16),
               mo.md(f"`contrast` is the difference in protein signal between the cell type with the most and the least; proteins with a small contrast are probably absent from resting blood and their row is noise. "
                     f"Among the {len(clear)} proteins with a clear contrast, the cell type carrying the most protein is also the one where the RNA is most often detected for {int((clear.most_protein_on == clear.rna_most_detected_in).sum())}. "
                     f"In that cell type the RNA is found in a median of **{clear.rna_detected_there.median():.0%}** of cells, and for {lowest.protein} in only {lowest.rna_detected_there:.0%}: even where the protein signal is strongest, most cells show no transcript. "
                     f"{int((~clear.passes_filter).sum())} of these {len(clear)} fall below the 10% detection filter. PD-1, with a weaker protein contrast ({pd1.contrast:.2f}), has its RNA in {pd1.rna_detected_there:.0%} of {pd1.most_protein_on} cells and is dropped by the filter. "
                     f"CD4 shows a different problem: the protein is highest on CD4 T cells (they are defined by it), while its RNA is detected most often in {tag_table.rna_most_detected_in[tag_table.gene == 'CD4'].iloc[0]}s. "
                     "RNA and surface protein are related, loosely: transcripts of many receptors are rare and are missed in most cells, and protein levels depend on translation, transport and turnover as well.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What is still missing

    Even with perfect protein measurements, the score has no place for three things that signalling needs.

    - **Proximity.** Most ligands act over a few cell diameters. Blood cells in a tube are not neighbours in any meaningful sense; in a tissue, two types may never touch. Spatial data (notebooks 18 and 31) can at least say who is next to whom.
    - **Amounts and competition.** The score is symmetric and additive: a huge ligand level and no receptor gives the same value as moderate levels of both. Real binding saturates, and receptors are shared between ligands.
    - **A response.** Evidence of communication is a change in the receiving cell. Some tools (NicheNet, CellPhoneDB's own newer module) look for target genes or transcription factors downstream of the receptor, which is a real step up. An experiment that blocks the ligand is the proof.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A ligand-receptor pair gets p = 0.005 from the label-shuffle test for monocytes → T cells. What has been shown?",
                ["The ligand binds the receptor", "Monocytes signal to T cells", "The ligand gene is enriched in monocytes or the receptor gene in T cells, compared with random groups of cells", "The interaction is stronger than in other tissues"], 2,
                "Shuffling cell labels tests cell-type specificity of expression. Binding comes from the database, and signalling is not measured at all."),
        ui.quiz("Random gene pairs are called significant as often as curated pairs. The right conclusion is that",
                ["the database is wrong", "the p-value adds no evidence that a pair interacts; it only filters for cell-type-specific expression", "more permutations are needed", "the cells were mislabelled"], 1,
                "The test never sees which pairs are real. Its result is the same kind of statement for any two genes."),
        ui.quiz("A receptor is a complex of two subunits with mean expression 3.0 and 0.1 in a cell type. Which level represents the receptor?",
                ["3.0", "1.55", "0.1", "3.1"], 2,
                "Without the scarce subunit the complex cannot form, so the minimum is used. Averaging would report a receptor that mostly is not there."),
        ui.quiz("The receptor's RNA is detected in 6% of the cells of a type, while an antibody finds the protein on most of them. A standard analysis will",
                ["report the interaction", "drop the receptor for that cell type at the 10% filter", "use the protein automatically", "raise an error"], 1,
                "Rare transcripts are missed in most cells. Absence of evidence in single-cell RNA is weak evidence of absence."),
        mo.md("## Limits"), ui.limitations("33"),
        mo.accordion({"Exercises": mo.md("""
    1. Replace the score by the product of the two means. Does the list of significant pairs change much? Why would it, or would it not?
    2. Change the detection filter from 10% to 5% and to 20%. How do the number of calls and the agreement between the two donors move?
    3. For the random-pair control, draw the receptor only from genes that are not in the table at all (any expressed gene). Is the share of significant tests different?
    4. Subsample the first run to 1,000 cells and repeat section 3 against the full run. How much of the disagreement between donors can cell number alone produce?
    5. Recompute the score for CD86 → CD28 with the protein signal of the second run in place of RNA. Which sender and receiver come out on top?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form33, view33 = panel.editor("P33")
    view33
    return (form33,)


@app.cell(hide_code=True)
def _(form33, panel):
    panel.result("P33", form33)


if __name__ == "__main__":
    app.run()
