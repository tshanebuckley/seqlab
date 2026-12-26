import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="37 Protein inference")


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
    ui.header("37 · Protein inference: which proteins were in the sample?", 50, [
        "explain why a list of identified peptides does not determine a list of proteins",
        "group proteins that cannot be told apart and find a smallest set that explains the peptides",
        "show that the error rate of proteins is higher than that of the peptides they rest on",
        "summarise peptide measurements into one number per protein and test the summary against a known answer",
    ], ["cptac_peptides"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 35 ended with a list of identified **peptides**. Biology is about **proteins**. The step between them looks like book-keeping and is not: enzymes cut every protein into short pieces, and a short piece often occurs in several proteins (paralogues, isoforms, repeated domains). The instrument never sees which protein a peptide came from.

    The data: the peptide table of CPTAC study 6 (the benchmark of notebook 35), yeast lysate with 48 human proteins spiked in at two known concentrations. It is the real output of a search engine (MaxQuant), decoys included. Nothing here is simulated.
    """)


@app.cell
def _():
    from seqlab.projects import p37

    table = p37.load_peptides(); real = table[~table.decoy & ~table.contaminant]; pep_map = p37.mapping(table)
    unique_n = p37.unique_counts(pep_map); groups = p37.protein_groups(pep_map); cover = p37.parsimonious_set(pep_map)
    n_shared = sum(len(v) > 1 for v in pep_map.values())
    return cover, groups, n_shared, p37, pep_map, real, table, unique_n


@app.cell(hide_code=True)
def _(mo, n_shared, pep_map, table, unique_n):
    mo.md(f"**{len(table):,}** peptides, of which {int(table.decoy.sum())} are decoys and {int(table.contaminant.sum())} belong to common contaminants (keratin, trypsin). "
          f"Of the {len(pep_map):,} others, **{n_shared:,}** ({n_shared / len(pep_map):.0%}) occur in more than one protein. Together the peptides name **{len(unique_n):,}** different proteins.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One list of peptides, several possible lists of proteins

    A small example first. Nine peptides, eight proteins; a line means "this protein contains this peptide".
    """)


@app.cell(hide_code=True)
def _(C, mo, p37, plt):
    _prot = sorted({p for v in p37.TOY.values() for p in v}); _pep = sorted(p37.TOY); _fig, _ax = plt.subplots(figsize=(10, 3)); _g = {p: tuple(sorted(k for k, v in p37.TOY.items() if p in v)) for p in _prot}
    toy_cover = p37.parsimonious_set(p37.TOY); toy_unique = p37.unique_counts(p37.TOY)
    for _i, _k in enumerate(_pep):
        for _p in p37.TOY[_k]: _ax.plot([_i, _prot.index(_p) * (len(_pep) - 1) / (len(_prot) - 1)], [0, 1], color=C["grey"], lw=1)
        _ax.text(_i, -0.12, _k, ha="center", va="top", fontsize=9)
    for _j, _p in enumerate(_prot): _x = _j * (len(_pep) - 1) / (len(_prot) - 1); _ax.scatter(_x, 1, s=420, color=C["blue"] if _p in toy_cover else C["light"], zorder=3); _ax.text(_x, 1, _p, ha="center", va="center", color="white" if _p in toy_cover else "k", fontsize=10, zorder=4)
    _ax.scatter(range(len(_pep)), [0] * len(_pep), s=40, color=C["orange"], zorder=3); _ax.set(ylim=(-0.4, 1.3), title="Proteins (top) and peptides (bottom). Blue: a smallest set of proteins that explains every peptide"); _ax.axis("off")
    mo.vstack([_fig, mo.md(f"- **{', '.join(p for p, n in toy_unique.items() if n)}** each have a peptide of their own: they were there.\n"
                           "- **B** and **C** have no peptide of their own. Peptide p3 says that at least one of them was there, and nothing says which.\n"
                           "- **E** and **F** contain exactly the same peptides. No measurement here can separate them: they form one **group**.\n"
                           "- **H** has only a peptide that G also has, and G has one of its own. H is not needed to explain anything; that does not show it was absent.\n\n"
                           f"A smallest explanation needs {len(toy_cover)} proteins: {', '.join(sorted(toy_cover))}. Others of the same size take B in place of C, or F in place of E.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three ways of counting follow from that picture, and papers use all three:

    | Count | Rule | Risk |
    |---|---|---|
    | Every protein named | any protein containing an identified peptide | counts proteins for which there is no evidence of their own |
    | Proteins with a unique peptide | at least one peptide that no other protein contains | drops real paralogues that only share peptides |
    | Parsimony | a smallest set of proteins that explains every peptide | the choice among equal answers is arbitrary |
    """)


@app.cell(hide_code=True)
def _(cover, groups, mo, pep_map, real, unique_n):
    _mq = len({g for l in real.groups.str.split(";") for g in l}); _multi = [g for g in groups if len(g) > 1]; _big = max(groups, key=len)
    mo.vstack([mo.hstack([mo.stat(f"{len(unique_n):,}", label="Every protein named"), mo.stat(f"{len(groups):,}", label="Groups", caption=f"{len(_multi)} hold more than one protein"), mo.stat(f"{sum(n > 0 for n in unique_n.values()):,}", label="With a unique peptide"),
                          mo.stat(f"{len(cover):,}", label="Parsimony (greedy)"), mo.stat(f"{_mq:,}", label="Groups reported by MaxQuant")], justify="start", gap=2),
               mo.md(f"The same {len(pep_map):,} peptides support anything from {min(len(cover), sum(n > 0 for n in unique_n.values())):,} to {len(unique_n):,} proteins, a spread of {len(unique_n) / min(len(cover), sum(n > 0 for n in unique_n.values())) - 1:.0%}. "
                     f"The largest group has {len(_big)} proteins with identical evidence ({_big[0].split('|')[-1]} and others: copies of one transposon). "
                     f"The greedy parsimony answer and the search engine's own count differ by {abs(len(cover) - _mq)}: the engine also merges proteins whose peptides are a subset of another's, and breaks ties by its own rule.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A count of proteins is therefore a statement about a rule, and two papers' counts can be compared only if the rule is the same. Honest reports say "protein groups".

    **Razor peptides.** For quantification each shared peptide has to go somewhere. The usual rule (Occam's razor, hence the name) gives it to the group that already has the most peptides. That is a convention, not a measurement: if the smaller protein was in fact the abundant one, its signal is credited to the wrong protein.

    ## 2. Errors add up on the way to proteins

    The search was filtered so that about 1% of peptide identifications are wrong, estimated with decoys as in notebook 35. Is 1% of the proteins wrong, then?
    """)


@app.cell
def _(mo):
    fdr_ui = mo.ui.slider(1, 5, value=1, label="Peptides required per protein", show_value=True)
    fdr_ui
    return (fdr_ui,)


@app.cell(hide_code=True)
def _(C, fdr_ui, mo, np, p37, pd, plt, table):
    per_protein = table.groupby("razor").agg(n=("decoy", "size"), decoy=("decoy", "first")); rates = pd.DataFrame([dict(min_peptides=k, **dict(zip(("real", "decoys", "rate"), p37.protein_error_rate(table.razor.to_numpy(), table.decoy.to_numpy(), k)))) for k in range(1, 6)])
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.3)); _b = np.arange(1, 16) - 0.5
    _ax[0].hist(np.clip(per_protein.n[~per_protein.decoy], 0, 14), bins=_b, color=C["blue"], alpha=0.8, weights=np.full((~per_protein.decoy).sum(), 1 / (~per_protein.decoy).sum()), label=f"Real proteins ({(~per_protein.decoy).sum():,})")
    _ax[0].hist(np.clip(per_protein.n[per_protein.decoy], 0, 14), bins=_b, color=C["orange"], alpha=0.7, weights=np.full(per_protein.decoy.sum(), 1 / per_protein.decoy.sum()), label=f"Decoy proteins ({per_protein.decoy.sum()})")
    _ax[0].set(xlabel="Peptides per protein (14 = 14 or more)", ylabel="Share of proteins", title="Wrong proteins rest on one peptide"); _ax[0].legend(fontsize=8)
    _ax[1].plot(rates.min_peptides, rates.rate * 100, "o-", color=C["orange"]); _ax[1].axhline(table.decoy.sum() / (~table.decoy).sum() * 100, color=C["blue"], ls="--", label="Peptides"); _ax[1].axvline(fdr_ui.value, color="k", ls=":", lw=0.8)
    _ax[1].set(xlabel="Peptides required per protein", ylabel="Decoys per 100 real", title="Estimated error rate"); _ax[1].legend(fontsize=8); _twin = _ax[1].twinx(); _twin.plot(rates.min_peptides, rates.real, "s-", color=C["grey"]); _twin.set_ylabel("Proteins kept (grey)"); plt.tight_layout()
    _row = rates[rates.min_peptides == fdr_ui.value].iloc[0]
    mo.vstack([_fig, mo.md(f"Among peptides there are **{table.decoy.sum() / (~table.decoy).sum():.2%}** decoys. Among proteins with at least {fdr_ui.value} peptide{'s' if fdr_ui.value > 1 else ''}: {int(_row.decoys)} decoys to {int(_row.real):,} real, **{_row.rate:.2%}**. "
                           f"{(per_protein.n[per_protein.decoy] == 1).mean():.0%} of decoy proteins rest on a single peptide, against {(per_protein.n[~per_protein.decoy] == 1).mean():.0%} of real ones.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The reason is counting. Correct peptides pile up on the proteins that are really there, many per protein. Wrong peptides land anywhere in the database, one each. So the wrong peptides create almost as many wrong proteins as there are wrong peptides, while the correct peptides create far fewer proteins than there are peptides. The same set of errors is divided by a smaller number.

    Requiring two peptides per protein removes most wrong proteins and also the real ones seen once: small proteins and rare ones. Move the slider and watch both lines. Whatever the rule, the error rate has to be **estimated at the level that is reported**: a "1% FDR" on peptides says little about a protein list.

    ## 3. One number per protein

    A protein is measured through its peptides, and peptides of one protein differ a thousandfold in signal, because they ionise differently. Here the truth is known: the spiked human proteins went from 0.25 to 0.74 fmol/µL, a log2 ratio of 1.57, and the yeast proteins did not change.
    """)


@app.cell
def _(mo):
    quant_ui = mo.ui.dictionary({"summary": mo.ui.dropdown({"Median of the peptides' ratios": "median", "Ratio of summed intensities": "sum", "Ratio of the three strongest peptides": "top3"}, value="Median of the peptides' ratios", label="Summary"),
                                 "which": mo.ui.dropdown({"Unique and razor peptides": "razor", "Unique peptides only": "unique"}, value="Unique and razor peptides", label="Peptides used"), "min_pep": mo.ui.slider(1, 5, value=1, label="Peptides required", show_value=True)})
    mo.hstack(list(quant_ui.values()), justify="start", gap=2)
    return (quant_ui,)


@app.cell
def _(np, p37, pd, quant_ui, real):
    import warnings

    def summarise(rows, how):
        a, b = rows[["A1", "A2", "A3"]].to_numpy(), rows[["B1", "B2", "B3"]].to_numpy()
        if how == "median": return p37.protein_log_ratio(a, b)
        if how == "top3": keep = np.argsort(-np.nan_to_num(np.nanmean(np.c_[a, b], axis=1), nan=-1))[:3]; a, b = a[keep], b[keep]
        sa, sb = np.nansum(2 ** a), np.nansum(2 ** b); return float(np.log2(sb / sa)) if sa > 0 and sb > 0 else float("nan")
    used = real if quant_ui.value["which"] == "razor" else real[real.proteins.map(len) == 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); protein_ratio = pd.DataFrame([dict(protein=name, n=len(rows), ratio=summarise(rows, quant_ui.value["summary"]), spiked=bool(rows.spiked.iloc[0])) for name, rows in used.groupby("razor") if len(rows) >= quant_ui.value["min_pep"]]).dropna()
    spiked_ratio, yeast_ratio = protein_ratio.ratio[protein_ratio.spiked], protein_ratio.ratio[~protein_ratio.spiked]
    return spiked_ratio, yeast_ratio


@app.cell(hide_code=True)
def _(C, mo, np, p37, plt, quant_ui, spiked_ratio, yeast_ratio):
    _fig, _ax = plt.subplots(figsize=(10, 3.3)); _bins = np.linspace(-3, 5, 81); _ax.hist(np.clip(yeast_ratio, -3, 5), bins=_bins, color=C["grey"], alpha=0.8, label=f"Yeast proteins ({len(yeast_ratio):,}): should be 0")
    _tw = _ax.twinx(); _tw.hist(np.clip(spiked_ratio, -3, 5), bins=_bins, color=C["orange"], alpha=0.8, label=f"Spiked proteins ({len(spiked_ratio)})"); _tw.set_yticks([]); _ax.axvline(p37.TRUE_LOG2_RATIO, color=C["orange"], ls="--"); _ax.axvline(0, color="k", ls="--", lw=0.8)
    _ax.set(xlabel="log2 ratio, high over low (dashed: the true values)", ylabel="Yeast proteins", title=quant_ui["summary"].selected_key); _ax.legend(loc="upper left", fontsize=8); _tw.legend(loc="upper right", fontsize=8)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{spiked_ratio.median():.2f}", label="Spiked proteins, median", caption=f"truth {p37.TRUE_LOG2_RATIO:.2f}"), mo.stat(f"{(spiked_ratio - p37.TRUE_LOG2_RATIO).abs().median():.2f}", label="Their typical error", caption="median distance from the truth"),
                                mo.stat(f"{yeast_ratio.std():.2f}", label="Spread of yeast proteins", caption="should be small"), mo.stat(f"{(yeast_ratio.abs() > 1).sum()}", label="Yeast proteins changed twofold", caption="every one is false")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Try the three summaries.

    - **The median of peptide ratios** compares each peptide with itself across conditions, so the thousandfold differences between peptides cancel. It uses only peptides seen in both conditions.
    - **Summed intensities** let the strongest peptides decide, and count a peptide that is missing in one condition as zero there. At the low concentration many spiked peptides fall below the detection limit, so the sum for the low condition is too small and the ratio too large. Missing values are not zeros.
    - Raising the number of **peptides required** makes every summary steadier and the list shorter.

    Read the four numbers under the figure for each setting: no summary gets the spiked proteins exactly right, and they differ in how many unchanged proteins they make look changed.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two proteins contain exactly the same identified peptides. What can be reported?",
                ["Both proteins", "The longer one", "One protein group: the data cannot say which member was present", "Neither"], 2,
                "Identical evidence means they are indistinguishable in this experiment."),
        ui.quiz("Peptides were filtered at 1% false discovery rate. The protein list built from them has",
                ["1% false proteins", "Fewer than 1%", "A higher rate, because wrong peptides each create a protein while correct ones share proteins", "No false proteins"], 2,
                "In these data the rate rises from about a quarter of a percent to more than one percent."),
        ui.quiz("A protein is 'identified by one peptide'. Compared with the rest of the list it is",
                ["As reliable", "More likely to be wrong: most decoy proteins have exactly one peptide", "Certainly wrong", "More abundant"], 1,
                "One-hit proteins are where the errors concentrate; some are real small or rare proteins."),
        ui.quiz("Why does a ratio of summed intensities overestimate an increase from a low concentration?",
                ["Sums are always biased upward", "Peptides below the detection limit in the low condition contribute nothing there, as if they were zero", "Because of razor peptides", "Because of decoys"], 1,
                "Missing is not zero. Comparing each peptide with itself avoids the problem by leaving such peptides out."),
        mo.md("## Limits"), ui.limitations("37"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For the largest protein group, look up two members in UniProt. Why do they share every peptide?
    2. Find a yeast protein without a unique peptide whose shared peptides all go to one partner. Is there any evidence that it is present?
    3. Greedy set cover is not always smallest. Construct a toy mapping of six peptides where it uses one protein too many.
    4. Compute a protein-level q-value: sort proteins by their best peptide's error probability (`pep`) and estimate the decoy rate down the list. How many proteins pass 1%?
    5. In section 3, replace the median by a mean. Which proteins change most, and what do their peptides look like?
    6. **Real tools:** MaxQuant and FragPipe (protein groups, razor peptides), ProteinProphet, Fido and EPIFANY (probabilistic inference), PIA; MSstats and MaxLFQ for the summary step; Picked protein FDR for large data.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form37, view37 = panel.editor("P37")
    view37
    return (form37,)


@app.cell(hide_code=True)
def _(form37, panel):
    panel.result("P37", form37)


if __name__ == "__main__":
    app.run()
