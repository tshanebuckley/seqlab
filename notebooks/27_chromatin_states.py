import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="27 Chromatin states")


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
    ui.header("27 · Chromatin states: reading combinations of marks with a hidden Markov model", 50, [
        "see why combinations of histone marks, not single marks, are the unit of interpretation",
        "write down a hidden Markov model with on/off emissions and fit it by expectation-maximisation",
        "name the learned states by what they overlap, and compare two cell types state by state",
        "judge how many states the data support and how stable the states are",
    ], ["chromhmm_gm12878", "chromhmm_k562", "hg18_tss", "hg18_cpg", "hg18_genes"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 22 called peaks for one protein at a time. Histone modifications are more useful together: H3K4me3 marks promoters, H3K4me1 with H3K27ac marks active enhancers, H3K36me3 the bodies of transcribed genes, H3K27me3 regions silenced by Polycomb. A **chromatin state** is a recurring combination of marks, and a map of states along the genome is the usual way to summarise a dozen ChIP-seq experiments in one track. The standard tool is ChromHMM; this notebook builds its model from scratch on its own sample data.

    The data (ENCODE): chromosome 11 in two human cell lines, GM12878 (a B-cell line) and K562 (a leukaemia line), cut into 200 bp bins. For each bin and each of nine marks, a 1 says that the ChIP-seq signal there is above background.
    """)


@app.cell
def _(np, pd):
    from seqlab.projects import p27

    chrom = p27.load_marks(); marks = list(chrom["marks"]); cells = list(chrom["cells"]); n_bins = chrom["X"].shape[1]; annotation = p27.load_annotation(n_bins)
    mark_share = pd.DataFrame(chrom["X"].mean(1), index=cells, columns=marks); _codes = chrom["X"][0] @ (2 ** np.arange(len(marks))); pattern_counts = pd.Series(_codes).value_counts(); empty_share = (chrom["X"].sum(2) == 0).mean()
    return (
        annotation,
        cells,
        chrom,
        empty_share,
        mark_share,
        marks,
        n_bins,
        p27,
        pattern_counts,
    )


@app.cell(hide_code=True)
def _(
    C,
    cells,
    empty_share,
    mark_share,
    marks,
    mo,
    n_bins,
    np,
    pattern_counts,
    plt,
):
    _fig, _ax = plt.subplots(figsize=(6.4, 3)); _x = np.arange(len(marks)); _ax.bar(_x - 0.2, mark_share.iloc[0], 0.4, color=C["blue"], label=cells[0]); _ax.bar(_x + 0.2, mark_share.iloc[1], 0.4, color=C["orange"], label=cells[1])
    _ax.set_xticks(_x, marks, rotation=45, ha="right", fontsize=8); _ax.set(ylabel="Share of bins with the mark", title="Every mark is rare"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.md(f"**{n_bins:,} bins** of 200 bp per cell line ({n_bins * 200 / 1e6:.0f} Mb), nine marks. {empty_share:.0%} of all bins carry no mark at all. "
                           f"Nine on/off marks allow 2⁹ = 512 combinations; {len(pattern_counts)} of them occur in {cells[0]}, and the {int((pattern_counts.cumsum() / pattern_counts.sum() < 0.99).sum()) + 1} commonest cover 99% of bins. "
                           "The combinations are far from random, which is what makes a small number of states a reasonable summary.")], widths=[1.1, 1])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The model

    Each bin is in one hidden **state**. A state has an **emission** profile: for every mark, the probability that it is present. And states have **transition** probabilities from one bin to the next, which let the model prefer runs of the same state: an enhancer is several bins wide, a transcribed gene hundreds.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("A hidden Markov model with on/off marks", [
        (r"P(x_t \mid z_t = k) = \prod_{m=1}^{M} p_{km}^{\,x_{tm}}(1-p_{km})^{1-x_{tm}}", "The marks of bin t, given its state k. Marks are independent once the state is known; p is the emission matrix."),
        (r"P(z_t = j \mid z_{t-1} = i) = T_{ij}", "The state depends on the previous bin's state only. Large diagonal entries make states persist."),
        (r"\alpha_t(j) = P(x_t \mid j)\sum_i \alpha_{t-1}(i)\,T_{ij}", "Forward pass: the probability of the data up to bin t, ending in state j. One sweep along the chromosome sums over all paths."),
        (r"\gamma_t(k) = P(z_t = k \mid x_1,\dots,x_N) \propto \alpha_t(k)\,\beta_t(k)", "With a matching backward sweep β, the probability of each state at each bin given all the data."),
        (r"p_{km} \leftarrow \frac{\sum_t \gamma_t(k)\,x_{tm}}{\sum_t \gamma_t(k)}", "Re-estimate the emissions as weighted frequencies (and the transitions likewise), then repeat. Each round cannot lower the likelihood (Baum-Welch, an EM algorithm)."),
        (r"\hat z = \arg\max_z P(z \mid x)", "Finally, the single most likely path of states (Viterbi) gives the segmentation."),
    ])


@app.cell
def _(mo):
    k_ui = mo.ui.slider(steps=[4, 6, 8, 10, 12], value=8, label="Number of states", show_value=True)
    k_ui
    return (k_ui,)


@app.cell
def _(annotation, cells, chrom, k_ui, marks, n_bins, np, p27, pd):
    def suggest(row):
        top = row.idxmax()
        if row.max() < 0.06: return "No marks"
        if row["CTCF"] > 0.5 and top == "CTCF": return "Insulator (CTCF)"
        if row["H3K4me3"] > 0.5: return "Promoter"
        if row["H3K4me1"] > 0.4: return "Enhancer"
        if top == "H3K36me3": return "Transcribed"
        if top == "H3K27me3": return "Polycomb-repressed"
        return "Weak signal"
    model = p27.fitted(k_ui.value); n_states = k_ui.value; emission = pd.DataFrame(model["emission"], columns=marks); kind_names = [suggest(emission.loc[s]) for s in range(n_states)]; state_names = [f"{s + 1} {n}" for s, n in enumerate(kind_names)]
    paths = [p27.decode(chrom["X"][c], model) for c in range(2)]; share = pd.DataFrame({cells[c]: np.bincount(paths[c], minlength=n_states) / n_bins for c in range(2)}, index=state_names)
    enrich = pd.DataFrame({k: p27.enrichment(paths[0], annotation[k].to_numpy(), n_states) for k in ("tss", "cpg_island", "gene_body")}, index=state_names)
    return (
        emission,
        enrich,
        kind_names,
        model,
        n_states,
        paths,
        share,
        state_names,
    )


@app.cell(hide_code=True)
def _(
    cells,
    emission,
    enrich,
    marks,
    mo,
    n_states,
    np,
    plt,
    share,
    state_names,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 0.42 * n_states + 1.6), gridspec_kw=dict(width_ratios=[2.2, 1]), layout="constrained"); _im = _ax[0].imshow(emission, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    _ax[0].set_xticks(range(len(marks)), marks, rotation=45, ha="right", fontsize=8); _ax[0].set_yticks(range(n_states), state_names, fontsize=8); _ax[0].set_title("Emission: probability of each mark in each state", fontsize=10)
    for _i in range(n_states):
        for _j in range(len(marks)): _ax[0].text(_j, _i, f"{emission.iloc[_i, _j]:.2f}", ha="center", va="center", fontsize=6, color="w" if emission.iloc[_i, _j] > 0.55 else "k")
    _e = np.log2(enrich.clip(lower=0.05)); _im2 = _ax[1].imshow(_e, cmap="RdBu_r", vmin=-4.5, vmax=4.5, aspect="auto"); _ax[1].set_xticks(range(3), ["Start site", "CpG island", "Gene body"], rotation=45, ha="right", fontsize=8); _ax[1].set_yticks([])
    for _i in range(n_states):
        for _j in range(3): _ax[1].text(_j, _i, f"{enrich.iloc[_i, _j]:.1f}×", ha="center", va="center", fontsize=7)
    _ax[1].set_title(f"Fold enrichment ({cells[0]})", fontsize=10)
    _promoter = enrich.tss.idxmax(); _tx = emission["H3K36me3"].idxmax()
    mo.vstack([_fig, mo.ui.table(share.map("{:.1%}".format).reset_index(names="state"), selection=None, page_size=12),
               mo.md(f"The model was given only the on/off marks, with no gene positions. States are numbered from most to least common; the names are suggestions from simple rules on the emission matrix and should be checked by eye. "
                     f"The check is the right-hand panel, computed afterwards from annotation the model never saw: state **{_promoter}** is {enrich.tss.max():.0f} times enriched at transcription start sites and {enrich.cpg_island[_promoter]:.0f} times at CpG islands, "
                     f"and the state richest in H3K36me3 ({state_names[_tx]}) is {enrich.gene_body.iloc[_tx]:.1f} times enriched in gene bodies and depleted at start sites ({enrich.tss.iloc[_tx]:.1f}×). "
                     f"The commonest state has no marks and covers {share.iloc[0, 0]:.0%} of {cells[0]}: most of the genome is silent in these assays.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What the transitions add

    Why a hidden Markov model, and not simply the best-fitting state for each bin on its own? Binarised ChIP-seq is noisy: a mark flickers off in one bin of an enhancer, or on in one bin of nowhere. The transition probabilities let neighbours vote.
    """)


@app.cell
def _(annotation, chrom, enrich, model, np, p27, paths):
    alone = p27.log_emission(chrom["X"][0], model["emission"]).argmax(1); run_hmm = p27.mean_run(paths[0]); run_alone = p27.mean_run(alone); stay = np.diag(model["transition"])
    _i = int(np.flatnonzero(annotation.tss.to_numpy() & (paths[0] == int(enrich.tss.to_numpy().argmax())))[40]); window = slice(_i - 60, _i + 60)
    return alone, run_alone, run_hmm, stay, window


@app.cell(hide_code=True)
def _(
    alone,
    cells,
    chrom,
    marks,
    mo,
    np,
    paths,
    plt,
    run_alone,
    run_hmm,
    stay,
    window,
):
    _fig, _ax = plt.subplots(3, 1, figsize=(10.5, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 0.5, 0.5]), layout="constrained"); _pos = (np.arange(window.start, window.stop) * 200) / 1e6
    _ax[0].imshow(chrom["X"][0][window].T, cmap="Greys", aspect="auto", extent=[_pos[0], _pos[-1], len(marks), 0], interpolation="nearest"); _ax[0].set_yticks(np.arange(len(marks)) + 0.5, marks, fontsize=7); _ax[0].set_title(f"{cells[0]}: marks in a 24 kb window around a start site", fontsize=10)
    for _a, _z, _t in ((_ax[1], alone[window], "Each bin alone"), (_ax[2], paths[0][window], "Hidden Markov model")): _a.imshow(_z[None], cmap="tab20", vmin=0, vmax=19, aspect="auto", extent=[_pos[0], _pos[-1], 0, 1], interpolation="nearest"); _a.set_yticks([]); _a.set_ylabel(_t, rotation=0, ha="right", va="center", fontsize=8)
    _ax[2].set_xlabel("Position on chromosome 11 (Mb, hg18)")
    mo.vstack([_fig, mo.md(f"Assigning each bin on its own gives runs of **{run_alone:.0f}** bins on average; the model's path gives runs of **{run_hmm:.0f}** bins ({run_hmm * 200 / 1000:.1f} kb). The learned probability of staying in the same state from one bin to the next ranges from {stay.min():.2f} to {stay.max():.2f}. "
                           "Each colour is a state. The model fills gaps and ignores isolated marks, at the price of blurring boundaries by a bin or two.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Two cell types, one model

    Because both cell lines were segmented with the same model, their state maps can be compared bin by bin.
    """)


@app.cell
def _(enrich, kind_names, n_states, np, paths, pd, state_names):
    agree = pd.DataFrame(dict(state=state_names, bins_in_first=[int((paths[0] == s).sum()) for s in range(n_states)], same_state_in_second=[(paths[1][paths[0] == s] == s).mean() if (paths[0] == s).any() else np.nan for s in range(n_states)],
                              expected_by_chance=[(paths[1] == s).mean() for s in range(n_states)])); agree["times_chance"] = agree.same_state_in_second / agree.expected_by_chance
    marked = (paths[0] != 0) | (paths[1] != 0); overall_same = (paths[0] == paths[1]).mean(); marked_same = (paths[0] == paths[1])[marked].mean()
    promoter_state = int(enrich.tss.to_numpy().argmax()); promoter_shared = agree.same_state_in_second[promoter_state]; enhancer_shared = agree.same_state_in_second[(pd.Series(kind_names) == "Enhancer").to_numpy()]
    return (
        agree,
        enhancer_shared,
        marked_same,
        overall_same,
        promoter_shared,
        promoter_state,
    )


@app.cell(hide_code=True)
def _(
    agree,
    cells,
    enhancer_shared,
    marked_same,
    mo,
    overall_same,
    promoter_shared,
    promoter_state,
    state_names,
):
    mo.vstack([mo.ui.table(agree.assign(same_state_in_second=agree.same_state_in_second.map("{:.0%}".format), expected_by_chance=agree.expected_by_chance.map("{:.1%}".format), times_chance=agree.times_chance.round(1)).rename(columns=dict(bins_in_first=f"bins in {cells[0]}", same_state_in_second=f"same state in {cells[1]}")), selection=None, page_size=12),
               mo.md(f"{overall_same:.0%} of bins are in the same state in both cell lines, but that is mostly the empty state agreeing with itself; among bins that carry a mark in at least one line, the figure is **{marked_same:.0%}**. "
                     + (f"The states differ in how much they are shared. Bins in the promoter state ({state_names[promoter_state]}) are in the same state in the other cell line {promoter_shared:.0%} of the time; bins in an enhancer state {enhancer_shared.mean():.0%} of the time. " if len(enhancer_shared) else "")
                     + "Promoters are shared between cell types far more than enhancers; enhancers are where cell types differ most. That is the main use of these maps: the enhancer states of a cell type point to the non-coding DNA that matters for it, which is where many of the disease-associated variants of notebook 10 fall.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. How many states?

    The number of states was an input. Nothing in the method says what it should be.
    """)


@app.cell
def _(chrom, marks, model, n_states, np, p27, paths, pd, state_names):
    n_train = len(chrom["segments"][::4]) * chrom["segments"].shape[1]; ladder = []
    for _k in (4, 6, 8, 10, 12):
        _m = p27.fitted(_k); _par = _k * len(marks) + _k * (_k - 1) + (_k - 1); ladder.append(dict(states=_k, log_likelihood=_m["loglik"][-1], parameters=_par, bic=-2 * _m["loglik"][-1] + _par * np.log(n_train)))
    ladder = pd.DataFrame(ladder); other = p27.fitted(n_states, seed=1); _c = np.corrcoef(np.r_[model["emission"], other["emission"]])[:n_states, n_states:]; match = pd.DataFrame(dict(state=state_names, best_match_in_second_run=_c.max(1)))
    path_other = p27.decode(chrom["X"][0], other); _map = _c.argmax(1); same_call = (_map[paths[0]] == path_other).mean(); same_call_marked = (_map[paths[0]] == path_other)[paths[0] != 0].mean()
    return ladder, match, n_train, same_call, same_call_marked


@app.cell(hide_code=True)
def _(
    C,
    ladder,
    match,
    mo,
    n_states,
    n_train,
    plt,
    same_call,
    same_call_marked,
):
    _fig, _ax = plt.subplots(figsize=(4.8, 3.3)); _ax.plot(ladder.states, ladder.bic / 1e3, "o-", color=C["blue"]); _ax.set(xlabel="Number of states", ylabel="BIC (thousands; lower is better)", title="More states always fit better")
    mo.hstack([_fig, mo.vstack([mo.ui.table(match.assign(best_match_in_second_run=match.best_match_in_second_run.round(2)), selection=None, page_size=12),
        mo.md(f"The likelihood rises with every added state, and so does the penalised score (BIC) across this whole range: with {n_train:,} bins, any real structure is 'significant', and there is always more. The criterion gives no stopping point. "
              f"In practice the number is chosen so that the states stay interpretable; published maps use between 5 and 25.\n\n"
              f"**Stability.** Fitting the {n_states}-state model again from a different random start and matching states by their emission profiles (table: correlation with the best match), {int((match.best_match_in_second_run > 0.9).sum())} of {n_states} states come back nearly unchanged and {int((match.best_match_in_second_run < 0.8).sum())} do not. "
              f"After matching, the two runs give the same state to {same_call:.0%} of bins, and to {same_call_marked:.0%} of the bins outside the empty state. The big, distinctive states are robust. The fine distinctions between similar states depend on the starting point, and should not be over-read.")])], widths=[1, 1.5])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What a state is, and is not

    - **A state is a summary of marks, not a function.** 'Enhancer' means 'looks like known enhancers in these assays'. Whether the element enhances anything needs a functional test (notebook 42, notebook 34).
    - **Binarisation discards strength.** A weak and a strong peak are both 1. Newer methods model the signal itself.
    - **Marks are assumed independent within a state**, and bins of 200 bp are assumed to depend only on their neighbours. Both are conveniences.
    - **The map is only as good as the antibodies** and the input control, bin by bin (notebook 22).
    - **One cell population.** In a mixture, a bin that is a promoter in half the cells and silent in the rest gets marks of both, and can come out as a state that exists in no cell.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why model the marks jointly instead of calling peaks for each and intersecting them?",
                ["It is faster", "Recurring combinations carry the meaning, and a joint model learns them while tolerating a missing mark in any one bin", "Peak callers do not work on histone marks", "Intersections are not defined for more than two sets"], 1,
                "An active promoter is H3K4me3 with acetylation and without H3K36me3. The combination, learned from the data, is the unit."),
        ui.quiz("What do the transition probabilities contribute to the segmentation?",
                ["They set the number of states", "They make neighbouring bins tend to share a state, which smooths over noise in the on/off calls", "They normalise for sequencing depth", "They encode the direction of transcription"], 1,
                "Without them each bin is classified alone and the map is fragmented."),
        ui.quiz("The likelihood and the BIC keep improving as states are added. What decides the number of states in practice?",
                ["The BIC minimum", "Interpretability and reproducibility: whether the added states are distinct, stable and meaningful", "The number of marks", "The number of chromosomes"], 1,
                "With hundreds of thousands of bins, statistical criteria always ask for more states. The choice is a judgement."),
        ui.quiz("An 'enhancer' state covers a region in GM12878 and not in K562. The safest statement is that",
                ["the region enhances a B-cell gene", "the region carries enhancer-like marks in GM12878 only, which makes it a candidate cell-type-specific regulatory element", "K562 has a deletion there", "the K562 experiment failed"], 1,
                "The state reports marks. Function and target gene are separate questions (notebook 26)."),
        mo.md("## Limits"), ui.limitations("27"),
        mo.accordion({"Exercises": mo.md("""
    1. Fit the model on GM12878 alone and on K562 alone. Do the two models learn the same states?
    2. Drop H3K27ac from the data and refit with 8 states. Which states merge?
    3. Compute, for each state, the mean length of its runs. Which states are short (elements) and which long (domains)?
    4. For the bins that are 'Enhancer' in GM12878 and 'No marks' in K562, how far is the nearest start site? Compare with enhancers shared by both.
    5. Replace Viterbi by the posterior: assign each bin its most probable state from γ. How often do the two differ, and where?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form27, view27 = panel.editor("P27")
    view27
    return (form27,)


@app.cell(hide_code=True)
def _(form27, panel):
    panel.result("P27", form27)


if __name__ == "__main__":
    app.run()
