import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="32 Immune repertoires")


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
    ui.header("33 · Immune repertoires: clones, sampling depth, public receptors and what a receptor sees", 55, [
        "describe a repertoire by how unevenly its clones share the reads, and say which summaries survive a change of sequencing depth",
        "show why some receptor sequences turn up in many people",
        "measure how similar two receptors are and predict what a receptor recognises from its nearest neighbour",
        "judge a comparison in which disease and sequencing run cannot be separated",
    ], ["tcr_repertoires", "tcr_epitopes"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Every T cell carries one receptor, assembled at random from gene segments (V, D and J) with nucleotides removed and added at the junctions. The most variable stretch, **CDR3**, lies across those junctions and touches the peptide the receptor recognises. Cells that share a receptor descend from one ancestor and form a **clone**. Sequencing the receptor genes of a blood sample returns a **repertoire**: a table of receptor sequences with the number of reads of each.

    Notebook 19 introduced clonotypes on simulated cells. Here everything is real, in two parts:

    - twelve people, six with multiple sclerosis (MS) and six without (C): beta-chain receptors, 8,500 reads per person;
    - 1,924 paired alpha-beta receptors from 78 mice, each from a T cell that was sorted because it binds one of seven known viral peptides (Dash et al. 2017).
    """)


@app.cell
def _(C, pd):
    from seqlab.projects import p33

    reps, people = p33.load_repertoires(); names = list(reps); status_colour = dict(C=C["blue"], MS=C["orange"])
    summary = pd.DataFrame({n: dict(status=people.status[n], lane=people.lane[n], reads=int(r.clones.sum()), clonotypes=len(r), largest_clone=r.clones.max() / r.clones.sum(),
                                    hill_1=p33.hill(r.clones, 1), hill_2=p33.hill(r.clones, 2)) for n, r in reps.items()}).T
    return names, p33, people, reps, status_colour, summary


@app.cell(hide_code=True)
def _(mo, summary):
    mo.vstack([mo.md(f"Each sample has exactly {summary.reads.min():,} reads (the data were cut to equal depth by their authors) in {summary.clonotypes.min():,} to {summary.clonotypes.max():,} clonotypes. "
                     f"The largest clone takes between {summary.largest_clone.min():.1%} and {summary.largest_clone.max():.1%} of a person's reads."),
               mo.ui.table(summary.assign(largest_clone=summary.largest_clone.map("{:.1%}".format), hill_1=summary.hill_1.map("{:,.0f}".format), hill_2=summary.hill_2.map("{:,.0f}".format)).reset_index(names="sample"), selection=None, page_size=12)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. How uneven is a repertoire?

    The number of clonotypes treats a clone of one read like a clone of five hundred. The **Hill numbers** are a family of diversity measures with one dial, the order $q$, that sets how much weight large clones get:

    $$D_q = \Big(\sum_i p_i^{\,q}\Big)^{1/(1-q)}$$

    Each is an "effective number of clones": the number of equally large clones that would give the same value.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("One formula, three familiar measures", [
        (r"D_0 = \sum_i p_i^{0} = S", "q = 0 counts every clone once: the richness."),
        (r"D_1 = \lim_{q\to1} D_q = \exp\!\Big(-\sum_i p_i\ln p_i\Big)", "At q = 1 the exponent 1/(1−q) has no value; the limit is the exponential of the Shannon index of notebook 42."),
        (r"D_2 = \frac{1}{\sum_i p_i^2}", "q = 2 is the inverse of the chance that two reads drawn at random belong to the same clone (Simpson)."),
        (r"p_i = \tfrac1S \;\Rightarrow\; D_q = S \text{ for every } q", "For equally large clones all orders agree. The faster the curve falls with q, the more uneven the repertoire."),
    ])


@app.cell
def _(np, p33, reps, stats, summary):
    orders = np.linspace(0, 3, 31); profile = {n: np.array([p33.hill(r.clones, q) for q in orders]) for n, r in reps.items()}
    d2 = summary.hill_2.astype(float); d2_p = stats.mannwhitneyu(d2[summary.status == "MS"], d2[summary.status == "C"]).pvalue
    return d2, d2_p, orders, profile


@app.cell(hide_code=True)
def _(
    d2,
    d2_p,
    mo,
    names,
    orders,
    people,
    plt,
    profile,
    status_colour,
    summary,
):
    _fig, _ax = plt.subplots(figsize=(7, 3.8))
    for _n in names: _ax.plot(orders, profile[_n], color=status_colour[people.status[_n]], lw=1.2, alpha=0.85)
    _ax.plot([], [], color=status_colour["C"], label="without MS"); _ax.plot([], [], color=status_colour["MS"], label="with MS"); _ax.set(yscale="log", xlabel="Order q (more weight on large clones →)", ylabel="Effective number of clones", title="Diversity profiles of twelve people"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"At q = 0 the twelve people look alike: {summary.clonotypes.min():,} to {summary.clonotypes.max():,} clonotypes, a factor of {summary.clonotypes.max() / summary.clonotypes.min():.1f}. At q = 2 they span {d2.min():,.0f} to {d2.max():,.0f}, a factor of **{d2.max() / d2.min():.0f}**. "
                           f"The difference between people is in a few expanded clones, which richness cannot see. Between the two groups there is no clear difference: comparing D₂ of six against six people gives p = {d2_p:.2f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Sequencing depth

    A blood sample holds a tiny part of a person's T cells, and the sequencer reads a part of that. How much do the summaries depend on how deep one looks? No simulation is needed for richness. If a repertoire of $N$ reads is cut down to $n$ reads, a clone with $c$ reads is missed with probability $\binom{N-c}{n}/\binom{N}{n}$, so the expected number of clones seen is

    $$\mathbb E[S_n] = \sum_i \left(1 - \frac{\binom{N-c_i}{n}}{\binom{N}{n}}\right).$$

    Plotted against $n$, this is the **rarefaction curve**.
    """)


@app.cell
def _(mo):
    depth_ui = mo.ui.slider(500, 8500, 500, value=2000, label="Reads kept per person", show_value=True)
    depth_ui
    return (depth_ui,)


@app.cell
def _(d2, depth_ui, names, np, p33, pd, reps, stats, summary):
    depths = np.unique(np.r_[np.arange(250, 8500, 250), 8500]); rare = {n: np.array([p33.expected_richness(r.clones, int(d)) for d in depths]) for n, r in reps.items()}
    _rng = np.random.default_rng(0); cut = {n: _rng.multivariate_hypergeometric(r.clones.to_numpy(), depth_ui.value) for n, r in reps.items()}
    at_depth = pd.DataFrame({n: dict(richness=p33.expected_richness(reps[n].clones, depth_ui.value), hill_2=p33.hill(cut[n], 2)) for n in names}).T
    rank_richness = stats.spearmanr(at_depth.richness, summary.clonotypes.astype(float)).statistic; rank_hill = stats.spearmanr(at_depth.hill_2, d2).statistic
    return at_depth, depths, rare


@app.cell(hide_code=True)
def _(
    C,
    at_depth,
    d2,
    depth_ui,
    depths,
    mo,
    names,
    np,
    people,
    plt,
    rare,
    status_colour,
    summary,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for _n in names: _ax[0].plot(depths, rare[_n], color=status_colour[people.status[_n]], lw=1.1)
    _ax[0].axvline(depth_ui.value, color=C["grey"], ls="--", lw=0.8); _ax[0].plot([0, 8500], [0, 8500], color=C["grey"], lw=0.6, ls=":"); _ax[0].set(xlabel="Reads kept", ylabel="Expected clonotypes", title="Rarefaction: no curve levels off")
    _ax[1].scatter(d2, at_depth.hill_2, color=[status_colour[s] for s in summary.status], s=30); _l = [d2.min() * 0.7, d2.max() * 1.3]; _ax[1].plot(_l, _l, color=C["grey"], lw=0.8)
    _ax[1].set(xscale="log", yscale="log", xlabel="D₂ with all 8,500 reads", ylabel=f"D₂ with {depth_ui.value:,} reads", title="The order-2 diversity moves far less")
    mo.vstack([_fig, mo.md(f"With {depth_ui.value:,} reads a person shows {at_depth.richness.min():,.0f} to {at_depth.richness.max():,.0f} clonotypes, in the median **{np.median(at_depth.richness / summary.clonotypes.astype(float)):.0%}** of what 8,500 reads show. "
                           f"D₂ at this depth is in the median **{np.median(at_depth.hill_2 / d2):.0%}** of its full value. The curves on the left are still climbing at the right edge (the dotted line is one new clonotype per read): "
                           "the number of clonotypes in a sample describes the sequencing effort as much as the person. Compare richness only at equal depth, and prefer orders 1 and 2, which are carried by clones large enough to be sampled reliably.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Receptors shared between people

    The number of possible receptors is far larger than the number of T cells in a person, so two people should share almost nothing. They share more than that argument predicts. A receptor found in several people is called **public**.
    """)


@app.cell
def _(names, pd, reps):
    pooled = pd.concat([r.assign(sample=n) for n, r in reps.items()], ignore_index=True)
    n_people = pooled.groupby("cdr3_aa")["sample"].nunique(); pooled["found_in"] = pooled.cdr3_aa.map(n_people).to_numpy(); pooled["length"] = pooled.cdr3_aa.str.len()
    versions = pooled.groupby(["sample", "cdr3_aa"]).cdr3_nt.nunique().reset_index(); versions["public"] = versions.cdr3_aa.map(n_people).to_numpy() > 1
    sets = {n: set(r.cdr3_aa) for n, r in reps.items()}; shared = pd.DataFrame([[len(sets[a] & sets[b]) for b in names] for a in names], index=names, columns=names)
    by_sharing = pooled.dropna(subset=["insertions"]).assign(found=lambda d: d.found_in.clip(upper=4)).groupby("found").agg(clonotypes=("cdr3_aa", "nunique"), median_insertions=("insertions", "median"), mean_insertions=("insertions", "mean"), mean_length=("length", "mean"))
    return by_sharing, n_people, pooled, shared, versions


@app.cell(hide_code=True)
def _(C, names, np, people, plt, pooled, shared):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    _b = np.arange(0, 26) - 0.5; _priv = pooled.insertions[pooled.found_in == 1].dropna(); _pub = pooled.insertions[pooled.found_in > 1].dropna()
    _ax[0].hist(_priv, bins=_b, density=True, color=C["grey"], alpha=0.75, label=f"Found in one person (median {_priv.median():.0f})"); _ax[0].hist(_pub, bins=_b, density=True, color=C["orange"], alpha=0.65, label=f"Found in several (median {_pub.median():.0f})")
    _ax[0].set(xlabel="Nucleotides inserted at the two junctions", ylabel="Share of clonotypes", title="Public receptors are the ones that are easy to make"); _ax[0].legend(fontsize=8)
    _m = shared.to_numpy().astype(float); np.fill_diagonal(_m, np.nan); _im = _ax[1].imshow(_m, cmap="viridis"); _ax[1].set_xticks(range(12), names, rotation=90, fontsize=7); _ax[1].set_yticks(range(12), [f"{n} ({people.lane[n]})" for n in names], fontsize=7)
    _ax[1].set_title("CDR3 sequences shared by two people", fontsize=10); _fig.colorbar(_im, ax=_ax[1], shrink=0.8); _fig


@app.cell(hide_code=True)
def _(by_sharing, mo, n_people, versions):
    mo.md(f"Of {len(n_people):,} distinct CDR3 amino-acid sequences, **{(n_people == 1).mean():.1%}** occur in one person only; {(n_people > 1).sum():,} occur in several and {(n_people >= 6).sum()} in at least half of the twelve. "
          f"The public ones are not a random subset. A private receptor carries {by_sharing.mean_insertions[1]:.1f} inserted nucleotides on average, one found in two people {by_sharing.mean_insertions[2]:.1f}, and one found in four or more {by_sharing.mean_insertions[4]:.1f}; "
          f"public CDR3s are also shorter ({by_sharing.mean_length[4]:.1f} against {by_sharing.mean_length[1]:.1f} amino acids). Within a person, a public amino-acid sequence is encoded by {versions.cdr3_nt[versions.public].mean():.2f} different nucleotide sequences on average, a private one by {versions.cdr3_nt[~versions.public].mean():.3f}. "
          "This is **convergent recombination**: sequences close to the inherited gene segments, with few random insertions, are produced again and again, in every person. Sharing by itself is therefore weak evidence of a shared immune response.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The heat map on the right holds a warning. The letter after each name is the sequencing lane.
    """)


@app.cell
def _(names, p33, pd, people, reps, shared):
    upper = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    pair_table = pd.DataFrame([dict(pair=f"{a} / {b}", kind="both without MS" if people.status[a] == people.status[b] == "C" else "both with MS" if people.status[a] == people.status[b] else "one of each",
                                    same_lane=people.lane[a] == people.lane[b], shared=shared.loc[a, b], overlap=p33.morisita_horn(*pd.concat([reps[a].groupby("cdr3_aa").clones.sum(), reps[b].groupby("cdr3_aa").clones.sum()], axis=1).fillna(0).to_numpy().T)) for a, b in upper])
    by_kind = pair_table.groupby("kind").shared.agg(["size", "mean"]); by_lane = pair_table[pair_table.kind == "both without MS"].groupby("same_lane").shared.mean()
    return by_kind, by_lane, pair_table


@app.cell(hide_code=True)
def _(by_kind, by_lane, mo, pair_table):
    mo.md(f"Two people without MS share {by_kind['mean']['both without MS']:.0f} sequences on average, two people with MS {by_kind['mean']['both with MS']:.0f}, one of each {by_kind['mean']['one of each']:.0f}. "
          f"It is tempting to read this as biology. But all six MS samples were sequenced in lane C and none of the others were, so **disease and lane are the same variable** in this table. "
          f"Among the people without MS, where lanes can be compared, two samples from the same lane share {by_lane[True]:.0f} sequences and two from different lanes {by_lane[False]:.0f}. "
          "A lane effect of that kind (samples prepared together exchange a little material, and share the same errors) is enough to produce the pattern. These data cannot tell the two explanations apart, and no analysis can repair that after the fact. "
          f"The Morisita-Horn overlap, which weighs clones by size, is below {pair_table.overlap.max():.3f} for every pair: the large clones of one person are absent or tiny in every other.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What does a receptor recognise?

    A repertoire lists receptors without saying what they bind. The mouse data supply that label: each receptor comes from a T cell that bound one of seven viral peptides (epitopes). If receptors for the same epitope resemble each other, then a new receptor's target can be guessed from the known receptors closest to it.

    "Close" needs a distance. The simplest is the **edit distance** between CDR3 sequences: the number of substitutions, insertions and deletions that turn one into the other (the alignment table of notebook A05 with cost 1 for every change). The distance between two paired receptors is taken here as the edit distance of the alpha CDR3s plus that of the beta CDR3s.
    """)


@app.cell
def _(mo, p33):
    tcr = p33.load_epitopes(); epitope = tcr.epitope.to_numpy(); mouse = tcr.subject.to_numpy(); epitopes = sorted(set(epitope))
    d_alpha = p33.edit_distances(tcr.cdr3_a); d_beta = p33.edit_distances(tcr.cdr3_b); v_differs = (tcr.v_a.to_numpy()[:, None] != tcr.v_a.to_numpy()[None, :]).astype(int) + (tcr.v_b.to_numpy()[:, None] != tcr.v_b.to_numpy()[None, :])
    distances = {"Beta chain CDR3": d_beta, "Alpha chain CDR3": d_alpha, "Both CDR3s": d_alpha + d_beta, "Both CDR3s and both V genes": d_alpha + d_beta + 3 * v_differs, "V genes only": v_differs}
    chain_ui = mo.ui.dropdown(list(distances), value="Both CDR3s", label="Distance built from")
    chain_ui
    return chain_ui, distances, epitope, epitopes, mouse, tcr


@app.cell
def _(chain_ui, distances, epitope, epitopes, mouse, np, p33, pd, tcr):
    D_tcr = distances[chain_ui.value]; pairs = np.triu_indices(len(tcr), 1); same_epitope = (epitope[:, None] == epitope[None, :])[pairs]; same_mouse = (mouse[:, None] == mouse[None, :])
    guess_any = epitope[p33.nearest_outside(D_tcr, np.arange(len(tcr)))]; guess_other = epitope[p33.nearest_outside(D_tcr, mouse)]
    recall = pd.DataFrame({e: dict(receptors=int((epitope == e).sum()), mice=len(set(mouse[epitope == e])), any_neighbour=(guess_any[epitope == e] == e).mean(), other_mouse=(guess_other[epitope == e] == e).mean()) for e in epitopes}).T
    accuracy = pd.DataFrame({k: dict(any_neighbour=(epitope[p33.nearest_outside(d, np.arange(len(tcr)))] == epitope).mean(), other_mouse=(epitope[p33.nearest_outside(d, mouse)] == epitope).mean()) for k, d in distances.items()}).T
    majority = pd.Series(epitope).value_counts(normalize=True).iloc[0]; nearest_is_same_mouse = same_mouse[np.arange(len(tcr)), p33.nearest_outside(distances["Both CDR3s"], np.arange(len(tcr)))].mean(); chance_same_mouse = (same_mouse.sum() - len(tcr)) / (len(tcr) * (len(tcr) - 1))
    return (
        D_tcr,
        accuracy,
        chance_same_mouse,
        majority,
        nearest_is_same_mouse,
        pairs,
        recall,
        same_epitope,
    )


@app.cell(hide_code=True)
def _(
    C,
    D_tcr,
    accuracy,
    chain_ui,
    epitopes,
    majority,
    mo,
    np,
    pairs,
    plt,
    recall,
    same_epitope,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8)); _d = D_tcr[pairs]; _b = np.arange(0, _d.max() + 2) - 0.5
    _ax[0].hist(_d[~same_epitope], bins=_b, density=True, color=C["grey"], alpha=0.75, label=f"Different epitopes (median {np.median(_d[~same_epitope]):.0f})"); _ax[0].hist(_d[same_epitope], bins=_b, density=True, color=C["blue"], alpha=0.65, label=f"Same epitope (median {np.median(_d[same_epitope]):.0f})")
    _ax[0].set(xlabel=f"Distance between two receptors ({chain_ui.value.lower()})", ylabel="Share of pairs", title="Receptors for one epitope are a little closer"); _ax[0].legend(fontsize=8)
    _x = np.arange(len(epitopes)); _ax[1].bar(_x - 0.2, recall.any_neighbour, 0.4, color=C["grey"], label="nearest receptor, any mouse"); _ax[1].bar(_x + 0.2, recall.other_mouse, 0.4, color=C["blue"], label="nearest receptor from another mouse")
    _ax[1].axhline(majority, color=C["orange"], ls="--", lw=0.8); _ax[1].set_xticks(_x, [f"{e}\n({int(recall.receptors[e])})" for e in epitopes], fontsize=8); _ax[1].set(ylabel="Share predicted correctly", ylim=(0, 1), title="Guessing the epitope from the nearest neighbour"); _ax[1].legend(fontsize=7)
    mo.vstack([_fig, mo.ui.table(accuracy.map("{:.0%}".format).reset_index(names="distance"), selection=None, page_size=5)])


@app.cell(hide_code=True)
def _(
    accuracy,
    chance_same_mouse,
    majority,
    mo,
    nearest_is_same_mouse,
    recall,
):
    mo.md(f"Always answering the commonest epitope would be right {majority:.0%} of the time (dashed line). The nearest neighbour by both CDR3s is right **{accuracy.any_neighbour['Both CDR3s']:.0%}** of the time, and adding the V genes brings it to {accuracy.any_neighbour['Both CDR3s and both V genes']:.0%}. "
          f"Two details matter.\n\n"
          f"- **Whose neighbour?** A receptor's nearest neighbour comes from the same mouse {nearest_is_same_mouse:.0%} of the time, against {chance_same_mouse:.0%} if mice did not matter: the receptors of one animal resemble each other, and some recur exactly. "
          f"Allowing only neighbours from another mouse is the fair test. Here it costs little ({accuracy.other_mouse['Both CDR3s']:.0%} against {accuracy.any_neighbour['Both CDR3s']:.0%}), because these responses are public: different mice answer the same peptide with similar receptors. That is a finding about these epitopes, not a rule. Notebook 42 showed a case where the same check changed everything.\n"
          f"- **Which epitope?** The share predicted correctly ranges from {recall.other_mouse.min():.0%} ({recall.other_mouse.astype(float).idxmin()}) to {recall.other_mouse.max():.0%} ({recall.other_mouse.astype(float).idxmax()}). Some epitopes select a narrow family of receptors, others are recognised by many unrelated ones, and for those sequence similarity says little.\n\n"
          f"The V genes alone reach {accuracy.other_mouse['V genes only']:.0%}: much of the signal is in which gene segments a response prefers, before any CDR3 detail.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The task solved here is easier than the one usually wanted. Every receptor in this table is known to bind one of seven peptides, so the question was only "which of the seven?". In a blood sample almost no receptor binds any of them, and the question becomes "does this receptor bind this peptide at all?", against a background of millions that do not. Published tools (TCRdist, GLIPH, and the neural networks that followed) use weighted substitution scores and the other CDR loops, and they work well for epitopes with many known receptors and poorly for new ones.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two samples from the same person are sequenced to 5,000 and 50,000 reads. The deeper sample shows four times as many clonotypes. What follows?",
                ["The deeper sample is more diverse", "Nothing about diversity: richness grows with depth, so compare at equal depth or use an order that weighs large clones", "The shallow sample failed", "The person has two repertoires"], 1,
                "Rarefaction curves of repertoires do not level off at these depths. The number of clonotypes mostly counts reads."),
        ui.quiz("A CDR3 sequence is found in 9 of 12 unrelated people. The most likely reason is that",
                ["all nine met the same pathogen", "the sequence needs few or no inserted nucleotides and is generated often in everyone", "the samples were swapped", "it is a sequencing error"], 1,
                "Public receptors are enriched for sequences close to the germline segments. A shared response is possible, but it needs more evidence than sharing."),
        ui.quiz("All patients were sequenced in one run and all controls in another. Patients share more clonotypes with each other than with controls. The comparison",
                ["shows a disease signature", "shows a run effect", "cannot separate disease from run, whatever the analysis", "needs a larger p-value threshold"], 2,
                "When two variables coincide in the design, the data hold no information about which one caused a difference. This has to be prevented when the samples are assigned to runs."),
        ui.quiz("A classifier predicts a receptor's epitope from its nearest neighbour and is tested by leaving out one receptor at a time. Why might the result be too good?",
                ["Edit distance is not a metric", "Cells of the same clone from the same animal sit in both the reference and the test", "Seven epitopes are too few", "CDR3 is too short"], 1,
                "A copy of the test receptor in the reference makes the task trivial. Leaving out whole animals removes it."),
        mo.md("## Limits"), ui.limitations("33"),
        mo.accordion({"Exercises": mo.md("""
    1. Plot the diversity profile of one person at 1,000, 4,000 and 8,500 reads (draw with `rng.multivariate_hypergeometric`). At which order do the three curves meet?
    2. Repeat the sharing analysis on nucleotide sequences instead of amino-acid sequences. How many clonotypes are still shared, and what does that say about convergent recombination?
    3. Count sharing only among clonotypes with at least three reads. Does the difference between lanes shrink? What would that suggest?
    4. Replace the nearest neighbour by a vote among the five nearest receptors from other mice. Which epitopes gain?
    5. Give a mismatch between similar amino acids (for example L and I) a cost of 0.5. Does the accuracy change?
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
