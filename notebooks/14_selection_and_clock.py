import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="57 Selection and the clock")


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
    ui.header("14 · Selection and the molecular clock: reading history out of sequence differences", 55, [
        "count synonymous and non-synonymous sites from the genetic code, which is less obvious than it sounds",
        "count differences between codons when the order of changes is unknown",
        "correct for the changes you cannot see, and estimate dN/dS",
        "check the estimator against sequences simulated with a known answer",
        "date an outbreak's common ancestor from sampling times alone, and find out how wide that estimate really is",
    ], ["zika_genomes", "zika_meta"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two questions can be asked of a set of related sequences without any experiment at all.

    **Is this gene under selection?** Changes that alter the protein face natural selection; changes that do not are nearly invisible to it. Comparing the two rates measures the selection directly.

    **When did these sequences share an ancestor?** If differences accumulate at a steady rate, the number of them is a clock, and sequences sampled on known dates calibrate it.

    The data are 20 Zika virus genomes collected between 2013 and 2016 across 13 countries, each carrying the same 3,423-codon polyprotein with no insertions or deletions, so no alignment step is needed. Notebook A07 builds trees from these genomes; this notebook measures rates instead.
    """)


@app.cell
def _():
    from seqlab.projects import p14

    coding, samples = p14.load_zika()
    strains = list(coding)
    return coding, p14, samples, strains


@app.cell(hide_code=True)
def _(coding, mo, samples, strains):
    mo.vstack([mo.hstack([mo.stat(f"{len(coding)}", label="genomes"), mo.stat(f"{len(coding[strains[0]]) // 3:,}", label="codons each"),
                          mo.stat(f"{samples.country.nunique()}", label="countries"),
                          mo.stat(f"{samples.date.iloc[0][:7]} to {samples.date.iloc[-1][:7]}", label="sampled")], justify="start", gap=2),
        mo.ui.table(samples.assign(year=samples.year.round(2)).head(8), selection=None),
        mo.md(f"Of the 34 genomes in the file, {len(coding)} carry a complete, unambiguous polyprotein of exactly {len(coding[strains[0]]):,} bases. The rest are partial, and dropping them is the first judgement call of the analysis: "
              f"keeping a genome with 200 missing bases would add a little information about the clock and a lot of noise to the codon counts.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Not every site is a site

    The first step is subtler than it looks. To compare the rate of synonymous and non-synonymous change, you need to know how many *opportunities* there were for each, and those opportunities are not evenly distributed: the genetic code is arranged so that third positions are often free to vary and first and second positions usually are not.

    So each codon contributes a fractional count of synonymous and non-synonymous **sites**, worked out from the code itself.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Counting sites in a codon", [
        (r"\text{nine single-base changes per codon: three positions} \times \text{three alternative bases}", "Each change either keeps the amino acid or does not. Count what fraction do."),
        (r"s_i = \frac{\#\{b \ne c_i : \text{aa}(c \text{ with } c_i \to b) = \text{aa}(c)\}}{3}", "At each position, the share of the three possible changes that are silent."),
        (r"S = \sum_{i=1}^{3} s_i, \qquad N = 3 - S", "Add the three positions. S is the codon's synonymous site count, between 0 and about 1.5, and the rest are non-synonymous."),
        (r"\text{TTT (Phe)}: S = \tfrac13, \qquad \text{CTA (Leu)}: S = \tfrac43", "Leucine has six codons and phenylalanine two, so a leucine codon offers four times as much room for silent change. A gene's codon usage therefore sets its own denominator."),
        (r"p_S = \frac{S_d}{S}, \qquad p_N = \frac{N_d}{N}", "The two rates are differences divided by opportunities, which is why the site counts matter as much as the difference counts."),
    ], height=350)


@app.cell
def _(coding, np, p14, pd, strains):
    example_codons = pd.DataFrame([dict(codon=c, amino_acid=p14.CODE[c], synonymous_sites=round(p14.codon_sites(c)[0], 3),
                                        non_synonymous_sites=round(p14.codon_sites(c)[1], 3)) for c in ("TTT", "CTA", "ATG", "TGG", "GGG", "AAA")])
    site_totals = np.array([p14.codon_sites(coding[strains[0]][i:i + 3]) for i in range(0, len(coding[strains[0]]), 3) if coding[strains[0]][i:i + 3] in p14.SENSE]).sum(0)
    return example_codons, site_totals


@app.cell(hide_code=True)
def _(example_codons, mo, site_totals):
    mo.vstack([mo.ui.table(example_codons, selection=None),
        mo.md(f"Across the whole polyprotein of the first genome the totals are **{site_totals[0]:,.0f} synonymous sites and {site_totals[1]:,.0f} non-synonymous**, out of {site_totals.sum():,.0f} bases. "
              f"Not the one-to-two split that a naive third-position argument would give: **{site_totals[0] / site_totals.sum():.1%}** of sites are synonymous, because many third positions are only partly free and a few first positions are free as well.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Counting differences when the order is unknown

    Two codons that differ at one position are easy to classify. Two that differ at two or three are not, because the changes happened in some order and the intermediate codons depend on that order. Nei and Gojobori's answer is to average over every path.
    """)


@app.cell
def _(p14, pd):
    paths_demo = pd.DataFrame([dict(pair=f"{a} ({p14.CODE[a]}) to {b} ({p14.CODE[b]})",
                                    synonymous=round(p14.codon_differences(a, b)[0], 3), non_synonymous=round(p14.codon_differences(a, b)[1], 3))
                               for a, b in (("TTT", "TTC"), ("TTT", "TTA"), ("TTT", "GTA"), ("CTT", "ATC"), ("ATG", "GTA"))])
    return (paths_demo,)


@app.cell(hide_code=True)
def _(mo, paths_demo):
    mo.vstack([mo.ui.table(paths_demo, selection=None),
        mo.md("TTT to GTA differs at two positions, so there are two orders. One passes through GTT (Val), the other through TTA (Leu), and they disagree about how many of the two steps were silent, so the counts come out fractional. "
              "Paths through a stop codon are dropped, on the argument that such an intermediate would not have survived to be observed.\n\n"
              "This is an approximation, and a visible one: with three differing positions there are six paths and the method weights them equally, although a real lineage took exactly one. "
              "It matters little between close sequences, where most codons differ at one position at most, and more between distant ones, which is one reason dN/dS is reported for closely related sequences where possible.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The changes you cannot see

    A site that changed twice looks like one change, or none. Over short times this is negligible; over longer ones the observed difference flattens out while the real divergence keeps rising.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The Jukes-Cantor correction", [
        (r"\text{every base changes to each of the other three at rate } \alpha", "The simplest possible model of substitution: no transition bias, no base composition bias."),
        (r"\frac{dP_{\text{same}}}{dt} = -3\alpha P_{\text{same}} + \alpha (1 - P_{\text{same}})", "The chance of still matching falls when the site changes and rises when it changes back."),
        (r"P_{\text{same}}(t) = \tfrac14 + \tfrac34 e^{-4\alpha t} \ \Rightarrow\ p = \tfrac34\left(1 - e^{-4\alpha t}\right)", "Solving gives the expected share of differing sites. Note where it heads: as t grows, p approaches 3/4, not 1."),
        (r"d = 3\alpha t = -\tfrac34 \log\!\left(1 - \tfrac43 p\right)", "Invert it for the real number of changes per site. At p = 0.05 the correction is 3 per cent; at p = 0.5 it is 60 per cent; at p = 0.75 it is infinite."),
        (r"\omega = \frac{d_N}{d_S}", "Correct both rates before taking the ratio. Synonymous sites saturate first, because they change fastest, and an uncorrected ratio therefore drifts upwards with distance."),
    ], height=360)


@app.cell
def _(p14, pd):
    checks = pd.DataFrame([dict(true_omega=w, estimated=round(p14.dn_ds(*p14.simulate(2000, w, 0.12, 7))[2], 3)) for w in (0.1, 0.3, 0.5, 1.0)])
    return (checks,)


@app.cell(hide_code=True)
def _(C, checks, mo, np, p14, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5))
    _p = np.linspace(0, 0.73, 200)
    _ax[0].plot(_p, [p14.jukes_cantor(v) for v in _p], color=C["blue"], lw=2, label="corrected")
    _ax[0].plot(_p, _p, color=C["grey"], ls="--", lw=1.4, label="observed")
    _ax[0].set(xlabel="Observed share of differing sites", ylabel="Changes per site", title="The correction grows with distance"); _ax[0].legend(fontsize=8)
    _ax[1].plot(checks.true_omega, checks.estimated, "o-", color=C["orange"], lw=2, ms=7)
    _ax[1].plot([0, 1], [0, 1], color="k", ls="--", lw=1)
    _ax[1].set(xlabel="Omega used in the simulation", ylabel="Omega estimated", title="The estimator on sequences with a known answer")
    mo.vstack([_fig, mo.md("Simulated sequences, 2,000 codons, 12 per cent divergence, with amino-acid changes accepted at a set probability: " +
        ", ".join(f"**{r.true_omega:g} gives {r.estimated:.2f}**" for r in checks.itertuples()) +
        ". The estimator is close to unbiased over this range, which is worth establishing before pointing it at real data and believing the answer.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Zika under selection

    Now the real genomes. Pooling counts over 40 randomly chosen pairs, rather than averaging each pair's ratio, because a pair with no synonymous differences has no ratio at all.
    """)


@app.cell
def _(p14):
    whole = p14.pooled_selection()
    windows = p14.pooled_selection(40, 300)
    return whole, windows


@app.cell(hide_code=True)
def _(C, mo, plt, whole, windows):
    _fig, _ax = plt.subplots(figsize=(8.4, 3.4))
    _mid = (windows.start_codon + windows.end_codon) / 2
    _ax.bar(_mid, windows.omega, width=260, color=C["blue"], alpha=0.85)
    _ax.axhline(whole.omega.iloc[0], color=C["orange"], lw=1.8, label=f"whole polyprotein, {whole.omega.iloc[0]:.3f}")
    _ax.axhline(1.0, color="k", ls="--", lw=1.2, label="no selection on the protein")
    _ax.set(xlabel="Codon position in the polyprotein", ylabel="dN/dS", title="Selection along the Zika polyprotein", ylim=(0, 1.1)); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"Over the whole polyprotein, **dS = {whole.dS.iloc[0]:.4f} and dN = {whole.dN.iloc[0]:.4f}, so omega = {whole.omega.iloc[0]:.3f}**. Synonymous changes accumulate about {whole.dS.iloc[0] / whole.dN.iloc[0]:.0f} times faster than amino-acid changes. "
        f"Nearly every protein change that occurred was removed before it could spread, which is what **purifying selection** looks like and is the normal state of a functioning gene.\n\n"
        f"Across {len(windows)} windows of 300 codons, omega runs from **{windows.omega.min():.3f} to {windows.omega.max():.3f}**, a {windows.omega.max() / windows.omega.min():.0f}-fold range, with a median of {windows.omega.median():.3f}. "
        f"**No window exceeds 1.** There is no evidence here of positive selection on any part of the polyprotein over this period, which agrees with what was published about this outbreak.\n\n"
        f"Two cautions about the windows. The counts are small, {windows.Nd.min():.0f} to {windows.Nd.max():.0f} non-synonymous differences per window, so much of that range is sampling noise. "
        f"And a gene-wide or even window-wide omega is an average: a handful of strongly selected codons inside a conserved protein is exactly the pattern this method hides, which is why site-level models exist.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The clock

    Every genome in the set was collected on a known date, and they have all been evolving since their common ancestor. That is enough to date the ancestor, with no tree and no outside calibration.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Dating an ancestor from sampling times", [
        (r"d_{ij} = \mu\,(t_i - T) + \mu\,(t_j - T)", "Two genomes sampled at t_i and t_j have each been accumulating changes since the common ancestor at time T, along their own branch."),
        (r"d_{ij} = \mu\,(t_i + t_j) - 2\mu T", "Which is a straight line in the sum of the two sampling times, with slope μ and intercept −2μT."),
        (r"\hat{\mu} = \text{slope}, \qquad \hat{T} = \frac{-\text{intercept}}{2 \times \text{slope}}", "So regress every pairwise distance on the sum of its two dates. The rate falls out of the slope and the ancestor's date out of the ratio."),
        (r"\text{assumes: one rate on every lineage, and a star-shaped history}", "The clock hypothesis, plus the approximation that each pair's path runs through the root. Real trees have shared internal branches, which makes nearby pairs look closer than this model expects."),
    ], height=330)


@app.cell
def _(coding, p14, samples, strains):
    distances = p14.distance_matrix([coding[s] for s in strains])
    years = samples.set_index("strain").loc[strains, "year"].to_numpy()
    rate, tmrca, r_squared = p14.pairwise_clock(distances, years)
    boot = p14.clock_bootstrap()
    return boot, distances, r_squared, rate, tmrca, years


@app.cell(hide_code=True)
def _(
    C,
    boot,
    coding,
    distances,
    mo,
    np,
    plt,
    r_squared,
    rate,
    strains,
    tmrca,
    years,
):
    _iu = np.triu_indices(len(strains), 1)
    _x = years[_iu[0]] + years[_iu[1]]; _y = distances[_iu]
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.7))
    _ax[0].plot(_x, _y, "o", color=C["grey"], ms=4, alpha=0.5)
    _g = np.linspace(_x.min(), _x.max(), 50)
    _ax[0].plot(_g, rate * _g - 2 * rate * tmrca, color=C["orange"], lw=2)
    _ax[0].set(xlabel="Sum of the two sampling dates (years)", ylabel="Share of sites differing", title=f"Pairwise clock: {len(_y)} pairs")
    _ax[1].hist(boot.tmrca.clip(2008, 2017), bins=30, color=C["blue"], alpha=0.85)
    _ax[1].axvline(tmrca, color=C["orange"], lw=2)
    _ax[1].set(xlabel="Estimated date of the common ancestor", ylabel="Resamples", title="Resampling the genomes, not the pairs")
    mo.vstack([_fig, mo.md(f"The fitted rate is **{rate:.2e} substitutions per site per year**, which over {len(coding[strains[0]]):,} coding bases is about **{rate * len(coding[strains[0]]):.0f} changes per genome per year**, and the ancestor dates to **{tmrca:.2f}**, the second half of {int(tmrca)}. "
        f"Both agree with the published estimates for this lineage, which is reassuring for a calculation that is one regression on a distance matrix.\n\n"
        f"The honest part is the interval. The regression's own p-value is around 1e-10, but it is meaningless: the {len(_y)} points come from only {len(strains)} genomes, so they are far from independent, and r² is only {r_squared:.2f}. "
        f"Resampling **genomes** gives a 95 per cent interval of **{boot.tmrca.quantile(0.025):.1f} to {boot.tmrca.quantile(0.975):.1f}** for the ancestor and **{boot.rate.quantile(0.025):.1e} to {boot.rate.quantile(0.975):.1e}** for the rate: a five-year window, not a date.\n\n"
        f"One resample in {len(boot)} put the ancestor in the year **{boot.tmrca.min():.0f}**. Nothing went wrong: T is a ratio of two fitted numbers, and when the slope lands near zero the ratio explodes. Ratio estimators have heavy tails, so report the median and the percentile interval, never the mean, which here is {boot.tmrca.mean():.0f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What these two numbers rest on

    - **dN/dS assumes synonymous changes are neutral.** They are not quite: codon usage, RNA structure and splicing all act on them, and in a compact viral genome overlapping functions are common.
    - **A gene-wide omega is an average.** Strong selection on a few sites inside a conserved protein averages away to nothing. Site and branch models exist for exactly this.
    - **Saturation sets a ceiling.** Synonymous sites saturate first; beyond a few tenths of a change per site, dS is unreliable and so is the ratio.
    - **The clock assumes one rate everywhere.** Lineages in different hosts, or under different selection, tick differently, and a relative rate test should be run before trusting a single rate.
    - **Sampling is not random.** These genomes come from the places and times that were sequenced, which is not the same as the places and times the virus was.
    - **Report the uncertainty from the right unit.** Twenty genomes give 190 pairs, and treating the pairs as independent makes a five-year window look like a month.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A gene gives dN/dS = 0.05. What does that mean?",
                ["Five per cent of the gene is under selection",
                 "Amino-acid changes accumulate at a twentieth the rate of silent ones, so nearly all protein changes were removed by purifying selection",
                 "The gene is evolving twenty times slower than average",
                 "Five per cent of the observed differences changed the protein"],
                1, "Omega compares rates per site, after correcting for the differing numbers of synonymous and non-synonymous sites and for multiple hits. A value well below 1 is the signature of a functioning, constrained protein, not of weak evolution."),
        ui.quiz("A window of 300 codons shows dN/dS = 0.4 while the gene average is 0.05. What should be checked first?",
                ["Whether that window encodes a surface protein",
                 "How many differences the window actually contains, since a ratio from a handful of counts is mostly noise",
                 "Whether the Jukes-Cantor correction was applied",
                 "Whether the window boundaries align with protein domains"],
                1, "In this notebook the extreme windows rest on a few dozen differences. Windowed ratios invite over-reading, and the first question for any outlying window is how much data is under it."),
        ui.quiz("Twenty dated genomes give 190 pairwise distances, and regressing them on the summed dates gives p = 1e-10. Why is that p-value not trustworthy?",
                ["Because the distances are not normally distributed",
                 "Because each genome appears in 19 pairs, so the 190 points carry far less independent information than the regression assumes",
                 "Because the Jukes-Cantor correction was not applied to them",
                 "Because twenty genomes is too few for any analysis"],
                1, "Resampling genomes rather than pairs gave a five-year interval for the ancestor. The unit of resampling has to be the unit that was sampled."),
        mo.md("## Limits"), ui.limitations("14"),
        mo.accordion({"Exercises": mo.md("""
    1. **A relative rate test.** Pick two genomes and a third as an outgroup, and compare the two ingroup-to-outgroup distances. Under a clock they should be equal; test whether any pair in this set rejects that, and consider what multiple testing does to the answer.
    2. **Saturation by simulation.** Simulate pairs at increasing divergence with omega fixed at 0.3 and plot the estimated omega against the true divergence. At what distance does the estimate start to drift, and in which direction?
    3. **Transitions and transversions.** Jukes-Cantor assumes all changes are equally likely. Count the transition to transversion ratio in these genomes, then implement the Kimura two-parameter correction and see how much dS changes.
    4. **Site-level selection.** For each codon, pool the differences across all pairs and find the codons with non-synonymous differences but no synonymous ones. How many would you expect by chance given the gene-wide omega, and is the observed number higher?
    5. **The clock without the star.** Build a neighbour-joining tree with the algorithms of notebook A07, root it at the earliest sample, and regress root-to-tip distance on sampling date. How does the rate compare with the pairwise estimate here, and why might they differ?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form14, view14 = panel.editor("P14")
    view14
    return form14, panel


@app.cell
def _(form14, panel):
    panel.result("P14", form14)


if __name__ == "__main__":
    app.run()
