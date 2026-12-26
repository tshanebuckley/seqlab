import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="40 The gut microbiome")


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
    ui.header("40 · The gut microbiome: compositions, diversity, and many samples from few people", 55, [
        "explain why a table of relative abundances cannot be analysed like a table of measurements",
        "compute diversity within a sample and distance between samples, and lay samples out by principal coordinates",
        "show that samples from one person resemble each other far more than samples from different people",
        "test a difference between groups without counting each person many times",
    ], ["hmp2_taxonomy", "hmp2_metadata"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A microbiome study sequences the DNA of a whole community and reports, for each sample, which organisms were found and in what proportion. Notebook 10 showed the central difficulty on a toy example: a sequencer returns **proportions**, so one species growing makes every other species look smaller.

    This notebook works on real data from the Integrative Human Microbiome Project (HMP2): stool samples from people with Crohn's disease (CD), ulcerative colitis (UC) or neither (nonIBD), each person sampled about every two weeks for a year. The table gives the relative abundance of 87 bacterial species, estimated from shotgun sequencing. Nothing here is simulated.
    """)


@app.cell
def _(C, np):
    from seqlab.projects import p40

    abundance, meta = p40.load_hmp2(); X = abundance.to_numpy(); species = np.array(abundance.columns); person = meta.subject.to_numpy(); diagnosis = meta.diagnosis.to_numpy()
    per_person = meta.groupby("subject").agg(samples=("diagnosis", "size"), diagnosis=("diagnosis", "first")); groups = ["nonIBD", "UC", "CD"]; group_colour = dict(nonIBD=C["blue"], UC=C["green"], CD=C["orange"])
    return (
        X,
        diagnosis,
        group_colour,
        groups,
        meta,
        p40,
        per_person,
        person,
        species,
    )


@app.cell(hide_code=True)
def _(X, groups, mo, np, per_person):
    mo.md(f"**{len(X):,}** samples from **{len(per_person)}** people: {', '.join(f'{(per_person.diagnosis == g).sum()} {g}' for g in groups)}. The median person gave {int(per_person.samples.median())} samples (from {per_person.samples.min()} to {per_person.samples.max()}). "
          f"A sample's abundances add up to {np.median(X.sum(1)):.2f} in the median: the rest of its reads could not be assigned to one of the {X.shape[1]} species. **{(X == 0).mean():.0%}** of all entries are zero.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Diversity within a sample

    The simplest summary of a community is how many species it has and how evenly they share it. The **Shannon index** combines both:

    $$H = -\sum_i p_i \ln p_i$$

    It is 0 when one species is everything and $\ln S$ when $S$ species are equally abundant. Reduced diversity in inflammatory bowel disease is one of the most repeated findings of the field. Is it in these data?
    """)


@app.cell
def _(X, diagnosis, meta, p40, per_person, stats):
    H = p40.shannon(X); h_table = meta.assign(shannon=H); h_person = h_table.groupby("subject").shannon.mean()
    h_p_samples = stats.mannwhitneyu(H[diagnosis == "CD"], H[diagnosis == "nonIBD"]).pvalue
    h_p_people = stats.mannwhitneyu(h_person[per_person.diagnosis == "CD"], h_person[per_person.diagnosis == "nonIBD"]).pvalue
    return H, h_p_people, h_p_samples, h_person


@app.cell(hide_code=True)
def _(
    H,
    diagnosis,
    group_colour,
    groups,
    h_p_people,
    h_p_samples,
    h_person,
    per_person,
    plt,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for _a, _vals, _t in ((_ax[0], [H[diagnosis == g] for g in groups], f"Every sample a point: CD against nonIBD, p = {h_p_samples:.1g}"), (_ax[1], [h_person[per_person.diagnosis == g].to_numpy() for g in groups], f"Every person a point: p = {h_p_people:.2g}")):
        _parts = _a.violinplot(_vals, showmedians=True, showextrema=False)
        for _b, _g in zip(_parts["bodies"], groups): _b.set_facecolor(group_colour[_g]); _b.set_alpha(0.7)
        _parts["cmedians"].set_color("k"); _a.set_xticks([1, 2, 3], [f"{g}\n(n = {len(v):,})" for g, v in zip(groups, _vals)]); _a.set_title(_t, fontsize=10)
    _ax[0].set_ylabel("Shannon diversity"); _fig


@app.cell(hide_code=True)
def _(H, diagnosis, groups, h_p_people, h_p_samples, mo, np, per_person):
    mo.md(f"The medians are {', '.join(f'{g} {np.median(H[diagnosis == g]):.2f}' for g in groups)}: lower in disease, as expected. Look at the two p-values. With every sample as a point, the test has {int((diagnosis == 'CD').sum() + (diagnosis == 'nonIBD').sum()):,} observations and reports p = {h_p_samples:.1g}. "
          f"With one average per person it has {int(per_person.diagnosis.isin(['CD', 'nonIBD']).sum())} and reports p = {h_p_people:.2g}. The difference between people is the same in both; only the claimed amount of evidence changed. Section 3 shows which one is right.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Distance between samples

    To compare whole communities, choose a distance between two samples. The classic is **Bray-Curtis**: the share of the two compositions that does not overlap,

    $$d(a, b) = \frac{\sum_i |a_i - b_i|}{\sum_i (a_i + b_i)}.$$

    It is 0 for identical samples and 1 for samples with no species in common. **Principal coordinates** then place the samples in a plane so that distances in the plane match the given distances as well as two dimensions allow.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From a table of distances to coordinates", [
        (r"D_{ij}\ \text{given};\quad \text{wanted: points } y_i \text{ with } \lVert y_i - y_j\rVert \approx D_{ij}", "Only distances are known, not positions."),
        (r"\lVert y_i-y_j\rVert^2 = y_i^\top y_i + y_j^\top y_j - 2\,y_i^\top y_j", "Squared distances are made of inner products."),
        (r"B = -\tfrac12\, J D^{(2)} J,\qquad J = I - \tfrac1n \mathbf 1\mathbf 1^\top", "Centring the squared distances twice removes the first two terms and leaves the inner products B = Y Yᵀ of centred points."),
        (r"B = V \Lambda V^\top", "Decompose B into eigenvectors and eigenvalues."),
        (r"Y = V_k \Lambda_k^{1/2}", "Coordinates on the first k axes. With Euclidean distances this is exactly principal components analysis."),
        (r"\text{share of axis } a = \frac{\lambda_a}{\sum_{\lambda>0}\lambda}", "Bray-Curtis is not a Euclidean distance, so some eigenvalues are negative: no set of points reproduces it exactly."),
    ])


@app.cell
def _(X, mo, np, p40, per_person, person):
    D = p40.bray_curtis(X); coords, axis_share = p40.pcoa(D, 3)
    same_person = person[:, None] == person[None, :]; upper = np.triu_indices(len(D), 1)
    within_d, between_d = D[upper][same_person[upper]], D[upper][~same_person[upper]]
    person_ui = mo.ui.dropdown(sorted(per_person.index[per_person.samples >= 15]), value=sorted(per_person.index[per_person.samples >= 15])[0], label="Highlight one person")
    person_ui
    return D, axis_share, between_d, coords, person_ui, within_d


@app.cell(hide_code=True)
def _(
    C,
    axis_share,
    between_d,
    coords,
    diagnosis,
    group_colour,
    groups,
    np,
    per_person,
    person,
    person_ui,
    plt,
    within_d,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for _g in groups: _m = diagnosis == _g; _ax[0].scatter(coords[_m, 0], coords[_m, 1], s=4, alpha=0.35, color=group_colour[_g], label=_g)
    _one = person == person_ui.value; _ax[0].scatter(coords[_one, 0], coords[_one, 1], s=40, facecolor="none", edgecolor="k", lw=1.2, label=f"{person_ui.value} ({_one.sum()} samples, {per_person.diagnosis[person_ui.value]})")
    _ax[0].set(xlabel=f"Coordinate 1 ({axis_share[0]:.0%} of the variation)", ylabel=f"Coordinate 2 ({axis_share[1]:.0%})", title="Principal coordinates of Bray-Curtis distances"); _ax[0].legend(fontsize=7, markerscale=1.5)
    _b = np.linspace(0, 1, 51); _ax[1].hist(between_d, bins=_b, density=True, color=C["grey"], alpha=0.7, label=f"Different people (median {np.median(between_d):.2f})"); _ax[1].hist(within_d, bins=_b, density=True, color=C["blue"], alpha=0.7, label=f"Same person (median {np.median(within_d):.2f})")
    _ax[1].set(xlabel="Bray-Curtis distance between two samples", ylabel="Density", title="Who is close to whom"); _ax[1].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(axis_share, between_d, mo, np, within_d):
    mo.md(f"The first two axes carry only {axis_share[0] + axis_share[1]:.0%} of the variation, so the plane is a rough picture: gut communities differ along many directions. The three diagnoses overlap almost completely. "
          f"What does stand out is the person. Pick different people in the list: one person's samples sit together. Two samples from the **same person** differ by {np.median(within_d):.2f} in the median, two from **different people** by {np.median(between_d):.2f}. "
          f"A sample is closer to another sample of its own person than to a random sample of someone else in {(within_d[:, None] < np.random.default_rng(0).choice(between_d, 2000)[None, :]).mean():.0%} of comparisons.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Testing a difference, when samples come in families

    Do the communities of the three diagnoses differ? The standard test is **PERMANOVA**. Its statistic, a pseudo-F, compares the distances between groups with the distances within groups. Its p-value comes from shuffling the labels and asking how often chance does as well.

    Everything depends on **what is shuffled**. Shuffling single samples assumes that any sample could as well have had another label. Here a sample cannot: all samples of a person share that person's diagnosis, and section 2 showed that they also share that person's community. The honest shuffle moves labels **between people**.
    """)


@app.cell
def _(mo):
    perm_ui = mo.ui.dropdown({"199": 199, "499": 499, "999": 999}, value="499", label="Number of shuffles")
    perm_ui
    return (perm_ui,)


@app.cell
def _(D, diagnosis, np, p40, pd, per_person, perm_ui, person):
    thin = np.arange(0, len(D), 2); D_thin, lab_thin, person_thin = D[np.ix_(thin, thin)], diagnosis[thin], person[thin]
    f_observed = p40.pseudo_f(D_thin, lab_thin); _r = np.random.default_rng(0)
    p_samples = (1 + sum(p40.pseudo_f(D_thin, _r.permutation(lab_thin)) >= f_observed for _ in range(perm_ui.value))) / (1 + perm_ui.value)
    p_people = p40.permanova(D_thin, lab_thin, person_thin, perm_ui.value, np.random.default_rng(0))
    # the same two tests when there is nothing to find: give every person a random label
    null_rows = []
    for _seed in range(20):
        _rr = np.random.default_rng(_seed); _people, _inv = np.unique(person_thin, return_inverse=True); _fake = _rr.permutation(per_person.diagnosis[_people].to_numpy())[_inv]; _f = p40.pseudo_f(D_thin, _fake)
        null_rows.append(dict(by_sample=(1 + sum(p40.pseudo_f(D_thin, _rr.permutation(_fake)) >= _f for _ in range(99))) / 100, by_person=p40.permanova(D_thin, _fake, person_thin, 99, _rr)))
    null_table = pd.DataFrame(null_rows)
    return f_observed, null_table, p_people, p_samples, thin


@app.cell(hide_code=True)
def _(f_observed, mo, null_table, p_people, p_samples, perm_ui, thin):
    mo.vstack([mo.hstack([mo.stat(f"{f_observed:.1f}", label="Pseudo-F, three diagnoses", caption=f"{len(thin)} samples (every second one)"), mo.stat(f"{p_samples:.3f}", label="p, shuffling samples", caption=f"smallest possible: {1 / (1 + perm_ui.value):.3f}"),
                          mo.stat(f"{p_people:.3f}", label="p, shuffling people", caption="labels move between people")], justify="start", gap=2),
               mo.md(f"**A check with no effect in it.** Give every person a random diagnosis, so that nothing is true, and run both tests; repeat 20 times. Shuffling samples declares a difference (p < 0.05) in **{(null_table.by_sample < 0.05).sum()} of 20** runs. Shuffling people does so in **{(null_table.by_person < 0.05).sum()} of 20**. "
                     "A test that finds an effect in random labels nearly every time is not measuring evidence.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The sample-level test is not slightly optimistic. It is wrong by a wide margin, because it counts a dozen near-copies of each person as a dozen independent observations. This is the same error as treating the cells of one donor as replicates (notebook 18), and it is common in published microbiome work.

    ## 4. Which species differ?

    Compare Crohn's disease with nonIBD, species by species. Two things have to be decided first.

    - **The scale.** A relative abundance going down may mean that the species shrank or that others grew. The centred log-ratio (notebook 30 used it for antibody tags) expresses each species relative to the geometric mean of the sample, after adding a small number to the zeros.
    - **The unit.** Per sample, or per person (the average over that person's samples)?
    """)


@app.cell
def _(X, diagnosis, np, p40, pd, per_person, person, species, stats, ui):
    clr_values = p40.clr(X); is_cd, is_ctrl = diagnosis == "CD", diagnosis == "nonIBD"
    p_by_sample = np.array([stats.mannwhitneyu(clr_values[is_cd, j], clr_values[is_ctrl, j]).pvalue for j in range(X.shape[1])])
    clr_person = pd.DataFrame(clr_values).groupby(person).mean(); dx_person = per_person.diagnosis[clr_person.index].to_numpy(); cd_p, ctrl_p = clr_person[dx_person == "CD"].to_numpy(), clr_person[dx_person == "nonIBD"].to_numpy()
    p_by_person = np.array([stats.mannwhitneyu(cd_p[:, j], ctrl_p[:, j]).pvalue for j in range(X.shape[1])])
    species_table = pd.DataFrame(dict(species=species, difference_in_clr=(cd_p.mean(0) - ctrl_p.mean(0)).round(2), q_by_person=ui.bh(p_by_person), q_by_sample=ui.bh(p_by_sample))).sort_values("q_by_person").reset_index(drop=True)
    return cd_p, ctrl_p, species_table


@app.cell(hide_code=True)
def _(C, cd_p, ctrl_p, mo, np, plt, species_table):
    _fig, _ax = plt.subplots(figsize=(6.5, 4)); _ax.scatter(-np.log10(species_table.q_by_sample), -np.log10(species_table.q_by_person), s=14, color=C["blue"]); _lim = -np.log10(species_table.q_by_sample.min()) * 1.05
    _ax.plot([0, _lim], [0, _lim], color=C["grey"], lw=0.8); _ax.axhline(-np.log10(0.05), color=C["orange"], ls="--", lw=0.8); _ax.axvline(-np.log10(0.05), color=C["orange"], ls="--", lw=0.8)
    _ax.set(xlabel="−log10 q, every sample a point", ylabel="−log10 q, every person a point", title="The same 87 species, tested two ways (dashed: 5% false discovery rate)")
    mo.vstack([_fig, mo.md(f"At a false discovery rate of 5%, the sample-level test reports **{(species_table.q_by_sample < 0.05).sum()} of {len(species_table)}** species as different between Crohn's disease and nonIBD. With one value per person ({len(cd_p)} against {len(ctrl_p)} people) it is **{(species_table.q_by_person < 0.05).sum()}**. "
                           "The table lists them, strongest first; a positive difference means relatively more in Crohn's disease."),
               mo.ui.table(species_table.head(15).assign(q_by_person=lambda d: d.q_by_person.map("{:.2g}".format), q_by_sample=lambda d: d.q_by_sample.map("{:.2g}".format)), selection=None, page_size=15)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Averaging per person is the bluntest correct method: it throws away the timing of the samples and weighs a person with 3 samples like one with 25. Mixed models with a random effect per person use the data better and are what tools such as MaAsLin apply. They answer the same question with the same unit, the person.

    What none of these analyses can say is **why** a species differs. Diet, medication (many patients take antibiotics, which is recorded in this table), inflammation itself and stool consistency all change the community. A difference between patients and controls is a property of the two groups, not yet of the disease.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Species A doubles its absolute number and nothing else changes. In relative abundances,",
                ["only A changes", "A goes up and every other species goes down", "nothing changes", "all species go up"], 1,
                "Proportions sum to one. The fall of the others is arithmetic, not biology."),
        ui.quiz("A study has 1,000 samples from 20 people, 10 patients and 10 controls. For a comparison of patients with controls, the sample size is closest to",
                ["1,000", "500", "28", "10"], 2,
                "The diagnosis belongs to the person, and a person's samples resemble each other. Twenty people carry the evidence."),
        ui.quiz("The first two principal coordinates explain 16% of the variation, and two groups overlap in the plot. What follows?",
                ["The groups do not differ", "Nothing certain: the plane shows a small part of the distances, and a test on all distances is needed", "The distance is wrong", "The groups differ strongly"], 1,
                "A plane is a picture of the largest directions of variation, which need not be the ones that separate the groups."),
        ui.quiz("A permutation test shuffles sample labels in a study with repeated samples per person and returns p = 0.001. What is the first thing to check?",
                ["The number of permutations", "Whether labels should have been shuffled between people instead", "The colour scheme", "The sequencing depth"], 1,
                "With random labels per person, the sample-level shuffle in this notebook finds an 'effect' in most runs."),
        mo.md("## Limits"), ui.limitations("40"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Repeat section 3 for Crohn's disease against nonIBD only, and for ulcerative colitis against nonIBD. Which difference is clearer?
    2. Replace Bray-Curtis by the Euclidean distance between centred log-ratios (the Aitchison distance). Do within-person and between-person distances separate more or less? Does the test change?
    3. Many people have samples taken during antibiotic treatment (`meta.antibiotics`). Within each such person, compare the Shannon diversity of samples with and without antibiotics. Why is the within-person comparison the strong one here?
    4. The pseudocount in the centred log-ratio is a choice. Change it by a factor of 100 in each direction. Which species' results depend on it, and what do those species have in common?
    5. How stable is a person? Plot the distance between two samples of the same person against the number of visits between them.
    6. **Real tools:** QIIME 2 and DADA2 (from reads to tables, 16S), MetaPhlAn and Kraken (shotgun), phyloseq and vegan (`adonis2` with `strata` or permutation blocks), MaAsLin, ANCOM-BC and ALDEx2 (differential abundance for compositions), scikit-bio.
    """)})])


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
