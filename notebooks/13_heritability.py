import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="13 Heritability")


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
    return C, data, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("13 · Heritability: how much of a trait's variation do genotypes explain?", 55, [
        "define heritability as a ratio of variances and estimate it from unrelated people",
        "estimate it two ways, by Haseman-Elston regression and by maximum likelihood, and check both on data where nothing is heritable",
        "see how ancestry differences fake heritability",
        "work out why precise estimates need tens of thousands of people",
        "recover heritability from association statistics alone with LD score regression",
    ], ["geuvadis_pgen", "geuvadis_pvar", "geuvadis_psam", "geuvadis_expr", "geuvadis_cov"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A genome-wide association study finds the variants with detectable effects. **Heritability** asks a different question: taking all variants together, detected or not, how much of the variation in a trait between people goes with variation in their genotypes? It is a ratio, between 0 and 1:

    $$h^2 = \frac{\text{variance explained by genotypes}}{\text{total variance of the trait}}$$

    It is the ceiling for any genetic predictor (the polygenic scores of notebook 12), and the gap between it and what the significant variants explain is the 'missing heritability'.

    The traits here are real and small: the expression levels of the 301 genes on chromosome 18 in 445 people (GEUVADIS), and the genotypes within a million bases of each gene. This **cis-heritability** is the quantity behind every expression predictor used to link genes to disease. One section at the end uses simulated traits, and says so.
    """)


@app.cell
def _():
    from seqlab.projects import p13, p12

    chr18 = p13.load_chr18(); Z = chr18["Z"]; n_people, n_variants = Z.shape; tss = chr18["tss"]; pos = chr18["pos"]; estimates = p13.cis_estimates("corrected"); null_estimates = p13.cis_estimates("permuted")
    return (
        Z,
        chr18,
        estimates,
        n_people,
        n_variants,
        null_estimates,
        p12,
        p13,
        pos,
        tss,
    )


@app.cell(hide_code=True)
def _(estimates, mo, n_people, n_variants):
    mo.md(f"**{n_people} people, {n_variants:,} variants** (every eighth variant of chromosome 18), **{len(estimates)} genes** with at least 50 variants within 1 Mb. Known covariates (ancestry components, sex) and the hidden factors of notebook 45 have been regressed out of genotypes and expression.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Relatedness without relatives

    Classical estimates come from families: twins, parents and children. The idea carries over to strangers. Even unrelated people differ in how many alleles they happen to share, and with thousands of variants that sharing can be measured. If a trait is heritable, pairs of people who are slightly more alike in genotype should be slightly more alike in the trait.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From a sum of small effects to a variance ratio", [
        (r"y = Z\beta + e", "A standardised trait y, standardised genotypes Z (people × M variants), one small effect per variant, and everything else in e."),
        (r"\beta_m \sim \mathcal N\!\left(0, \tfrac{h^2}{M}\right),\qquad e_i \sim \mathcal N(0,\, 1-h^2)", "No single effect is estimated. All M effects are drawn from one distribution whose total variance is h²."),
        (r"\operatorname{Cov}(y) = h^2\,\frac{ZZ^\top}{M} + (1-h^2)\,I = h^2 K + (1-h^2)\,I", "K is the genetic relatedness matrix: K_ij is the average product of two people's standardised genotypes."),
        (r"\mathbb E[\,y_i\,y_j\,] = h^2\,K_{ij}\quad (i \ne j)", "So the product of two people's trait values is, on average, h² times their relatedness. Regressing one on the other gives h² (Haseman-Elston)."),
        (r"\hat h^2_{HE} = \frac{\sum_{i<j} K_{ij}\,y_i y_j}{\sum_{i<j} K_{ij}^2}", "The regression slope through the origin, over all pairs of people."),
        (r"\hat h^2_{ML} = \arg\max_h\ \mathcal N\big(y \mid 0,\ \sigma^2[hK + (1-h)I]\big)", "Or fit the covariance model by maximum likelihood (the approach of GCTA). It uses the data more efficiently and keeps the answer between 0 and 1."),
    ])


@app.cell
def _(estimates, mo):
    ranked = estimates[(estimates.he > -0.05) & (estimates.he < 1)].sort_values("reml"); menu = {f"{g} (strongly heritable)": g for g in ranked.gene.iloc[-3:][::-1]} | {f"{g} (moderately)": g for g in ranked.gene.iloc[len(ranked) * 3 // 4: len(ranked) * 3 // 4 + 2]} | {f"{g} (not detectably)": g for g in ranked.gene.iloc[:2]}
    gene_ui = mo.ui.dropdown(menu, value=next(iter(menu)), label="Gene")
    gene_ui
    return (gene_ui,)


@app.cell
def _(Z, chr18, gene_ui, n_people, np, p13, pd, pos, tss):
    chosen = gene_ui.value; _g = int(np.flatnonzero(chr18["genes"] == chosen)[0]); near = np.abs(pos - tss[_g]) < 1_000_000; K_gene = p13.grm(Z[:, near]); y_gene = chr18["Y"][_g]
    pair_i, pair_j = np.triu_indices(n_people, 1); k_pairs = K_gene[pair_i, pair_j]; product = y_gene[pair_i] * y_gene[pair_j]; he_gene = p13.haseman_elston(K_gene, y_gene); reml_gene = p13.reml_h2(K_gene, y_gene)
    _s, _U = np.linalg.eigh(K_gene); _yt = (_U.T @ y_gene) ** 2; grid = np.arange(1000) / 1000; _v = np.clip(grid[:, None] * _s + (1 - grid[:, None]), 1e-12, None); curve = -0.5 * (np.log(_v).sum(1) + n_people * np.log((_yt / _v).mean(1)))
    _edges = np.quantile(k_pairs, np.linspace(0, 1, 21)); _bin = np.clip(np.digitize(k_pairs, _edges) - 1, 0, 19); binned = pd.DataFrame(dict(k=[k_pairs[_bin == b].mean() for b in range(20)], p=[product[_bin == b].mean() for b in range(20)]))
    return binned, chosen, curve, grid, he_gene, k_pairs, near, reml_gene


@app.cell(hide_code=True)
def _(
    C,
    binned,
    chosen,
    curve,
    grid,
    he_gene,
    k_pairs,
    mo,
    near,
    np,
    plt,
    reml_gene,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); _ax[0].plot(binned.k, binned.p, "o", color=C["blue"]); _x = np.array([k_pairs.min(), k_pairs.max()]); _ax[0].plot(_x, he_gene * _x, color=C["orange"], label=f"slope = {he_gene:.2f}")
    _ax[0].set(xlabel="Relatedness of the pair in this region (K)", ylabel="Mean product of their expression values", title=f"{chosen}: {len(k_pairs):,} pairs in 20 bins"); _ax[0].legend(fontsize=8)
    _ax[1].plot(grid, curve - curve.max(), color=C["blue"]); _ax[1].axvline(reml_gene, color=C["orange"], ls="--"); _ax[1].set(xlabel="h²", ylabel="Log-likelihood (relative to its maximum)", ylim=(-12, 0.5), title=f"Maximum likelihood: h² = {reml_gene:.2f}")
    mo.vstack([_fig, mo.md(f"For this gene, {int(near.sum())} variants lie within 1 Mb. Pairs of people who share more alleles there have more similar expression: the slope over all {len(k_pairs):,} pairs is **{he_gene:.2f}**, and maximum likelihood gives **{reml_gene:.2f}**. "
                           f"The width of the likelihood curve shows the uncertainty: values of h² within 2 log-units of the top run from {grid[curve > curve.max() - 2].min():.2f} to {grid[curve > curve.max() - 2].max():.2f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. All genes, and a check with nothing in it

    A method that estimates a variance can easily report one where there is none. The control: shuffle the people in the expression data, which breaks every link between genotype and expression, and run the identical analysis.
    """)


@app.cell
def _(estimates, np, null_estimates, pd):
    he_threshold = null_estimates.he.quantile(0.95); detected = (estimates.he > he_threshold).mean(); above_one = int((estimates.he > 1).sum()); method_r = np.corrcoef(estimates.he, estimates.reml)[0, 1]
    summary = pd.DataFrame({"Real data": dict(mean_he=estimates.he.mean(), median_he=estimates.he.median(), mean_ml=estimates.reml.mean(), best_single_variant=estimates.top_r2.mean()), "People shuffled": dict(mean_he=null_estimates.he.mean(), median_he=null_estimates.he.median(), mean_ml=null_estimates.reml.mean(), best_single_variant=null_estimates.top_r2.mean())}).T
    return above_one, detected, method_r, summary


@app.cell(hide_code=True)
def _(
    C,
    above_one,
    detected,
    estimates,
    method_r,
    mo,
    np,
    null_estimates,
    plt,
    summary,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); _b = np.linspace(-0.2, 1.2, 57)
    _ax[0].hist(np.clip(estimates.he, -0.2, 1.2), bins=_b, color=C["blue"], alpha=0.75, label="Real"); _ax[0].hist(null_estimates.he, bins=_b, color=C["grey"], alpha=0.8, label="People shuffled"); _ax[0].set(xlabel="Haseman-Elston estimate of cis-heritability", ylabel="Genes", title="301 genes"); _ax[0].legend(fontsize=8)
    _ax[1].scatter(estimates.top_r2, estimates.reml, s=10, color=C["blue"]); _ax[1].plot([0, 0.8], [0, 0.8], color=C["grey"], lw=0.8); _ax[1].set(xlabel="Variance explained by the best single variant (r²)", ylabel="Maximum-likelihood h²", title="All variants together against the best one")
    mo.vstack([_fig, mo.ui.table(summary.round(3).rename(columns=dict(mean_he="mean, Haseman-Elston", median_he="median, Haseman-Elston", mean_ml="mean, maximum likelihood", best_single_variant="mean r² of best single variant")).reset_index(names=""), selection=None),
               mo.md(f"**The control behaves.** With people shuffled the Haseman-Elston estimates centre on {null_estimates.he.mean():.3f} with a spread of {null_estimates.he.std():.3f}; that spread is the noise of one gene's estimate at this sample size. "
                     f"Maximum likelihood cannot go below zero, so its average under the null is slightly positive ({null_estimates.reml.mean():.3f}).\n\n"
                     f"**The real data.** The mean cis-heritability of expression is **{estimates.he.mean():.2f}** (Haseman-Elston) or {estimates.reml.mean():.2f} (maximum likelihood), with a median of {estimates.he.median():.2f}: a few genes are strongly heritable and most only slightly. "
                     f"{detected:.0%} of genes lie above the 95th percentile of the shuffled control. The two estimators agree on which genes are heritable (correlation {method_r:.2f}).\n\n"
                     f"**Two warnings in these numbers.** {above_one} genes have a Haseman-Elston estimate above 1, which no variance ratio can be. The model assumes many small effects spread evenly over the variants; a gene with one strong eQTL in a block of tightly linked variants breaks that, and the regression overshoots. "
                     f"And the 'best single variant' is flattering: it explains {estimates.top_r2.mean():.3f} of the variance on average, but picking the best of about a thousand variants gives {null_estimates.top_r2.mean():.3f} even in the shuffled data.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Ancestry fakes heritability

    These 445 people come from five populations, four European and one West African. Allele frequencies differ between populations at most variants, so the relatedness matrix of any region mostly says who shares ancestry with whom. Anything else that differs between the populations, including how and where the cell lines were made, then looks heritable.

    The cleanest demonstration uses a trait with **no genetic cause at all**: a number that depends only on which population a person belongs to, plus noise.
    """)


@app.cell
def _(Z, chr18, data, n_people, np, p12, p13, pd, pos, tss):
    _ids, yoruba = p12.people(); _r = np.random.default_rng(0); fake = np.where(yoruba, 1.0, 0.0) + _r.normal(0, 1, n_people); fake = (fake - fake.mean()) / fake.std()
    _cov = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[list(_ids)].to_numpy(float).T; fake_adjusted = p13._residual(fake[:, None], _cov)[:, 0]; fake_adjusted = fake_adjusted / fake_adjusted.std()
    windows = [np.abs(pos - t) < 1_000_000 for t in tss[::6]]; windows = [w for w in windows if w.sum() >= 50]
    fake_raw = np.array([p13.haseman_elston(p13.grm(chr18["Z_raw"][:, w]), fake) for w in windows]); fake_fixed = np.array([p13.haseman_elston(p13.grm(Z[:, w]), fake_adjusted) for w in windows])
    uncorrected = p13.cis_estimates("uncorrected")
    return fake_fixed, fake_raw, uncorrected, windows, yoruba


@app.cell(hide_code=True)
def _(estimates, fake_fixed, fake_raw, mo, uncorrected, windows, yoruba):
    mo.md(f"The invented trait differs between the West African sample ({int(yoruba.sum())} people) and the rest, and has nothing to do with chromosome 18. Estimated from the raw genotypes of {len(windows)} regions along the chromosome, its 'heritability' is **{fake_raw.mean():.2f}** on average (from {fake_raw.min():.2f} to {fake_raw.max():.2f}). "
          f"Every region of the genome 'explains' it, because every region carries the ancestry signal. After regressing the ancestry components out of trait and genotypes, the estimate is {fake_fixed.mean():.3f}.\n\n"
          f"For the real expression data the correction changes the answer too: the mean Haseman-Elston estimate is {uncorrected.he.mean():.2f} without it and {estimates.he.mean():.2f} with it. "
          "Ancestry components remove the broad structure. They do not remove finer structure, family relatedness or the tendency of partners to resemble each other, each of which biases estimates in real studies. Heritability in a mixed sample is not a well-defined quantity in the first place: the ratio depends on the population it is computed in.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Why so many people are needed

    The regression of section 1 has one predictor: the relatedness of each pair. How precisely the slope is known depends on how much that predictor varies. Under the null, the standard error of the Haseman-Elston estimate is close to $1/\sqrt{\sum_{i<j}K_{ij}^2}$.
    """)


@app.cell
def _(Z, n_people, np, p13, pd, windows):
    def precision(K): return 1 / np.sqrt((K[np.triu_indices(len(K), 1)] ** 2).sum())
    K_chromosome = p13.grm(Z); se_cis = np.median([precision(p13.grm(Z[:, w])) for w in windows[:20]]); se_chromosome = precision(K_chromosome); spread_cis = np.median([p13.grm(Z[:, w])[np.triu_indices(n_people, 1)].std() for w in windows[:20]]); spread_chromosome = K_chromosome[np.triu_indices(n_people, 1)].std()
    needed = pd.DataFrame([dict(people=n, standard_error=se_chromosome * n_people / n) for n in (445, 2_000, 10_000, 50_000, 200_000)])
    return needed, se_chromosome, se_cis, spread_chromosome, spread_cis


@app.cell(hide_code=True)
def _(
    mo,
    needed,
    null_estimates,
    se_chromosome,
    se_cis,
    spread_chromosome,
    spread_cis,
):
    mo.hstack([mo.ui.table(needed.assign(standard_error=needed.standard_error.map("{:.3f}".format)).rename(columns=dict(standard_error="standard error of h² (whole chromosome 18)")), selection=None),
               mo.md(f"Within one megabase, two strangers' relatedness varies with a standard deviation of {spread_cis:.3f}: a region holds few independent blocks, so chance sharing is large. That gives a standard error near **{se_cis:.3f}**, in line with the spread of {null_estimates.he.std():.3f} seen in the shuffled control. "
                     f"Using all of chromosome 18, relatedness between strangers varies by only {spread_chromosome:.3f}, and the standard error rises to **{se_chromosome:.2f}**. For the whole genome the variation is smaller still. "
                     f"The number of pairs grows with the square of the sample, so the standard error falls in proportion to 1/n (table). A commonly quoted rule for whole-genome estimates in unrelated people is a standard error of about 316/n: 0.7 for 445 people, 0.03 for ten thousand. "
                     "This is why cis-heritability of expression can be studied in hundreds of people and the heritability of height needed tens of thousands.")], widths=[1, 1.6])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. From summary statistics: LD score regression

    Individual genotypes of a hundred thousand people are rarely shared. Association statistics, one number per variant, usually are. **LD score regression** estimates heritability from those alone. A variant in a large block of correlated neighbours 'tags' more of the genome, so under a polygenic model it collects more signal. Confounding such as ancestry differences, in contrast, inflates all variants alike.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why association statistics grow with LD", [
        (r"\chi^2_j = N\,\hat r_j^{\,2}", "The association statistic of variant j: sample size times the squared correlation between variant and trait."),
        (r"\ell_j = \sum_k r^2_{jk}", "The LD score: the summed squared correlation of variant j with all variants nearby, itself included."),
        (r"\mathbb E[\chi^2_j] = \frac{N h^2}{M}\,\ell_j + 1 + N a", "Each variant picks up the effects of everything it is correlated with (first term). Confounding adds the same amount a to every variant, whatever its LD (last term)."),
        (r"\text{slope} \Rightarrow h^2 = \text{slope}\cdot\frac{M}{N},\qquad \text{intercept} - 1 \Rightarrow \text{confounding}", "Regress χ² on LD score across variants. The slope is heritability; an intercept above 1 is inflation that is not polygenic signal."),
    ])


@app.cell
def _(Z, n_people, n_variants, np, p13, pd, pos):
    ld = p13.ld_scores(Z, pos, 1_000_000); _r = np.random.default_rng(0); runs = []
    for _h in (0.5, 0.0):
        for _k in range(30):
            _beta = np.zeros(n_variants); _c = _r.choice(n_variants, 2000, replace=False); _beta[_c] = _r.normal(0, 1, 2000); _gen = Z @ _beta; _y = np.sqrt(_h) * (_gen - _gen.mean()) / _gen.std() + np.sqrt(1 - _h) * _r.normal(0, 1, n_people); _y = (_y - _y.mean()) / _y.std()
            _chi = n_people * (Z.T @ _y / n_people) ** 2; _i, _est = p13.ldsc(_chi, ld, n_people); runs.append(dict(true_h2=_h, intercept=_i, estimate=_est, mean_chi2=_chi.mean()))
            if _h == 0.5 and _k == 0: example_chi = _chi
    runs = pd.DataFrame(runs); ldsc_summary = runs.groupby("true_h2").agg(mean_estimate=("estimate", "mean"), spread=("estimate", "std"), mean_intercept=("intercept", "mean"), mean_chi2=("mean_chi2", "mean")).sort_index(ascending=False)
    return ld, ldsc_summary, runs


@app.cell(hide_code=True)
def _(C, ld, ldsc_summary, mo, n_people, np, plt, runs):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _ax[0].hist(ld, bins=50, color=C["blue"]); _ax[0].set(xlabel="LD score (real genotypes, chromosome 18)", ylabel="Variants", title=f"LD scores: median {np.median(ld):.0f}, up to {ld.max():.0f}")
    for _h, _col in ((0.5, C["orange"]), (0.0, C["grey"])): _ax[1].hist(runs.estimate[runs.true_h2 == _h], bins=np.linspace(-1.5, 2, 29), color=_col, alpha=0.7, label=f"true h² = {_h}")
    _ax[1].set(xlabel="LD score regression estimate of h²", ylabel="Simulated traits", title="30 simulated traits each, 445 people"); _ax[1].legend(fontsize=8)
    mo.vstack([mo.md("The LD scores below are computed from the real genotypes. **The traits are simulated**: 2,000 causal variants drawn at random on chromosome 18 with a known heritability, so that the estimate can be compared with the truth."), _fig,
               mo.ui.table(ldsc_summary.round(2).reset_index().rename(columns=dict(true_h2="true h²", mean_estimate="mean estimate", spread="spread of estimates", mean_intercept="mean intercept", mean_chi2="mean χ²")), selection=None),
               mo.md(f"On average the method is right: {ldsc_summary.mean_estimate.iloc[0]:.2f} for a true value of 0.5, and {ldsc_summary.mean_estimate.iloc[1]:.2f} for a true value of 0. Any single estimate is useless: the spread is **{ldsc_summary.spread.iloc[0]:.2f}**. "
                     f"With {n_people} people the mean χ² is {ldsc_summary.mean_chi2.iloc[0]:.2f} against 1 under the null, a signal far too faint to regress on. Published analyses use association statistics from tens or hundreds of thousands of people, where the mean χ² is well above 1 and the standard error is a few percent. "
                     f"The intercept averages {ldsc_summary.mean_intercept.iloc[0]:.2f} for the heritable traits although nothing confounds them: with so few people and causal variants on one chromosome, the line is too poorly determined for its intercept to be read either. "
                     "The method's strength is not precision. It needs no individual data, and its intercept separates polygenic signal from confounding, which the inflation factor of notebook 10 cannot.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What heritability is not

    - **Not a property of a person.** It describes variation in a population. 'Height is 80% heritable' does not mean 80% of anyone's height comes from genes.
    - **Not fixed.** It is a ratio. Make the environment more uniform and heritability rises; make it more varied and it falls, with no change in any gene.
    - **Not a measure of importance or of changeability.** A highly heritable trait can respond strongly to the environment (short sight, height over the last century).
    - **Not transferable between populations**, and silent about the causes of differences *between* groups.
    - **Not all the same number.** Estimates from common variants in unrelated people are lower than estimates from twins, because rare variants and non-additive effects are missed, and because family studies can be inflated by shared environment.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("The Haseman-Elston estimate of h² is the slope of a regression. Of what on what?",
                ["The trait on the number of risk alleles", "The product of two people's trait values on their genetic relatedness, over all pairs", "Relatedness on distance", "The trait on ancestry"], 1,
                "If the trait is heritable, pairs who share more alleles have more similar values. The slope of that relation is h²."),
        ui.quiz("A trait that depends only on which population a person comes from has an estimated heritability of 0.3 in a mixed sample. Why?",
                ["It is 30% genetic", "Relatedness in a mixed sample mostly reflects ancestry, so anything that differs between populations appears heritable", "The sample is too small", "The estimator is biased downwards"], 1,
                "Allele sharing tracks ancestry at every locus. Without correction, environment and ancestry cannot be told apart."),
        ui.quiz("Doubling the number of unrelated people does what to the standard error of a relatedness-based estimate?",
                ["Divides it by √2", "Roughly halves it", "Leaves it unchanged", "Divides it by 4"], 1,
                "Information comes from pairs, and the number of pairs grows with n². The standard error falls as 1/n."),
        ui.quiz("In LD score regression the intercept is 1.15 and the slope is clearly positive. What does that say?",
                ["No heritability", "A polygenic signal, plus some inflation that does not depend on LD, such as residual population structure", "The trait is monogenic", "The LD scores are wrong"], 1,
                "The slope carries the heritability. An intercept above 1 is inflation shared by all variants, the signature of confounding."),
        ui.quiz("A trait has a heritability of 0.8. Which statement follows?",
                ["80% of a person's trait value is due to genes", "In that population and environment, 80% of the variance between people goes with genetic differences", "The trait cannot be changed by the environment", "Group differences in the trait are 80% genetic"], 1,
                "Heritability is a ratio of variances in one population at one time. It says nothing about individuals, malleability or groups."),
        mo.md("## Limits"), ui.limitations("13"),
        mo.accordion({"Exercises": mo.md("""
    1. Estimate cis-heritability with windows of 100 kb and of 5 Mb. How do the mean estimate and the spread of the shuffled control change?
    2. For the gene with the largest Haseman-Elston estimate, remove the best single variant's effect from the expression and estimate again. How much heritability is left?
    3. Repeat section 3 with an invented trait that differs between two of the European populations (use the sample names). Is the fake heritability smaller? Why?
    4. Simulate traits with all causal variants in high-LD regions (LD score in the top fifth). What happens to the LD score regression estimate?
    5. In section 5, add 0.5 × (West African or not) to the simulated trait and use the uncorrected genotypes. What happens to the intercept?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form13, view13 = panel.editor("P13")
    view13
    return (form13,)


@app.cell(hide_code=True)
def _(form13, panel):
    panel.result("P13", form13)


if __name__ == "__main__":
    app.run()
