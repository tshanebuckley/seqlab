import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="56 Meta-analysis")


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
    ui.header("54 · Combining studies: pooling, heterogeneity, and when more studies make it worse", 50, [
        "derive inverse-variance pooling as the minimum-variance combination",
        "measure disagreement between studies with Q, tau squared and I squared",
        "explain 92 per cent heterogeneity in the BCG trials with one covariate",
        "read a funnel plot and run Egger's test for small-study effects",
        "see a meta-analysis of sixteen trials give opposite answers depending on the model, and find out which one was right",
    ], ["bcg_trials", "passive_smoking", "magnesium_trials", "hmp2_taxonomy", "hmp2_metadata"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The previous notebook estimated one effect from one cohort. The next question is what to do with several, which is the normal situation: a biomarker reported in four papers, a trial repeated in a different country, the same analysis run at five clinical centres.

    Pooling is not simply averaging. Studies differ in precision, which is easy to handle, and in the thing they are actually estimating, which is not. This notebook works through both on three classic datasets, and then on the cohort from notebook 53 split by clinical centre.
    """)


@app.cell
def _():
    from seqlab.projects import p54

    bcg = p54.load_bcg()
    smoking = p54.load_passive_smoking()
    magnesium = p54.load_magnesium()
    return bcg, magnesium, p54, smoking


@app.cell(hide_code=True)
def _(bcg, magnesium, mo, smoking):
    mo.vstack([mo.hstack([mo.stat(f"{len(bcg)}", label="BCG vaccine trials"), mo.stat(f"{len(smoking)}", label="passive smoking studies"),
                          mo.stat(f"{len(magnesium)}", label="magnesium trials"), mo.stat(f"{int(magnesium['size'].max()):,}", label="patients in the largest")], justify="start", gap=2),
        mo.md("- **BCG**: thirteen randomised trials of the tuberculosis vaccine, run between 1933 and 1968 at latitudes from the tropics to northern Canada.\n"
              "- **Passive smoking**: thirty-seven studies of lung cancer in non-smokers living with a smoker.\n"
              "- **Magnesium**: sixteen trials of intravenous magnesium after a heart attack. Fifteen are small. One enrolled 58,050 patients.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Pooling, and why the weights are what they are

    If every study estimates the same quantity $\mu$ with its own precision, the question is which weighted average of them is best. The answer falls out of one line of calculus and is the whole of fixed-effect meta-analysis.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The minimum-variance combination", [
        (r"y_i = \mu + \varepsilon_i, \qquad \varepsilon_i \sim N(0, v_i)", "Each study reports an estimate with a known sampling variance. For a ratio, y is its logarithm, because that is what is nearly normal."),
        (r"\hat{\mu} = \sum_i w_i y_i \ \text{ with } \sum_i w_i = 1, \qquad \operatorname{Var}(\hat\mu) = \sum_i w_i^2 v_i", "Consider any weighted average that is unbiased. Its variance is this."),
        (r"\min_w \sum_i w_i^2 v_i \ \text{ subject to } \sum_i w_i = 1 \ \Rightarrow\ 2 w_i v_i = \lambda", "Minimise with a Lagrange multiplier. Every study's weight times its variance must come out the same."),
        (r"w_i \propto 1/v_i, \qquad \hat{\mu} = \frac{\sum_i y_i / v_i}{\sum_i 1 / v_i}, \qquad \operatorname{Var}(\hat\mu) = \frac{1}{\sum_i 1/v_i}", "So weight by the reciprocal of the variance. A study with four times the variance gets a quarter of the say."),
        (r"\operatorname{Var}(\hat\mu) \le \min_i v_i", "The pooled estimate is at least as precise as the best single study, which is the entire appeal, and it is true only if they are all estimating the same thing."),
    ], height=360)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Do they agree? Q, tau squared and I squared

    That last line is a large assumption. Test it: if the studies share a true effect, each $y_i$ should sit within its own sampling error of the pooled estimate, and the weighted sum of squared deviations has a known distribution.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Measuring the disagreement", [
        (r"Q = \sum_i w_i (y_i - \hat{\mu})^2, \qquad w_i = 1/v_i", "The weighted residual sum of squares around the fixed-effect estimate."),
        (r"Q \sim \chi^2_{k-1} \quad \text{under a common effect}", "So Q should be about k − 1. Much larger means the studies differ by more than sampling error can explain."),
        (r"y_i = \mu + u_i + \varepsilon_i, \qquad u_i \sim N(0, \tau^2)", "The random-effects model: each study has its own true effect, drawn around a mean. τ² is how much the true effects vary."),
        (r"\hat{\tau}^2 = \max\left(0,\ \frac{Q - (k-1)}{\sum_i w_i - \sum_i w_i^2 / \sum_i w_i}\right)", "DerSimonian and Laird: whatever Q exceeds its expectation, converted to the scale of the effects."),
        (r"I^2 = \max\left(0, \frac{Q - (k-1)}{Q}\right)", "The share of the observed variability that is not sampling error. Note what it is not: a large I² does not mean the effects are large, or that the pooled estimate is wrong, only that one number may not describe them all."),
        (r"w_i^{\ast} = \frac{1}{v_i + \hat{\tau}^2}", "Pool again with τ² added to every variance. Precise studies lose their dominance, and the interval widens to cover the spread of true effects."),
    ], height=380)


@app.cell
def _(bcg, p54, pd, smoking):
    bcg_summary = pd.concat([p54.summarise(bcg.yi, bcg.vi, "BCG"), p54.summarise(smoking.yi, smoking.vi, "Passive smoking")], ignore_index=True)
    return (bcg_summary,)


@app.cell(hide_code=True)
def _(C, bcg, bcg_summary, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(7.4, 4.6))
    _o = np.argsort(bcg.ablat.to_numpy())
    _y, _v = bcg.yi.to_numpy()[_o], bcg.vi.to_numpy()[_o]
    _ax.errorbar(_y, np.arange(len(_y)), xerr=1.96 * np.sqrt(_v), fmt="s", color=C["blue"], ms=4, capsize=2, lw=1)
    _f, _r = bcg_summary.iloc[0], bcg_summary.iloc[0]
    _ax.axvline(_f.fixed, color=C["orange"], lw=1.6, label=f"fixed effect, RR {np.exp(_f.fixed):.2f}")
    _ax.axvline(_f.random, color=C["green"], lw=1.6, ls="--", label=f"random effects, RR {np.exp(_f.random):.2f}")
    _ax.axvline(0, color="k", lw=0.8)
    _ax.set_yticks(np.arange(len(_y))); _ax.set_yticklabels([f"{a} ({int(l)}°)" for a, l in zip(bcg.author.to_numpy()[_o], bcg.ablat.to_numpy()[_o])], fontsize=7)
    _ax.set(xlabel="Log risk ratio (left of zero favours the vaccine)", title="BCG trials, ordered by latitude"); _ax.legend(fontsize=8, loc="lower left")
    mo.vstack([_fig, mo.ui.table(bcg_summary.round(3), selection=None),
        mo.md(f"The thirteen trials give **Q = {bcg_summary.Q.iloc[0]:.0f} on {len(bcg) - 1} degrees of freedom**, where about {len(bcg) - 1} was expected, so p is effectively zero and **I² = {bcg_summary.I2.iloc[0]:.0%}**. These trials are not estimating the same thing.\n\n"
              f"The two models disagree accordingly: fixed effect gives a risk ratio of **{np.exp(bcg_summary.fixed.iloc[0]):.2f}** with a tight interval, random effects **{np.exp(bcg_summary.random.iloc[0]):.2f}** with one {(bcg_summary.random_hi.iloc[0] - bcg_summary.random_lo.iloc[0]) / (bcg_summary.fixed_hi.iloc[0] - bcg_summary.fixed_lo.iloc[0]):.0f} times wider. "
              f"The fixed-effect interval is answering a question nobody asked, namely how precisely we know a common effect that does not exist. The passive smoking studies, by contrast, have I² = {bcg_summary.I2.iloc[1]:.0%} and the two models nearly agree.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Explaining the disagreement

    I² says there is something to explain, not what. A meta-regression puts study-level covariates on the right-hand side, weighted by $1/(v_i + \tau^2)$.

    For BCG there is an old and famous candidate: latitude. The hypothesis is that exposure to environmental mycobacteria near the equator gives partial immunity already, leaving the vaccine less to add.
    """)


@app.cell
def _(bcg, p54, stats):
    coefficients, errors, residual_i2 = p54.meta_regression(bcg.yi, bcg.vi, bcg.ablat)
    slope_p = float(2 * stats.norm.sf(abs(coefficients[1] / errors[1])))
    return coefficients, errors, residual_i2, slope_p


@app.cell(hide_code=True)
def _(
    C,
    bcg,
    bcg_summary,
    coefficients,
    errors,
    mo,
    np,
    plt,
    residual_i2,
    slope_p,
):
    _fig, _ax = plt.subplots(figsize=(6.8, 3.7))
    _sizes = 300 / (1 + bcg.vi.to_numpy() / bcg.vi.min())
    _ax.scatter(bcg.ablat, bcg.yi, s=_sizes, color=C["blue"], alpha=0.65)
    _g = np.linspace(bcg.ablat.min() - 2, bcg.ablat.max() + 2, 50)
    _ax.plot(_g, coefficients[0] + coefficients[1] * _g, color=C["orange"], lw=2)
    _ax.axhline(0, color="k", lw=0.8)
    _ax.set(xlabel="Absolute latitude of the trial (degrees)", ylabel="Log risk ratio", title="Marker area is the study's weight")
    mo.vstack([_fig, mo.md(f"The slope is **{coefficients[1]:.4f} per degree** (standard error {errors[1]:.4f}, p = {slope_p:.3f}): every ten degrees away from the equator multiplies the risk ratio by {np.exp(10 * coefficients[1]):.2f}. "
        f"The fitted line predicts a risk ratio of **{np.exp(coefficients[0] + coefficients[1] * 13):.2f}** at 13 degrees and **{np.exp(coefficients[0] + coefficients[1] * 55):.2f}** at 55 degrees.\n\n"
        f"**Residual I² falls from {bcg_summary.I2.iloc[0]:.0%} to {residual_i2:.0%}.** One covariate accounts for essentially all the disagreement, and the right summary of these trials is not a pooled number at all but a statement about where the vaccine works.\n\n"
        f"Two cautions. This is an observational comparison *between* trials, not a randomised one: latitude travels with decade, strain, diagnostic criteria and study quality, any of which could be the real reason. And with thirteen studies, one covariate and a slope at p = {slope_p:.3f}, this is a hypothesis that a fourteenth trial could overturn.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Are the small studies telling the same story?

    A study is more likely to be published if it found something, and a small study needs a large effect to reach significance. The result is that the small studies in a literature can be biased upwards while the large ones are not.

    A **funnel plot** shows each study's effect against its precision. Without bias it is a symmetric triangle, wide at the bottom where the small studies scatter. **Egger's test** regresses the standardised effect on precision; a non-zero intercept means the small studies are systematically different.
    """)


@app.cell
def _(magnesium, p54, smoking):
    egger_smoking = p54.egger_test(smoking.yi, smoking.vi)
    egger_magnesium = p54.egger_test(magnesium.yi, magnesium.vi)
    return egger_magnesium, egger_smoking


@app.cell(hide_code=True)
def _(C, egger_magnesium, egger_smoking, magnesium, mo, np, p54, plt, smoking):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for _a, _d, _t, _e in ((_ax[0], smoking, "Passive smoking", egger_smoking), (_ax[1], magnesium, "Magnesium after a heart attack", egger_magnesium)):
        _se = np.sqrt(_d.vi.to_numpy())
        _a.scatter(_d.yi, _se, color=C["blue"], alpha=0.75, s=28)
        _m = p54.fixed_effect(_d.yi, _d.vi)[0]
        _a.axvline(_m, color=C["orange"], lw=1.4)
        _top = _se.max() * 1.05
        _a.plot([_m - 1.96 * _top, _m, _m + 1.96 * _top], [_top, 0, _top], color=C["grey"], ls=":", lw=1)
        _a.invert_yaxis(); _a.set(xlabel="Log effect", ylabel="Standard error", title=f"{_t}: Egger p {_e[1]:.3f}")
    mo.vstack([_fig, mo.md(f"The passive smoking funnel is mildly asymmetric: Egger's intercept is **{egger_smoking[0]:.2f}, p = {egger_smoking[1]:.3f}**. The pooled odds ratio of {np.exp(p54.random_effects(smoking.yi, smoking.vi)[0]):.2f} is probably a little too high, and the finding survives in weaker form.\n\n"
        f"The magnesium funnel is not mildly anything: **p = {egger_magnesium[1]:.1g}**. The small trials sit far to the left of the large one. The next section is what that cost.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The magnesium trials, and the limits of pooling

    Through the 1980s a series of small trials suggested that intravenous magnesium after a heart attack reduced deaths, and meta-analyses of them agreed. Then ISIS-4 enrolled 58,050 patients.
    """)


@app.cell
def _(magnesium, np, p54, pd):
    small = magnesium["size"] < 1000
    verdicts = pd.DataFrame([
        dict(analysis=f"the {int(small.sum())} small trials, fixed effect", estimate=p54.fixed_effect(magnesium.yi[small], magnesium.vi[small])[0]),
        dict(analysis="all 16 trials, random effects", estimate=p54.random_effects(magnesium.yi, magnesium.vi)[0]),
        dict(analysis="all 16 trials, fixed effect", estimate=p54.fixed_effect(magnesium.yi, magnesium.vi)[0]),
        dict(analysis=f"the single largest trial (n = {int(magnesium['size'].max()):,})", estimate=float(magnesium.yi[magnesium['size'].idxmax()])),
    ])
    verdicts["odds_ratio"] = np.exp(verdicts.estimate)
    return (verdicts,)


@app.cell(hide_code=True)
def _(C, mo, plt, verdicts):
    _fig, _ax = plt.subplots(figsize=(7.6, 3.1))
    _ax.barh(verdicts.analysis, verdicts.odds_ratio, color=[C["orange"], C["orange"], C["blue"], C["blue"]], alpha=0.9, height=0.6)
    _ax.axvline(1, color="k", lw=1.2)
    _ax.set(xlabel="Odds ratio for death (below 1 means magnesium helps)", xlim=(0, 1.3))
    plt.setp(_ax.get_yticklabels(), fontsize=8)
    mo.vstack([_fig, mo.md(f"The small trials alone give an odds ratio of **{verdicts.odds_ratio.iloc[0]:.2f}**, a {1 - verdicts.odds_ratio.iloc[0]:.0%} reduction in deaths, with a confident interval. The large trial gives **{verdicts.odds_ratio.iloc[3]:.2f}**. Magnesium does not work.\n\n"
        f"Now look at the middle rows, which is the part worth taking away. Pooling all sixteen trials with **fixed effects** gives {verdicts.odds_ratio.iloc[2]:.2f}, essentially the large trial, because inverse-variance weighting hands it almost all the weight. Pooling the same sixteen with **random effects** gives **{verdicts.odds_ratio.iloc[1]:.2f}**, close to the biased small trials.\n\n"
        f"Random effects are often presented as the cautious default. They are not cautious here: adding tau squared to every variance deliberately shrinks the advantage of the huge trial, so that a literature whose heterogeneity is *caused by bias in the small studies* produces a worse answer the more carefully it is pooled. "
        f"The model is only conservative when the heterogeneity is real variation between settings, as it is for BCG. Deciding which case you are in is a judgement about the studies, not a statistic.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The same arithmetic on omics data

    None of this is specific to clinical trials. The cohort from notebook 53 ran at five clinical centres, which can be treated as five small studies of the same question: does antibiotic use go with dysbiosis?
    """)


@app.cell
def _(p54):
    centres = p54.by_centre()
    centre_summary = p54.summarise(centres.yi, centres.vi, "HMP2 centres")
    return centre_summary, centres


@app.cell(hide_code=True)
def _(C, centre_summary, centres, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(7, 2.9))
    _ax.errorbar(centres.yi, np.arange(len(centres)), xerr=1.96 * np.sqrt(centres.vi), fmt="s", color=C["blue"], ms=5, capsize=3)
    _ax.axvline(centre_summary.random.iloc[0], color=C["green"], ls="--", lw=1.5)
    _ax.axvline(0, color="k", lw=0.8)
    _ax.set_yticks(np.arange(len(centres))); _ax.set_yticklabels([f"{r.centre} (n={r.n})" for r in centres.itertuples()], fontsize=7)
    _ax.set(xlabel="Difference in the chance of dysbiosis")
    mo.vstack([_fig, mo.md(f"Four centres had enough exposed samples to contribute. Their estimates run from **{centres.yi.min():+.3f} to {centres.yi.max():+.3f}**, pooling to {centre_summary['random'].iloc[0]:+.3f} [{centre_summary.random_lo.iloc[0]:+.3f}, {centre_summary.random_hi.iloc[0]:+.3f}] under random effects, against {centre_summary.fixed.iloc[0]:+.3f} under fixed effects.\n\n"
        f"I² is {centre_summary.I2.iloc[0]:.0%}, which sounds substantial, but Q = {centre_summary.Q.iloc[0]:.1f} on {len(centres) - 1} degrees of freedom gives p = {centre_summary.p_Q.iloc[0]:.2f}: with four studies there is **no useful evidence either way** about whether the centres differ, and tau squared estimated from four numbers is barely an estimate. "
        f"This is the usual situation in omics, where a meta-analysis means three or four cohorts rather than thirty, and it is a reason to report the individual estimates alongside any pooled one.\n\n"
        f"Note also what pooling cannot fix: notebook 53 showed that most of this association is confounding. Combining four confounded estimates gives a precise confounded estimate.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. What to carry away

    - **Inverse-variance weighting is optimal only if the studies estimate the same thing.** Check Q and I² before quoting a pooled number.
    - **A large I² is a prompt to explain, not to switch models.** Meta-regression took BCG from 92 per cent to nothing with one covariate, which is a far more useful result than a wider interval.
    - **Random effects widen the interval and change the estimate.** They are conservative when heterogeneity reflects real variation between settings, and anti-conservative when it reflects bias in small studies.
    - **Always look at the funnel plot**, and prefer a test to an eyeball. Asymmetry has causes other than publication bias, including real differences in how small studies are run.
    - **One very large study is not one study.** If a single trial dominates, say so and report it separately.
    - **With fewer than about ten studies**, tau squared is estimated so poorly that random-effects intervals are unreliable. Show the individual estimates.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A meta-analysis of 13 trials reports I² = 92%. What does that justify?",
                ["Discarding the pooled estimate as meaningless",
                 "Looking for a study-level covariate that explains the differences, since something other than sampling error is driving them",
                 "Switching to a random-effects model and reporting the wider interval as the answer",
                 "Collecting more trials until I² falls"],
                1, "Switching models is the common response and the least informative: it widens the interval without saying why the studies differ. Here latitude explained essentially all of the heterogeneity, which is a scientific finding rather than a statistical patch."),
        ui.quiz("Fifteen small trials of a treatment give a pooled odds ratio of 0.40. A sixteenth trial with 58,050 patients gives 1.06. Pooling all sixteen with random effects gives 0.50. Why?",
                ["Random effects correctly down-weight the outlying large trial",
                 "Adding tau squared to every variance shrinks the large trial's weight advantage, so the biased small trials dominate the result",
                 "The large trial must have been analysed differently",
                 "Fixed-effect pooling would give the same answer"],
                1, "Fixed-effect pooling gives 1.01, essentially the large trial. The random-effects model assumes the spread reflects genuine differences between settings; when it reflects publication bias instead, the model propagates the bias."),
        ui.quiz("Four clinical centres give effect estimates ranging from +0.05 to +0.28, with I² = 46% and a heterogeneity p-value of 0.13. What should be reported?",
                ["The random-effects pooled estimate, since I² is substantial",
                 "The individual centre estimates alongside the pooled one, noting that four studies cannot establish or exclude heterogeneity",
                 "The fixed-effect estimate, since the heterogeneity test is not significant",
                 "Nothing, as four studies are too few to combine"],
                1, "With k = 4 the test has almost no power and tau squared is estimated from three degrees of freedom. The honest presentation shows the inputs, which is cheap when there are only four of them."),
        mo.md("## Limits"), ui.limitations("54"),
        mo.accordion({"Exercises": mo.md("""
    1. **Leave one out.** Recompute the BCG pooled estimate dropping each trial in turn. Which trial moves the random-effects estimate most, and is it the largest, the smallest, or the most extreme?
    2. **Trim and fill.** Implement the trim-and-fill algorithm on the magnesium trials: remove the most extreme small studies until the funnel is symmetric, then impute mirror-image studies. What adjusted estimate does it give, and does it recover the large trial's answer?
    3. **The allocation covariate.** The BCG table records how each trial allocated participants. Add it to the meta-regression alongside latitude. Does it explain anything that latitude does not, and what does the collinearity between them do to the standard errors?
    4. **A prediction interval.** The random-effects interval covers the mean of the true effects. Compute the prediction interval, which covers the effect in a new setting, as the estimate plus or minus t times sqrt(se² + tau²). How much wider is it for BCG?
    5. **Combining p-values instead.** For the HMP2 centres, combine the four one-sided p-values by Fisher's and Stouffer's methods and compare with the pooled effect estimate. What does each approach lose?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form54, view54 = panel.editor("P54")
    view54
    return form54, panel


@app.cell
def _(form54, panel):
    panel.result("P54", form54)


if __name__ == "__main__":
    app.run()
