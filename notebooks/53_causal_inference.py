import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="55 Causal inference")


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
    ui.header("53 · Causal inference from observational data: four estimates and a negative control", 55, [
        "see what confounding does to a plausible exposure-outcome association",
        "derive the propensity score and inverse probability weighting, and check them on data whose truth you know",
        "use each person as their own control, which removes every confounder that does not change",
        "use a negative control outcome to measure the confounding an adjustment left behind",
        "put a number on how strong an unmeasured confounder would have to be",
    ], ["hmp2_taxonomy", "hmp2_metadata"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The previous notebook asked whether a model predicts. This one asks something harder: whether an exposure *causes* an outcome, using data from people who were not randomised.

    The question is real and the answer matters: **does taking antibiotics push the gut community into dysbiosis?** The HMP2 cohort has 1,595 stool samples from 130 people, 158 of them taken while the person was on antibiotics, each scored as dysbiotic or not against a healthy reference.

    The naive comparison is easy, publishable, and almost certainly wrong.
    """)


@app.cell
def _():
    from seqlab.projects import p53

    cohort = p53.load_cohort()
    treated = cohort.antibiotic.to_numpy()
    outcome = cohort.dysbiosis.to_numpy(float)
    naive = float(outcome[treated == 1].mean() - outcome[treated == 0].mean())
    risk_ratio = float(outcome[treated == 1].mean() / outcome[treated == 0].mean())
    return cohort, naive, outcome, p53, risk_ratio, treated


@app.cell(hide_code=True)
def _(cohort, mo, naive, outcome, pd, risk_ratio, treated):
    mo.vstack([mo.hstack([mo.stat(f"{outcome[treated == 1].mean():.1%}", label="dysbiotic, on antibiotics"),
                          mo.stat(f"{outcome[treated == 0].mean():.1%}", label="dysbiotic, not on antibiotics"),
                          mo.stat(f"{risk_ratio:.2f}", label="risk ratio"),
                          mo.stat(f"{int(treated.sum())}", label="exposed samples")], justify="start", gap=2),
        mo.ui.table(pd.crosstab(cohort.diagnosis, cohort.antibiotics, normalize="index").round(3).reset_index(), selection=None),
        mo.md(f"Samples taken on antibiotics are dysbiotic **{naive:.1%} points** more often, a risk ratio of {risk_ratio:.2f}. "
              f"But look at the table: people with Crohn's disease are on antibiotics {cohort[cohort.diagnosis == 'CD'].antibiotic.mean() / cohort[cohort.diagnosis == 'nonIBD'].antibiotic.mean():.1f} times as often as people without inflammatory bowel disease, "
              f"and Crohn's disease is itself the strongest predictor of dysbiosis in this cohort. The comparison above is partly a comparison of sick people with healthy ones.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What confounding is, exactly

    A confounder is a common cause of the exposure and the outcome. Disease severity sends people to antibiotics *and* disturbs their gut community, so some of the association above flows along that path rather than from antibiotics to dysbiosis.

    ```
                disease severity
                  /          \
                 v            v
          antibiotics  --->  dysbiosis
    ```

    Blocking the indirect path means comparing exposed and unexposed people **who are alike in the confounder**. Three classical ways to do that, all of them the same idea.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Adjustment, and why one number is enough", [
        (r"E[Y^1 - Y^0] \ne E[Y \mid T=1] - E[Y \mid T=0]", "What we want is the difference between what would happen if everyone were exposed and if nobody were. What we see is a comparison between two different groups of people."),
        (r"Y^t \perp T \mid X \quad\text{(no unmeasured confounding)}", "The assumption everything rests on: within people who match on the measured X, who got treated is as good as random. It cannot be checked from the data, only argued."),
        (r"E[Y^1 - Y^0] = \sum_x \big( E[Y \mid T=1, X=x] - E[Y \mid T=0, X=x] \big) P(X=x)", "Standardisation: compare within each stratum of X, then average the differences over the population. This is the first estimator below."),
        (r"e(x) = P(T = 1 \mid X = x), \qquad Y^t \perp T \mid e(X)", "Rosenbaum and Rubin: if adjusting for all of X suffices, adjusting for the single number e(X) suffices too. A twenty-dimensional matching problem becomes a one-dimensional one."),
        (r"E[Y^1 - Y^0] = E\!\left[\frac{TY}{e(X)}\right] - E\!\left[\frac{(1-T)Y}{1 - e(X)}\right]", "Weighting: a treated person with a 1-in-10 chance of treatment stands for the ten like them, so weight by the reciprocal. This is the Horvitz-Thompson estimator, and dividing by the summed weights instead of n gives the steadier Hajek form used here."),
        (r"0 < e(x) < 1 \quad \text{for all } x \ \text{(positivity)}", "Every kind of person must have had some chance of going either way. Where that fails there is nothing to compare, and the weights explode trying."),
    ], height=380)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Do the estimators work? Check on data whose truth you know

    Before touching the real question, run the machinery on a simulation where the effect is set to exactly 0.10 and a confounder raises both the chance of treatment and the outcome.
    """)


@app.cell
def _(np, p53, pd):
    sim_x, sim_t, sim_y = p53._toy(1, 8000)
    sim_scores = p53.propensity_scores(sim_x, sim_t)
    sim = pd.DataFrame([
        dict(estimate="the truth", value=0.100),
        dict(estimate="naive difference", value=float(sim_y[sim_t == 1].mean() - sim_y[sim_t == 0].mean())),
        dict(estimate="stratified on a coarse grid", value=p53.stratified_ate(sim_y, sim_t, np.digitize(sim_x[:, 0], [-1.5, -0.5, 0.5, 1.5]))),
        dict(estimate="inverse probability weighting", value=p53.ipw_ate(sim_y, sim_t, sim_scores)),
    ])
    return (sim,)


@app.cell(hide_code=True)
def _(C, mo, plt, sim):
    _fig, _ax = plt.subplots(figsize=(6.8, 2.8))
    _ax.barh(sim.estimate, sim.value, color=[C["grey"], C["orange"], C["blue"], C["blue"]], alpha=0.9, height=0.6)
    _ax.axvline(0.1, color="k", ls="--", lw=1)
    _ax.set(xlabel="Estimated effect", title="A simulation with a known answer")
    mo.vstack([_fig, mo.md(f"The naive difference is **{sim.value.iloc[1]:.3f}**, three times the truth, because the confounder is doing most of the work. Weighting on a correctly specified propensity model returns **{sim.value.iloc[3]:.3f}**, which is right. "
        f"Stratifying on a coarse grid returns **{sim.value.iloc[2]:.3f}**: better than naive, still biased, because people inside one stratum are not actually alike. **Residual confounding is a matter of degree, not a yes or no**, and coarse adjustment leaves some behind. "
        f"That is worth remembering for the real data, where nobody hands you the model.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The real question, four ways

    Now the cohort. The measured confounders are diagnosis, clinical centre and age.
    """)


@app.cell
def _(cohort, naive, np, outcome, p53, pd, treated):
    X = p53.confounders(cohort)
    scores = p53.propensity_scores(X, treated)
    weights = np.where(treated == 1, 1 / scores, 1 / (1 - scores))
    effective_n = float(weights.sum() ** 2 / (weights ** 2).sum())
    within, people = p53.within_person_ate(outcome, treated, cohort.subject.to_numpy())
    estimates = pd.DataFrame([
        dict(method="naive difference", estimate=naive, note="compares anyone with anyone"),
        dict(method="stratified on diagnosis", estimate=p53.stratified_ate(outcome, treated, cohort.diagnosis.to_numpy()), note="compares within CD, UC and nonIBD"),
        dict(method="inverse probability weighting", estimate=p53.ipw_ate(outcome, treated, scores), note="diagnosis, centre and age"),
        dict(method="weighting, scores truncated at 0.05", estimate=p53.ipw_ate(outcome, treated, scores, 0.05), note="less noise, a little more bias"),
        dict(method="each person as their own control", estimate=within, note=f"{people} people with samples both on and off"),
    ])
    return effective_n, estimates, people, scores, weights, within


@app.cell(hide_code=True)
def _(
    C,
    cohort,
    effective_n,
    estimates,
    mo,
    naive,
    people,
    plt,
    scores,
    treated,
    weights,
    within,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax[0].hist(scores[treated == 0], bins=30, color=C["blue"], alpha=0.75, density=True, label="not on antibiotics")
    _ax[0].hist(scores[treated == 1], bins=30, color=C["orange"], alpha=0.75, density=True, label="on antibiotics")
    _ax[0].set(xlabel="Propensity score", ylabel="Density", title="Overlap is good here"); _ax[0].legend(fontsize=8)
    _ax[1].barh(estimates.method, estimates.estimate, color=[C["orange"], C["blue"], C["blue"], C["blue"], C["green"]], alpha=0.9, height=0.6)
    _ax[1].axvline(0, color="k", lw=1)
    _ax[1].set(xlabel="Estimated effect on the chance of dysbiosis", title="The same data, five estimates")
    plt.setp(_ax[1].get_yticklabels(), fontsize=7)
    mo.vstack([_fig, mo.ui.table(estimates.round(3), selection=None),
        mo.md(f"Both propensity distributions span {scores.min():.2f} to {scores.max():.2f}, so positivity holds: nobody in this cohort was certain to get antibiotics or certain not to. That is the good case, and it is worth checking before any weighting, because weights do not warn you.\n\n"
              f"Adjustment moves the estimate from **{naive:+.3f}** to **{estimates.estimate.iloc[2]:+.3f}**, a modest change. Using each person as their own control moves it much further, to **{within:+.3f}**, less than a third of the naive figure. "
              f"The within-person design subtracts away everything about a person that does not change over the year: their genetics, their diet, their disease, their clinic, whether or not any of it was measured. The price is sample size, since only {people} of {cohort.subject.nunique()} people were observed both ways, "
              f"and a different estimand: it speaks for people whose antibiotic use varied, not for everyone.\n\n"
              f"Weighting also costs precision. The weights here range up to {weights.max():.0f}, and the **effective sample size is {effective_n:.0f} of {len(weights)}**: three quarters of the data's worth has been spent on balancing.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. A negative control: measuring what the adjustment missed

    Four estimates, spread from +0.13 to +0.04, and no way yet to say which is closest. There is one more thing the data can do.

    Antibiotics taken at this visit cannot have caused dysbiosis at the *previous* visit. So estimate that "effect" with the same naive comparison. Whatever comes out is not causation; it is the confounding the design carries.
    """)


@app.cell
def _(cohort):
    pairs = cohort.dropna(subset=["previous_dysbiosis"])
    control_effect = float(pairs[pairs.antibiotic == 1].previous_dysbiosis.mean() - pairs[pairs.antibiotic == 0].previous_dysbiosis.mean())
    forward_effect = float(pairs[pairs.antibiotic == 1].dysbiosis.mean() - pairs[pairs.antibiotic == 0].dysbiosis.mean())
    return control_effect, forward_effect, pairs


@app.cell(hide_code=True)
def _(C, control_effect, estimates, forward_effect, mo, pairs, plt, within):
    _fig, _ax = plt.subplots(figsize=(7, 2.9))
    _ax.barh(["antibiotics now,\ndysbiosis now", "antibiotics now,\ndysbiosis at the previous visit\n(cannot be causal)"], [forward_effect, control_effect],
             color=[C["orange"], C["grey"]], alpha=0.9, height=0.55)
    _ax.axvline(0, color="k", lw=1); _ax.set(xlabel="Difference in the chance of dysbiosis")
    plt.setp(_ax.get_yticklabels(), fontsize=7)
    mo.vstack([_fig, mo.md(f"Over the {len(pairs):,} samples that have a previous visit, antibiotics at this visit are associated with **{control_effect:+.3f}** on dysbiosis *at the previous visit*. The future does not cause the past, so that entire {control_effect:.3f} is confounding.\n\n"
        f"Set it against the adjusted estimate of {estimates.estimate.iloc[2]:+.3f}: **more than half of what survived the adjustment is bias the adjustment did not remove.** Subtracting leaves roughly {estimates.estimate.iloc[2] - control_effect:+.3f}, "
        f"which is close to the within-person estimate of {within:+.3f} arrived at by a completely different route. Two designs with different weaknesses agreeing is the strongest evidence this cohort can offer.\n\n"
        f"A negative control outcome is cheap and badly under-used. It needs something the exposure cannot affect but the confounders can: a prior measurement, an unrelated outcome, or an outcome in a period before exposure. "
        f"When it comes out at zero, the measured adjustment has done its job; when it does not, you have measured your own residual bias.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How much unmeasured confounding would it take?

    The last question an observational study should answer is how fragile its result is. The **E-value** is the smallest association, on the risk-ratio scale, that an unmeasured confounder would have to have with *both* the exposure and the outcome to explain the whole result away.
    """)


@app.cell
def _(np, p53, risk_ratio):
    rr_grid = np.linspace(1.01, 4, 100)
    e_curve = np.array([p53.e_value(r) for r in rr_grid])
    observed_e = p53.e_value(risk_ratio)
    return e_curve, observed_e, rr_grid


@app.cell(hide_code=True)
def _(
    C,
    e_curve,
    mo,
    observed_e,
    outcome,
    p53,
    plt,
    risk_ratio,
    rr_grid,
    treated,
    within,
):
    _fig, _ax = plt.subplots(figsize=(6.6, 3.4))
    _ax.plot(rr_grid, e_curve, color=C["blue"], lw=2)
    _ax.plot(risk_ratio, observed_e, "o", color=C["orange"], ms=9)
    _ax.annotate(f"this study\nRR {risk_ratio:.2f}, E {observed_e:.2f}", (risk_ratio, observed_e), xytext=(10, -22), textcoords="offset points", fontsize=8)
    _ax.set(xlabel="Observed risk ratio", ylabel="E-value", title="What it would take to explain the result away")
    mo.vstack([_fig, mo.md(f"The naive risk ratio of {risk_ratio:.2f} has an E-value of **{observed_e:.2f}**: a confounder associated with both antibiotic use and dysbiosis by a factor of {observed_e:.1f}, beyond diagnosis, centre and age, would account for all of it. "
        f"Disease activity is exactly such a variable, and it was not measured here.\n\n"
        f"For comparison, the within-person estimate corresponds to a risk ratio near {1 + within / outcome[treated == 0].mean():.2f} and an E-value of {p53.e_value(1 + within / outcome[treated == 0].mean()):.2f}, which is weak enough that almost any unmeasured variable could produce it. "
        f"The E-value does not prove a confounder exists; it converts a result into the question a reader should be asking, which is whether something that strong is plausible.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What an observational analysis can and cannot deliver

    - **State the assumption.** Every estimate here rests on no unmeasured confounding given what was adjusted for. It is an argument, not a result, and it should be written down and defended.
    - **Check positivity before weighting**, by looking at the propensity distributions in both arms, and report the effective sample size afterwards.
    - **Prefer a design to an adjustment.** Using each person as their own control removed more bias here than any model, because it handles the confounders nobody measured.
    - **Run a negative control.** It is the only part of this notebook that measures residual confounding rather than assuming it away.
    - **Report a sensitivity bound.** A result whose E-value is below about 2 should be presented as a hypothesis.
    - **The answer here**: this cohort provides weak evidence that antibiotics raise the chance of dysbiosis, with an effect several times smaller than the headline comparison, and not distinguishable from residual confounding.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("An observational study adjusts for every confounder the authors could measure and reports a risk ratio of 1.8. A negative control outcome, which the exposure cannot possibly affect, shows an association of similar size. What should be concluded?",
                ["The adjustment worked, since the negative control is not the real outcome",
                 "The adjustment left substantial confounding behind, and the reported effect is at least partly that same bias",
                 "The negative control was chosen badly",
                 "The study needs a larger sample"],
                1, "A negative control is precisely a measurement of residual bias. An association where none can exist means the comparison is still comparing unlike people, and the real outcome has no reason to be exempt."),
        ui.quiz("Why does comparing each person with themselves remove more confounding than adjusting for diagnosis, centre and age?",
                ["Because within-person comparisons have more statistical power",
                 "Because subtracting a person's own baseline cancels every characteristic of that person that does not change, measured or not",
                 "Because it uses more of the data",
                 "Because repeated samples are independent of each other"],
                1, "It uses far less data: here only 47 of 130 people contributed. What it buys is that unmeasured stable confounders, diet, genetics, disease history, cancel in the subtraction. It cannot handle confounders that change over time."),
        ui.quiz("Inverse probability weighting gives an effective sample size of 371 from 1,595 samples. What does that mean?",
                ["The analysis discarded 1,224 samples",
                 "The weights are uneven enough that the estimate has about the precision of a balanced study of 371 samples, so confidence intervals must reflect that",
                 "The propensity model is misspecified",
                 "Positivity is violated"],
                1, "Weighting trades precision for balance. Nothing was discarded, but a handful of heavily weighted samples now carry much of the estimate, and treating n as 1,595 would understate the uncertainty."),
        mo.md("## Limits"), ui.limitations("53"),
        mo.accordion({"Exercises": mo.md("""
    1. **Matching instead of weighting.** Match each exposed sample to its nearest unexposed one by propensity score, with and without replacement, and compare the estimate and its spread with the weighted one. How many exposed samples find an acceptable match?
    2. **A time-varying design.** Restrict the within-person analysis to consecutive pairs of visits and estimate the effect of starting antibiotics between them. Does the estimate differ from the one that pools all of a person's samples, and which confounders does each handle?
    3. **The negative control, adjusted.** Run the negative control through the propensity weighting rather than the naive comparison. Does adjustment reduce the spurious association, and by how much relative to its effect on the real outcome?
    4. **A continuous outcome.** Repeat the whole analysis with Shannon diversity in place of dysbiosis. The naive effect is close to zero; does the within-person estimate stay there, and what does that say about the dysbiosis result?
    5. **Bootstrap the lot.** Resample people, not samples, and recompute all five estimates. Which has the widest interval, and does the ordering of the point estimates survive?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form53, view53 = panel.editor("P53")
    view53
    return form53, panel


@app.cell
def _(form53, panel):
    panel.result("P53", form53)


if __name__ == "__main__":
    app.run()
