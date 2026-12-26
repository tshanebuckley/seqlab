import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="44 Survival analysis")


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
    ui.header("50 · Survival analysis with clinical and omics predictors", 60, [
        "estimate survival when many patients have not had the event by the end of follow-up",
        "compare groups with the log-rank test and adjust for covariates with Cox regression",
        "see how searching for the best cut-off manufactures significance",
        "evaluate a gene signature honestly when there are more genes than events",
        "check whether an effect is the same early and late in follow-up",
    ], ["breast_survival"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Most clinical questions asked of omics data are about time: how long until relapse, metastasis or death, and does a measurement taken at diagnosis predict it? The data have a feature that ordinary regression cannot handle. When the study ends, many patients have not had the event. Their time is not missing; it is known to be *at least* their follow-up. Such observations are **censored**.

    The data: 198 women with lymph-node-negative breast cancer who received no systemic therapy, followed for up to 25 years (the TRANSBIG series, Desmedt et al. 2007). The event is distant metastasis. For each patient there are four clinical variables and the 76 genes of a prognostic signature that this study was set up to validate.
    """)


@app.cell
def _(np):
    from seqlab.projects import p50

    clinical, expression = p50.load_breast(); years = clinical.years.to_numpy(); event = clinical.event.to_numpy(); naive = dict(events=int(event.sum()), share=event.mean(), mean_time_events=years[event == 1].mean(), median_followup=np.median(years))
    return clinical, event, expression, naive, p50, years


@app.cell(hide_code=True)
def _(clinical, event, mo, naive, np, years):
    mo.md(f"**{len(clinical)} patients, {naive['events']} metastases.** The other {len(clinical) - naive['events']} were free of metastasis when last seen, after a median of {np.median(years[event == 0]):.1f} years. "
          f"Two tempting summaries are both wrong. \"{naive['share']:.0%} of patients developed metastases\" ignores that patients were followed for different lengths of time (from {years.min():.1f} to {years.max():.1f} years). "
          f"\"Metastasis occurred after {naive['mean_time_events']:.1f} years on average\" uses only the patients who had one, who are by construction the early ones.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The Kaplan-Meier curve

    The idea is to use every patient for as long as she was observed. Surviving to year 10 means surviving year 1, then year 2 given year 1, and so on. Each of those conditional steps can be estimated from the patients who were still under observation at that moment.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Survival as a product of small steps", [
        (r"S(t) = P(T > t)", "The share of patients still event-free at time t. This is what we want."),
        (r"S(t_k) = \prod_{j \le k} P(T > t_j \mid T \ge t_j)", "Chain rule over the times t₁ < t₂ < … at which events happened."),
        (r"\hat P(T > t_j \mid T \ge t_j) = 1 - \frac{d_j}{n_j}", "At time t_j, n_j patients are still being followed (at risk) and d_j of them have the event."),
        (r"\hat S(t) = \prod_{t_j \le t}\left(1 - \frac{d_j}{n_j}\right)", "The Kaplan-Meier estimate. A censored patient counts in every n_j up to her last visit, and silently leaves afterwards."),
        (r"\text{assumption: censoring is unrelated to prognosis}", "If sicker patients drop out early, the curve is too optimistic. No formula detects this."),
    ])


@app.cell
def _(mo):
    split_ui = mo.ui.dropdown({"Oestrogen receptor (positive against negative)": "er_positive", "Grade (poorly differentiated against the rest)": "grade3", "Tumour larger than 2 cm": "size", "Older than 50": "age"}, value="Oestrogen receptor (positive against negative)", label="Compare")
    split_ui
    return (split_ui,)


@app.cell
def _(clinical, event, p50, split_ui, years):
    in_group = {"er_positive": clinical.er_positive == 1, "grade3": clinical.grade3 == 1, "size": clinical["size"] > 2, "age": clinical.age > 50}[split_ui.value].to_numpy().astype(int)
    km_all = p50.kaplan_meier(years, event); km_groups = [p50.kaplan_meier(years[in_group == k], event[in_group == k]) for k in (0, 1)]; chi_split, p_split = p50.logrank(years, event, in_group)
    def survival_at(km, t): return km[1][km[0] <= t][-1] if (km[0] <= t).any() else 1.0

    return chi_split, in_group, km_all, km_groups, p_split, survival_at


@app.cell(hide_code=True)
def _(
    C,
    chi_split,
    event,
    in_group,
    km_all,
    km_groups,
    mo,
    np,
    p_split,
    plt,
    split_ui,
    survival_at,
    years,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    _ax[0].step(np.r_[0, km_all[0], years.max()], np.r_[1, km_all[1], km_all[1][-1]], where="post", color=C["blue"]); _ax[0].plot(years[event == 0], [survival_at(km_all, t) for t in years[event == 0]], "|", color=C["grey"], ms=5)
    _ax[0].set(xlabel="Years since diagnosis", ylabel="Free of distant metastasis", ylim=(0, 1.02), title="All patients (ticks: censored)")
    for _k, _name, _col in ((0, "no", C["grey"]), (1, "yes", C["orange"])): _ax[1].step(np.r_[0, km_groups[_k][0], years[in_group == _k].max()], np.r_[1, km_groups[_k][1], km_groups[_k][1][-1]], where="post", color=_col, label=f"{_name} (n = {int((in_group == _k).sum())}, {int(event[in_group == _k].sum())} events)")
    _ax[1].set(xlabel="Years since diagnosis", ylim=(0, 1.02), title=f"{split_ui.selected_key}"); _ax[1].title.set_fontsize(9); _ax[1].legend(fontsize=8, loc="lower left")
    mo.vstack([_fig, mo.md(f"The estimate of being metastasis-free is {survival_at(km_all, 5):.0%} at 5 years and {survival_at(km_all, 10):.0%} at 10 years. Most events happen early; the curve then flattens. "
                           f"For the chosen split the two groups stand at {survival_at(km_groups[0], 10):.0%} (no) and {survival_at(km_groups[1], 10):.0%} (yes) at 10 years. The **log-rank test** asks whether the curves differ anywhere: at each event time it compares the events seen in a group "
                           f"with the number expected if the groups shared one curve, and sums. Here χ² = {chi_split:.2f}, p = {p_split:.3f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Cox regression

    The log-rank test handles two groups and nothing else. To use continuous variables and adjust for several at once, model the **hazard**: the rate of events at time t among those still at risk. Cox's model says that each variable multiplies the hazard by a constant factor.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The partial likelihood", [
        (r"h(t \mid x) = h_0(t)\,e^{x^\top\beta}", "An unknown baseline hazard h₀(t), shared by everyone, times a factor that depends on the patient. exp(β) is the hazard ratio per unit of x."),
        (r"P(\text{patient } i \text{ has the event} \mid \text{one event at } t_i) = \frac{h_0(t_i)e^{x_i^\top\beta}}{\sum_{j \in R(t_i)} h_0(t_i)e^{x_j^\top\beta}}", "Given that someone in the risk set R(t_i) had an event at this moment, how likely is it to be patient i?"),
        (r"= \frac{e^{x_i^\top\beta}}{\sum_{j \in R(t_i)} e^{x_j^\top\beta}}", "The baseline hazard cancels. Nothing has to be assumed about its shape."),
        (r"\ell(\beta) = \sum_{i:\,\text{event}} \Big[x_i^\top\beta - \log\!\!\sum_{j \in R(t_i)}\! e^{x_j^\top\beta}\Big]", "Multiply over the events and take logs. Only the order of the events matters, not their times."),
        (r"\hat\beta = \arg\max_\beta\, \ell(\beta)", "Maximised by Newton's method; the curvature at the maximum gives the standard errors."),
    ])


@app.cell
def _(clinical, event, np, p50, pd, stats, years):
    X_clinical = np.c_[clinical.age / 10, clinical["size"], clinical.grade3, clinical.er_positive].astype(float); beta_clinical, se_clinical = p50.cox_fit(X_clinical, years, event)
    cox_table = pd.DataFrame(dict(variable=["Age (per 10 years)", "Tumour size (per cm)", "Grade 3", "Oestrogen receptor positive"], hazard_ratio=np.exp(beta_clinical), low=np.exp(beta_clinical - 1.96 * se_clinical), high=np.exp(beta_clinical + 1.96 * se_clinical), p=2 * stats.norm.sf(np.abs(beta_clinical / se_clinical))))
    c_clinical = p50.concordance(X_clinical @ beta_clinical, years, event); _grade_alone = p50.cox_fit(clinical.grade3.to_numpy(float), years, event); grade_alone = np.exp(_grade_alone[0][0])
    return X_clinical, c_clinical, cox_table, grade_alone


@app.cell(hide_code=True)
def _(c_clinical, cox_table, grade_alone, mo):
    mo.vstack([mo.ui.table(cox_table.assign(hazard_ratio=cox_table.hazard_ratio.round(2), low=cox_table.low.round(2), high=cox_table.high.round(2), p=cox_table.p.round(3)).rename(columns=dict(low="95% from", high="to")), selection=None),
               mo.md(f"Each additional centimetre of tumour multiplies the hazard by {cox_table.hazard_ratio[1]:.2f}; a receptor-positive tumour has {cox_table.hazard_ratio[3]:.2f} times the hazard of a negative one, the others held fixed. "
                     f"Adjustment matters: grade 3 alone has a hazard ratio of {grade_alone:.2f}, and {cox_table.hazard_ratio[2]:.2f} once receptor status and size are in the model, because high-grade tumours are more often receptor-negative and larger. "
                     f"How well does the model order patients? The **concordance index** takes every pair of patients whose order is known and asks how often the one with the earlier event had the higher predicted risk: **{c_clinical:.2f}** here (0.5 is a coin, 1 is perfect).")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The best cut-off is a trap

    Papers often report that patients with "high" expression of a gene do worse, with the threshold between high and low chosen to give the clearest separation. Take a gene with no detectable relation to outcome and try it.
    """)


@app.cell
def _(event, expression, np, p50, stats, years):
    Z = ((expression - expression.mean()) / expression.std()).to_numpy(); gene_p = np.array([2 * stats.norm.sf(abs(b[0] / s[0])) for b, s in (p50.cox_fit(Z[:, [j]], years, event) for j in range(Z.shape[1]))])
    dull_index = int(np.argsort(np.abs(gene_p - 0.5))[2]); dull = expression.iloc[:, dull_index].to_numpy(); cuts = np.quantile(dull, np.linspace(0.2, 0.8, 25)); scan = np.array([p50.logrank(years, event, (dull > c).astype(int))[1] for c in cuts])
    _r = np.random.default_rng(0); null_best = np.array([p50.smallest_p(_r.permutation(dull), years, event, cuts) for _ in range(200)])
    median_calls = int(sum(p50.logrank(years, event, (expression.iloc[:, j] > expression.iloc[:, j].median()).to_numpy().astype(int))[1] < 0.05 for j in range(Z.shape[1])))
    best_calls = int(sum(p50.smallest_p(expression.iloc[:, j].to_numpy(), years, event, np.quantile(expression.iloc[:, j], np.linspace(0.2, 0.8, 25))) < 0.05 for j in range(Z.shape[1])))
    return (
        Z,
        best_calls,
        dull,
        dull_index,
        gene_p,
        median_calls,
        null_best,
        scan,
    )


@app.cell(hide_code=True)
def _(
    C,
    best_calls,
    dull,
    dull_index,
    event,
    expression,
    gene_p,
    median_calls,
    mo,
    np,
    null_best,
    p50,
    plt,
    scan,
    years,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _ax[0].plot(np.linspace(20, 80, 25), scan, "o-", color=C["blue"], ms=4); _ax[0].axhline(0.05, color=C["orange"], ls="--"); _ax[0].set(yscale="log", xlabel="Threshold (percentile of the gene's expression)", ylabel="Log-rank p", title=f"Probe {expression.columns[dull_index]}: one gene, 25 thresholds")
    _ax[1].hist(null_best, bins=np.linspace(0, 1, 21), color=C["grey"]); _ax[1].axvline(0.05, color=C["orange"], ls="--"); _ax[1].set(xlabel="Smallest p over the 25 thresholds, expression shuffled", ylabel="Shuffles", title="What the search finds when there is nothing")
    mo.vstack([_fig, mo.md(f"As a continuous variable this gene has p = {gene_p[dull_index]:.2f} in a Cox model, and split at its median p = {p50.logrank(years, event, (dull > np.median(dull)).astype(int))[1]:.2f}. Scanning 25 thresholds finds one with **p = {scan.min():.3f}**. "
                           f"To see how much the search alone is worth, shuffle the gene's values between patients (so that it cannot carry information) and search again: the smallest p falls below 0.05 in **{(null_best < 0.05).mean():.0%}** of 200 shuffles, not 5%. "
                           f"Across the 76 genes, {median_calls} are significant at the median split and {best_calls} at their best threshold. "
                           "A threshold has to be fixed before looking at the outcome, or the p-value has to come from a procedure that repeats the search, as the shuffle does. Better still, keep the variable continuous: dichotomising throws information away.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Seventy-six genes, fifty-one events

    Now the omics question. Does the 76-gene signature predict metastasis in this independent series?
    """)


@app.cell
def _(mo):
    ridge_ui = mo.ui.slider(steps=[1, 3, 10, 30, 100, 300, 1000], value=30, label="Ridge penalty", show_value=True)
    ridge_ui
    return (ridge_ui,)


@app.cell
def _(
    X_clinical,
    Z,
    event,
    expression,
    gene_p,
    np,
    p50,
    pd,
    ridge_ui,
    ui,
    years,
):
    n_nominal = int((gene_p < 0.05).sum()); n_fdr = int((ui.bh(gene_p) < 0.05).sum()); beta_free, _se = p50.cox_fit(Z, years, event); c_free = p50.concordance(Z @ beta_free, years, event) if np.isfinite(beta_free).all() else np.nan
    beta_ridge, _se = p50.cox_fit(Z, years, event, ridge_ui.value); c_inside = p50.concordance(Z @ beta_ridge, years, event)
    def honest(X, ridge): return float(np.mean([p50.concordance(p50.cross_validated_risk(X, years, event, ridge, seed=s), years, event) for s in range(5)]))
    c_genes = honest(expression.to_numpy(), ridge_ui.value); c_clin_cv = honest(X_clinical, 0.0); c_both = honest(np.c_[X_clinical, expression.to_numpy()], ridge_ui.value)
    ladder = pd.DataFrame([dict(penalty=r, fitted_and_tested_on_the_same_patients=p50.concordance(Z @ p50.cox_fit(Z, years, event, r)[0], years, event), cross_validated=honest(expression.to_numpy(), r)) for r in (1, 10, 100, 1000)])
    return (
        c_both,
        c_clin_cv,
        c_free,
        c_genes,
        c_inside,
        ladder,
        n_fdr,
        n_nominal,
    )


@app.cell(hide_code=True)
def _(
    C,
    c_both,
    c_clin_cv,
    c_free,
    c_genes,
    c_inside,
    event,
    ladder,
    mo,
    n_fdr,
    n_nominal,
    np,
    plt,
    ridge_ui,
):
    _fig, _ax = plt.subplots(figsize=(5.6, 3.5)); _names = ["Clinical", "76 genes", "Both"]; _vals = [c_clin_cv, c_genes, c_both]
    _ax.bar(range(3), _vals, color=[C["grey"], C["blue"], C["orange"]]); _ax.axhline(0.5, color="k", lw=0.6); _ax.set_xticks(range(3), _names); _ax.set(ylim=(0.45, 0.8), ylabel="Cross-validated concordance", title=f"Five-fold cross-validation, penalty {ridge_ui.value}")
    for _i, _v in enumerate(_vals): _ax.text(_i, _v + 0.005, f"{_v:.2f}", ha="center", fontsize=9)
    mo.hstack([_fig, mo.vstack([mo.ui.table(ladder.round(3), selection=None),
        mo.md(f"One gene at a time, {n_nominal} of the 76 reach p < 0.05 and **{n_fdr}** survive a 5% false-discovery rate. With all 76 in one model there are more coefficients than events ({int(event.sum())}), and an unpenalised fit "
              f"{'reaches a concordance of ' + format(c_free, '.2f') + ' on the patients it was fitted to' if np.isfinite(c_free) else 'does not converge'}. That number is memory, not prediction. "
              f"A ridge penalty shrinks the coefficients; at the chosen penalty the fitted-and-tested concordance is {c_inside:.2f}, and the same model judged on patients it never saw gives **{c_genes:.2f}**. "
              f"The clinical variables reach {c_clin_cv:.2f} by the same procedure, and both together {c_both:.2f}. So the signature does carry prognostic information in an independent series, a little more than the four clinical variables, and nowhere near what the in-sample figure suggests. "
              "With 51 events these estimates are rough: repeat the cross-validation with other splits before reading anything into a difference of 0.03.")])], widths=[1, 1.4])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Is the effect constant over time?

    Cox's model assumes that a hazard ratio is the same in year 1 and in year 15. The paper these data come from is titled for the finding that this fails. A simple check: fit the model to the first five years (censoring everyone at five), and separately to the patients still metastasis-free at five years.
    """)


@app.cell
def _(clinical, event, expression, np, p50, pd, years):
    def early_late(x, cut=5.0):
        b1, s1 = p50.cox_fit(x, np.minimum(years, cut), event * (years <= cut)); later = years > cut; b2, s2 = p50.cox_fit(x[later], years[later], event[later])
        return dict(early=np.exp(b1[0]), early_low=np.exp(b1[0] - 1.96 * s1[0]), early_high=np.exp(b1[0] + 1.96 * s1[0]), late=np.exp(b2[0]), late_low=np.exp(b2[0] - 1.96 * s2[0]), late_high=np.exp(b2[0] + 1.96 * s2[0]), z=(b1[0] - b2[0]) / np.hypot(s1[0], s2[0]))
    signature_risk = p50.cross_validated_risk(expression.to_numpy(), years, event, 30.0); signature_risk = (signature_risk - signature_risk.mean()) / signature_risk.std()
    periods = pd.DataFrame({"Oestrogen receptor positive": early_late(clinical.er_positive.to_numpy(float)), "Grade 3": early_late(clinical.grade3.to_numpy(float)), "Signature score (per SD, cross-validated)": early_late(signature_risk)}).T
    events_early, events_late = int((event * (years <= 5)).sum()), int(event[years > 5].sum())
    return events_early, events_late, periods


@app.cell(hide_code=True)
def _(C, events_early, events_late, mo, np, periods, plt):
    _fig, _ax = plt.subplots(figsize=(6.4, 3.2)); _y = np.arange(len(periods))
    _ax.errorbar(periods.early, _y + 0.12, xerr=[periods.early - periods.early_low, periods.early_high - periods.early], fmt="o", color=C["blue"], label=f"First 5 years ({events_early} events)"); _ax.errorbar(periods.late, _y - 0.12, xerr=[periods.late - periods.late_low, periods.late_high - periods.late], fmt="s", color=C["orange"], label=f"After 5 years ({events_late} events)")
    _ax.axvline(1, color="k", lw=0.6); _ax.set_yticks(_y, periods.index, fontsize=8); _ax.set(xscale="log", xlabel="Hazard ratio (95% interval)", title="The same variable, early and late"); _ax.legend(fontsize=7)
    mo.vstack([_fig, mo.md(f"In the first five years a receptor-positive tumour has **{periods.early.iloc[0]:.2f}** times the hazard of a negative one; after five years the ratio is {periods.late.iloc[0]:.2f}, with an interval that includes 1. "
                           f"Grade 3 goes from {periods.early.iloc[1]:.2f} to {periods.late.iloc[1]:.2f}, and the signature score from {periods.early.iloc[2]:.2f} to {periods.late.iloc[2]:.2f} per standard deviation. "
                           f"The three markers predict **early** metastasis. Among women who reach five years without one, receptor status and the signature are close to 1, and grade even points the other way, though with only {events_late} late events its interval reaches {periods.late_high.iloc[1]:.2f}. "
                           "The single hazard ratios of section 2 are averages over a period in which the effect changes; they describe no particular year. Always look at the curves, or test the assumption, before quoting one number.")])


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A patient is censored at 3 years. In the Kaplan-Meier estimate she",
                ["is removed from the data", "is counted as an event at 3 years", "counts among those at risk up to 3 years and not afterwards", "is assumed to survive to the end"], 2,
                "She contributes the information she has: no event during three years of observation."),
        ui.quiz("Why does the baseline hazard not need to be specified in Cox regression?",
                ["It is assumed constant", "It cancels in the ratio that makes up each term of the partial likelihood", "It is estimated first by Kaplan-Meier", "It is set to 1"], 1,
                "Each term compares patients at risk at the same moment, so the shared factor h₀(t) drops out."),
        ui.quiz("An author tests 25 thresholds for a marker and reports the one with p = 0.02. The honest reading is",
                ["significant at 5%", "not interpretable as it stands: under no effect, the best of 25 thresholds is below 0.05 far more often than 5% of the time", "significant after Bonferroni", "the marker is bimodal"], 1,
                "The thresholds are correlated, so Bonferroni is too harsh and the raw p far too generous. A permutation that repeats the search gives the right answer."),
        ui.quiz("A model with 76 genes fitted on 198 patients has a concordance of 0.9 on those same patients and 0.68 in cross-validation. Which describes its value for a new patient?",
                ["0.9", "0.68", "their average", "neither"], 1,
                "With more coefficients than events the model can memorise the training patients. Only patients held out of the fit measure prediction."),
        ui.quiz("A hazard ratio of 0.4 in the first five years and about 0.9 afterwards means that",
                ["the Cox model is wrong and useless", "the proportional-hazards assumption fails, and a single hazard ratio for the whole follow-up hides a time-dependent effect", "the late data are unreliable", "the variable should be dichotomised"], 1,
                "The model is still useful with time-dependent effects or separate periods. One overall number is the misleading part."),
        mo.md("## Limits"), ui.limitations("50"),
        mo.accordion({"Exercises": mo.md("""
    1. Add Greenwood's formula for the variance of the Kaplan-Meier estimate and draw 95% bands. How wide are they at 15 years?
    2. Stratify the log-rank test for receptor status by grade (sum observed − expected and the variances within each grade). Does the conclusion change?
    3. Choose the ridge penalty inside the cross-validation (an inner loop on each training set). Is the honest concordance lower than the best value in the table?
    4. Repeat the five-fold cross-validation of section 4 with 50 different splits and plot the spread of clinical, genes and both. Is the gain from the genes larger than the spread?
    5. Replace the five-year split of section 5 by a model with an interaction between the marker and log(time). (Hint: this needs the data split at every event time.)
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form50, view50 = panel.editor("P50")
    view50
    return (form50,)


@app.cell(hide_code=True)
def _(form50, panel):
    panel.result("P50", form50)


if __name__ == "__main__":
    app.run()
