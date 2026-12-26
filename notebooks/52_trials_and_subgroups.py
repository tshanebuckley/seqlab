import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="46 Trials and subgroups")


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
    return C, data, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("52 · A randomised trial and its subgroups", 50, [
        "say what randomisation buys, and check it on the baseline table",
        "express a treatment effect on the absolute and the relative scale, with its uncertainty",
        "see why 'significant in women, not in men' is not evidence that the effect differs",
        "test for a difference between subgroups directly, and count how often chance produces one",
        "connect all this to predictive biomarkers, which are subgroup claims",
    ], ["indo_rct"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 50 separated *prognostic* markers (who will do badly) from *predictive* ones (who will benefit from a treatment). A predictive biomarker is a claim about a **subgroup of a randomised trial**: the treatment works in marker-positive patients and not in the others. Most such claims do not survive, and the reason can be seen in any trial.

    The data are a real one (Elmunzer et al., 2012). ERCP is an endoscopic procedure on the bile and pancreatic ducts; its commonest serious complication is pancreatitis. 602 patients at raised risk were randomised to a single dose of rectal indomethacin, an anti-inflammatory drug, or placebo, immediately after the procedure. The outcome is pancreatitis: yes or no.
    """)


@app.cell
def _(pd):
    from seqlab.projects import p52

    treated, pancreatitis, subgroups = p52.load_trial(); n_patients = len(treated); risk_control = pancreatitis[treated == 0].mean(); risk_treated = pancreatitis[treated == 1].mean()
    counts = pd.DataFrame([[int(pancreatitis[treated == a].sum()), int((treated == a).sum()), pancreatitis[treated == a].mean()] for a in (0, 1)], index=["Placebo", "Indomethacin"], columns=["Pancreatitis", "Patients", "Risk"])
    return (
        counts,
        n_patients,
        p52,
        pancreatitis,
        risk_control,
        risk_treated,
        subgroups,
        treated,
    )


@app.cell(hide_code=True)
def _(counts, mo, n_patients, risk_control, risk_treated, treated):
    mo.hstack([mo.ui.table(counts.assign(Risk=counts.Risk.map("{:.1%}".format)).reset_index(names="Arm"), selection=None),
               mo.md(f"**{n_patients} patients**, {int((treated == 1).sum())} given indomethacin and {int((treated == 0).sum())} placebo. Pancreatitis followed in {risk_control:.1%} of the placebo group and {risk_treated:.1%} of the indomethacin group.")], widths=[1, 1.2])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What randomisation buys

    In observational data, treated and untreated patients differ in ways that also affect the outcome, and no adjustment is guaranteed to remove that. Randomisation removes it by construction: which arm a patient lands in is decided by chance, so it cannot be related to anything about the patient, measured or not. The baseline table shows it for the measured characteristics.
    """)


@app.cell
def _(np, p52, pd, subgroups, treated):
    balance = pd.DataFrame(dict(characteristic=subgroups.columns, placebo=[subgroups[c][treated == 0].mean() for c in subgroups], indomethacin=[subgroups[c][treated == 1].mean() for c in subgroups], standardised_difference=[p52.standardised_difference(treated, subgroups[c]) for c in subgroups]))
    _r = np.random.default_rng(0); chance_balance = np.array([np.abs([p52.standardised_difference(_r.permutation(treated), subgroups[c]) for c in subgroups]).max() for _ in range(300)])
    return balance, chance_balance


@app.cell(hide_code=True)
def _(balance, chance_balance, mo, np):
    mo.vstack([mo.ui.table(balance.assign(placebo=balance.placebo.map("{:.0%}".format), indomethacin=balance.indomethacin.map("{:.0%}".format), standardised_difference=balance.standardised_difference.round(2)), selection=None, page_size=8),
               mo.md(f"The largest imbalance among {len(balance)} characteristics is a standardised difference of {balance.standardised_difference.abs().max():.2f} ({balance.characteristic[balance.standardised_difference.abs().idxmax()]}). "
                     f"Re-drawing the allocation at random 300 times gives a largest imbalance of {np.median(chance_balance):.2f} in the median, so this is what chance looks like. "
                     "Baseline differences in a randomised trial are chance by definition, which is why testing them for 'significance' is pointless: the null hypothesis is known to be true.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How large is the effect?

    The same result can be stated in several ways, and they do not sound alike.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Absolute and relative effects", [
        (r"\mathrm{RD} = p_1 - p_0", "Risk difference: how many fewer events per patient treated. The scale on which benefit and harm are weighed."),
        (r"\mathrm{SE}(\mathrm{RD}) = \sqrt{\frac{p_1(1-p_1)}{n_1} + \frac{p_0(1-p_0)}{n_0}}", "Two independent proportions."),
        (r"\mathrm{NNT} = \frac{1}{|\mathrm{RD}|}", "Number needed to treat: how many patients must be treated to prevent one event."),
        (r"\mathrm{RR} = \frac{p_1}{p_0},\qquad \mathrm{SE}(\log \mathrm{RR}) = \sqrt{\frac1a - \frac1{n_1} + \frac1c - \frac1{n_0}}", "Relative risk, with a and c the events in the two arms. Its interval is built on the log scale."),
        (r"\mathrm{RD} = p_0\,(\mathrm{RR} - 1)", "The link between the two: for the same relative risk, the absolute benefit is proportional to the risk the patient started with."),
    ])


@app.cell
def _(np, p52, pancreatitis, stats, treated):
    rd, rd_se = p52.risk_difference(treated, pancreatitis); rr, rr_low, rr_high = p52.relative_risk(treated, pancreatitis); p_overall = 2 * stats.norm.sf(abs(rd / rd_se))
    _r = np.random.default_rng(1); shuffled = np.array([p52.risk_difference(_r.permutation(treated), pancreatitis)[0] for _ in range(5000)]); p_permutation = (1 + (np.abs(shuffled) >= abs(rd)).sum()) / 5001
    return p_overall, p_permutation, rd, rd_se, rr, rr_high, rr_low, shuffled


@app.cell(hide_code=True)
def _(
    C,
    mo,
    p_overall,
    p_permutation,
    plt,
    rd,
    rd_se,
    rr,
    rr_high,
    rr_low,
    shuffled,
):
    _fig, _ax = plt.subplots(figsize=(5.4, 3.3)); _ax.hist(shuffled * 100, bins=40, color=C["grey"]); _ax.axvline(rd * 100, color=C["orange"], lw=2); _ax.set(xlabel="Risk difference (percentage points) with the arms re-drawn at random", ylabel="Re-randomisations", title="The observed difference against chance allocations")
    mo.hstack([_fig, mo.md(f"- **Risk difference:** {rd * 100:.1f} percentage points (95% interval {100 * (rd - 1.96 * rd_se):.1f} to {100 * (rd + 1.96 * rd_se):.1f}).\n- **Number needed to treat:** {1 / abs(rd):.0f} patients for one case of pancreatitis prevented (interval {1 / abs(rd - 1.96 * rd_se):.0f} to {1 / abs(rd + 1.96 * rd_se):.0f}).\n"
                           f"- **Relative risk:** {rr:.2f} ({rr_low:.2f} to {rr_high:.2f}), that is, {1 - rr:.0%} fewer cases.\n\n'Nearly halves the risk' and 'prevents one case in {1 / abs(rd):.0f}' are the same finding. "
                           f"The p-value is {p_overall:.3f} by the normal approximation. Randomisation also supplies its own test, with no model at all: re-draw the allocation and see how often chance alone gives a difference this large. In 5,000 re-randomisations it happens with probability **{p_permutation:.3f}**.")], widths=[1, 1.2])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Who benefits?

    The natural next question, and where things go wrong. Split the patients by a baseline characteristic and estimate the effect in each part.
    """)


@app.cell
def _(p52, pancreatitis, pd, stats, subgroups, treated):
    def subgroup_row(name):
        g = subgroups[name].to_numpy(); d1, s1 = p52.risk_difference(treated[g == 1], pancreatitis[g == 1]); d0, s0 = p52.risk_difference(treated[g == 0], pancreatitis[g == 0]); z, p = p52.interaction(treated, pancreatitis, g)
        return dict(characteristic=name, n_yes=int(g.sum()), effect_yes=d1, se_yes=s1, p_yes=2 * stats.norm.sf(abs(d1 / s1)), n_no=int((g == 0).sum()), effect_no=d0, se_no=s0, p_no=2 * stats.norm.sf(abs(d0 / s0)), p_interaction=p)
    forest = pd.DataFrame([subgroup_row(c) for c in subgroups]); discordant = forest[(forest.p_yes < 0.05) != (forest.p_no < 0.05)]; sex = forest[forest.characteristic == "Male"].iloc[0]
    return discordant, forest, sex


@app.cell(hide_code=True)
def _(C, discordant, forest, mo, plt, rd, sex):
    _fig, _ax = plt.subplots(figsize=(8.4, 0.34 * 2 * len(forest) + 1)); _y = 0; _ticks = []; _labels = []
    for _row in forest.itertuples():
        for _name, _d, _s, _n in ((f"{_row.characteristic}: yes", _row.effect_yes, _row.se_yes, _row.n_yes), (f"{_row.characteristic}: no", _row.effect_no, _row.se_no, _row.n_no)):
            _sig = abs(_d / _s) > 1.96; _ax.errorbar(_d * 100, _y, xerr=196 * _s, fmt="o", color=C["blue"] if _sig else C["grey"], ms=4, lw=1.2); _ticks.append(_y); _labels.append(f"{_name} (n = {_n})"); _y -= 1
        _y -= 0.4
    _ax.axvline(0, color="k", lw=0.6); _ax.axvline(rd * 100, color=C["orange"], ls="--", lw=1, label="All patients"); _ax.set_yticks(_ticks, _labels, fontsize=6.5); _ax.set(xlabel="Risk difference, indomethacin − placebo (percentage points, 95% interval)", title="Effect in each subgroup (blue: p < 0.05 within the subgroup)"); _ax.legend(fontsize=7)
    mo.vstack([_fig, mo.md(f"Every one of the {2 * len(forest)} estimates favours indomethacin. But the intervals of {int((forest.p_yes >= 0.05).sum() + (forest.p_no >= 0.05).sum())} of them cross zero. For **{len(discordant)} of the {len(forest)} characteristics**, the effect is 'significant' in one subgroup and 'not significant' in the other. "
                           f"For example: in women the risk difference is {sex.effect_no * 100:.1f} points (p = {sex.p_no:.3f}); in men it is {sex.effect_yes * 100:.1f} points (p = {sex.p_yes:.2f}). A careless report would say that indomethacin works in women and not in men.\n\n"
                           f"That reading is wrong. There are {sex.n_no} women and {sex.n_yes} men, so the men's estimate is simply less precise; its interval comfortably includes the women's value. 'Not significant' in a small subgroup is what a real effect looks like when there are too few patients to see it.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The right question: do the effects differ?

    To claim that the treatment works differently in two subgroups, compare the two effects with each other. That is the **interaction test**: the difference between the two risk differences, divided by its standard error.
    """)


@app.cell
def _(forest, p52):
    forest_sorted = forest.sort_values("p_interaction").reset_index(drop=True); adjusted = p52.holm(forest_sorted.p_interaction.to_numpy()); n_interactions = int((forest.p_interaction < 0.05).sum())
    return adjusted, forest_sorted, n_interactions


@app.cell(hide_code=True)
def _(
    adjusted,
    discordant,
    forest,
    forest_sorted,
    mo,
    n_interactions,
    pd,
    sex,
):
    mo.vstack([mo.ui.table(pd.DataFrame(dict(characteristic=forest_sorted.characteristic, effect_if_yes=(forest_sorted.effect_yes * 100).round(1), effect_if_no=(forest_sorted.effect_no * 100).round(1), p_interaction=forest_sorted.p_interaction.round(2), holm_adjusted=adjusted.round(2))), selection=None, page_size=8),
               mo.md(f"The interaction p-value for sex is {sex.p_interaction:.2f}. Of the {len(forest)} characteristics, **{n_interactions}** show a difference between subgroups at p < 0.05, and the smallest p-value is {forest.p_interaction.min():.2f} ({forest_sorted.characteristic[0]}). "
                     f"The {len(discordant)} 'significant in one, not in the other' patterns of section 3 were all produced by unequal subgroup sizes and chance. The data are consistent with indomethacin lowering the risk by a similar amount in everyone.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How often does chance produce a subgroup finding?

    Sixteen characteristics give thirty-two subgroups and sixteen interaction tests. To see what that many looks can turn up, make trials in which the treatment certainly does nothing: keep the patients and their outcomes, re-draw who was 'treated' at random, and run the same subgroup analysis.
    """)


@app.cell
def _(np, p52, pancreatitis, subgroups, treated):
    _r = np.random.default_rng(2); G = subgroups.to_numpy(); null_runs = []
    for _ in range(400):
        _t = _r.permutation(treated); _overall = abs(np.divide(*p52.risk_difference(_t, pancreatitis))) > 1.96; _benefit = _inter = False
        for _j in range(G.shape[1]):
            _g = G[:, _j]; _d1, _s1 = p52.risk_difference(_t[_g == 1], pancreatitis[_g == 1]); _d0, _s0 = p52.risk_difference(_t[_g == 0], pancreatitis[_g == 0])
            _benefit |= (_d1 / _s1 < -1.96) or (_d0 / _s0 < -1.96); _inter |= abs((_d1 - _d0) / np.hypot(_s1, _s0)) > 1.96
        null_runs.append((_overall, _benefit, _inter))
    null_runs = np.array(null_runs); expected_any = 1 - 0.95 ** G.shape[1]
    return expected_any, null_runs


@app.cell(hide_code=True)
def _(C, expected_any, mo, null_runs, plt):
    _fig, _ax = plt.subplots(figsize=(5.6, 3.2)); _v = null_runs.mean(0); _ax.bar(range(3), _v, color=[C["grey"], C["orange"], C["orange"]]); _ax.axhline(0.05, color="k", ls="--", lw=0.8)
    _ax.set_xticks(range(3), ["Overall effect\nsignificant", "Some subgroup shows\n'significant benefit'", "Some interaction\nsignificant"], fontsize=8); _ax.set(ylabel="Share of trials with no effect", ylim=(0, 1), title="400 trials in which the drug does nothing")
    for _i, _x in enumerate(_v): _ax.text(_i, _x + 0.02, f"{_x:.0%}", ha="center", fontsize=9)
    mo.hstack([_fig, mo.md(f"The overall comparison is wrong at the promised rate: {null_runs[:, 0].mean():.0%} of these empty trials come out 'significant'. But **{null_runs[:, 1].mean():.0%}** contain at least one subgroup in which the useless drug 'significantly' helps, and **{null_runs[:, 2].mean():.0%}** at least one 'significant' interaction "
                           f"(sixteen independent tests would give {expected_any:.0%}). So a trial that failed overall can be 'rescued' by a subgroup in {null_runs[:, 1].mean():.0%} of cases, and a trial that succeeded can be decorated with a 'differential effect' in {null_runs[:, 2].mean():.0%}. "
                           "Holm's correction in section 4 is one defence. The better ones are made before the data exist: name a few subgroups in the protocol with a biological reason for each, test them by interaction, and treat anything else as a hypothesis for the next trial.")], widths=[1, 1.3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. A difference that is real: baseline risk

    One kind of subgroup difference is expected even when the drug works identically in everyone. If the *relative* effect is constant, patients at higher risk gain more in *absolute* terms.
    """)


@app.cell
def _(data, p52, pancreatitis, pd, rr, treated):
    _d = pd.read_csv(data.fetch("indo_rct")); score = _d.risk.to_numpy(); strata = []
    for _lo, _hi, _name in ((0, 2, "Risk score below 2"), (2, 3, "Risk score 2 to 2.5"), (3, 99, "Risk score 3 or more")):
        _m = (score >= _lo) & (score < _hi); _rd, _se = p52.risk_difference(treated[_m], pancreatitis[_m]); _rr = p52.relative_risk(treated[_m], pancreatitis[_m])
        strata.append(dict(stratum=_name, patients=int(_m.sum()), risk_on_placebo=pancreatitis[_m & (treated == 0)].mean(), risk_difference=_rd, relative_risk=_rr[0], rr_low=_rr[1], rr_high=_rr[2], needed_to_treat=1 / abs(_rd), expected_if_constant=pancreatitis[_m & (treated == 0)].mean() * (rr - 1)))
    strata = pd.DataFrame(strata)
    return (strata,)


@app.cell(hide_code=True)
def _(mo, rr, strata):
    mo.vstack([mo.ui.table(strata.assign(risk_on_placebo=strata.risk_on_placebo.map("{:.1%}".format), risk_difference=(strata.risk_difference * 100).round(1), relative_risk=strata.relative_risk.round(2), rr_low=strata.rr_low.round(2), rr_high=strata.rr_high.round(2), needed_to_treat=strata.needed_to_treat.round(0), expected_if_constant=(strata.expected_if_constant * 100).round(1))
                           .rename(columns=dict(risk_difference="risk difference (points)", rr_low="95% from", rr_high="to", expected_if_constant="points expected at the overall relative risk")), selection=None),
               mo.md(f"The trial recorded a risk score for each patient before randomisation. Risk on placebo rises from {strata.risk_on_placebo.iloc[0]:.0%} to {strata.risk_on_placebo.iloc[2]:.0%} across the three strata. If the overall relative risk of {rr:.2f} held in each, the absolute benefit would grow from {abs(strata.expected_if_constant.iloc[0]) * 100:.1f} to {abs(strata.expected_if_constant.iloc[2]) * 100:.1f} points. "
                     f"The observed differences are {abs(strata.risk_difference.iloc[0]) * 100:.1f}, {abs(strata.risk_difference.iloc[1]) * 100:.1f} and {abs(strata.risk_difference.iloc[2]) * 100:.1f} points, with relative risks whose intervals all overlap widely. "
                     "With about 200 patients per stratum the trial cannot confirm or refute the constant-relative-risk pattern; it is shown here because it is the reasoning used to decide whom to treat: the relative effect comes from the trial, the baseline risk from the patient, and their product is the benefit to weigh against harm and cost.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Back to biomarkers

    A claim that a gene signature or a mutation predicts benefit from a drug is an interaction claim, and needs what section 4 needs: both marker groups randomised to both treatments, and a test of the difference in effect. Three common shortcuts fail for the reasons above.

    - **Treated patients only.** If marker-positive patients on the drug do better than marker-negative patients on the drug, the marker may simply be prognostic (notebook 50). Without the untreated arm there is no way to tell.
    - **Significant in marker-positive, not in marker-negative.** Section 3.
    - **A marker chosen after looking.** With thousands of genes there is always one that splits the trial 'significantly' (sections 5 here and 3 of notebook 50).
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why is a p-value for baseline differences between the arms of a randomised trial uninformative?",
                ["Baseline data are unreliable", "Any difference is due to chance by construction, so the null hypothesis being tested is known to be true", "The samples are too small", "Because of multiple testing only"], 1,
                "Randomisation guarantees that imbalances are chance. Their size matters for precision; their 'significance' means nothing."),
        ui.quiz("A drug lowers risk from 2% to 1% in one population and from 40% to 20% in another. Which is true?",
                ["The drug works better in the second", "The relative risk is the same (0.5); the number needed to treat is 100 in the first and 5 in the second", "The drug works better in the first", "The two results contradict each other"], 1,
                "Relative effects often transfer between populations. Absolute benefit depends on baseline risk."),
        ui.quiz("The effect is significant in women (p = 0.004) and not in men (p = 0.46). What can be concluded about a difference between the sexes?",
                ["The drug works only in women", "Nothing, until the two effects are compared directly with an interaction test", "The drug harms men", "Men should not be treated"], 1,
                "Two p-values on opposite sides of 0.05 do not differ significantly from each other. Here the interaction p-value is about 0.5."),
        ui.quiz("A trial is negative overall, and the authors report a significant benefit in one of twenty subgroups examined. The sensible response is",
                ["adopt the drug for that subgroup", "treat it as a hypothesis: with twenty looks, such a finding arises by chance in a large share of trials of an ineffective drug", "ignore the trial", "pool the subgroups"], 1,
                "In the re-randomised trials of section 5, a large share showed a 'significant' subgroup with a drug that did nothing."),
        ui.quiz("Patients with a mutation who received drug X lived longer than patients without it who received drug X. Does the mutation predict benefit from X?",
                ["Yes", "Not shown: without untreated patients, the mutation may just mark a better prognosis", "No", "Only if p < 0.001"], 1,
                "Prediction of benefit is a treatment-by-marker interaction. It needs the comparison with control in both marker groups."),
        mo.md("## Limits"), ui.limitations("52"),
        mo.accordion({"Exercises": mo.md("""
    1. Compute the odds ratio and its interval for the overall effect. How does it compare with the relative risk, and why are they close here?
    2. Redo section 3 on the relative-risk scale. Do the same characteristics look 'discordant'?
    3. Fit a logistic regression with treatment, sex and their product. Is the interaction p-value close to the one in section 4?
    4. How large would the trial need to be to detect, with 80% power, an effect in men that is half the effect in women? (Simulate.)
    5. In the re-randomised trials, apply Holm's correction to the sixteen interaction tests. How often does any survive?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form52, view52 = panel.editor("P52")
    view52
    return (form52,)


@app.cell(hide_code=True)
def _(form52, panel):
    panel.result("P52", form52)


if __name__ == "__main__":
    app.run()
