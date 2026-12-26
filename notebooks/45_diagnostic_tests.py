import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="45 Diagnostic tests")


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
    ui.header("45 · Is this test any good? Evaluating biomarkers and risk models", 55, [
        "turn a marker and a threshold into sensitivity and specificity, and read a ROC curve",
        "put honest uncertainty on an AUC and on a difference between two markers",
        "see why a threshold chosen on the data looks better than it is",
        "convert test accuracy into what a patient wants to know, which depends on prevalence",
        "check a risk model's calibration in new patients, and ask whether using it would do more good than harm",
    ], ["asah_biomarkers", "pima_train", "pima_test"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Much of omics is aimed at this: a measurement that tells who is ill, who will do badly, or who will respond. Before any of that reaches a patient, the measurement has to be evaluated as a **test**. The methods are simple and the ways to fool oneself are many.

    Two real datasets:

    - **A biomarker study.** 113 patients after a brain haemorrhage (aneurysmal subarachnoid haemorrhage). Two proteins were measured in blood on admission, S100B and NDKA, and each patient's outcome at six months was recorded as good or poor (Turck et al. 2010). A clinical severity grade (WFNS, 1 to 5) is available too.
    - **A risk model.** Diabetes in Pima women (Smith et al. 1988): seven routine measurements, 200 women to develop a model and 332 others to check it.
    """)


@app.cell
def _():
    from seqlab.projects import p45

    asah = p45.load_asah(); poor = asah.poor.to_numpy(); s100b = asah.s100b.to_numpy(); ndka = asah.ndka.to_numpy(); wfns = asah.wfns.to_numpy(float)
    return asah, ndka, p45, poor, s100b, wfns


@app.cell(hide_code=True)
def _(asah, mo, np, poor, s100b):
    mo.md(f"**{len(asah)} patients, {int(poor.sum())} with a poor outcome** ({poor.mean():.0%}). S100B ranges from {s100b.min():.2f} to {s100b.max():.2f} µg/l, with a median of {np.median(s100b[poor == 1]):.2f} in those who did poorly and {np.median(s100b[poor == 0]):.2f} in those who did well.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One threshold, two error rates

    A continuous marker becomes a test by choosing a threshold. Each choice gives two numbers: **sensitivity** (of those with a poor outcome, the share above the threshold) and **specificity** (of those with a good outcome, the share below it). Raise the threshold and one goes up as the other goes down.
    """)


@app.cell
def _(mo):
    threshold_ui = mo.ui.slider(0.05, 0.6, 0.01, value=0.2, label="Call the test positive when S100B is at least", show_value=True)
    threshold_ui
    return (threshold_ui,)


@app.cell
def _(ndka, p45, pd, poor, s100b, threshold_ui, wfns):
    sens, spec = p45.sens_spec(s100b, poor, threshold_ui.value); positive = s100b >= threshold_ui.value; table22 = pd.DataFrame([[int((positive & (poor == 1)).sum()), int((positive & (poor == 0)).sum())], [int((~positive & (poor == 1)).sum()), int((~positive & (poor == 0)).sum())]], index=["Test positive", "Test negative"], columns=["Poor outcome", "Good outcome"])
    fpr_s, tpr_s, auc_s = p45.roc(s100b, poor); fpr_n, tpr_n, auc_n = p45.roc(ndka, poor); fpr_w, tpr_w, auc_w = p45.roc(wfns, poor)
    return (
        auc_n,
        auc_s,
        auc_w,
        fpr_n,
        fpr_s,
        fpr_w,
        sens,
        spec,
        table22,
        tpr_n,
        tpr_s,
        tpr_w,
    )


@app.cell(hide_code=True)
def _(
    C,
    auc_n,
    auc_s,
    auc_w,
    fpr_n,
    fpr_s,
    fpr_w,
    mo,
    np,
    plt,
    poor,
    s100b,
    sens,
    spec,
    table22,
    threshold_ui,
    tpr_n,
    tpr_s,
    tpr_w,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); _b = np.linspace(0, 0.8, 33)
    _ax[0].hist(np.clip(s100b[poor == 0], 0, 0.8), bins=_b, color=C["blue"], alpha=0.7, label="Good outcome"); _ax[0].hist(np.clip(s100b[poor == 1], 0, 0.8), bins=_b, color=C["orange"], alpha=0.7, label="Poor outcome"); _ax[0].axvline(threshold_ui.value, color="k", ls="--"); _ax[0].set(xlabel="S100B (µg/l; values above 0.8 shown at 0.8)", ylabel="Patients", title="The two groups overlap"); _ax[0].legend(fontsize=8)
    _ax[1].plot(fpr_s, tpr_s, color=C["blue"], label=f"S100B (AUC {auc_s:.2f})"); _ax[1].plot(fpr_n, tpr_n, color=C["grey"], label=f"NDKA (AUC {auc_n:.2f})"); _ax[1].plot(fpr_w, tpr_w, color=C["orange"], label=f"Clinical grade (AUC {auc_w:.2f})"); _ax[1].plot([0, 1], [0, 1], color="k", lw=0.5, ls=":")
    _ax[1].plot(1 - spec, sens, "o", color="k", ms=7); _ax[1].set(xlabel="1 − specificity (false-positive rate)", ylabel="Sensitivity", title="ROC curves: every threshold at once"); _ax[1].legend(fontsize=8, loc="lower right")
    mo.vstack([_fig, mo.hstack([mo.ui.table(table22.reset_index(names=""), selection=None), mo.md(f"At a threshold of **{threshold_ui.value:.2f}**: sensitivity **{sens:.0%}**, specificity **{spec:.0%}** (the black dot). "
        f"The **ROC curve** traces that dot over all thresholds, and the area under it (AUC) summarises the marker without choosing one. The AUC has a direct meaning: the probability that a randomly chosen patient with a poor outcome has a higher value than a randomly chosen patient with a good one. It is the rank statistic of notebook 43. "
        f"S100B reaches {auc_s:.2f}, NDKA {auc_n:.2f}, and the bedside clinical grade, which costs nothing, {auc_w:.2f}.")], widths=[1, 2])])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How sure are we?

    An AUC from 113 patients is an estimate. The bootstrap gives its uncertainty: resample the patients with replacement many times and recompute. For a **comparison** of two markers measured in the same patients, resample patients and recompute both, so that the difference is taken within each resample.
    """)


@app.cell
def _(auc_n, auc_s, auc_w, ndka, np, pd, poor, s100b, wfns):
    from scipy.stats import rankdata

    def auc(marker, outcome): r = rankdata(marker); n1 = outcome.sum(); return (r[outcome == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(outcome) - n1))
    _r = np.random.default_rng(0); boot = []
    for _ in range(2000):
        _i = _r.integers(0, len(poor), len(poor))
        if 0 < poor[_i].sum() < len(_i): boot.append((auc(s100b[_i], poor[_i]), auc(ndka[_i], poor[_i]), auc(wfns[_i], poor[_i])))
    boot = np.array(boot); interval = lambda v: (np.quantile(v, 0.025), np.quantile(v, 0.975))
    intervals = pd.DataFrame([dict(quantity=name, estimate=est, low=interval(v)[0], high=interval(v)[1]) for name, est, v in (("AUC of S100B", auc_s, boot[:, 0]), ("AUC of NDKA", auc_n, boot[:, 1]), ("AUC of clinical grade", auc_w, boot[:, 2]), ("S100B minus NDKA", auc_s - auc_n, boot[:, 0] - boot[:, 1]), ("Clinical grade minus S100B", auc_w - auc_s, boot[:, 2] - boot[:, 0]))])
    return auc, intervals


@app.cell(hide_code=True)
def _(auc_n, auc_s, auc_w, intervals, mo):
    mo.vstack([mo.ui.table(intervals.round(2).rename(columns=dict(low="95% from", high="to")), selection=None),
               mo.md(f"The AUC of S100B is known only to within {intervals.low[0]:.2f} to {intervals.high[0]:.2f}. S100B looks better than NDKA by {auc_s - auc_n:.2f}, but the interval for the difference runs from {intervals.low[3]:.2f} to {intervals.high[3]:.2f}: "
                     f"{'it includes zero, so this study cannot say that one marker is better than the other' if intervals.low[3] < 0 < intervals.high[3] else 'it excludes zero'}. "
                     f"The clinical grade beats S100B by {auc_w - auc_s:.2f} ({intervals.low[4]:.2f} to {intervals.high[4]:.2f}). The question that matters for a new marker is rarely its own AUC. It is whether it adds anything to what the clinician already has.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The 'optimal' threshold

    A paper usually reports a threshold, often the one that maximises sensitivity + specificity − 1 (Youden's index). Chosen on the same patients it is reported on, it is the best of many tries, like the cut-off of notebook 44. To measure the optimism: choose the threshold in a bootstrap sample, then apply it to the patients left out of that sample.
    """)


@app.cell
def _(np, p45, pd, poor, s100b):
    def youden(marker, outcome, t): a, b = p45.sens_spec(marker, outcome, t); return a + b - 1
    candidates = np.unique(s100b); index_all = np.array([youden(s100b, poor, t) for t in candidates]); best_threshold = candidates[index_all.argmax()]; best_sens, best_spec = p45.sens_spec(s100b, poor, best_threshold)
    _r = np.random.default_rng(1); optimism = []
    for _ in range(500):
        _i = _r.integers(0, len(poor), len(poor)); _out = np.setdiff1d(np.arange(len(poor)), _i)
        if not (0 < poor[_out].sum() < len(_out)) or not (0 < poor[_i].sum() < len(_i)): continue
        _c = np.unique(s100b[_i]); _v = np.array([youden(s100b[_i], poor[_i], t) for t in _c]); _t = _c[_v.argmax()]; optimism.append(dict(threshold=_t, chosen_on=_v.max(), left_out=youden(s100b[_out], poor[_out], _t)))
    optimism = pd.DataFrame(optimism)
    return best_sens, best_spec, best_threshold, index_all, optimism


@app.cell(hide_code=True)
def _(best_sens, best_spec, best_threshold, index_all, mo, optimism):
    mo.md(f"On all patients the best threshold is **{best_threshold:.2f} µg/l**, with sensitivity {best_sens:.0%} and specificity {best_spec:.0%} (Youden's index {index_all.max():.2f}). "
          f"In the resampling, the index averages {optimism.chosen_on.mean():.2f} on the patients used to choose the threshold and **{optimism.left_out.mean():.2f}** on those left out. The chosen threshold itself moves between {optimism.threshold.quantile(0.05):.2f} and {optimism.threshold.quantile(0.95):.2f} from one resample to the next. "
          "A threshold found in one study and its accuracy should be treated as a proposal to be tested in new patients, with the threshold fixed in advance.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What the patient wants to know

    Sensitivity and specificity describe the test given the truth. A patient with a positive result wants the reverse: given this result, what is the chance of the outcome? Those are the **predictive values**, and they depend on how common the outcome is among the people tested.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From accuracy to predictive value", [
        (r"\text{sens} = P(+ \mid D),\qquad \text{spec} = P(- \mid \bar D)", "Properties of the test, measured in people whose true state is known."),
        (r"P(D \mid +) = \frac{P(+ \mid D)\,P(D)}{P(+ \mid D)\,P(D) + P(+ \mid \bar D)\,P(\bar D)}", "Bayes' rule. P(D) is the prevalence: the probability of disease before testing."),
        (r"\mathrm{PPV} = \frac{\text{sens}\cdot \pi}{\text{sens}\cdot \pi + (1-\text{spec})(1-\pi)}", "The positive predictive value, with prevalence π."),
        (r"\frac{\mathrm{PPV}}{1-\mathrm{PPV}} = \frac{\pi}{1-\pi}\times\frac{\text{sens}}{1-\text{spec}}", "On the odds scale: odds after a positive test = odds before × the likelihood ratio. The test multiplies whatever odds the patient arrived with."),
    ])


@app.cell
def _(mo, poor):
    prevalence_ui = mo.ui.slider(0.01, 0.6, 0.01, value=round(float(poor.mean()), 2), label="Prevalence among those tested", show_value=True)
    prevalence_ui
    return (prevalence_ui,)


@app.cell
def _(best_sens, best_spec, np, p45, poor, prevalence_ui):
    ppv, npv = p45.predictive_values(best_sens, best_spec, prevalence_ui.value); prevalence_grid = np.linspace(0.005, 0.6, 120); curve_ppv = np.array([p45.predictive_values(best_sens, best_spec, q) for q in prevalence_grid]); ppv_rare = p45.predictive_values(best_sens, best_spec, 0.02)[0]; ppv_study = p45.predictive_values(best_sens, best_spec, poor.mean())[0]
    return curve_ppv, npv, ppv, ppv_rare, ppv_study, prevalence_grid


@app.cell(hide_code=True)
def _(
    C,
    best_sens,
    best_spec,
    curve_ppv,
    mo,
    npv,
    plt,
    poor,
    ppv,
    ppv_rare,
    ppv_study,
    prevalence_grid,
    prevalence_ui,
):
    _fig, _ax = plt.subplots(figsize=(5.6, 3.4)); _ax.plot(prevalence_grid, curve_ppv[:, 0], color=C["orange"], label="Positive predictive value"); _ax.plot(prevalence_grid, curve_ppv[:, 1], color=C["blue"], label="Negative predictive value"); _ax.axvline(prevalence_ui.value, color="k", ls="--", lw=0.8)
    _ax.set(xlabel="Prevalence", ylabel="Predictive value", ylim=(0, 1.02), title=f"Same test (sens {best_sens:.0%}, spec {best_spec:.0%})"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.md(f"With the threshold of section 3 and a prevalence of **{prevalence_ui.value:.0%}**, a positive test means a {ppv:.0%} chance of a poor outcome and a negative test a {npv:.0%} chance of a good one. "
                           f"In this study, where {poor.mean():.0%} did poorly, a positive result means {ppv_study:.0%}. Use the identical test where the outcome is rare, say 2%, and a positive result means **{ppv_rare:.0%}**: nearly all positives are false. "
                           "This is why a marker that performs well in a hospital series of sick patients disappoints as a screening test, and why accuracy figures cannot be carried from one setting to another without the prevalence.")], widths=[1, 1.3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. A risk model in new patients

    Several measurements are usually combined into a model that returns a probability. Two different things can be asked of it. **Discrimination**: do those with the outcome get higher probabilities than those without (the AUC)? **Calibration**: among people told '30%', do about 30% have the outcome? A model can rank perfectly and still give wrong probabilities.

    The diabetes model is a logistic regression on seven measurements, fitted in 200 women. The other 332 were not used in any way.
    """)


@app.cell
def _(auc, np, p45, pd):
    develop, validate = p45.load_pima(); y_dev = develop.diabetes.to_numpy(); y_val = validate.diabetes.to_numpy(); beta = p45.logistic(develop[p45.PIMA], y_dev); p_dev = p45.predict(beta, develop[p45.PIMA]); p_val = p45.predict(beta, validate[p45.PIMA])
    def slope_intercept(p, y): b = p45.logistic(np.log(p / (1 - p))[:, None], y); return b[1], b[0]
    cal_pred, cal_obs = p45.calibration(p_val, y_val, 10); cal_slope, cal_intercept = slope_intercept(p_val, y_val); brier = np.mean((p_val - y_val) ** 2); brier_null = np.mean((y_val.mean() - y_val) ** 2); glucose_auc = auc(validate.glu.to_numpy(float), y_val)
    _r = np.random.default_rng(0); noise_dev = np.c_[develop[p45.PIMA].to_numpy(float), _r.normal(0, 1, (len(develop), 25))]; noise_val = np.c_[validate[p45.PIMA].to_numpy(float), _r.normal(0, 1, (len(validate), 25))]
    beta_big = p45.logistic(noise_dev, y_dev); p_big_dev = p45.predict(beta_big, noise_dev); p_big = p45.predict(beta_big, noise_val); big_pred, big_obs = p45.calibration(p_big, y_val, 10); big_slope, big_intercept = slope_intercept(np.clip(p_big, 1e-6, 1 - 1e-6), y_val)
    models = pd.DataFrame({"Seven measurements": dict(auc_development=auc(p_dev, y_dev), auc_validation=auc(p_val, y_val), calibration_slope=cal_slope, brier=brier), "Seven measurements + 25 columns of noise": dict(auc_development=auc(p_big_dev, y_dev), auc_validation=auc(p_big, y_val), calibration_slope=big_slope, brier=np.mean((p_big - y_val) ** 2))}).T
    return (
        big_obs,
        big_pred,
        big_slope,
        brier,
        brier_null,
        cal_obs,
        cal_pred,
        cal_slope,
        develop,
        glucose_auc,
        models,
        p_val,
        validate,
        y_dev,
        y_val,
    )


@app.cell(hide_code=True)
def _(
    C,
    big_obs,
    big_pred,
    big_slope,
    brier,
    brier_null,
    cal_obs,
    cal_pred,
    cal_slope,
    glucose_auc,
    mo,
    models,
    plt,
):
    _fig, _ax = plt.subplots(figsize=(4.6, 4)); _ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":"); _ax.plot(cal_pred, cal_obs, "o-", color=C["blue"], label="Seven measurements"); _ax.plot(big_pred, big_obs, "s-", color=C["orange"], label="With 25 noise columns")
    _ax.set(xlabel="Predicted probability (mean of tenth)", ylabel="Observed share with diabetes", title="Calibration in 332 new women"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.vstack([mo.ui.table(models.round(2).reset_index(names="model").rename(columns=dict(auc_development="AUC, development", auc_validation="AUC, validation", calibration_slope="calibration slope", brier="Brier score")), selection=None),
        mo.md(f"**The seven-measurement model holds up.** Its AUC is {models.auc_development.iloc[0]:.2f} in the women it was fitted on and {models.auc_validation.iloc[0]:.2f} in the new ones (glucose alone: {glucose_auc:.2f}). The calibration points lie near the diagonal, "
              f"and the **calibration slope**, which is 1 for a perfectly calibrated model, is {cal_slope:.2f}. Its Brier score (mean squared error of the probabilities) is {brier:.3f}, against {brier_null:.3f} for giving everyone the average risk. A simple model, enough events and a similar population: this is what success looks like.\n\n"
              f"**Now the same model with 25 columns of random numbers added** (the extra columns are invented; everything else is the real data). In development it looks better: AUC {models.auc_development.iloc[1]:.2f}. In validation it is worse on both counts: AUC {models.auc_validation.iloc[1]:.2f}, and a calibration slope of **{big_slope:.2f}**. "
              "A slope below 1 is the signature of overfitting: predictions are too extreme, so people told 90% have the outcome far less often, and people told 5% more often. With omics data, where candidate predictors outnumber patients, this is the default outcome unless something is done about it (penalties, as in notebook 44, and validation in patients the model never saw).")])], widths=[1, 1.5])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. A different prevalence, and whether to use the model at all

    These women had a diabetes prevalence of about a third. Suppose the model is used in a clinic where 8% have diabetes. If the measurements behave the same in people with and without diabetes, every predicted probability must be shifted on the odds scale, exactly as in section 4. To show it on real data, the validation women are reweighted so that 8% of the weighted sample has diabetes.
    """)


@app.cell
def _(mo, np, p45, p_val, y_dev, y_val):
    target = 0.08; old = y_dev.mean(); weight = np.where(y_val == 1, target / y_val.mean(), (1 - target) / (1 - y_val.mean())); p_shifted = p45.shift_prevalence(p_val, old, target)
    mean_before, mean_after = np.average(p_val, weights=weight), np.average(p_shifted, weights=weight)
    pt_ui = mo.ui.slider(0.05, 0.6, 0.05, value=0.2, label="Treat when the predicted probability is at least", show_value=True)
    pt_ui
    return mean_after, mean_before, pt_ui, target


@app.cell
def _(develop, np, p45, p_val, pt_ui, validate, y_dev, y_val):
    pt_grid = np.arange(0.05, 0.65, 0.05); nb_model = np.array([p45.net_benefit(p_val, y_val, t) for t in pt_grid]); nb_all = np.array([p45.net_benefit(np.ones(len(y_val)), y_val, t) for t in pt_grid]); _bg = p45.logistic(develop[["glu"]], y_dev); nb_glucose = np.array([p45.net_benefit(p45.predict(_bg, validate[["glu"]]), y_val, t) for t in pt_grid])
    k = int(np.argmin(np.abs(pt_grid - pt_ui.value))); treated = p_val >= pt_ui.value
    return k, nb_all, nb_glucose, nb_model, pt_grid, treated


@app.cell(hide_code=True)
def _(
    C,
    k,
    mean_after,
    mean_before,
    mo,
    nb_all,
    nb_glucose,
    nb_model,
    plt,
    pt_grid,
    pt_ui,
    target,
    treated,
    y_val,
):
    _fig, _ax = plt.subplots(figsize=(5.6, 3.5)); _ax.plot(pt_grid, nb_model, "o-", color=C["blue"], label="Seven-measurement model"); _ax.plot(pt_grid, nb_glucose, "s-", color=C["grey"], label="Glucose only"); _ax.plot(pt_grid, nb_all, color=C["orange"], label="Treat everyone"); _ax.axhline(0, color="k", lw=0.6, label="Treat no one"); _ax.axvline(pt_ui.value, color="k", ls="--", lw=0.8)
    _ax.set(xlabel="Threshold probability for treating", ylabel="Net benefit", ylim=(-0.1, 0.35), title="Decision curve (validation women)"); _ax.legend(fontsize=7)
    mo.hstack([_fig, mo.md(f"**Prevalence.** Applied unchanged where 8% have diabetes, the model's average prediction is {mean_before:.0%}: it overstates risk about {mean_before / target:.1f}-fold, although its ranking of people is as good as before. After the odds shift the average is {mean_after:.0%}. Discrimination travels between settings; calibration does not, and has to be rechecked wherever a model is used.\n\n"
                           f"**Net benefit.** Accuracy says nothing about consequences. Choosing to act at a predicted probability of {pt_ui.value:.0%} says that one is willing to treat {round((1 - pt_ui.value) / pt_ui.value, 1):g} people without diabetes to catch one with it. On that scale, net benefit counts true positives minus false positives at their agreed cost, per person. "
                           f"At this threshold the model treats {int(treated.sum())} of {len(y_val)} women and has a net benefit of **{nb_model[k]:.3f}**, against {nb_all[k]:.3f} for treating everyone, {nb_glucose[k]:.3f} for a model on glucose alone, and 0 for treating no one. "
                           "A model is worth using only over the range of thresholds where its curve lies above both simple policies. This is the comparison a clinician needs, and an AUC cannot supply it.")], widths=[1, 1.4])


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("An AUC of 0.73 means that",
                ["73% of patients are classified correctly", "a randomly chosen patient with the outcome has a higher marker value than a randomly chosen patient without it 73% of the time", "the test has 73% sensitivity", "the positive predictive value is 73%"], 1,
                "The AUC is a rank statistic over pairs. It involves no threshold and no prevalence."),
        ui.quiz("A test has 90% sensitivity and 90% specificity. Used for screening where 1% have the disease, a positive result means the disease is present in about",
                ["90% of cases", "50% of cases", "8% of cases", "1% of cases"], 2,
                "Of 1,000 people, 10 are ill and 9 test positive; 990 are healthy and 99 test positive. 9 of 108 positives are true."),
        ui.quiz("Marker A has an AUC of 0.73 and marker B 0.61 in the same 113 patients. The 95% interval for the difference includes zero. The conclusion is",
                ["A is better than B", "the study cannot distinguish the two markers", "B is useless", "the AUCs were computed wrongly"], 1,
                "An observed difference is an estimate. With this many patients the uncertainty is larger than the difference."),
        ui.quiz("A model's calibration slope in new patients is 0.4. This indicates",
                ["good calibration", "overfitting: predicted risks are too extreme, high ones too high and low ones too low", "a prevalence difference only", "poor discrimination"], 1,
                "A prevalence difference shifts the intercept. A slope well below 1 means the model learned noise in its development data."),
        ui.quiz("Why can a model with a high AUC still be worse than treating everyone?",
                ["It cannot", "If missing a case is far costlier than an unnecessary treatment, the threshold is low and nearly everyone should be treated anyway", "Because AUC ignores sample size", "Because of overfitting only"], 1,
                "Net benefit weighs errors by their consequences. At low thresholds a model adds little over treating all."),
        mo.md("## Limits"), ui.limitations("45"),
        mo.accordion({"Exercises": mo.md("""
    1. Combine S100B and the clinical grade in a logistic model. Does the AUC exceed that of the grade alone? Put a bootstrap interval on the gain, refitting the model in every resample.
    2. Compute sensitivity at a fixed specificity of 90% for S100B, with a bootstrap interval. Is this easier or harder to estimate than the AUC?
    3. Fit the diabetes model on the 332 women and validate on the 200. Are the conclusions the same?
    4. Add a ridge penalty to the model with 25 noise columns and choose it by cross-validation within the development set. How far does the calibration slope recover?
    5. Draw the decision curve for the prevalence-8% clinic (weighted), with and without the odds shift. Where does the unshifted model do harm?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form45, view45 = panel.editor("P45")
    view45
    return (form45,)


@app.cell(hide_code=True)
def _(form45, panel):
    panel.result("P45", form45)


if __name__ == "__main__":
    app.run()
