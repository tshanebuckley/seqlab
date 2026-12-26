import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="49 Dose-response curves")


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
    return C, mo, np, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("50 · Dose-response curves: EC50, potency, and how far to trust them", 50, [
        "derive the four-parameter logistic curve from binding, and fit it by least squares",
        "put an honest, asymmetric interval on EC50, and see what fixing the bottom does to it",
        "compare two compounds properly, which needs a slope held in common",
        "fit LD50 from counts with the binomial likelihood instead of the observed fractions",
        "measure how much EC50 moves between runs of the same assay, which is usually more than any one run's interval admits",
    ], ["ryegrass_roots", "salba_herbicides", "budworm_mortality", "vinclozolin_ar", "lettuce_hormesis"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A dose-response curve is the most-fitted model in biology. Screening (notebook 49) ranks compounds by one number from one concentration; here the whole curve is measured, and the summary is **EC50**, the concentration that produces half the maximal effect. It appears in papers to two decimal places and is usually quoted without an interval.

    This notebook fits that curve to five real assays and asks, at each step, how much of the quoted precision is real.

    - **Ryegrass.** Root length at six concentrations of ferulic acid, with untreated controls.
    - **Sinapis alba.** Dry matter under two herbicides, for comparing potency.
    - **Tobacco budworms.** Out of twenty animals per dose, how many died: counts, not means.
    - **An androgen-receptor assay.** The same vinclozolin experiment run six times.
    - **Lettuce.** A compound that makes lettuce grow *faster* at low doses.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Where the curve comes from

    The curve is not an arbitrary S shape. Suppose a ligand binds a receptor with dissociation constant $K$, and the response is proportional to the fraction of receptor occupied. Mass action gives the occupied fraction, and a Hill coefficient $h$ allows for several binding sites acting together. Add a baseline and a maximum, because no assay reads zero at zero dose or has an unbounded ceiling, and the four-parameter logistic appears.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From binding to the four-parameter logistic", [
        (r"R + L \rightleftharpoons RL, \qquad K = \frac{[R][L]}{[RL]}", "A ligand binds its receptor. K is the concentration at which half the receptor is occupied."),
        (r"\theta = \frac{[RL]}{[R]+[RL]} = \frac{x}{K + x}", "Rearranging gives the occupied fraction θ at free concentration x. This is the Michaelis-Menten form."),
        (r"\theta = \frac{x^h}{K^h + x^h}", "With h sites binding cooperatively the curve steepens. h is the Hill coefficient; h = 1 is the independent case."),
        (r"\theta = \frac{1}{1 + (K/x)^h} = \frac{1}{1 + (x/K)^{-h}}", "The same thing written as a logistic function of log x. On a log-dose axis the curve is symmetric about K."),
        (r"y = b + \frac{t - b}{1 + (x/e)^{h}}", "An assay reads t at zero dose and approaches b at a large dose, and an inhibitor runs downhill, so h > 0 with this sign. At x = e the response is exactly (t + b)/2: that is the definition of EC50."),
    ], height=360)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two things in that last line are worth holding on to.

    **EC50 is halfway between the fitted top and the fitted bottom**, not halfway between the highest and lowest measurements. If the fit puts the bottom somewhere the assay never reached, EC50 is an extrapolation.

    **On a log-dose axis the curve is symmetric about EC50.** So EC50 is a location parameter in $\log x$, and its uncertainty is roughly symmetric there, which means it is *not* symmetric in the units the paper reports.
    """)


@app.cell
def _(mo):
    hill_ui = mo.ui.dictionary({"hill": mo.ui.slider(0.4, 6.0, step=0.1, value=1.0, label="Hill coefficient h", show_value=True), "ec50": mo.ui.slider(-1.0, 2.0, step=0.05, value=0.5, label="EC50 (log10 units)", show_value=True), "bottom": mo.ui.slider(0.0, 0.6, step=0.05, value=0.0, label="Bottom", show_value=True)})
    mo.hstack(list(hill_ui.values()), justify="start", gap=2)
    return (hill_ui,)


@app.cell(hide_code=True)
def _(C, hill_ui, mo, np, plt):
    from seqlab.projects import p50

    _x = np.logspace(-2, 3, 300); _e = 10 ** hill_ui["ec50"].value
    _y = p50.four_pl(_x, 1.0, hill_ui["bottom"].value, _e, hill_ui["hill"].value)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    _ax[0].semilogx(_x, _y, color=C["blue"], lw=2); _ax[0].axvline(_e, color="k", ls="--", lw=0.8); _ax[0].axhline((1 + hill_ui["bottom"].value) / 2, color="k", ls=":", lw=0.8)
    _ax[0].set(xlabel="Dose (log scale)", ylabel="Response", title="The curve is symmetric on a log-dose axis", ylim=(-0.05, 1.08))
    _ax[1].plot(_x, _y, color=C["blue"], lw=2); _ax[1].axvline(_e, color="k", ls="--", lw=0.8)
    _ax[1].set(xlabel="Dose (linear scale)", ylabel="Response", title="The same curve, linear axis", xlim=(0, min(20 * _e, 1000)), ylim=(-0.05, 1.08))
    _slope = hill_ui["hill"].value * (1 - hill_ui["bottom"].value) / 4
    mo.vstack([_fig, mo.md(f"At h = {hill_ui['hill'].value:.1f} the curve covers the span from 10% to 90% of the way down over a dose range of **{10 ** (2 * np.log10(9) / hill_ui['hill'].value):.0f}-fold**. "
        f"The steepest part, at EC50, falls at {_slope:.2f} response units per log-e of dose. A steep curve (h above about 3) needs closely spaced doses to be measured at all; a shallow one needs a wide range.")])
    return (p50,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Fitting one curve

    Ferulic acid, a compound released by decaying plants, shortens ryegrass roots. Six doses with three replicates each and six untreated controls, 24 measurements in all. Least squares on the four parameters: minimise $\sum_i (y_i - f(x_i))^2$, starting from the response at zero dose, the response at the top doses, the geometric mean concentration and $h = 2$.
    """)


@app.cell
def _(p50):
    rye_x, rye_y = p50.load_ryegrass()
    rye_fit = p50.fit_four_pl(rye_x, rye_y); rye_ci = p50.ec50_interval(rye_x, rye_y)
    rye_resid = rye_y - p50.four_pl(rye_x, *rye_fit)
    return rye_ci, rye_fit, rye_resid, rye_x, rye_y


@app.cell(hide_code=True)
def _(C, mo, np, p50, plt, rye_fit, rye_resid, rye_x, rye_y):
    _g = np.logspace(np.log10(0.3), np.log10(60), 200)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    _ax[0].semilogx(np.where(rye_x > 0, rye_x, 0.4), rye_y, "o", color=C["blue"], ms=5, alpha=0.8, label="measured (zero dose drawn at 0.4)")
    _ax[0].semilogx(_g, p50.four_pl(_g, *rye_fit), color=C["orange"], lw=2, label="fitted curve")
    _ax[0].axhline(rye_fit[0], color=C["grey"], ls=":", lw=0.8); _ax[0].axhline(rye_fit[1], color=C["grey"], ls=":", lw=0.8)
    _ax[0].axvline(rye_fit[2], color="k", ls="--", lw=0.8)
    _ax[0].set(xlabel="Ferulic acid (mM)", ylabel="Root length (cm)", title="Ryegrass roots"); _ax[0].legend(fontsize=8)
    _ax[1].semilogx(np.where(rye_x > 0, rye_x, 0.4), rye_resid, "o", color=C["blue"], ms=5, alpha=0.8); _ax[1].axhline(0, color="k", lw=0.7)
    _ax[1].set(xlabel="Ferulic acid (mM)", ylabel="Measured − fitted (cm)", title="Residuals: no pattern left")
    mo.vstack([_fig, mo.md(f"**Top {rye_fit[0]:.2f} cm, bottom {rye_fit[1]:.2f} cm, EC50 {rye_fit[2]:.2f} mM, Hill {rye_fit[3]:.2f}.** The residual standard deviation is {np.sqrt((rye_resid ** 2).sum() / (len(rye_x) - 4)):.2f} cm, "
        f"about {np.sqrt((rye_resid ** 2).sum() / (len(rye_x) - 4)) / (rye_fit[0] - rye_fit[1]):.0%} of the span of the curve. Nothing in the residuals suggests the model is wrong here.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How sure is EC50?

    The usual interval comes from the covariance matrix: invert $J^\top J$ at the optimum, take the square root of the diagonal, and report $\hat{e} \pm 1.96\,\mathrm{se}$. That is the **delta method**, and it is symmetric by construction.

    The honest version does not assume symmetry. Hold EC50 fixed at a value, refit the other three parameters, and record the residual sum of squares. That gives $\mathrm{RSS}(e)$, which has a minimum at the fitted value and rises on either side. The interval is the set of values where it has not risen too far:

    $$\mathrm{RSS}(e) \le \mathrm{RSS}_{\min}\left(1 + \frac{F_{0.95,\,1,\,n-4}}{n-4}\right)$$

    This is the **profile** interval. It needs no normality of the parameter, only of the residuals, and it comes out asymmetric whenever the problem is.
    """)


@app.cell
def _(np, p50, rye_fit, rye_resid, rye_x, rye_y):
    _t, _b, _e, _h = rye_fit
    _J = np.stack([(p50.four_pl(rye_x, _t + 1e-6, _b, _e, _h) - p50.four_pl(rye_x, _t - 1e-6, _b, _e, _h)) / 2e-6,
                   (p50.four_pl(rye_x, _t, _b + 1e-6, _e, _h) - p50.four_pl(rye_x, _t, _b - 1e-6, _e, _h)) / 2e-6,
                   (p50.four_pl(rye_x, _t, _b, _e + 1e-6, _h) - p50.four_pl(rye_x, _t, _b, _e - 1e-6, _h)) / 2e-6,
                   (p50.four_pl(rye_x, _t, _b, _e, _h + 1e-6) - p50.four_pl(rye_x, _t, _b, _e, _h - 1e-6)) / 2e-6], axis=1)
    rye_se = float(np.sqrt(np.diag(np.linalg.inv(_J.T @ _J) * (rye_resid ** 2).sum() / (len(rye_x) - 4)))[2])
    fixed_bottom = p50.fit_fixed_bottom(rye_x, rye_y)[1]
    return fixed_bottom, rye_se


@app.cell(hide_code=True)
def _(
    C,
    fixed_bottom,
    mo,
    np,
    p50,
    plt,
    rye_ci,
    rye_fit,
    rye_se,
    rye_x,
    rye_y,
    stats,
):
    _grid = np.linspace(np.log(rye_fit[2]) - 0.6, np.log(rye_fit[2]) + 0.6, 41)
    _rss = np.array([p50.rss_at(rye_x, rye_y, e) for e in _grid])
    _limit = p50.rss_at(rye_x, rye_y, np.log(rye_fit[2])) * (1 + stats.f.ppf(0.95, 1, len(rye_x) - 4) / (len(rye_x) - 4))
    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _ax.plot(np.exp(_grid), _rss, color=C["blue"], lw=2); _ax.axhline(_limit, color="k", ls=":", lw=0.9)
    _ax.axvspan(rye_ci[0], rye_ci[1], color=C["orange"], alpha=0.18, label="profile 95% interval")
    _ax.axvspan(rye_fit[2] - 1.96 * rye_se, rye_fit[2] + 1.96 * rye_se, color=C["grey"], alpha=0.25, label="± 1.96 standard errors")
    _ax.set(xlabel="EC50 held at this value (mM)", ylabel="Best residual sum of squares", title="Profiling EC50"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"**Profile interval {rye_ci[0]:.2f} to {rye_ci[1]:.2f} mM**, against **{rye_fit[2] - 1.96 * rye_se:.2f} to {rye_fit[2] + 1.96 * rye_se:.2f}** from the standard error. "
        f"The profile reaches {rye_ci[1] - rye_fit[2]:.2f} mM above the estimate and only {rye_fit[2] - rye_ci[0]:.2f} below it: the curve is better determined on its steep side than where it flattens. Here the two agree closely, because 24 points over a wide range determine all four parameters well. Section 6 shows a case where they do not.\n\n"
        f"**What fixing a parameter does.** Setting the bottom to exactly zero, which many analyses do because 'full inhibition means zero', moves EC50 from {rye_fit[2]:.2f} to **{fixed_bottom:.2f} mM**, a {abs(fixed_bottom / rye_fit[2] - 1):.0%} shift, and reports no extra uncertainty for the assumption. The fitted bottom was {rye_fit[1]:.2f} cm, which is not zero: roots do not disappear.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Two compounds: potency needs a common slope

    Comparing compounds is the usual reason for fitting at all. Two herbicides were applied to *Sinapis alba* and dry matter measured. Fit each separately and the ratio of EC50s is the **relative potency**.

    That ratio only summarises the comparison if the two curves are **parallel**: same top, same bottom, same Hill slope. If the slopes differ, one compound is more potent at some doses and less at others, and a single ratio hides that. So fit both ways and test.
    """)


@app.cell
def _(p50):
    salba = p50.load_salba(); sa_names = sorted(salba)
    sa_free = {k: p50.fit_four_pl(*salba[k]) for k in sa_names}
    sa_shared = p50.shared_curve(*salba[sa_names[0]], *salba[sa_names[1]])
    sa_f, sa_p, _, _ = p50.parallel_test(*salba[sa_names[0]], *salba[sa_names[1]])
    sa_df = sum(len(salba[k][0]) for k in sa_names) - 8
    return sa_df, sa_f, sa_free, sa_names, sa_p, sa_shared, salba


@app.cell(hide_code=True)
def _(
    C,
    mo,
    np,
    p50,
    plt,
    sa_df,
    sa_f,
    sa_free,
    sa_names,
    sa_p,
    sa_shared,
    salba,
):
    _g = np.logspace(np.log10(0.5), np.log10(400), 200)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for _k, _c in zip(sa_names, [C["blue"], C["orange"]]):
        _ax[0].semilogx(np.where(salba[_k][0] > 0, salba[_k][0], 0.6), salba[_k][1], "o", color=_c, ms=5, alpha=0.8, label=f"{_k} (EC50 {sa_free[_k][2]:.0f}, h {sa_free[_k][3]:.1f})")
        _ax[0].semilogx(_g, p50.four_pl(_g, *sa_free[_k]), color=_c, lw=2)
    _ax[0].set(xlabel="Dose (g/ha; zero drawn at 0.6)", ylabel="Dry matter (g)", title="Fitted separately: the slopes differ"); _ax[0].legend(fontsize=8)
    for _i, (_k, _c) in enumerate(zip(sa_names, [C["blue"], C["orange"]])):
        _ax[1].semilogx(np.where(salba[_k][0] > 0, salba[_k][0], 0.6), salba[_k][1], "o", color=_c, ms=5, alpha=0.8, label=f"{_k} (EC50 {sa_shared[2 + _i]:.0f})")
        _ax[1].semilogx(_g, p50.four_pl(_g, sa_shared[0], sa_shared[1], sa_shared[2 + _i], sa_shared[4]), color=_c, lw=2)
    _ax[1].set(xlabel="Dose (g/ha; zero drawn at 0.6)", ylabel="Dry matter (g)", title=f"One slope for both (h {sa_shared[4]:.1f})"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"Fitted freely, the Hill slopes are **{sa_free[sa_names[0]][3]:.1f}** and **{sa_free[sa_names[1]][3]:.1f}**, and the potency ratio is {sa_free[sa_names[0]][2] / sa_free[sa_names[1]][2]:.2f}. "
        f"Forced parallel, the ratio is **{sa_shared[2] / sa_shared[3]:.2f}** with a common slope of {sa_shared[4]:.1f}.\n\n"
        f"Is the parallel fit good enough? Comparing the two by an F test on the three extra parameters gives F = {sa_f:.2f} on 3 and {sa_df} degrees of freedom, p = {sa_p:.3g}. "
        + ("The parallel model is rejected, so neither ratio describes the comparison at every dose." if sa_p < 0.01 else
           f"That sits on the conventional line, so the parallel model is not clearly rejected, yet the free slopes differ by {max(sa_free[k][3] for k in sa_names) / min(sa_free[k][3] for k in sa_names):.1f}-fold. Borderline is the common case, and it is the one where a bare ratio misleads most." if sa_p < 0.1 else
           "The parallel model survives, so the single ratio is a fair summary here.")
        + f" Either way, the comparison is only complete with the response level it refers to: at 50% the ratio is {sa_shared[2] / sa_shared[3]:.2f}, "
        f"while at 90% of the way down the separately fitted curves put it at {(sa_free[sa_names[0]][2] * 9 ** (1 / sa_free[sa_names[0]][3])) / (sa_free[sa_names[1]][2] * 9 ** (1 / sa_free[sa_names[1]][3])):.2f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Counts are not means

    The budworm assay gives a different kind of measurement: of twenty animals at each dose, how many died. Three ways to analyse it, two of them wrong.

    The temptation is to turn the counts into fractions and fit those by least squares. That weights a dose where 1 of 20 died the same as one where 10 of 20 died, although the second is far more informative, and it cannot use a dose where all or none died, because the transformed value is infinite there.

    The right way states the likelihood of the counts: $\Pr(k \mid n, p) \propto p^k(1-p)^{n-k}$, with $\operatorname{logit} p = a + b \log x$. Maximise it. **LD50** is then the dose where $p = 0.5$, which is $\exp(-a/b)$.
    """)


@app.cell
def _(np, p50):
    bud = p50.load_budworm()
    bud_fit = {k: p50.ld50(*bud[k]) for k in sorted(bud)}
    bud_naive = {}
    for _k, (_d, _k2, _n2) in bud.items():
        _w = _k2 / _n2; _ok = (_w > 0) & (_w < 1); _c = np.polyfit(np.log(_d[_ok]), np.log(_w[_ok] / (1 - _w[_ok])), 1)
        bud_naive[_k] = (float(np.exp(-_c[1] / _c[0])), int(_ok.sum()), int(len(_d)))
    return bud, bud_fit, bud_naive


@app.cell(hide_code=True)
def _(C, bud, bud_fit, bud_naive, mo, np, plt):
    _g = np.logspace(np.log10(0.7), np.log10(50), 200)
    _fig, _ax = plt.subplots(figsize=(6.8, 3.8))
    for _k, _c in zip(sorted(bud), [C["orange"], C["blue"]]):
        _d, _dead, _tot = bud[_k]; _a, _b = bud_fit[_k]
        _ax.semilogx(_d, _dead / _tot, "o", color=_c, ms=6, alpha=0.85, label=f"{_k} (LD50 {_a:.1f} µg)")
        _ax.semilogx(_g, 1 / (1 + np.exp(-(_b * np.log(_g) - _b * np.log(_a)))), color=_c, lw=2)
    _ax.axhline(0.5, color="k", ls=":", lw=0.8)
    _ax.set(xlabel="Dose (µg)", ylabel="Share dead", title="Tobacco budworms: 20 animals per dose"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md("".join(f"**{_k.capitalize()}s:** LD50 {bud_fit[_k][0]:.2f} µg, slope {bud_fit[_k][1]:.2f}; fitting the observed fractions instead gives {bud_naive[_k][0]:.2f} µg from the {bud_naive[_k][1]} of {bud_naive[_k][2]} doses it can use. " for _k in sorted(bud))
        + f"\n\nThe sexes differ by **{max(a for a, _ in bud_fit.values()) / min(a for a, _ in bud_fit.values()):.1f}-fold** in LD50. The two methods happen to agree closely here because no dose is near 0 or 100%; "
        f"the naive fit's real cost is that it discards whole doses and gives no likelihood, so there is nothing to build an interval or a test from.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The number nobody reports: between-run variation

    Everything so far describes one run of one assay. The androgen-receptor assay was run six times with the same compound. Each run gets its own curve, its own EC50 and its own profile interval.
    """)


@app.cell
def _(np, p50):
    runs = p50.between_run_ec50()
    runs_log_sd = float(np.std(np.log(runs.ec50), ddof=1))
    runs_unbounded = int(np.isinf(runs.high).sum())
    return runs, runs_log_sd, runs_unbounded


@app.cell(hide_code=True)
def _(C, mo, np, p50, plt, runs, runs_log_sd, runs_unbounded, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    _v = p50.load_vinclozolin(); _g = np.logspace(-3, 0.5, 200)
    for _e, _c in zip(sorted(_v), ui.CYCLE):
        _x2, _y2 = _v[_e]; _p = p50.fit_four_pl(_x2, _y2)
        _ax[0].semilogx(np.where(_x2 > 0, _x2, 1e-3), _y2, "o", color=_c, ms=4, alpha=0.8); _ax[0].semilogx(_g, p50.four_pl(_g, *_p), color=_c, lw=1.5, label=str(_e))
    _ax[0].set(xlabel="Vinclozolin (µM; zero drawn at 0.001)", ylabel="Response", title="Six runs of the same assay"); _ax[0].legend(fontsize=7, title="Experiment", title_fontsize=7)
    _hi = np.where(np.isinf(runs.high), runs.ec50 * 60, runs.high)
    _ax[1].errorbar(runs.ec50, np.arange(len(runs)), xerr=[runs.ec50 - runs.low, _hi - runs.ec50], fmt="o", color=C["blue"], capsize=3)
    for _i, _r in enumerate(runs.itertuples()):
        if np.isinf(_r.high): _ax[1].annotate("no upper bound", (_r.ec50 * 60, _i), fontsize=7, va="center", ha="right", color=C["orange"])
    _ax[1].set_xscale("log"); _ax[1].set_yticks(np.arange(len(runs))); _ax[1].set_yticklabels(runs.experiment)
    _ax[1].axvline(float(np.exp(np.mean(np.log(runs.ec50)))), color="k", ls="--", lw=0.8)
    _ax[1].set(xlabel="EC50 (µM), with its 95% profile interval", ylabel="Experiment", title="The same compound, six answers")
    mo.vstack([_fig, mo.md(f"EC50 ranges from **{runs.ec50.min():.3f} to {runs.ec50.max():.3f} µM**, spanning **{runs.ec50.max() / runs.ec50.min():.1f}-fold**, with a standard deviation of {runs_log_sd:.2f} on the natural-log scale "
        f"(about {np.exp(runs_log_sd):.1f}-fold). The geometric mean is {np.exp(np.mean(np.log(runs.ec50))):.3f} µM.\n\n"
        f"Two lessons. First, **{runs_unbounded} of the {len(runs)} runs have no upper bound at all**: with nine points and a top the data never reach, EC50 could be arbitrarily large and still fit. The profile interval says so; a standard error would have printed a tidy symmetric number instead. "
        f"Second, a potency difference of less than about {np.exp(2 * runs_log_sd):.0f}-fold between two compounds measured in different runs of this assay is not evidence of anything. Published EC50 values are routinely compared across papers at far smaller ratios.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Where the model is simply wrong

    The four-parameter logistic is monotone: response can only move one way as dose rises. Some compounds raise the response at low doses before lowering it, which is called **hormesis**. Lettuce under an isobutyl ester does exactly that.

    A monotone fit cannot show it. It compromises: the fitted top is pulled above the control mean to accommodate the raised low-dose points, and EC50 drifts.
    """)


@app.cell
def _(p50):
    let_x, let_y = p50.load_lettuce()
    let_fit = p50.fit_four_pl(let_x, let_y); let_gain = p50.hormesis_gain()
    return let_fit, let_gain, let_x, let_y


@app.cell(hide_code=True)
def _(C, let_fit, let_gain, let_x, let_y, mo, np, p50, plt):
    _g = np.logspace(np.log10(0.3), np.log10(200), 200)
    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _ax.semilogx(np.where(let_x > 0, let_x, 0.35), let_y, "o", color=C["blue"], ms=6, alpha=0.85, label="measured (zero dose at 0.35)")
    _ax.semilogx(_g, p50.four_pl(_g, *let_fit), color=C["orange"], lw=2, label="monotone fit")
    _ax.axhline(let_gain["control"], color=C["grey"], ls=":", lw=1)
    _ax.set(xlabel="Dose (zero drawn at 0.35)", ylabel="Weight (g)", title="Hormesis: low doses help"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"The controls average **{let_gain['control']:.2f} g** and the two lowest doses average **{let_gain['low_dose']:.2f} g**, {let_gain['low_dose'] / let_gain['control'] - 1:.0%} higher. "
        f"The monotone curve puts its top at {let_gain['fitted_top']:.2f} g, between the two, so it sits above every control point and below every low-dose point. "
        f"The honest response is to plot the data, see the rise, and fit a model that allows it (Brain and Cousens 1989 add a term for exactly this) or to restrict the fit to the descending part and say so. Residual plots catch this; a table of EC50s does not.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. What to report

    A dose-response result that another laboratory can use says, at a minimum: the curve's four fitted parameters, not just EC50; which of them were fixed and at what; a profile interval for EC50; the number of independent runs, and the spread across them; and the dose range tested, so a reader can see whether the asymptotes were measured or extrapolated.

    Almost none of that appears in a typical figure caption, which is why potency comparisons across papers are so often argued about.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A paper reports an IC50 of 12 nM with a 95% interval of 11 to 13 nM, from one experiment with three technical replicates per dose. What does that interval describe?",
                ["How much IC50 would vary if the experiment were repeated",
                 "How well the three technical replicates agree within this one run, which says nothing about repeating the assay",
                 "The range of concentrations where the compound is active",
                 "The precision of the pipetting"],
                1, "Technical replicates measure the same wells again. The vinclozolin assay here varied 11.6-fold between runs while each single run's interval looked tight. An interval from one run is a within-run interval, whatever it is called."),
        ui.quiz("Two compounds are fitted separately. A has EC50 20 nM and Hill slope 1.1; B has EC50 40 nM and Hill slope 3.5. What is wrong with saying that A is twice as potent as B?",
                ["Nothing; the ratio of EC50s is the definition of relative potency",
                 "The curves are not parallel, so the ratio changes with the dose at which the comparison is made",
                 "The slopes should be averaged before taking the ratio",
                 "EC50 cannot be compared between compounds at all"],
                1, "Relative potency is a single number only for parallel curves. With slopes of 1.1 and 3.5 the two curves cross the response range at different rates, so at 90% inhibition the ratio differs from the ratio at 50%."),
        ui.quiz("In a mortality assay, two of the six doses killed none of the animals and one killed all of them. Why does fitting the observed fractions by least squares after a logit transform go wrong?",
                ["The logit of 0 and of 1 is infinite, so those three doses are dropped, and the rest are weighted as if equally informative",
                 "Least squares cannot fit S-shaped curves",
                 "The sample size is too small for any method",
                 "Mortality is not a dose-response phenomenon"],
                0, "Those doses carry real information about where the curve is, and the binomial likelihood uses them. Dropping them is both wasteful and biased, since they are the extremes."),
        mo.md("## Limits"), ui.limitations("50"),
        mo.accordion({"Exercises": mo.md("""
    1. **The asymmetry grows.** Refit the ryegrass data using only the four lowest concentrations, and compare the profile interval with ± 1.96 standard errors. With the top of the curve measured but the bottom not, which side runs away?
    2. **Fixing the top.** Many analyses normalise every plate so the control is exactly 100% and then fix the top at 100. Do that to each vinclozolin run (divide by the mean of its zero-dose wells, fix the top at 1) and recompute the six EC50s. Does the between-run spread shrink, or only the intervals?
    3. **How many doses.** Simulate from a known curve (top 1, bottom 0, EC50 10, h = 2) with normal noise of sd 0.05, using 5 doses spaced over 100-fold against 10 doses over the same range, 3 replicates each. Over 500 simulations, compare the spread of the EC50 estimates and the coverage of the profile interval.
    4. **A dose beyond the range.** Add one simulated dose far above the tested range to the ryegrass data, with a response equal to the fitted bottom. How much does the interval for EC50 narrow? This is why the asymptotes are worth measuring.
    5. **Hormesis properly.** Fit the Brain-Cousens model, which multiplies the numerator by (1 + fx), to the lettuce data, and test whether f differs from zero by comparing residual sums of squares. Does the fitted EC50 change?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form50, view50 = panel.editor("P50")
    view50
    return form50, panel


@app.cell
def _(form50, panel):
    panel.result("P50", form50)


if __name__ == "__main__":
    app.run()
