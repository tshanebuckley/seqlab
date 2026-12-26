import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="03 Experimental design and power")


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
    ui.header("03 · Experimental design and power: decisions before the first sample", 60, [
        "compute the power of a comparison and the sample size it needs",
        "see why sequencing depth stops helping and replicates do not",
        "say what technical replicates can and cannot buy",
        "use pairing and blocking to remove variation you do not care about",
        "randomise a layout so that batch and condition stay apart",
        "recognise the winner's curse in underpowered studies",
    ], ["airway_counts", "airway_meta"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Every other notebook starts with data. This one is about the choices that decide whether those data can answer the question: how many samples, how deep, which samples together, in what order. No analysis repairs a design that confounds the effect of interest or is too small to see it (notebook 14 showed the first; this notebook is mostly about the second).

    ## 1. Power

    **Power** is the probability that a study detects an effect that is really there. For a comparison of two group means it depends on four things: the size of the effect $\delta$, the variation between samples $\sigma$, the number of samples per group $n$, and the significance level $\alpha$. A useful approximation for the sample size:

    $$
    n\approx\frac{2\,(z_{1-\alpha/2}+z_{\text{power}})^2\,\sigma^2}{\delta^2}
    $$

    Only the ratio $\delta/\sigma$ matters, and it enters squared: half the effect needs four times the samples.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    n_map, _view = ui.formula_map({
        "d": dict(tex=r"d=\frac{\tangle{delta}}{\tangle{sigma}}", fn=lambda delta, sigma: delta / sigma, label="effect in units of the sample-to-sample sd"),
        "n": dict(tex=r"n\approx\frac{2\,(\tangle{za}+\tangle{zb})^2}{\use{d}^2}", fn=lambda za, zb, d: 2 * (za + zb) ** 2 / d ** 2, label="samples per group"),
    }, dict(delta=ui.num(1.0, 0.1, 3, 0.1, r"\delta", "true difference", 1), sigma=ui.num(1.0, 0.1, 3, 0.1, r"\sigma", "sd between samples", 1), za=ui.num(1.96, 1.64, 4.9, 0.01, "z_{1-\\alpha/2}", "1.96 for 0.05; 3.29 for 0.001; 4.87 for one test in 50,000", 2), zb=ui.num(0.84, 0, 2.33, 0.01, "z_{power}", "0.84 for 80%; 1.28 for 90%", 2)))
    mo.vstack([mo.md("**Drag the numbers.** Set $z_{1-\\alpha/2}$ to 4.87, the threshold after testing 20,000 genes with a Bonferroni correction. How many samples does the same effect need now?"), _view])


@app.cell
def _(mo):
    from seqlab.projects import p03, p16

    pw = mo.ui.dictionary({"effect": mo.ui.slider(0.2, 3, step=0.1, value=1.0, label="Effect δ / σ", show_value=True), "alpha": mo.ui.slider(-6, -1.3, step=0.1, value=-1.3, label="Significance level (log10)", show_value=True)})
    mo.hstack(list(pw.values()), justify="start", gap=2)
    return p03, p16, pw


@app.cell(hide_code=True)
def _(C, mo, np, p03, plt, pw):
    _ns = np.arange(2, 41); _a = 10 ** pw.value["alpha"]; _p = [p03.power_two_sample(n, pw.value["effect"], 1, _a) for n in _ns]; _need = p03.samples_needed(pw.value["effect"], 1, 0.8, _a) if pw.value["effect"] >= 0.3 else None
    _fig, _ax = plt.subplots(figsize=(8, 3.2)); _ax.plot(_ns, _p, "o-", color=C["blue"], ms=3); _ax.axhline(0.8, color="k", ls="--", lw=0.8); _ax.set(xlabel="Samples per group", ylabel="Power", ylim=(0, 1.02), title=f"δ/σ = {pw.value['effect']:.1f}, α = {_a:.2g}: " + (f"80% power needs {_need} per group" if _need else "80% power needs more than 200 per group"))
    mo.vstack([_fig, mo.md(f"With **3 per group**, the usual minimum, the power is **{p03.power_two_sample(3, pw.value['effect'], 1, _a):.0%}**. (Exact calculation with the non-central t distribution, which matters for small n: the approximation above is too optimistic there.)")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With three samples per group and an effect as large as the sample-to-sample variation, the power at α = 0.05 is about one in six. Lower α to what a genome-wide experiment requires and it is close to zero. Small experiments find only very large effects, and section 6 shows what that does to the effects they report.

    ## 2. RNA-seq: depth or replicates?

    For counts, the variation between samples has two parts (notebook 01): counting noise, which shrinks with depth, and biological variation, which does not.

    $$
    \text{CV}^2=\underbrace{\frac{1}{\mu}}_{\text{counting}}+\underbrace{\alpha}_{\text{biology}}
    \qquad\Longrightarrow\qquad
    \operatorname{Var}(\log\text{fold change})\approx\frac{2}{n}\left(\frac{1}{\mu}+\alpha\right)
    $$

    Once a gene has a few dozen reads, $1/\mu$ is small next to $\alpha$, and more depth buys almost nothing. What is $\alpha$ in practice? Measured on real data: the airway experiment, four cell lines with and without a drug.
    """)


@app.cell
def _(data, mo, np, p16, pd):
    airway = pd.read_csv(data.fetch("airway_counts"), index_col=0); air_meta = pd.read_csv(data.fetch("airway_meta")).set_index("id").loc[airway.columns]
    air = airway[(airway > 0).all(1)].to_numpy(float); air_norm = air / p16.size_factors(air)
    treated = (air_meta.dex == "treated").to_numpy()
    air_disp = (p16.moment_dispersion(air_norm[:, treated]) + p16.moment_dispersion(air_norm[:, ~treated])) / 2
    expressed = air_norm.mean(1) > 50
    alpha_real = float(np.median(air_disp[expressed]))
    mo.md(f"Median dispersion of the {expressed.sum():,} well-expressed genes: **{alpha_real:.3f}**, a coefficient of variation of {np.sqrt(alpha_real):.0%} between cell lines of different donors. (Inbred mice and cell-line replicates are usually lower; human tissue is usually higher.)")
    return air_meta, air_norm, alpha_real, expressed, treated


@app.cell
def _(alpha_real, mo):
    rs = mo.ui.dictionary({"alpha": mo.ui.slider(0.005, 0.6, step=0.005, value=round(alpha_real, 3), label="Dispersion α", show_value=True), "lfc": mo.ui.slider(0.25, 3, step=0.25, value=1.0, label="log2 fold change", show_value=True),
                           "budget": mo.ui.slider(100, 2000, step=50, value=600, label="Budget: million reads in total", show_value=True), "share": mo.ui.slider(1, 100, value=20, label="Gene's reads per million", show_value=True)})
    mo.hstack([mo.vstack([rs["alpha"], rs["lfc"]]), mo.vstack([rs["budget"], rs["share"]])], justify="start", gap=3)
    return (rs,)


@app.cell(hide_code=True)
def _(C, np, p03, plt, rs):
    _v = rs.value; _ns = np.arange(2, 25); _depth = _v["budget"] / (2 * _ns); _pow = [p03.rnaseq_power(d * _v["share"], _v["alpha"], n, _v["lfc"], 1e-4) for n, d in zip(_ns, _depth)]; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.5))
    _d = np.logspace(-0.5, 2, 60)
    for _n, _c in zip((3, 6, 12), (C["sky"], C["blue"], C["black"])): _ax[0].plot(_d, [p03.rnaseq_power(d * _v["share"], _v["alpha"], _n, _v["lfc"], 1e-4) for d in _d], color=_c, label=f"{_n} per group")
    _ax[0].set(xscale="log", xlabel="Depth (million reads per sample)", ylabel="Power at p < 0.0001", ylim=(0, 1.02), title="Depth saturates; replicates do not"); _ax[0].legend(fontsize=8)
    _ax[1].plot(_ns, _pow, "o-", color=C["orange"], ms=3); _best = _ns[int(np.argmax(_pow))]; _ax[1].set(xlabel="Samples per group (the budget is split among them)", ylabel="Power", ylim=(0, 1.02), title=f"Fixed budget of {_v['budget']} M reads: best split is {_best} per group at {_v['budget'] / (2 * _best):.0f} M each")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The left panel is the reason for the standard advice: 10 to 20 million reads per sample for differential expression of genes, and the rest of the money on replicates. The right panel makes it a calculation: for a fixed number of reads, power is highest with many samples sequenced shallowly, until each sample has so few reads that counting noise takes over. Lower the gene's share of reads to see where that happens for weakly expressed genes, the one case where depth matters.

    This formula ignores the cost of making a library and the genes lost to multiple testing, so use it for the shape, not the third digit.

    ## 3. Technical replicates

    Measuring the same sample twice reduces measurement noise, and nothing else:

    $$
    \operatorname{Var}(\text{group mean})=\frac{\sigma^2_{\text{bio}}}{n_{\text{bio}}}+\frac{\sigma^2_{\text{tech}}}{n_{\text{bio}}\,n_{\text{tech}}}
    $$
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    var_map, _view = ui.formula_map({
        "bio": dict(tex=r"V_{bio}=\frac{\tangle{sb}}{\tangle{nb}}", fn=lambda sb, nb: sb / nb, label="from biological variation"),
        "tech": dict(tex=r"V_{tech}=\frac{\tangle{st}}{\tangle{nb}\cdot\tangle{nt}}", fn=lambda st, nb, nt: st / (nb * nt), label="from measurement noise"),
        "tot": dict(tex=r"\operatorname{Var}=\use{bio}+\use{tech}", symbol=r"\operatorname{Var}", fn=lambda bio, tech: bio + tech, label="variance of the group mean"),
    }, dict(sb=ui.num(1.0, 0, 3, 0.1, r"\sigma^2_{bio}", "variance between animals", 1), st=ui.num(0.5, 0, 3, 0.1, r"\sigma^2_{tech}", "variance between repeat measurements", 1), nb=ui.num(3, 1, 30, 1, "n_{bio}", "animals per group"), nt=ui.num(1, 1, 30, 1, "n_{tech}", "measurements per animal")))
    mo.vstack([mo.md("**Drag $n_{tech}$ up to 30.** The variance stops falling at $\\sigma^2_{bio}/n_{bio}$. Then compare: 3 animals measured 4 times each, or 12 animals measured once. Both cost twelve measurements."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Technical replicates are worth it when measurement noise dominates and biological units are scarce or expensive. They never replace biological replicates, and they must never be counted as samples (notebook 38 showed what happens when they are).

    ## 4. Pairing and blocking: remove the variation you do not care about

    In the airway experiment each of four donors' cells was split into treated and control. Donors differ a lot; the drug's effect within a donor is the question. An analysis that compares each treated sample with **its own** control removes the donor differences from the noise.
    """)


@app.cell
def _(air_meta, air_norm, expressed, np, stats, treated):
    logcpm = np.log2(air_norm[expressed] / air_norm[expressed].sum(0) * 1e6 + 1)
    donor = air_meta.celltype.to_numpy(); order_c = [np.flatnonzero((donor == d) & ~treated)[0] for d in np.unique(donor)]; order_t = [np.flatnonzero((donor == d) & treated)[0] for d in np.unique(donor)]
    p_unpaired = stats.ttest_ind(logcpm[:, order_t], logcpm[:, order_c], axis=1).pvalue
    p_paired = stats.ttest_rel(logcpm[:, order_t], logcpm[:, order_c], axis=1).pvalue
    diff = logcpm[:, order_t] - logcpm[:, order_c]
    sd_between = np.sqrt((logcpm[:, order_c].var(1, ddof=1) + logcpm[:, order_t].var(1, ddof=1)) / 2); sd_within = diff.std(1, ddof=1) / np.sqrt(2)
    return p_paired, p_unpaired, sd_between, sd_within


@app.cell(hide_code=True)
def _(C, expressed, p_paired, p_unpaired, plt, sd_between, sd_within, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.5)); _ax[0].scatter(sd_between, sd_within, s=2, color=C["grey"], alpha=0.4); _l = [0.01, 3]; _ax[0].plot(_l, _l, color="k", lw=0.8)
    _ax[0].set(xscale="log", yscale="log", xlabel="SD between donors (within a condition)", ylabel="SD of the treatment effect between donors, per sample", title=f"Pairing removes donor variation: smaller for {(sd_within < sd_between).mean():.0%} of genes")
    _n = [(ui.bh(p_unpaired) < 0.05).sum(), (ui.bh(p_paired) < 0.05).sum()]; _ax[1].bar(["Unpaired t-test", "Paired t-test"], _n, color=[C["light"], C["blue"]]); _ax[1].set(ylabel="Genes at q < 0.05", title=f"Same 8 samples, {expressed.sum():,} genes"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same eight samples, and the paired analysis finds about a third more genes, because the donor-to-donor variation is no longer in the way. The gain is modest here because these donors' cell lines are fairly alike; with patients or outbred animals it is usually larger. (Both are plain t-tests on log values, to isolate the effect of pairing. Notebook 16 does the full analysis.) The price of pairing is degrees of freedom: 3 instead of 6 here. When units within a pair are not more alike than units in general, pairing loses power.

    The general rule: **block what you can, randomise what you cannot.** Put one sample of each condition in every block (donor, litter, day, plate, lane), and include the block in the model.

    ## 5. Randomisation

    Whatever is not blocked must be randomised: which animal gets which treatment, the order of processing, the position on the plate. Convenient orders (controls first, treated in the afternoon) line up hidden effects with the condition.
    """)


@app.cell
def _(mo):
    layout_ui = mo.ui.dictionary({"how": mo.ui.radio(["Convenient: in the order the samples are listed", "Randomised completely", "Randomised blocks"], value="Convenient: in the order the samples are listed", label="How samples are assigned to 4 batches"),
                                  "seed": mo.ui.slider(0, 20, value=0, label="Random seed", show_value=True)})
    mo.vstack(list(layout_ui.values()))
    return (layout_ui,)


@app.cell(hide_code=True)
def _(C, layout_ui, mo, np, p03, pd, plt, stats):
    _cond = np.repeat(["control", "treated", "rescue"], 8); _r = np.random.default_rng(layout_ui.value["seed"]); _how = layout_ui.value["how"]
    _b = np.arange(24) // 6 if _how.startswith("Conv") else _r.permutation(np.arange(24) % 4) if _how.endswith("completely") else p03.randomised_blocks(_cond, 4, _r)
    _tab = pd.crosstab(pd.Series(_b, name="batch"), pd.Series(_cond, name="condition")); _chi = stats.chi2_contingency(_tab.to_numpy())[0]; _v = np.sqrt(_chi / (24 * 2)); _fig, _ax = plt.subplots(figsize=(8, 1.9)); _cc = dict(control=C["blue"], treated=C["orange"], rescue=C["green"])
    for _k in range(4):
        for _i, _s in enumerate(np.flatnonzero(_b == _k)): _ax.add_patch(plt.Circle((_k * 7.5 + _i, 0), 0.4, color=_cc[_cond[_s]]))
        _ax.text(_k * 7.5 + 2.5, 1, f"Batch {_k + 1}", ha="center", fontsize=9)
    _ax.set(xlim=(-1, 29), ylim=(-0.8, 1.6)); _ax.set_aspect("equal"); _ax.axis("off")
    mo.vstack([_fig, mo.md(f"Blue: control, orange: treated, green: rescue. Association between batch and condition (Cramér's V, 0 = none, 1 = complete): **{_v:.2f}**."), mo.ui.table(_tab.reset_index(), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The convenient layout confounds batch with condition completely for the first batch and partly for the others: no analysis can then tell a batch effect from a treatment effect. Complete randomisation is safe on average but with 24 samples it often produces an unlucky, unbalanced draw: move the seed. Randomised blocks give balance every time and randomness within it.

    ## 6. The winner's curse

    An underpowered study that reaches significance has, by selection, an estimate that is too large. Simulate many studies of the same true effect and keep the significant ones:
    """)


@app.cell
def _(mo):
    wc = mo.ui.dictionary({"n": mo.ui.slider(2, 40, value=3, label="Samples per group", show_value=True), "effect": mo.ui.slider(0.2, 2, step=0.1, value=0.8, label="True effect δ / σ", show_value=True)})
    mo.hstack(list(wc.values()), justify="start", gap=2)
    return (wc,)


@app.cell(hide_code=True)
def _(C, mo, np, plt, stats, wc):
    _r = np.random.default_rng(0); _n, _e = wc.value["n"], wc.value["effect"]; _a = _r.normal(0, 1, (20000, _n)); _b = _r.normal(_e, 1, (20000, _n)); _est = _b.mean(1) - _a.mean(1); _p = stats.ttest_ind(_b, _a, axis=1).pvalue; _sig = _p < 0.05
    _fig, _ax = plt.subplots(figsize=(8.5, 3.1)); _bins = np.linspace(-2, 4.5, 70); _ax.hist(_est, bins=_bins, color=C["light"], label="All studies"); _ax.hist(_est[_sig], bins=_bins, color=C["orange"], label="Significant at 0.05"); _ax.axvline(_e, color="k", lw=1.5, label="True effect"); _ax.set(xlabel="Estimated effect", ylabel="Simulated studies"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{_sig.mean():.0%}", label="Power"), mo.stat(f"{_est[_sig].mean() / _e:.1f}×", label="Significant estimates / true effect", caption="1.0 would be unbiased"), mo.stat(f"{(_est[_sig] < 0).mean():.1%}", label="Significant with the wrong sign")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At low power the significant studies overstate the effect, sometimes several-fold, and a few have the wrong sign. This is why first reports of an effect shrink on replication, and why a pilot study's effect size is a poor basis for the sample size of the main study: it is already inflated. Increase the samples per group until the power is high, and the bias disappears.

    ## 7. Before the experiment

    | Decision | Rule of thumb | Why |
    |---|---|---|
    | Unit of replication | The thing treated independently (animal, donor, culture), not the measurement | Sections 3 and notebook 38 |
    | Number of units | From a power calculation with a realistic effect and the multiple-testing threshold; rarely below 5 or 6 per group | Sections 1 and 6 |
    | Depth | Enough reads for the genes you care about, then stop | Section 2 |
    | Pairing and blocks | One of each condition per donor, litter, day, lane | Section 4 |
    | Order and position | Randomised, and recorded | Section 5 |
    | Controls | Decided beforehand, processed alongside | A control run later is a batch |
    | Analysis | Written down before the data arrive | Many reasonable analyses give many chances for a small p-value |
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("An effect half as large as planned for needs how many times the samples for the same power?", ["Two", "Four", "The same", "Eight"], 1, "n grows with 1/δ²."),
        ui.quiz("A gene has 500 reads per sample and dispersion 0.2. Doubling the depth will change the variance of its log fold change by about", ["Half", "A quarter", "Less than 1%", "Nothing can be said"], 2, "1/μ falls from 0.002 to 0.001, next to α = 0.2."),
        ui.quiz("Six mice per group, or three mice per group each sequenced twice?", ["The same: twelve libraries either way", "Six mice: technical replicates do not reduce the variation between mice", "Three mice twice: fewer animals, same information", "It depends on the sequencer"], 1, "Only more biological units shrink the biological term."),
        ui.quiz("A pilot with 3 per group finds a significant 2.5-fold change. For the main study's power calculation you should assume", ["2.5-fold", "A smaller effect: significant results of small studies are biased upwards", "A larger effect", "No effect"], 1, "The winner's curse."),
        mo.md("## Limits"), ui.limitations("03"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For 20,000 genes of which 5% change by δ/σ = 1.5, how many samples per group give 80% power at a Benjamini-Hochberg FDR of 5%? (The threshold on p is roughly 0.05 × the fraction of tests that will be called.)
    2. Use the dispersions of the airway genes (`air_disp`) instead of one value: what fraction of expressed genes has 80% power for a two-fold change with 4 per group?
    3. In section 4, shuffle which control belongs to which treated sample and repeat the paired test. What happens, and why?
    4. Add a cost per library to section 2 (for example the price of 5 million reads). How does the best split change?
    5. Simulate a batch effect of one standard deviation in the convenient layout of section 5 and test "treated versus control". How often is the test significant with no true effect?
    6. **Real tools:** `statsmodels.stats.power`, G*Power; `RNASeqPower`, `ssizeRNA`, `PROPER` and `powsimR` for RNA-seq; `OSAT` and `anticlust` for balanced layouts; pre-registration templates (OSF).
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form03, view03 = panel.editor("P03")
    view03
    return (form03,)


@app.cell(hide_code=True)
def _(form03, panel):
    panel.result("P03", form03)


if __name__ == "__main__":
    app.run()
