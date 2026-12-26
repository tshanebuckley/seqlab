import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="12 Several causal variants, polygenic scores and Mendelian randomisation",
)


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
    ui.header("12 · After the association: several causal variants, polygenic scores, Mendelian randomisation", 75, [
        "fine-map a region with more than one causal variant using the sum of single effects",
        "build a polygenic score and measure it honestly, in people it was not trained on",
        "see why a score trained in one population loses accuracy in another",
        "estimate a causal effect with a genetic variant as an instrument, and find out when that fails",
    ], ["geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar", "geuvadis_expr", "geuvadis_cov", "gene_annotation"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 11 fine-mapped a region under the assumption of one causal variant, and ended on a pair of genes, *SS18* and *TAF4B*, where that assumption looked wrong. This notebook picks up there, with three methods that all start from the same association statistics:

    1. **Fine-mapping with several causal variants** (SuSiE: Wang and colleagues, 2020).
    2. **Polygenic scores**: adding up many variants to predict a trait.
    3. **Mendelian randomisation**: using a variant as a natural experiment to ask whether one trait causes another.

    The data are again the 445 people of GEUVADIS, chromosome 18, with gene expression as the trait. All three methods are run on real genotypes and real expression; simulations on the real genotypes are used where the truth must be known, and are labelled.
    """)


@app.cell
def _(np):
    from seqlab.projects import p11, p12

    X, y_ss18, pos, ids = p12.standardised(p12.SS18)
    y_taf4b = p11.load_pair(p12.SS18, p12.TAF4B)[2]; y_taf4b = (y_taf4b - y_taf4b.mean()) / y_taf4b.std()
    z_ss18 = np.divide(*p11.marginal_effects(X, y_ss18)); z_taf4b = np.divide(*p11.marginal_effects(X, y_taf4b))
    n_people, n_variants = X.shape
    return (
        X,
        n_people,
        n_variants,
        p11,
        p12,
        pos,
        y_ss18,
        y_taf4b,
        z_ss18,
        z_taf4b,
    )


@app.cell(hide_code=True)
def _(mo, n_people, n_variants):
    mo.md(f"{n_people} people, {n_variants:,} variants within 250 kb of *SS18*, every variant and both expression traits scaled to mean 0 and variance 1.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. More than one causal variant

    With one causal variant, each variant's posterior probability is its Bayes factor divided by the sum (notebook 11). With two, the obvious extension is to try all pairs, then all triples: the number of combinations explodes.

    SuSiE avoids the search. Write the trait as a **sum of single effects**:

    $$y = X(b_1 + b_2 + \dots + b_L) + \text{noise},$$

    where each $b_l$ has exactly one non-zero entry. Fit one effect at a time: remove the current fit of all the *other* effects from $y$, and run the one-variant analysis on what is left. Go round until nothing changes.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("One round of the fit", [
        (r"r_l = y - X\sum_{l'\ne l} b_{l'}", "Take away what the other effects explain. What is left should hold one signal."),
        (r"\hat\beta_j=\frac{x_j^\top r_l}{x_j^\top x_j},\qquad s_j^2=\frac{\sigma^2}{x_j^\top x_j}", "Regress the remainder on each variant alone."),
        (r"\text{BF}_j=\sqrt{\frac{s_j^2}{s_j^2+W}}\exp\!\left(\frac{\hat\beta_j^2}{2s_j^2}\cdot\frac{W}{s_j^2+W}\right)", "The Bayes factor of notebook 11, with prior variance W for the effect."),
        (r"\alpha_{lj}=\frac{\text{BF}_j}{\sum_k \text{BF}_k}", "The probability that variant j carries effect l."),
        (r"\mu_{lj}=\hat\beta_j\cdot\frac{W}{W+s_j^2}", "The size of the effect if it is at j: the estimate, shrunk towards zero."),
        (r"b_l=\alpha_l\circ\mu_l", "The effect's coefficients are the average over where it might be. Now move on to effect l + 1."),
        (r"\text{PIP}_j=1-\prod_l(1-\alpha_{lj})", "After convergence: the probability that j carries any of the effects."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each effect gives its own credible set. An effect that finds nothing ends with its probability spread thinly over the region; its "set" is large and its variants are unrelated to each other. Such sets are dropped by a **purity** filter (here: every pair in the set must have |r| of at least 0.5). That is how the number of signals is chosen: ask for up to L effects and count the pure sets.

    The version here is deliberately small: the prior variance W is fixed, and the noise variance is the plain variance of the residual. The published method estimates both.
    """)


@app.cell
def _(mo):
    susie_ui = mo.ui.dictionary({"trait": mo.ui.dropdown(["SS18", "TAF4B"], value="SS18", label="Trait: expression of"), "L": mo.ui.slider(1, 8, value=5, label="Largest number of effects L", show_value=True)})
    mo.hstack(list(susie_ui.values()), justify="start", gap=2)
    return (susie_ui,)


@app.cell
def _(X, np, p12, susie_ui, y_ss18, y_taf4b, z_ss18, z_taf4b):
    y_pick = y_ss18 if susie_ui.value["trait"] == "SS18" else y_taf4b; z_pick = z_ss18 if susie_ui.value["trait"] == "SS18" else z_taf4b
    alpha_pick = p12.susie(X, y_pick, susie_ui.value["L"]); sets_pick = p12.credible_sets(alpha_pick, X); pip_pick = 1 - np.prod(1 - alpha_pick, axis=0)
    return pip_pick, sets_pick, z_pick


@app.cell(hide_code=True)
def _(C, np, pip_pick, plt, pos, sets_pick, susie_ui, ui, z_pick):
    _fig, _ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True); _ax[0].scatter(pos / 1e6, np.abs(z_pick), s=5, color=C["light"]); _ax[1].scatter(pos / 1e6, pip_pick, s=5, color=C["light"])
    for _k, _s in enumerate(sets_pick): _ax[0].scatter(pos[_s] / 1e6, np.abs(z_pick[_s]), s=14, color=ui.CYCLE[_k % len(ui.CYCLE)], label=f"set {_k + 1}: {len(_s)} variants"); _ax[1].scatter(pos[_s] / 1e6, pip_pick[_s], s=14, color=ui.CYCLE[_k % len(ui.CYCLE)])
    _ax[0].set(ylabel="|z|", title=f"{susie_ui.value['trait']}: {len(sets_pick)} credible set{'s' if len(sets_pick) != 1 else ''} from up to {susie_ui.value['L']} effects"); _ax[1].set(xlabel="Position on chromosome 18 (Mb)", ylabel="Probability of carrying an effect")
    if sets_pick: _ax[0].legend(fontsize=7)
    plt.tight_layout(); _fig


@app.cell
def _(X, p12, y_ss18, y_taf4b):
    sets_ss18 = p12.credible_sets(p12.susie(X, y_ss18), X); sets_taf4b = p12.credible_sets(p12.susie(X, y_taf4b), X)
    overlap = [[len(set(a) & set(b)) for b in sets_taf4b] for a in sets_ss18]
    return overlap, sets_ss18, sets_taf4b


@app.cell(hide_code=True)
def _(mo, overlap, sets_ss18, sets_taf4b):
    mo.md(f"With L = 5, *SS18* has **{len(sets_ss18)}** credible sets ({', '.join(str(len(s)) for s in sets_ss18)} variants) and *TAF4B* has **{len(sets_taf4b)}** ({', '.join(str(len(s)) for s in sets_taf4b)} variants). "
          f"One set of each gene is almost the same set: they share **{max(max(r) for r in overlap)}** variants. The other set of each gene shares {min(min(r) for r in overlap)} with anything of the other gene. "
          "So the puzzle of notebook 11 has a plain answer: both genes have two signals, and one of them is common to both.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""

    """)


@app.cell
def _(X, np, p12, y_ss18):
    alpha_one = p12.susie(X, y_ss18, 1)[0]; order_one = np.argsort(-alpha_one); set_one = order_one[:int(np.searchsorted(np.cumsum(alpha_one[order_one]), 0.95)) + 1]
    purity_one = float(np.abs(np.corrcoef(X[:, set_one].T)).min()) if len(set_one) > 1 else 1.0; kept_one = len(p12.credible_sets(alpha_one[None], X))
    return kept_one, purity_one, set_one


@app.cell(hide_code=True)
def _(kept_one, mo, purity_one, set_one):
    mo.md(f"**Set L to 1** for *SS18*: that is the single-variant analysis of notebook 11. Its 95% set has **{len(set_one)}** variants, and the least related pair in it has |r| = **{purity_one:.2f}**: "
          f"{'the set mixes variants of both signals, fails the purity filter, and nothing is reported' if kept_one == 0 else 'it passes the purity filter and is reported as one signal'}. "
          "Without the filter, notebook 11 would have presented that set as a 95% credible set for one causal variant. **Set L to 8:** the answer is the same as with 5, because the extra effects find nothing and are dropped.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Does it work when the truth is known?** Plant two causal variants on the real genotypes (not in strong LD with each other), simulate a trait, and count how often each planted variant lies in a credible set. *Simulated traits on real genotypes.*
    """)


@app.cell
def _(mo):
    check_ui = mo.ui.slider(0.25, 0.7, step=0.05, value=0.45, label="Effect of each planted variant (in standard deviations)", show_value=True)
    check_ui
    return (check_ui,)


@app.cell
def _(X, check_ui, p12):
    found_one = found_susie = false_sets = all_sets = 0; n_sim = 30
    for _seed in range(n_sim):
        _y, _causal = p12.planted(X, _seed, 2, check_ui.value); _sets = p12.credible_sets(p12.susie(X, _y), X); _one = p12.credible_sets(p12.susie(X, _y, 1), X)
        found_susie += sum(any(c in s for s in _sets) for c in _causal); found_one += sum(any(c in s for s in _one) for c in _causal)
        false_sets += sum(not any(c in s for c in _causal) for s in _sets); all_sets += len(_sets)
    return all_sets, false_sets, found_one, found_susie, n_sim


@app.cell(hide_code=True)
def _(all_sets, false_sets, found_one, found_susie, mo, n_sim):
    mo.hstack([mo.stat(f"{found_one / (2 * n_sim):.0%}", label="Planted variants found, one effect", caption="at most half is possible"), mo.stat(f"{found_susie / (2 * n_sim):.0%}", label="Found, up to five effects", caption=f"{n_sim} simulated traits"),
               mo.stat(f"{false_sets} of {all_sets}", label="Credible sets without a planted variant", caption="usually a proxy of a variant that was missed")], justify="start", gap=2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The sets are nominally 95% sets. In this small version, with a fixed prior, they hold the planted variant a little less often than that: read the number above. When a set misses, it usually holds close proxies of the causal variant instead. Lower the effect: signals are first missed altogether (no set), which is honest, and the sets that remain grow.

    ## 2. Polygenic scores

    A polygenic score predicts a trait from genotypes: $\hat y = \sum_j w_j x_j$. Everything is in the choice of weights and of which variants to include. Two standard choices:

    - **Clumping and thresholding.** Take the variants above a z threshold, strongest first, skipping any that is correlated (r² above 0.1) with one already taken. Weights are the single-variant estimates.
    - **Ridge regression.** Use all variants at once and shrink the weights: minimise $|y - Xw|^2 + \lambda |w|^2$.

    The rule that matters more than the method: **measure the score in people who were not used to build it.** Here the trait is the expression of one gene, which a few nearby variants control. A trait such as height has thousands of small effects and needs hundreds of thousands of people, but the mechanics are the same.
    """)


@app.cell
def _(mo, np, p11, p12):
    people_ids, is_yoruba = p12.people()
    _r = np.random.default_rng(0); european = _r.permutation(np.flatnonzero(~is_yoruba)); train, test = european[:240], european[240:]; yoruba = np.flatnonzero(is_yoruba)
    score_ui = mo.ui.dictionary({"gene": mo.ui.dropdown({p11.symbol(g): g for g in p11.GENES}, value=p11.symbol(p11.GENES[0]), label="Gene"), "min_z": mo.ui.slider(0, 8, step=0.5, value=5, label="Clumping: smallest |z|", show_value=True),
                                 "lam": mo.ui.slider(1, 5, step=0.25, value=3.5, label="Ridge penalty λ (log10)", show_value=True)})
    mo.hstack(list(score_ui.values()), justify="start", gap=2)
    return score_ui, test, train, yoruba


@app.cell
def _(np, p11, p12, pd, score_ui, test, train, yoruba):
    Xg, yg, pos_g, _ = p12.standardised(score_ui.value["gene"])
    b_train, se_train = p11.marginal_effects(Xg[train] - Xg[train].mean(0), yg[train] - yg[train].mean()); z_train = b_train / se_train
    r2_of = lambda score, who: float(np.corrcoef(score[who], yg[who])[0, 1] ** 2) if score[who].std() > 0 else 0.0
    rows_score = []
    for _mz in np.arange(0, 8.5, 0.5):
        _k = p12.clump(z_train, Xg[train], 0.1, _mz); _s = Xg[:, _k] @ b_train[_k] if _k else np.zeros(len(yg)); rows_score.append(dict(method="clump", setting=_mz, variants=len(_k), train=r2_of(_s, train), test=r2_of(_s, test), yoruba=r2_of(_s, yoruba)))
    for _ll in np.arange(1, 5.25, 0.25):
        _s = Xg @ p12.ridge_weights(Xg[train], yg[train], 10 ** _ll); rows_score.append(dict(method="ridge", setting=_ll, variants=Xg.shape[1], train=r2_of(_s, train), test=r2_of(_s, test), yoruba=r2_of(_s, yoruba)))
    scores = pd.DataFrame(rows_score)
    return (scores,)


@app.cell(hide_code=True)
def _(C, mo, p11, plt, score_ui, scores, test, train, yoruba):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for _a, _m, _x, _pick in ((_ax[0], "clump", "Smallest |z| of the variants used", score_ui.value["min_z"]), (_ax[1], "ridge", "Ridge penalty λ (log10)", score_ui.value["lam"])):
        _d = scores[scores.method == _m]
        for _col, _lab, _c, _mk in (("train", f"the {len(train)} Europeans it was built on", C["grey"], "o"), ("test", f"{len(test)} other Europeans", C["blue"], "s"), ("yoruba", f"{len(yoruba)} Yoruba", C["orange"], "^")): _a.plot(_d.setting, _d[_col], marker=_mk, ms=4, color=_c, label=_lab)
        _a.axvline(_pick, color="k", ls=":", lw=0.8); _a.set(xlabel=_x, title={"clump": "Clumping and thresholding", "ridge": "Ridge regression"}[_m])
    _ax[0].set(ylabel="r² between score and expression"); _ax[0].legend(fontsize=7); plt.tight_layout()
    _c = scores[(scores.method == "clump") & (scores.setting == score_ui.value["min_z"])].iloc[0]; _g = scores[(scores.method == "ridge") & (scores.setting == score_ui.value["lam"])].iloc[0]
    mo.vstack([_fig, mo.md(f"**{score_ui.value['gene'] and p11.symbol(score_ui.value['gene'])}.** Clumping at |z| ≥ {score_ui.value['min_z']:g} uses {int(_c.variants)} variants: r² = {_c.train:.2f} in the training people, **{_c.test:.2f}** in other Europeans, **{_c.yoruba:.2f}** in the Yoruba. "
                           f"Ridge with λ = 10^{score_ui.value['lam']:g}: {_g.train:.2f}, **{_g.test:.2f}**, **{_g.yoruba:.2f}**.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three things to see, and to check on each gene rather than take on trust:

    - **The grey line lies.** Add weaker variants (move left in the first panel) or shrink less (left in the second): the fit in the training people keeps improving while the fit in new people gets worse. With little shrinkage ridge "explains" nearly all of the training data, because there are more variants than people.
    - **The tuning setting must be chosen without the test people**, by cross-validation inside the training set. Picking the best blue point and reporting it is a quiet form of the same overfitting.
    - **The orange line is usually lower.** The score was built in Europeans. In the Yoruba the causal variants may be the same, but the variants that stood in for them are in different LD, and allele frequencies differ. How much accuracy is lost differs from gene to gene: the table below gives all five. This is the portability problem of polygenic scores, in miniature, and it is one reason scores built in European cohorts serve other populations worse.
    """)


@app.cell(hide_code=True)
def _(mo, np, p11, p12, pd, test, train, yoruba):
    port = []
    for _g in p11.GENES:
        _X, _y, _, _ = p12.standardised(_g); _b, _se = p11.marginal_effects(_X[train] - _X[train].mean(0), _y[train] - _y[train].mean()); _k = p12.clump(_b / _se, _X[train], 0.1, 5.0); _s = _X[:, _k] @ _b[_k] if _k else np.zeros(len(_y))
        port.append(dict(gene=p11.symbol(_g), variants=len(_k), other_europeans=round(float(np.corrcoef(_s[test], _y[test])[0, 1] ** 2), 2), yoruba=round(float(np.corrcoef(_s[yoruba], _y[yoruba])[0, 1] ** 2), 2)))
    port = pd.DataFrame(port)
    mo.vstack([mo.md(f"The same score (clumping at |z| ≥ 5) for five genes. Accuracy is lower in the Yoruba for **{(port.yoruba < port.other_europeans).sum()} of {len(port)}** genes."), mo.ui.table(port, selection=None)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Mendelian randomisation

    Two traits are correlated. Does one cause the other? Correlation cannot say: something unmeasured may drive both. A genetic variant offers a way round, because genotypes are assigned at conception, before any of the traits and independent of most confounders. If a variant $Z$ changes the exposure $X$, and $X$ changes the outcome $Y$, then $Z$ must be associated with $Y$ too, in a fixed proportion:
    """)


@app.cell(hide_code=True)
def _(mo, np, ui):
    mr_map, _view = ui.formula_map({
        "ratio": dict(tex=r"\hat\theta=\frac{\hat\beta_{ZY}}{\hat\beta_{ZX}}=\frac{\tangle{bzy}}{\tangle{bzx}}", symbol=r"\hat\theta", fn=lambda bzy, bzx: bzy / bzx, label="effect of exposure on outcome"),
        "se": dict(tex=r"\text{se}(\hat\theta)\approx\sqrt{\frac{\tangle{szy}^2}{\tangle{bzx}^2}+\frac{\tangle{bzy}^2\cdot\tangle{szx}^2}{\tangle{bzx}^4}}", symbol=r"\text{se}", fn=lambda szy, bzx, bzy, szx: float(np.sqrt(szy ** 2 / bzx ** 2 + bzy ** 2 * szx ** 2 / bzx ** 4)), label="its standard error"),
        "f": dict(tex=r"F=\left(\frac{\tangle{bzx}}{\tangle{szx}}\right)^2", symbol="F", fn=lambda bzx, szx: (bzx / szx) ** 2, label="strength of the instrument"),
    }, dict(bzx=ui.num(0.36, 0.02, 1, 0.02, r"\hat\beta_{ZX}", "variant on exposure", 2), szx=ui.num(0.04, 0.01, 0.3, 0.01, r"s_{ZX}", "its standard error", 2), bzy=ui.num(0.53, -1, 1, 0.01, r"\hat\beta_{ZY}", "variant on outcome", 2), szy=ui.num(0.04, 0.01, 0.3, 0.01, r"s_{ZY}", "its standard error", 2)))
    mo.vstack([mo.md("**The Wald ratio.** Lower the variant's effect on the exposure towards its standard error: the estimate becomes wild. An instrument with F below about 10 is called weak."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The ratio is a causal effect only if three things hold, and only the first can be checked in the data:

    1. the variant really changes the exposure (**relevance**);
    2. the variant is not related to confounders of exposure and outcome (**independence**);
    3. the variant affects the outcome **only through** the exposure (**exclusion**; its failure is called horizontal pleiotropy).

    **First with the truth known.** *Simulated traits; the variant is a real one.* An unmeasured confounder drives both exposure and outcome. Set the true causal effect to 0 and look at the ordinary regression. Then let the variant act on the outcome directly.
    """)


@app.cell
def _(mo):
    mr_ui = mo.ui.dictionary({"theta": mo.ui.slider(-0.5, 0.5, step=0.1, value=0.0, label="True effect of exposure on outcome", show_value=True), "confounding": mo.ui.slider(0, 1.5, step=0.1, value=0.8, label="Strength of the confounder", show_value=True),
                              "direct": mo.ui.slider(0, 0.3, step=0.05, value=0.0, label="Direct effect of the variant on the outcome", show_value=True), "strength": mo.ui.slider(0.05, 0.6, step=0.05, value=0.4, label="Effect of the variant on the exposure", show_value=True)})
    mo.hstack([mo.vstack([mr_ui["theta"], mr_ui["confounding"]]), mo.vstack([mr_ui["direct"], mr_ui["strength"]])], justify="start", gap=3)
    return (mr_ui,)


@app.cell
def _(X, mr_ui, n_people, np, p11, p12, z_ss18):
    _v = mr_ui.value; g_inst = X[:, int(np.abs(z_ss18).argmax())]; ols, wald = [], []
    for _seed in range(300):
        _r = np.random.default_rng(_seed); _u = _r.normal(0, 1, n_people); _x = _v["strength"] * g_inst + _v["confounding"] * _u + _r.normal(0, 1, n_people); _y = _v["theta"] * _x + _v["confounding"] * _u + _v["direct"] * g_inst + _r.normal(0, 1, n_people)
        _x -= _x.mean(); _y -= _y.mean(); ols.append(float(_x @ _y / (_x @ _x))); _bx, _sx = p11.marginal_effects(g_inst[:, None], _x); _by, _sy = p11.marginal_effects(g_inst[:, None], _y); wald.append(p12.wald_ratio(_bx[0], _sx[0], _by[0], _sy[0])[0])
    ols, wald = np.array(ols), np.array(wald)
    return ols, wald


@app.cell(hide_code=True)
def _(C, mr_ui, np, ols, plt, wald):
    _fig, _ax = plt.subplots(figsize=(9, 3.2)); _lim = np.percentile(np.r_[ols, wald], [1, 99]); _bins = np.linspace(min(_lim[0], mr_ui.value["theta"] - 0.3), max(_lim[1], mr_ui.value["theta"] + 0.3), 50)
    _ax.hist(ols, bins=_bins, color=C["grey"], alpha=0.7, label=f"Ordinary regression: median {np.median(ols):+.2f}"); _ax.hist(wald, bins=_bins, color=C["blue"], alpha=0.6, label=f"Wald ratio: median {np.median(wald):+.2f}")
    _ax.axvline(mr_ui.value["theta"], color="k", lw=1.5, label=f"Truth {mr_ui.value['theta']:+.1f}"); _ax.set(xlabel="Estimated effect of exposure on outcome", ylabel="Simulations", title="300 simulated studies of 445 people"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - With a confounder, the ordinary regression finds an effect that is not there. The Wald ratio centres on the truth, with a wider spread: that is the price.
    - Give the variant a **direct** effect on the outcome: the Wald ratio is now biased, and nothing in the data from this one variant can reveal it.
    - Weaken the variant: the estimates scatter widely, and in a single sample they drift towards the confounded regression.

    **Now real data.** *SS18* and *TAF4B* are neighbours whose expression is correlated. The shared signal of section 1 is a variant associated with both. Is that because one gene's expression drives the other's? Each gene also has a signal of its own, which gives a separate instrument for each direction.
    """)


@app.cell
def _(X, np, p11, p12, pd, sets_ss18, sets_taf4b, y_ss18, y_taf4b):
    lead_of = lambda sets, y: [int(s[np.abs(X[:, s].T @ y).argmax()]) for s in sets]
    own_ss18 = next(j for s, j in zip(sets_ss18, lead_of(sets_ss18, y_ss18)) if not any(set(s) & set(t) for t in sets_taf4b))
    own_taf4b = next(j for s, j in zip(sets_taf4b, lead_of(sets_taf4b, y_taf4b)) if not any(set(s) & set(t) for t in sets_ss18))
    shared = next(j for s, j in zip(sets_ss18, lead_of(sets_ss18, y_ss18)) if any(set(s) & set(t) for t in sets_taf4b))
    effect_of = lambda j, y: tuple(float(v[0]) for v in p11.marginal_effects(X[:, [j]], y))
    mr_rows = []
    for _name, _j in (("Shared signal", shared), ("SS18's own signal", own_ss18), ("TAF4B's own signal", own_taf4b)):
        _bs, _ss = effect_of(_j, y_ss18); _bt, _st = effect_of(_j, y_taf4b); _f, _fe = p12.wald_ratio(_bs, _ss, _bt, _st); _b, _be = p12.wald_ratio(_bt, _st, _bs, _ss)
        mr_rows.append({"instrument": _name, "z on SS18": round(_bs / _ss, 1), "z on TAF4B": round(_bt / _st, 1), "SS18 → TAF4B": f"{_f:+.2f} ± {_fe:.2f}" if abs(_bs / _ss) > 3.2 else "weak instrument", "TAF4B → SS18": f"{_b:+.2f} ± {_be:.2f}" if abs(_bt / _st) > 3.2 else "weak instrument"})
    mr_table = pd.DataFrame(mr_rows); expr_r = float(np.corrcoef(y_ss18, y_taf4b)[0, 1])
    return expr_r, mr_table


@app.cell(hide_code=True)
def _(expr_r, mo, mr_table):
    mo.vstack([mo.md(f"The two genes' expression correlates with r = {expr_r:.2f}. Each row uses one variant as the instrument; an estimate is shown only where the variant has F above 10 for the exposure."), mo.ui.table(mr_table, selection=None)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the rows in order.

    - **The shared variant** gives a clear "effect" in *both* directions. That cannot be right twice, and it shows what one variant can and cannot do: a ratio of two associations is always computable.
    - **SS18's own signal** is a strong instrument for *SS18* and has no visible effect on *TAF4B*. If *SS18* expression drove *TAF4B*, it would. So the shared variant acts on *TAF4B* by a route that does not pass through *SS18*: assumption 3 fails for it. The likeliest reading is one regulatory element serving both genes.
    - **TAF4B's own signal** is a much weaker instrument. Its estimate for the reverse direction has a wide interval; read the table before drawing a conclusion from it.

    Two honest caveats. Both associations come from the same 445 people, where the standard-error formula is only approximate and weak instruments bias towards the plain correlation; published studies take the two from separate samples. And these are cell lines, one tissue, one chromosome.

    With many independent variants, the estimates are combined, each weighted by its precision (**inverse-variance weighting**, a task in the project), and the variants can be checked against each other: if they disagree more than their errors allow, some of them are pleiotropic.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("SuSiE is run with L = 10 on a region with two causal variants. What happens to the other eight effects?",
                ["They split the two signals into ten", "They end with diffuse probabilities, and their credible sets are dropped as impure", "The method fails", "They each pick a random variant with probability 1"], 1,
                "L is an upper limit. The purity filter removes effects that found nothing."),
        ui.quiz("A polygenic score explains 60% of the variance in the people it was trained on. What do you know about its accuracy in new people?",
                ["It is 60%", "It is at most 60%, and may be far lower", "It is higher, because new people are independent", "Nothing can be said"], 1,
                "In-sample fit includes fitted noise. With more variants than people it can approach 100% for a useless score."),
        ui.quiz("Why does a score built in one population usually predict worse in another?",
                ["The genes are different", "The variants in the score are often stand-ins for causal variants, and LD and allele frequencies differ between populations", "Because of sequencing errors", "Scores only work in the people they were trained on"], 1,
                "Causal effects may be shared; the tagging is not."),
        ui.quiz("One variant is associated with both an exposure and an outcome, and the Wald ratio is far from zero. This shows that",
                ["The exposure causes the outcome", "The variant is associated with both; whether through the exposure cannot be told from this variant alone", "The outcome causes the exposure", "There is no confounding"], 1,
                "The exclusion assumption cannot be tested with a single instrument. The SS18 and TAF4B example shows it failing."),
        mo.md("## Limits"), ui.limitations("12"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In section 1, compare the SuSiE sets of *SS18* with what conditioning on the lead variant (notebook 11, section 4) finds. Do they agree?
    2. Add the published refinement: after each single-effect fit, set that effect's prior variance to Σ α·(μ² + posterior variance). Does the coverage in the planted-variant check improve?
    3. Choose the ridge penalty by five-fold cross-validation inside the training people only. How close is its test r² to the best point on the blue curve?
    4. Build the score in the Yoruba and test it in Europeans. With only 87 training people, what changes?
    5. In the simulation of section 3, give the variant a direct effect and add four more independent variants without one. Does inverse-variance weighting hide or reveal the problem? Plot each variant's ratio.
    6. **Real tools:** susieR, FINEMAP, PolyFun (fine-mapping); PLINK `--clump` and `--score`, PRSice, LDpred2, PRS-CS (scores); TwoSampleMR, MendelianRandomization, MR-Egger, MR-PRESSO (Mendelian randomisation); the PGS Catalog for published scores.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form12, view12 = panel.editor("P12")
    view12
    return (form12,)


@app.cell(hide_code=True)
def _(form12, panel):
    panel.result("P12", form12)


if __name__ == "__main__":
    app.run()
