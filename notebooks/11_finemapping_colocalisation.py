import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="11 Fine-mapping and colocalisation",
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
    return C, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("11 · Fine-mapping and colocalisation: from a region to a variant", 70, [
        "explain why an association signal belongs to a region and not to a variant",
        "turn effect estimates into Bayes factors and posterior probabilities",
        "build a credible set and check by simulation that it contains the causal variant as often as it claims",
        "find where the assumption of one causal variant breaks",
        "test whether two traits share a causal variant, and see what the answer depends on",
    ], ["geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar", "geuvadis_expr", "geuvadis_cov", "gene_annotation"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebooks 10 and 42 found associations: a variant whose genotype goes with a trait or with a gene's expression. But neighbouring variants are inherited together (linkage disequilibrium, LD), so a causal variant drags its neighbours along. The strongest variant is often not the causal one. **Fine-mapping** asks, for each variant in the region, how probable it is that this one is causal. **Colocalisation** asks whether the signals of two traits in one region come from the same variant.

    The data are the 445 people of GEUVADIS again: genotypes on chromosome 18, and expression of nearby genes in their cell lines, with covariates removed as in notebook 42. The eQTLs are real. For colocalisation we need a second trait. We first **simulate** one on the same genotypes, so that the truth is known, and then use pairs of real genes.
    """)


@app.cell
def _(mo):
    from seqlab.projects import p11

    gene_pick = mo.ui.dropdown({p11.symbol(g): g for g in p11.GENES}, value=p11.symbol(p11.GENES[1]), label="Gene")
    gene_pick
    return gene_pick, p11


@app.cell
def _(gene_pick, np, p11):
    X, y, pos, ids, tss = p11.load_region(gene_pick.value)
    y = y - y.mean(); n_people = len(y)
    b, se = p11.marginal_effects(X, y); z = b / se
    lead = int(np.abs(z).argmax())
    r2_lead = np.corrcoef(X.T)[lead] ** 2
    return X, b, ids, lead, n_people, pos, r2_lead, se, tss, y, z


@app.cell(hide_code=True)
def _(C, X, gene_pick, lead, np, plt, pos, r2_lead, tss, z):
    _fig, _ax = plt.subplots(figsize=(11, 3.6)); _sc = _ax.scatter(pos / 1e6, np.abs(z), c=r2_lead, cmap="viridis_r", s=8, vmin=0, vmax=1); plt.colorbar(_sc, ax=_ax, label="r² with the lead variant"); _ax.axvline(tss / 1e6, color="k", ls=":", lw=0.8)
    _ax.scatter(pos[lead] / 1e6, abs(z[lead]), marker="D", s=50, color=C["orange"], zorder=5); _ax.set(xlabel="Position on chromosome 18 (Mb); dotted: gene start", ylabel="|z| of the association with expression", title=f"{gene_pick.selected_key}: {X.shape[1]:,} variants within 250 kb"); _fig


@app.cell(hide_code=True)
def _(lead, mo, np, r2_lead, z):
    mo.md(f"The lead variant has |z| = **{abs(z[lead]):.1f}**. **{(r2_lead > 0.8).sum() - 1}** other variants are in strong LD with it (r² above 0.8) and **{(np.abs(z) > abs(z[lead]) - 2).sum() - 1}** have a z-score within 2 of it. Statistics alone must choose among them.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. From an estimate to a Bayes factor

    For one variant we have an effect estimate $\hat b$ with standard error $s$. Compare two hypotheses: no effect, or an effect drawn from a normal distribution with standard deviation $w$ (the prior: how large real effects tend to be). Both make $\hat b$ normal, with variance $s^2$ or $s^2+w^2$, and the ratio of the two densities is Wakefield's approximate Bayes factor:

    $$
    \text{ABF}=\sqrt{\frac{s^2}{s^2+w^2}}\ \exp\!\left(\frac{z^2}{2}\cdot\frac{w^2}{s^2+w^2}\right),\qquad z=\frac{\hat b}{s}
    $$
    """)


@app.cell(hide_code=True)
def _(mo, np, ui):
    abf_map, _view = ui.formula_map({
        "z": dict(tex=r"z=\frac{\tangle{b}}{\tangle{s}}", fn=lambda b, s: b / s, label="z-score"),
        "r": dict(tex=r"r=\frac{\tangle{w}^2}{\tangle{s}^2+\tangle{w}^2}", fn=lambda w, s: w * w / (s * s + w * w), label="share of the prior in the total variance"),
        "l": dict(tex=r"\log_{10}\text{ABF}=\frac{\tfrac12\ln(1-\use{r})+\tfrac12\,\use{z}^2\,\use{r}}{\ln 10}", symbol=r"\log_{10}\text{ABF}", fn=lambda r, z: (0.5 * np.log(1 - r) + 0.5 * z * z * r) / np.log(10), label="evidence for an effect"),
    }, dict(b=ui.num(0.30, -1, 1, 0.01, r"\hat b", "effect estimate", 2), s=ui.num(0.08, 0.01, 0.5, 0.01, "s", "standard error", 2), w=ui.num(0.15, 0.02, 1, 0.01, "w", "prior sd of effects", 2)))
    mo.vstack([mo.md("**Drag the numbers.** Set the estimate to 0.10 with standard error 0.08 (z = 1.25): the evidence is *against* an effect. A Bayes factor, unlike a p-value, can favour the null. Then make the prior very wide: the evidence for any modest effect falls, because a wide prior predicts large effects that were not seen."), _view])


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Where the Bayes factor comes from", [
        (r"\hat b\mid b\sim N(b,\ s^2)", "The estimate scatters around the true effect with the standard error s."),
        (r"H_0:\ b=0\quad\Rightarrow\quad \hat b\sim N(0,\ s^2)", "With no effect, the estimate is pure noise."),
        (r"H_1:\ b\sim N(0,\ w^2)\quad\Rightarrow\quad \hat b\sim N(0,\ s^2+w^2)", "With an effect drawn from the prior, the two variances add."),
        (r"\text{ABF}=\frac{N(\hat b;\,0,\,s^2+w^2)}{N(\hat b;\,0,\,s^2)}", "The Bayes factor is the ratio of the two densities at the estimate we saw."),
        (r"=\sqrt{\frac{s^2}{s^2+w^2}}\,\exp\!\left(\frac{\hat b^2}{2}\left[\frac{1}{s^2}-\frac{1}{s^2+w^2}\right]\right)", "Write out the two normal densities."),
        (r"=\sqrt{1-r}\ \exp\!\left(\frac{z^2}{2}\,r\right),\qquad r=\frac{w^2}{s^2+w^2}", "In terms of z. The first factor is a penalty for the wider alternative; the second rewards a large z."),
        (r"\text{PIP}_i=\frac{\pi_i\,\text{ABF}_i}{\sum_j \pi_j\,\text{ABF}_j}", "With one causal variant and prior weights π, Bayes' rule gives each variant's share."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Posterior probabilities and the credible set

    Assume **exactly one** variant in the region is causal, and that before seeing data each is equally likely. Then the posterior probability of variant $i$ is its share of the Bayes factors, and the **95% credible set** is the smallest group of variants whose probabilities add up to 0.95:

    $$
    \text{PIP}_i=\frac{\text{ABF}_i}{\sum_j \text{ABF}_j}
    $$
    """)


@app.cell
def _(mo):
    prior_sd = mo.ui.slider(0.05, 0.6, step=0.05, value=0.15, label="Prior sd of effects w", show_value=True)
    prior_sd
    return (prior_sd,)


@app.cell
def _(b, p11, prior_sd, se):
    log_bf = p11.log_bayes_factor(b, se, prior_sd.value)
    pip = p11.posterior_probabilities(log_bf)
    cs = p11.credible_set(pip, 0.95)
    return cs, log_bf, pip


@app.cell(hide_code=True)
def _(C, cs, ids, mo, np, pd, pip, plt, pos, r2_lead, z):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.4)); _in = np.isin(np.arange(len(pip)), cs); _ax[0].scatter(pos[~_in] / 1e6, pip[~_in], s=6, color=C["light"]); _ax[0].scatter(pos[_in] / 1e6, pip[_in], s=28, color=C["orange"], label=f"95% credible set ({len(cs)} variants)")
    _ax[0].set(xlabel="Position (Mb)", ylabel="Posterior probability", xlim=(pos[cs].min() / 1e6 - 0.03, pos[cs].max() / 1e6 + 0.03), title="Zoomed on the credible set"); _ax[0].legend(fontsize=8)
    _o = np.argsort(-pip)[:25]; _ax[1].bar(range(len(_o)), pip[_o], color=[C["orange"] if i in set(cs.tolist()) else C["light"] for i in _o]); _ax[1].plot(range(len(_o)), np.cumsum(pip[_o]), "o-", color=C["blue"], ms=3, label="Running total"); _ax[1].axhline(0.95, color="k", ls="--", lw=0.8); _ax[1].set(xlabel="Variants, most probable first", ylabel="Probability", title="Adding up to 0.95"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"The credible set has **{len(cs)}** variant(s) spanning {(pos[cs].max() - pos[cs].min()) / 1e3:.1f} kb; the most probable has probability {pip.max():.2f}. The weakest LD between the lead variant and a set member is r² = {r2_lead[cs].min():.2f}."),
               mo.ui.table(pd.DataFrame({"variant": ids[cs], "position": pos[cs], "z": z[cs].round(1), "probability": pip[cs].round(3), "r2 with lead": r2_lead[cs].round(2)}), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The set is short because 445 people and a strong eQTL separate variants well, unless they are in near-perfect LD: variants that always travel together get equal shares and cannot be told apart by any amount of statistics. Only an experiment, or a population with different LD, can split them.

    The prior matters less than one might fear: move the slider and the set changes little, because all variants share the same prior and it largely cancels.

    ## 3. Does the set contain the truth as often as it says?

    A 95% credible set should contain the causal variant 95% of the time, if the model is right. With real traits the causal variant is unknown, so test it by simulation on the **real genotypes**: pick a causal variant, simulate a trait, fine-map, and see if the set contains it.
    """)


@app.cell
def _(mo):
    sim_ui = mo.ui.dictionary({"effect": mo.ui.slider(0.1, 0.8, step=0.05, value=0.3, label="Effect (trait sd per genotype sd)", show_value=True), "n": mo.ui.slider(100, 445, step=15, value=445, label="People used", show_value=True),
                               "causal": mo.ui.slider(1, 2, value=1, label="Causal variants in the truth", show_value=True)})
    mo.hstack(list(sim_ui.values()), justify="start", gap=2)
    return (sim_ui,)


@app.cell
def _(X, n_people, np, p11, sim_ui):
    def calibration(effect, n, n_causal, runs=150, seed=0):
        r = np.random.default_rng(seed); rows = []
        for _ in range(runs):
            who = r.choice(n_people, n, replace=False); Xs = X[who] - X[who].mean(0); keep = Xs.std(0) > 0; causal = r.choice(np.flatnonzero(keep), n_causal, replace=False)
            trait = sum(effect * Xs[:, c] / Xs[:, c].std() for c in causal) + r.normal(0, 1, n); trait -= trait.mean()
            bb, ss = p11.marginal_effects(Xs[:, keep], trait); s = np.flatnonzero(keep)[p11.credible_set(p11.posterior_probabilities(p11.log_bayes_factor(bb, ss)))]
            rows.append((np.isin(causal, s).all(), np.isin(causal, s).any(), len(s)))
        return np.array(rows)

    calib = calibration(sim_ui.value["effect"], sim_ui.value["n"], sim_ui.value["causal"])
    return (calib,)


@app.cell(hide_code=True)
def _(C, calib, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(7.5, 3)); _ax.hist(np.clip(calib[:, 2], 0, 100), bins=np.arange(0, 104, 4), color=C["sky"]); _ax.set(xlabel="Variants in the 95% credible set (100 = that or more)", ylabel="Simulated traits", title="Set size")
    mo.vstack([mo.hstack([mo.stat(f"{calib[:, 0].mean():.0%}", label="Sets containing every causal variant", caption="should be 95% if the model holds"), mo.stat(f"{calib[:, 1].mean():.0%}", label="Sets containing at least one"), mo.stat(f"{int(np.median(calib[:, 2]))}", label="Median set size")], justify="start", gap=2), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With one causal variant the sets keep their promise (coverage near or above 95%), and they grow as the effect or the sample shrinks: an honest method answers weak data with a long list, not a wrong short one. Now set **two causal variants**. The model allows one, so it reports a set around the stronger signal, or around a third variant in LD with both, and the share of sets containing both collapses. Nothing in the output warns you.

    ## 4. One causal variant? Ask the data

    A simple check is **conditional analysis**: remove the lead variant's effect from the trait and from the other variants, and test again. If something is left, there is a second signal.
    """)


@app.cell
def _(X, lead, n_people, np, p11, y, z):
    X_cond, y_cond = p11.condition_on(X, y, lead)
    ok = (X_cond ** 2).sum(0) > 1e-6 * (X ** 2).sum(0)
    b_cond, se_cond = p11.marginal_effects(X_cond[:, ok], y_cond); z_cond = np.zeros(len(z)); z_cond[ok] = b_cond / se_cond * np.sqrt((n_people - 3) / (n_people - 2))
    second = int(np.abs(z_cond).argmax())
    return second, z_cond


@app.cell(hide_code=True)
def _(C, gene_pick, np, plt, pos, second, stats, z, z_cond):
    _fig, _ax = plt.subplots(figsize=(11, 3)); _ax.scatter(pos / 1e6, np.abs(z), s=5, color=C["light"], label="Before"); _ax.scatter(pos / 1e6, np.abs(z_cond), s=5, color=C["blue"], label="After conditioning on the lead variant"); _ax.axhline(stats.norm.isf(0.05 / len(z) / 2), color="k", ls="--", lw=0.8)
    _ax.set(xlabel="Position (Mb)", ylabel="|z|", title=f"{gene_pick.selected_key}: strongest remaining signal |z| = {abs(z_cond[second]):.1f} (dashed: Bonferroni threshold for {len(z):,} variants)"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Try the genes in the menu. Where a clear second signal remains after conditioning, the gene has at least two independent eQTLs, and the single-variant credible set of section 2 describes only the first. Methods such as SuSiE and FINEMAP model several causal variants at once and return one credible set per signal; they need the LD matrix of the *same* people, or a very well matched reference. A mismatched LD reference is the commonest cause of confident, wrong fine-mapping from published summary statistics.

    ## 5. Colocalisation: one variant or two?

    A GWAS finds a disease signal near a gene with an eQTL. Does the variant act on the disease **through** this gene's expression? A necessary condition is that both signals come from the same variant. The coloc method (Giambartolomei and colleagues, 2014) compares five hypotheses, each allowing at most one causal variant per trait:

    | | Trait 1 | Trait 2 | |
    |---|---|---|---|
    | H0 | no signal | no signal | |
    | H1 | signal | none | |
    | H2 | none | signal | |
    | H3 | signal | signal | **different** causal variants |
    | H4 | signal | signal | the **same** causal variant |

    Their posterior probabilities follow from the two sets of Bayes factors and three priors: $p_1$, $p_2$ (a variant is causal for one trait) and $p_{12}$ (for both).

    Trait 1 is the real eQTL. Trait 2 is **simulated** on the same genotypes, with its causal variant where you choose:
    """)


@app.cell
def _(mo, np, r2_lead):
    partners = np.flatnonzero((r2_lead > 0.3) & (r2_lead < 0.7))
    coloc_ui = mo.ui.dictionary({"where": mo.ui.dropdown({"The eQTL's lead variant (truth: shared)": "same", "A different variant in moderate LD with it (truth: distinct)": "ld", "An unlinked variant in the region (truth: distinct)": "far", "Nowhere (trait 2 has no signal)": "none"}, value="The eQTL's lead variant (truth: shared)", label="Causal variant of trait 2"),
                                 "effect": mo.ui.slider(0.1, 0.8, step=0.05, value=0.4, label="Effect on trait 2", show_value=True), "p12": mo.ui.slider(-7, -4, step=0.5, value=-5, label="Prior p12 (log10)", show_value=True)})
    mo.hstack(list(coloc_ui.values()), justify="start", gap=2)
    return coloc_ui, partners


@app.cell
def _(X, coloc_ui, lead, log_bf, n_people, np, p11, partners, pos, r2_lead):
    _r = np.random.default_rng(1)
    causal2 = {"same": lead, "ld": int(partners[len(partners) // 2]) if len(partners) else lead, "far": int(np.argmin(r2_lead + (np.abs(pos - pos[lead]) < 50_000))), "none": None}[coloc_ui.value["where"]]
    trait2 = _r.normal(0, 1, n_people) + (0 if causal2 is None else coloc_ui.value["effect"] * X[:, causal2] / X[:, causal2].std()); trait2 -= trait2.mean()
    b2, se2 = p11.marginal_effects(X, trait2); log_bf2 = p11.log_bayes_factor(b2, se2)
    posterior = p11.coloc_posteriors(log_bf, log_bf2, 1e-4, 1e-4, 10 ** coloc_ui.value["p12"])
    return b2, causal2, posterior, se2


@app.cell(hide_code=True)
def _(C, b2, causal2, lead, mo, np, plt, pos, posterior, r2_lead, se2, z):
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.5)); _ax[0].scatter(pos / 1e6, np.abs(z), s=5, color=C["blue"], label="Trait 1: expression (real)"); _ax[0].scatter(pos / 1e6, -np.abs(b2 / se2), s=5, color=C["orange"], label="Trait 2 (simulated), mirrored")
    if causal2 is not None: _ax[0].axvline(pos[causal2] / 1e6, color=C["orange"], lw=0.8)
    _ax[0].axvline(pos[lead] / 1e6, color=C["blue"], lw=0.8, ls=":"); _ax[0].set(xlabel="Position (Mb)", ylabel="|z|", title="Two signals in one region"); _ax[0].legend(fontsize=7)
    _ax[1].scatter(z, b2 / se2, s=5, c=r2_lead, cmap="viridis_r", vmin=0, vmax=1); _ax[1].set(xlabel="z, trait 1", ylabel="z, trait 2", title="Same variant: points on a line")
    _ax[2].bar(["H0\nnone", "H1\nonly 1", "H2\nonly 2", "H3\ndistinct", "H4\nshared"], posterior, color=[C["light"], C["light"], C["light"], C["orange"], C["blue"]]); _ax[2].set(ylabel="Posterior probability", ylim=(0, 1), title=f"P(shared) = {posterior[4]:.2f}, P(distinct) = {posterior[3]:.2f}")
    mo.vstack([_fig, mo.md(f"r² between the two true causal variants: **{r2_lead[causal2]:.2f}**." if causal2 is not None else "Trait 2 has no causal variant in the region.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Work through the menu.

    - **Shared**: the z-scores of the two traits line up, and H4 wins if both signals are strong. Lower the effect on trait 2: the evidence drifts to H1 ("only trait 1"). **A low H4 is not evidence of distinct variants**; often it only says that one study is too small.
    - **Distinct, in moderate LD**: this is the hard and common case. With a strong trait 2 the method separates the two; with a weak one it cannot, and the answer leans on the prior.
    - **The prior $p_{12}$**: move it. Between the usual values $10^{-5}$ and $10^{-6}$ a borderline result can flip. Report the sensitivity, not one number.

    Even a clear H4 says only that the same variant is associated with both traits. The variant might change expression which changes disease (mediation), or change both independently (pleiotropy), and with many genes and tissues tested some colocalisations arise by chance. And like fine-mapping, coloc assumes one causal variant per trait: section 4 shows how often that fails.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Two real traits

    The simulation shows what coloc does when the truth is known. Here are real pairs: two neighbouring genes, both with a strong eQTL, measured in the same 445 people. Do the two genes share one causal variant?
    """)


@app.cell
def _(mo, p11):
    pair_pick = mo.ui.dropdown(list(p11.REAL_PAIRS), value="PPP4R1 and RAB31", label="Gene pair")
    pair_pick
    return (pair_pick,)


@app.cell
def _(np, p11, pair_pick):
    Xp, ya, yb, pos_p, ids_p = p11.load_pair(*p11.REAL_PAIRS[pair_pick.value])
    ba, sea = p11.marginal_effects(Xp, ya); bb, seb = p11.marginal_effects(Xp, yb); za, zb = ba / sea, bb / seb
    post_pair = p11.coloc_posteriors(p11.log_bayes_factor(ba, sea), p11.log_bayes_factor(bb, seb))
    lead_a, lead_b = int(np.abs(za).argmax()), int(np.abs(zb).argmax()); r2_leads = float(np.corrcoef(Xp[:, lead_a], Xp[:, lead_b])[0, 1] ** 2)
    return lead_a, lead_b, pos_p, post_pair, r2_leads, za, zb


@app.cell(hide_code=True)
def _(
    C,
    lead_a,
    lead_b,
    mo,
    np,
    pair_pick,
    plt,
    pos_p,
    post_pair,
    r2_leads,
    za,
    zb,
):
    _na, _nb = pair_pick.value.split(" and "); _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.5))
    _ax[0].scatter(pos_p / 1e6, np.abs(za), s=5, color=C["blue"], label=_na); _ax[0].scatter(pos_p / 1e6, -np.abs(zb), s=5, color=C["orange"], label=f"{_nb}, mirrored"); _ax[0].set(xlabel="Position on chromosome 18 (Mb)", ylabel="|z|", title="Two real eQTLs"); _ax[0].legend(fontsize=7)
    _ax[1].scatter(za, zb, s=5, color=C["grey"]); _ax[1].set(xlabel=f"z, {_na}", ylabel=f"z, {_nb}", title="One variant: points on a line")
    _ax[2].bar(["H0\nnone", "H1\nonly 1", "H2\nonly 2", "H3\ndistinct", "H4\nshared"], post_pair, color=[C["light"], C["light"], C["light"], C["orange"], C["blue"]]); _ax[2].set(ylabel="Posterior probability", ylim=(0, 1), title=f"P(shared) = {post_pair[4]:.2f}, P(distinct) = {post_pair[3]:.2f}")
    plt.tight_layout()
    mo.vstack([_fig, mo.md(f"**{pair_pick.value}:** the strongest variants of the two genes have z = {abs(za[lead_a]):.1f} and {abs(zb[lead_b]):.1f}, and their genotypes correlate with r² = {r2_leads:.2f}. "
                           f"Coloc gives a probability of {post_pair[4]:.2f} for one shared variant and {post_pair[3]:.2f} for two distinct ones.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Go through the list. Three pairs share a signal, two clearly do not, and *USP14 and THOC1* is undecided: the data cannot tell. *ROCK1P1 and USP14* is the instructive one: the two lead variants are in moderate LD, and yet coloc is sure the causes differ, because each gene's best variants are poor for the other gene.

    *SS18 and TAF4B* is a warning about lead variants. The two leads are nearly uncorrelated, yet coloc reports a shared variant. Look closer: at TAF4B's lead variant, SS18 has a z-score of about 8, almost as high as at its own lead. SS18 appears to have two separate signals of similar strength, and one of them is TAF4B's. Comparing lead variants would have missed that. It also means the assumption of one causal variant per trait is broken here, so treat the number with care and condition on each signal in turn (section 4).

    A shared variant does not prove that one gene acts through the other. Two genes can share a regulatory element, and with one variant there is no way to tell the direction.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("The lead variant of a GWAS signal has the smallest p-value in its region. The probability that it is the causal variant is", ["About 95%", "Whatever its posterior probability is; often well below 50% when neighbours are in strong LD", "100%", "Equal to 1 − p"], 1, "Variants in LD share the evidence. The smallest p-value is often not the causal variant."),
        ui.quiz("Two variants are in perfect LD (r² = 1) in your sample. Fine-mapping will", ["Pick the one closer to the gene", "Give them equal probability: no statistical method can separate them in this sample", "Pick the more common one", "Fail"], 1, "Identical genotype columns carry identical evidence."),
        ui.quiz("A region truly holds two causal variants, and you run a single-causal-variant method. The 95% credible set", ["Still contains both 95% of the time", "May miss one or both, with no warning in the output", "Is empty", "Becomes very large"], 1, "The guarantee holds only under the model's assumption. Check with conditional analysis."),
        ui.quiz("Colocalisation of a small eQTL study with a large GWAS gives P(H4) = 0.10 and P(H2) = 0.80. The right conclusion is", ["The variants are distinct", "The eQTL study shows no convincing signal here; shared or distinct cannot be judged", "The gene is not involved", "The GWAS is wrong"], 1, "H2 says only one trait has a signal. Distinct variants would be H3."),
        mo.md("## Limits"), ui.limitations("11"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For the gene with the clearest second signal, fine-map the conditional z-scores. Is the second credible set as tight as the first?
    2. In section 3, use 150 people and an effect of 0.2. How long do the sets get, and do they still cover?
    3. Compute the credible set from p-values alone: take all variants with p within a factor of 100 of the best. Compare its size and coverage with the Bayesian set in the simulation.
    4. Replace the LD of these 445 people by the LD of only the first 100 when conditioning (a "mismatched reference"). How does the conditional signal change?
    5. In section 5, simulate trait 2 with two causal variants, one of them the eQTL lead. What does coloc report?
    6. **Real tools:** SuSiE and `susieR`, FINEMAP, PAINTOR, CAVIAR; `coloc` (including `coloc.susie` for several signals), eCAVIAR, HyPrColoc; PolyFun for functional priors; LDstore and plink for LD.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form11, view11 = panel.editor("P11")
    view11
    return (form11,)


@app.cell(hide_code=True)
def _(form11, panel):
    panel.result("P11", form11)


if __name__ == "__main__":
    app.run()
