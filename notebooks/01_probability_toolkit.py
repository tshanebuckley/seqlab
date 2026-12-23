import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="01 Probability toolkit")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    from seqlab import ui
    from seqlab.ui import C

    ui.set_style()
    return C, mo, np, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("01 · Probability toolkit for sequencing", 45, [
        "explain why read counts follow Poisson and negative binomial distributions",
        "find a maximum-likelihood estimate and say what it means",
        "correct thousands of p-values with Benjamini-Hochberg, step by step",
        "update a belief with Bayes' rule, the engine of variant callers",
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Reads are random draws

    A library holds a huge number of molecules. Sequencing draws $N$ of them. If a gene makes up a fraction $p$ of the
    library, its count is **binomial**:

    $$P(X=k)=\binom{N}{k}p^k(1-p)^{N-k},\qquad \mathbb{E}[X]=Np$$

    With $N$ in the millions and $p$ tiny, the binomial becomes the **Poisson** distribution with $\lambda=Np$:

    $$P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!},\qquad \operatorname{Var}(X)=\mathbb{E}[X]=\lambda$$

    Variance equal to the mean is the signature of pure counting noise. Watch the two distributions merge as $N$ grows with $Np$ fixed.
    """)
    return


@app.cell
def _(mo):
    log_n = mo.ui.slider(1, 5, step=0.25, value=1.25, label="log10 reads N", show_value=True)
    lam = mo.ui.slider(1, 15, step=0.5, value=6, label="Expected count λ = Np", show_value=True)
    mo.hstack([log_n, lam], justify="start", gap=2)
    return lam, log_n


@app.cell(hide_code=True)
def _(C, lam, log_n, np, plt, stats):
    _n = max(int(10**log_n.value), int(lam.value) + 1)
    _k = np.arange(0, 35)
    _b, _p = stats.binom.pmf(_k, _n, lam.value / _n), stats.poisson.pmf(_k, lam.value)
    _fig, _ax = plt.subplots()
    _ax.bar(_k, _b, color=C["sky"], label=f"Binomial, N = {_n:,}")
    _ax.plot(_k, _p, "o-", color=C["orange"], ms=4, label="Poisson")
    _ax.set(xlabel="Read count for one gene", ylabel="Probability",
            title=f"Largest difference between the two: {np.abs(_b - _p).max():.4f}")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Biology adds variance: the negative binomial

    Two mice never have exactly the same expression level. Let the true level itself vary between replicates as a gamma
    distribution with mean $\mu$, then draw a Poisson count from it:

    $$\lambda\sim\text{Gamma}(\text{shape}=1/\alpha,\ \text{scale}=\alpha\mu),\qquad X\mid\lambda\sim\text{Poisson}(\lambda)$$

    Averaging over $\lambda$ gives the **negative binomial**. The law of total variance shows where its spread comes from:

    $$\operatorname{Var}(X)=\underbrace{\mathbb{E}[\operatorname{Var}(X\mid\lambda)]}_{\text{counting: }\mu}+\underbrace{\operatorname{Var}(\mathbb{E}[X\mid\lambda])}_{\text{biology: }\alpha\mu^2}=\mu+\alpha\mu^2$$

    The **dispersion** $\alpha$ is the squared coefficient of variation between replicates: $\alpha=0.04$ means about 20%
    biological variation. DESeq2, edgeR and most count-based tools rest on this formula.
    """)
    return


@app.cell
def _(mo):
    mu = mo.ui.slider(5, 200, step=5, value=50, label="Mean μ", show_value=True)
    alpha = mo.ui.slider(0.0, 0.6, step=0.02, value=0.1, label="Dispersion α", show_value=True)
    mo.hstack([mu, alpha], justify="start", gap=2)
    return alpha, mu


@app.cell
def _(C, alpha, mu, np, plt, stats):
    _rng = np.random.default_rng(0)
    _a = max(alpha.value, 1e-6)
    levels = _rng.gamma(1 / _a, _a * mu.value, 20_000)      # biology
    counts = _rng.poisson(levels)                           # counting

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    _top = int(np.quantile(counts, 0.998)) + 5
    _k = np.arange(_top)
    _a1.hist(counts, bins=np.arange(_top + 1) - 0.5, density=True, color=C["light"], label="Gamma then Poisson draws")
    _a1.plot(_k, stats.nbinom.pmf(_k, 1 / _a, 1 / (1 + _a * mu.value)), color=C["orange"], lw=2, label="Negative binomial")
    _a1.plot(_k, stats.poisson.pmf(_k, mu.value), color=C["blue"], lw=1.5, ls="--", label="Poisson")
    _a1.set(xlabel="Count", ylabel="Probability", title=f"Sample variance {counts.var():.0f}, theory {mu.value + alpha.value * mu.value**2:.0f}")
    _a1.legend()
    _m = np.logspace(0, 4, 100)
    _a2.loglog(_m, _m, "--", color=C["blue"], label="Poisson: μ")
    _a2.loglog(_m, _m + alpha.value * _m**2, color=C["orange"], label="NB: μ + αμ²")
    _a2.axvline(1 / _a if alpha.value else 1e4, color=C["grey"], lw=1, ls=":")
    _a2.set(xlabel="Mean count", ylabel="Variance", title="Right of the dotted line, biology dominates", xlim=(1, 1e4))
    _a2.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(mo.md(r"""
    **Why this matters for your budget.** Counting noise falls as you sequence deeper. Biological noise does not. Once
    $\mu > 1/\alpha$ (the dotted line), more reads barely help and more replicates help a lot.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _(ui):
    ui.quiz("A gene has mean 1,000 and dispersion 0.1. You double the sequencing depth. What happens to its coefficient of variation?",
            ["It halves", "It falls by about 30% (1/√2)", "It hardly changes", "It doubles"], 2,
            "CV² = 1/μ + α = 0.001 + 0.1. Doubling depth halves only the tiny first term.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Maximum likelihood: let the data choose the parameter

    You saw some counts. Which $\lambda$ explains them best? Write the probability of the data as a function of the
    parameter, the **likelihood**, and find its peak. For Poisson counts $x_1,\dots,x_n$:

    $$\ell(\lambda)=\sum_i\left(x_i\log\lambda-\lambda-\log x_i!\right),\qquad \frac{d\ell}{d\lambda}=\frac{\sum x_i}{\lambda}-n=0\ \Rightarrow\ \hat\lambda=\bar x$$

    The curvature at the peak gives the uncertainty: $\operatorname{SE}(\hat\lambda)=1/\sqrt{-\ell''(\hat\lambda)}=\sqrt{\hat\lambda/n}$.
    Edit the counts, then move your guess to climb the hill.
    """)
    return


@app.cell
def _(mo):
    observed = mo.ui.text("4, 7, 3, 6, 5", label="Observed counts")
    guess = mo.ui.slider(0.5, 20, step=0.25, value=12, label="Your guess for λ", show_value=True)
    mo.hstack([observed, guess], justify="start", gap=2)
    return guess, observed


@app.cell(hide_code=True)
def _(C, guess, mo, np, observed, plt, stats):
    try:
        _x = np.array([int(v) for v in observed.value.replace(";", ",").split(",") if v.strip()])
        _bad = len(_x) == 0 or _x.min() < 0 or _x.sum() == 0
    except ValueError:
        _bad = True
    mo.stop(_bad, mo.callout("Enter whole numbers separated by commas, with at least one above zero.", kind="warn"))
    _l = np.linspace(0.3, max(20, _x.max() * 1.5), 400)
    _ll = np.array([stats.poisson.logpmf(_x, v).sum() for v in _l])
    _g = stats.poisson.logpmf(_x, guess.value).sum()
    _hat = _x.mean()
    _se = np.sqrt(_hat / len(_x))
    _slope = _x.sum() / guess.value - len(_x)
    _fig, _ax = plt.subplots()
    _ax.plot(_l, _ll, color=C["blue"])
    _ax.axvspan(_hat - 1.96 * _se, _hat + 1.96 * _se, color=C["blue"], alpha=0.12, label="Approximate 95% interval")
    _ax.plot(guess.value, _g, "o", color=C["orange"], ms=9, label=f"Your guess, slope {_slope:+.1f}")
    _ax.plot(_hat, stats.poisson.logpmf(_x, _hat).sum(), "*", color=C["green"], ms=14, label=f"Maximum: mean = {_hat:.2f}")
    _ax.set(xlabel="λ", ylabel="Log-likelihood", ylim=(_ll.max() - 40, _ll.max() + 14))
    _ax.legend(loc="upper right")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Testing thousands of genes

    A **p-value** is the chance of data at least this extreme *if the null hypothesis is true*. So for genes with no change,
    p-values are uniform between 0 and 1, and 5% fall below 0.05 by definition. Test 10,000 unchanged genes and you
    get about 500 "discoveries".

    The **false discovery rate** (FDR) is the expected fraction of your discoveries that are false. The Benjamini-Hochberg
    procedure controls it at level $q$:

    1. Sort the $m$ p-values: $p_{(1)}\le\dots\le p_{(m)}$.
    2. Find the largest $i$ with $p_{(i)}\le \dfrac{i}{m}q$.
    3. Call the first $i$ genes significant.

    *Why it works:* at a cut-off $t$ you expect at most $mt$ false hits, and you observe $i$ hits. The estimated FDR is
    $mt/i$. Requiring $mt/i\le q$ gives step 2.
    """)
    return


@app.cell
def _(mo):
    bh = mo.ui.dictionary({
        "m": mo.ui.slider(200, 5000, step=100, value=2000, label="Genes tested", show_value=True),
        "frac": mo.ui.slider(0.0, 0.5, step=0.05, value=0.1, label="Fraction truly changed", show_value=True),
        "effect": mo.ui.slider(0.0, 5.0, step=0.25, value=3.0, label="Effect size (z units)", show_value=True),
        "q": mo.ui.slider(0.01, 0.3, step=0.01, value=0.1, label="FDR target q", show_value=True),
    })
    mo.hstack([mo.vstack([bh["m"], bh["frac"]]), mo.vstack([bh["effect"], bh["q"]])], justify="start", gap=3)
    return (bh,)


@app.cell
def _(bh, np, stats):
    _rng = np.random.default_rng(1)
    _v = bh.value
    truth = _rng.random(_v["m"]) < _v["frac"]
    z = _rng.normal(truth * _v["effect"], 1)
    p = 2 * stats.norm.sf(np.abs(z))

    # Benjamini-Hochberg, written out
    order = np.argsort(p)
    line = np.arange(1, len(p) + 1) / len(p) * _v["q"]
    below = np.flatnonzero(p[order] <= line)
    n_called = below.max() + 1 if len(below) else 0
    called = np.zeros(len(p), bool)
    called[order[:n_called]] = True
    return called, line, n_called, order, p, truth


@app.cell(hide_code=True)
def _(C, bh, called, line, mo, n_called, np, order, p, plt, truth):
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    _bins = np.linspace(0, 1, 21)
    _a1.hist([p[~truth], p[truth]], bins=_bins, stacked=True, color=[C["light"], C["orange"]], label=["Unchanged", "Truly changed"])
    _a1.set(xlabel="p-value", ylabel="Genes", title="A flat floor of nulls plus a spike of signal")
    _a1.legend()
    _show = max(30, int(n_called * 1.6))
    _i = np.arange(1, _show + 1)
    _a2.scatter(_i, p[order][:_show], s=10, c=np.where(truth[order][:_show], C["orange"], C["grey"]))
    _a2.plot(_i, line[:_show], color=C["blue"], label="i/m · q")
    if n_called:
        _a2.axvline(n_called, color=C["green"], ls="--", label=f"Last p below the line: i = {n_called}")
    _a2.set(xlabel="Rank i", ylabel="Sorted p-value", title="BH: last crossing decides")
    _a2.legend(loc="upper left")
    _naive = p < 0.05
    _fdr = lambda c: f"{(c & ~truth).sum() / c.sum():.1%}" if c.sum() else "none called"
    mo.vstack([_fig, mo.hstack([
        mo.stat(int(_naive.sum()), label="Called at p < 0.05", caption=f"actual false fraction {_fdr(_naive)}"),
        mo.stat(int(called.sum()), label=f"Called by BH at q = {bh.value['q']}", caption=f"actual false fraction {_fdr(called)}"),
        mo.stat(f"{(called & truth).sum() / max(1, truth.sum()):.0%}", label="Power", caption="true changes found by BH"),
    ], justify="start", gap=2)])
    return


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        mo.md("Set *Fraction truly changed* to 0. How many genes does each approach call?"),
        ui.quiz("At FDR 10% you call 200 genes. What do you know?",
                ["Each gene has a 10% chance of being false", "About 20 of the 200 are expected to be false, on average",
                 "20 specific genes are false", "90% of all true changes were found"], 1,
                "FDR describes the list on average. Genes near the cut-off are riskier than those at the top, and FDR says nothing about what was missed."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Bayes' rule: how variant callers think

    Combine what you believed before (the **prior**) with what the data say (the **likelihood**):

    $$P(\theta\mid\text{data})\propto P(\text{data}\mid\theta)\,P(\theta)$$

    For a proportion $\theta$ with a $\text{Beta}(a,b)$ prior and $k$ successes in $n$ reads, the answer is simply
    $\text{Beta}(a+k,\ b+n-k)$. The prior behaves like $a+b$ reads you saw in advance. This one formula reappears for
    allele fractions (03), methylation (12) and splicing (08).
    """)
    return


@app.cell
def _(mo):
    prior_ab = mo.ui.array([mo.ui.slider(0.5, 50, step=0.5, value=5, label="Prior a", show_value=True),
                            mo.ui.slider(0.5, 50, step=0.5, value=5, label="Prior b", show_value=True)])
    n_obs = mo.ui.slider(1, 200, value=10, label="Reads n", show_value=True)
    frac_obs = mo.ui.slider(0, 1, step=0.05, value=0.9, label="Observed fraction k/n", show_value=True)
    mo.hstack([mo.vstack([prior_ab[0], prior_ab[1]]), mo.vstack([n_obs, frac_obs])], justify="start", gap=3)
    return frac_obs, n_obs, prior_ab


@app.cell(hide_code=True)
def _(C, frac_obs, n_obs, np, plt, prior_ab, stats):
    _a, _b = prior_ab.value
    _k = round(frac_obs.value * n_obs.value)
    _t = np.linspace(0.002, 0.998, 500)
    _post = stats.beta(_a + _k, _b + n_obs.value - _k)
    _lik = stats.beta(_k + 1, n_obs.value - _k + 1).pdf(_t)
    _fig, _ax = plt.subplots()
    _ax.plot(_t, stats.beta(_a, _b).pdf(_t), color=C["grey"], ls="--", label="Prior")
    _ax.plot(_t, _lik, color=C["sky"], label=f"Likelihood (scaled): {_k} of {n_obs.value}")
    _ax.plot(_t, _post.pdf(_t), color=C["orange"], lw=2.5, label="Posterior")
    _lo, _hi = _post.ppf([0.025, 0.975])
    _ax.axvspan(_lo, _hi, color=C["orange"], alpha=0.1)
    _ax.set(xlabel="θ", ylabel="Density", title=f"Posterior mean {_post.mean():.2f}, 95% credible interval {_lo:.2f} to {_hi:.2f}")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("With prior Beta(5, 5) and 9 of 10 reads supporting a variant, the posterior mean is",
                ["0.90", "0.70", "0.50", "0.95"], 1, "(5 + 9) / (10 + 10) = 0.70. The prior acts like ten earlier reads split 5 and 5."),
        mo.accordion({"Exercises": mo.md(r"""
        1. In section 2, find the $\alpha$ at which replicates differ by 30% (CV). Check it in the formula $\sqrt\alpha$.
        2. In section 4, change `p < 0.05` in the stats cell to the Bonferroni cut-off `0.05 / len(p)`. What happens to power?
        3. Prove that the BH-adjusted p-value of rank $i$ is $\min_{j\ge i} \frac{m}{j}p_{(j)}$, then compare with `seqlab.ui.bh`.
        """)}),
    ])
    return


if __name__ == "__main__":
    app.run()
