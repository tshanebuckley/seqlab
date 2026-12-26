import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="52 Regularised regression")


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
    return C, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("52 · Ridge, lasso and the elastic net: what a sparse signature is worth", 55, [
        "see why least squares has no answer when there are more genes than samples, and what adding a penalty does about it",
        "read ridge's shrinkage straight off the singular values, and count its effective degrees of freedom",
        "write the lasso yourself by coordinate descent, from the soft-thresholding rule",
        "watch the lasso choose arbitrarily between two near-identical genes while ridge splits the weight",
        "measure how little of a 43-gene signature survives a bootstrap, and how poorly mRNA predicts protein",
    ], ["breast_tcga"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The previous notebook was about validating a classifier. This one is about the model itself, for the case that dominates omics: a continuous outcome, hundreds or thousands of correlated predictors, and not many samples.

    The task here is real and unglamorous: **predict each protein's abundance from the 200 mRNA measurements** in the same 150 tumours. Transcript and protein are made by the same cell from the same gene, so the relationship ought to be strong. The answer is a useful corrective.
    """)


@app.cell
def _():
    from seqlab.projects import p52

    mrna, protein, subtype = p52.load_layers()
    mrna_z, _, _ = p52.standardise(mrna.to_numpy(float))
    r2_table = p52.protein_r2()
    return mrna_z, p52, protein, r2_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Why a penalty is needed at all

    Least squares needs $(X^\top X)^{-1}$, and with 200 genes and 150 samples that matrix is singular: there are infinitely many coefficient vectors that fit the training data exactly. Ridge adds a constant to the diagonal, which makes the problem well posed again and, more usefully, says what to do with the directions the data barely measure.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Ridge, and what it does to each direction of the data", [
        (r"\hat{b} = \arg\min_b \lVert y - Xb \rVert^2 + \lambda \lVert b \rVert^2", "Penalise large coefficients. The penalty is a statement that small coefficients are more plausible, which is a claim about the world, not a trick."),
        (r"\hat{b} = (X^\top X + \lambda I)^{-1} X^\top y", "Differentiate and solve. The matrix is now invertible for any λ > 0, however few samples there are."),
        (r"X = U D V^\top, \qquad D = \operatorname{diag}(d_1 \ge d_2 \ge \dots)", "Take the singular value decomposition. The columns of V are the directions of the data, and dᵢ² is how much variance each carries."),
        (r"\hat{y} = \sum_i u_i \frac{d_i^2}{d_i^2 + \lambda} u_i^\top y", "The fit keeps each direction in proportion to that factor. A direction with large dᵢ passes through almost untouched; one with small dᵢ, which the data barely pin down, is shrunk towards zero."),
        (r"\mathrm{df}(\lambda) = \sum_i \frac{d_i^2}{d_i^2 + \lambda}", "Adding the factors gives the effective number of parameters: p at λ = 0, falling towards 0 as λ grows. This is the honest answer to how big the model is."),
    ], height=360)


@app.cell
def _(mo):
    lam_ui = mo.ui.slider(-2.0, 4.0, step=0.25, value=1.0, label="log10 of the ridge penalty", show_value=True)
    lam_ui
    return (lam_ui,)


@app.cell(hide_code=True)
def _(C, lam_ui, mo, mrna_z, np, p52, plt):
    _lam = 10 ** lam_ui.value
    _f, _df = p52.shrinkage(mrna_z, _lam)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    _d = np.linalg.svd(mrna_z, compute_uv=False)
    _ax[0].semilogy(_d, color=C["blue"], lw=2); _ax[0].set(xlabel="Direction", ylabel="Singular value", title="The data are far from isotropic")
    _ax[1].plot(_f, color=C["orange"], lw=2); _ax[1].set(xlabel="Direction", ylabel="Fraction kept", title=f"Shrinkage at lambda = {_lam:,.1f}", ylim=(-0.03, 1.03))
    mo.vstack([_fig, mo.md(f"At this penalty the fit uses **{_df:.1f} effective parameters** out of {mrna_z.shape[1]} genes, and keeps {(_f > 0.5).sum()} directions at more than half strength. "
        f"The largest singular value is {_d[0] / _d[-1]:,.0f} times the smallest, so without a penalty the fit would be dominated by directions the 150 samples hardly measure. "
        f"Note what the penalty does *not* do: every gene keeps a non-zero coefficient. Ridge shrinks, it does not select.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The lasso: the same idea with a different penalty

    Replacing the squared penalty with the absolute value changes the geometry. The constraint region $\sum|b_j| \le t$ has corners on the axes, and the first point where a growing ellipse of the residual sum of squares touches it is usually a corner, where some coefficients are exactly zero. That is where sparsity comes from.

    For a single coordinate the answer is in closed form, and the whole algorithm follows from it.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From one coordinate to the whole lasso", [
        (r"\min_b \tfrac12 (z - b)^2 + \lambda |b|", "One coefficient, with everything else held fixed. The absolute value has no derivative at zero, so the usual approach does not apply directly."),
        (r"0 \in (b - z) + \lambda\, \partial|b|, \qquad \partial|0| = [-1, 1]", "Use the subgradient. At zero the penalty's slope can be anything between −λ and λ, which lets zero be a genuine solution rather than a limit."),
        (r"\hat{b} = \operatorname{sign}(z)\,\max(|z| - \lambda,\, 0)", "Soft thresholding: anything smaller than λ is set exactly to zero, and everything else is pulled towards zero by λ. Ridge would have multiplied by 1/(1+λ) instead, which never reaches zero."),
        (r"r^{(j)} = y - Xb + x_j b_j, \qquad b_j \leftarrow \frac{S(x_j^\top r^{(j)}/n,\ \lambda)}{x_j^\top x_j / n}", "Now cycle over the coordinates. Each update is the one-dimensional answer applied to the partial residual, because the penalty is separable."),
        (r"\text{repeat until nothing moves}", "The objective is convex and decreases at every step, so this converges. Fifty lines of Python match a library to twelve decimal places."),
    ], height=380)


@app.cell
def _(p52, protein):
    example = "ER-alpha"
    target = protein[example].to_numpy(float); target = (target - target.mean()) / target.std()
    path_lams, path, path_genes = p52.lasso_path(example)
    return example, path, path_genes, path_lams


@app.cell(hide_code=True)
def _(C, example, mo, mrna_z, np, path, path_genes, path_lams, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for _j in range(path.shape[1]):
        if np.abs(path[:, _j]).max() > 0.02: _ax[0].semilogx(path_lams, path[:, _j], lw=1.2, color=C["grey"], alpha=0.6)
    for _j in np.argsort(-np.abs(path[0]))[:4]:
        _ax[0].semilogx(path_lams, path[:, _j], lw=2, label=path_genes[_j])
    _ax[0].axhline(0, color="k", lw=0.6)
    _ax[0].set(xlabel="lambda", ylabel="Coefficient", title=f"The lasso path for {example}"); _ax[0].legend(fontsize=7)
    _ax[1].semilogx(path_lams, (path != 0).sum(1), color=C["orange"], lw=2)
    _ax[1].set(xlabel="lambda", ylabel="Genes with a non-zero coefficient", title="Sparsity against the penalty")
    mo.vstack([_fig, mo.md(f"Every coefficient enters at its own value of lambda and grows from exactly zero, which is the picture usually shown to argue that the lasso performs selection. "
        f"At the smallest penalty here it keeps {(path[0] != 0).sum()} of {mrna_z.shape[1]} genes, at the largest {(path[-1] != 0).sum()}. "
        f"The question the picture does not answer is whether the genes it names would be the same genes on a different sample of 150 tumours.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Two genes that say the same thing

    Omics measurements are correlated by construction: genes in a pathway move together, probes overlap, and a protein's abundance tracks its own transcript and everything co-regulated with it. So the question above is not academic.

    Here is the cleanest version of it. Take the gene most correlated with the outcome, add a near-identical copy of it (the same values plus a little noise, which is openly a construction and not a measurement), and refit on 200 bootstrap resamples.
    """)


@app.cell
def _(np, p52):
    twins, twin_gene = p52.twin_demo()
    twin_only_one = float(((twins.lasso_a != 0) ^ (twins.lasso_b != 0)).mean())
    twin_share = (twins.lasso_a / (twins.lasso_a + twins.lasso_b)).replace([np.inf, -np.inf], np.nan).dropna()
    return twin_gene, twin_only_one, twin_share, twins


@app.cell(hide_code=True)
def _(C, mo, plt, twin_gene, twin_only_one, twin_share, twins):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    _ax[0].plot(twins.lasso_a, twins.lasso_b, "o", color=C["orange"], ms=4, alpha=0.6)
    _ax[0].set(xlabel=f"Coefficient on {twin_gene}", ylabel="Coefficient on its copy", title="Lasso: one or the other")
    _ax[1].plot(twins.ridge_a, twins.ridge_b, "o", color=C["blue"], ms=4, alpha=0.6)
    _ax[1].set(xlabel=f"Coefficient on {twin_gene}", ylabel="Coefficient on its copy", title="Ridge: both, split between them")
    for _a in _ax: _a.axhline(0, color="k", lw=0.5); _a.axvline(0, color="k", lw=0.5)
    mo.vstack([_fig, mo.md(f"The two columns correlate at **{twins.correlation.mean():.3f}**. Across {len(twins)} resamples the lasso keeps **exactly one of them {twin_only_one:.0%} of the time** and both only {((twins.lasso_a != 0) & (twins.lasso_b != 0)).mean():.0%}; "
        f"ridge keeps both in **{((twins.ridge_a != 0) & (twins.ridge_b != 0)).mean():.0%}**. The share of the lasso's weight landing on the original averages {twin_share.mean():.2f} with a standard deviation of {twin_share.std():.2f}, which is what a coin flip looks like.\n\n"
        f"This is not a flaw in the implementation, it is the geometry: at a corner of the constraint region only one of two interchangeable coordinates can be non-zero, and which one depends on noise. "
        f"The practical consequence is that a lasso signature naming {twin_gene} rather than its partner is reporting an accident of sampling as a biological finding. The **elastic net** exists for this reason: "
        f"adding a small squared penalty to the absolute one makes the objective strictly convex, so interchangeable genes share the weight instead of competing for it, at the cost of a less sparse answer.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. How much of a real signature survives a resample?

    The constructed twins make the mechanism visible. The same question can be asked of the real data without any construction: fit the lasso at the penalty cross-validation chooses, then refit on bootstrap resamples and count how often each gene is kept.
    """)


@app.cell
def _(example, p52):
    freq, chosen_alpha, kept = p52.bootstrap_selection(example)
    stable = freq[freq.frequency > 0.8]
    return chosen_alpha, freq, kept, stable


@app.cell(hide_code=True)
def _(C, chosen_alpha, example, freq, kept, mo, plt, stable):
    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    _ax.hist(freq.frequency[freq.frequency > 0], bins=20, color=C["blue"], alpha=0.85)
    _ax.set(xlabel="Share of bootstrap resamples in which the gene is kept", ylabel="Genes", title=f"A {kept}-gene signature for {example}")
    mo.vstack([_fig, mo.md(f"Cross-validation chose a penalty of {chosen_alpha:.3f}, at which the lasso keeps **{kept} of {len(freq)} genes** on the full data. On resamples of the same tumours:\n\n"
        f"- **{int((freq.frequency > 0.8).sum())} genes** appear in more than 80% of resamples: {', '.join(stable.gene.head(6))}.\n"
        f"- **{int((freq.frequency > 0.5).sum())} genes** appear in more than half.\n"
        f"- **{int((freq.frequency > 0).sum())} of {len(freq)} genes** appear in at least one.\n\n"
        f"So the published list of {kept} would mostly be a different list of {kept} if the study had enrolled different patients. Keeping only the genes that survive most resamples, which is the idea behind **stability selection**, "
        f"gives a much shorter list that can actually be repeated. It is worth noticing that this says nothing against the model's predictions: the same 43 genes predict well, they are simply not a unique explanation.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The result that matters: mRNA does not predict protein

    All of the above is machinery. Here is the biology it was built for, across all 142 proteins, each predicted from all 200 transcripts and scored by cross-validated $R^2$.
    """)


@app.cell
def _(r2_table):
    best = r2_table.sort_values("ridge", ascending=False).head(8)
    return (best,)


@app.cell(hide_code=True)
def _(C, best, mo, plt, r2_table):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax[0].hist(r2_table.ridge, bins=28, color=C["blue"], alpha=0.85)
    _ax[0].axvline(0, color="k", ls="--", lw=1)
    _ax[0].set(xlabel="Cross-validated R² (ridge)", ylabel="Proteins", title=f"{len(r2_table)} proteins from 200 transcripts")
    _ax[1].plot(r2_table.lasso, r2_table.ridge, "o", color=C["grey"], ms=4, alpha=0.7)
    _lims = (-0.6, 0.85); _ax[1].plot(_lims, _lims, "k--", lw=0.8)
    _ax[1].set(xlim=_lims, ylim=_lims, xlabel="Lasso R²", ylabel="Ridge R²", title="Ridge is usually a little better here")
    mo.vstack([_fig, mo.ui.table(best.round(3), selection=None),
        mo.md(f"**The median protein has a cross-validated R² of {r2_table.ridge.median():.3f}.** {(r2_table.ridge < 0).mean():.0%} of proteins are predicted *worse than by their own mean*, which is what a negative R² means and is the correct answer when there is nothing to find. "
              f"Only {int((r2_table.ridge > 0.3).sum())} of {len(r2_table)} proteins reach 0.3.\n\n"
              f"The exceptions are instructive: the best predicted are {', '.join(best.protein.head(3))}, the hormone receptors and their transcription factors, whose abundance is largely set by transcription and which differ sharply between the subtypes in this cohort. "
              f"For most proteins, transcript abundance explains little, because translation rate, protein degradation and antibody behaviour all intervene. A multi-omics analysis that treats mRNA as a stand-in for protein is assuming the top of this distribution and getting the middle.\n\n"
              f"Ridge beats the lasso for {(r2_table.ridge >= r2_table[['lasso', 'enet']].max(axis=1)).mean():.0%} of proteins, with median R² {r2_table.ridge.median():.3f} against {r2_table.lasso.median():.3f} and {r2_table.enet.median():.3f} for the elastic net. "
              f"That ordering is not universal, but it is the usual one when the signal is spread thinly over many correlated features rather than concentrated in a few: sparsity is an assumption about the biology, and here it is the wrong one.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Choosing between them

    - **Ridge** when you expect many small contributions, which is the default situation in expression data. It cannot select, and its coefficients are not individually interpretable, but it predicts well and is stable.
    - **The lasso** when you need a short list and can defend sparsity as a claim about the biology. Treat the list as one of many that would have done as well, and report stability, not just the coefficients.
    - **The elastic net** when both apply: correlated features that must be grouped, with some sparsity. Its second parameter costs another layer of cross-validation.
    - **Always standardise first**, or the penalty falls unequally on features measured in different units.
    - **Report the baseline.** A positive R² is not the same as a useful model; the mean is free.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A lasso fitted to 200 genes keeps 43 of them. Refitting on bootstrap resamples, 166 different genes appear in at least one fit and only 6 in more than 80%. What follows?",
                ["The lasso is poorly implemented or the penalty is wrong",
                 "The 43-gene list is largely interchangeable with other lists that fit as well, so it should be reported with its stability rather than as the signature",
                 "The model does not predict well and should be discarded",
                 "Bootstrapping is inappropriate for feature selection"],
                1, "Prediction and selection are different claims. These 43 genes predict ER-alpha at an R² of 0.72; what the bootstrap shows is that the particular 43 are not identifiable from 150 samples."),
        ui.quiz("Two genes correlate at 0.99 and both are associated with the outcome. What do ridge and the lasso do with them?",
                ["Both methods split the coefficient evenly between them",
                 "Ridge splits the weight between them; the lasso tends to keep one and zero the other, and which one depends on the sample",
                 "Both methods drop one of them to avoid collinearity",
                 "Ridge drops one and the lasso keeps both"],
                1, "The squared penalty is minimised by sharing weight between identical predictors, while the absolute penalty is indifferent between sharing and concentrating, so noise decides. Here the lasso kept exactly one in two thirds of resamples."),
        ui.quiz("A cross-validated R² of −0.15 is reported for predicting a protein from mRNA. What does it mean?",
                ["The correlation is negative",
                 "The model predicts held-out samples worse than always answering with their mean, so it has found nothing",
                 "The calculation is wrong, since R² cannot be negative",
                 "The model explains 15% of the variance in the wrong direction"],
                1, "R² is only bounded below by zero in-sample. Out of sample a model can be arbitrarily worse than the mean, and 36% of the proteins here are."),
        mo.md("## Limits"), ui.limitations("52"),
        mo.accordion({"Exercises": mo.md("""
    1. **Effective degrees of freedom in practice.** For the ER-alpha model, plot cross-validated R² against the effective degrees of freedom instead of against lambda. Where is the optimum, and how does it compare with the number of genes the lasso keeps at its own optimum?
    2. **Elastic net on the twins.** Repeat the twin experiment with an elastic net at a few values of the mixing parameter. At what point do both copies reliably survive, and what does it cost in sparsity?
    3. **Stability selection properly.** Implement the version that resamples half the data many times and keeps features above a frequency threshold. Compare the cross-validated R² of a model built on the stable genes alone with the full lasso.
    4. **The other direction.** Predict each transcript from the 142 proteins. Is the relationship as asymmetric as the biology would suggest?
    5. **A fair comparison with the previous notebook.** The subtypes are partly defined by these very proteins. Rerun the protein-from-mRNA analysis within a single subtype and see how much of the predictable variance was between-subtype rather than within.
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form52, view52 = panel.editor("P52")
    view52
    return form52, panel


@app.cell
def _(form52, panel):
    panel.result("P52", form52)


if __name__ == "__main__":
    app.run()
