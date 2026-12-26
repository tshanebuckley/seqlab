import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="51 Learning and leakage")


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
    ui.header("51 · Machine learning on omics data: what a reported accuracy is worth", 55, [
        "see why an in-sample fit says nothing when there are more features than samples",
        "compute the AUC from its definition as a rank sum",
        "measure the selection leak: cross-validation around feature selection, instead of inside it, scores pure noise at 0.72",
        "measure the tuning leak as well, and find it eight times smaller",
        "read a learning curve, and judge a held-out result against the right baseline",
    ], ["breast_tcga"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Every notebook so far has tested hypotheses: is this gene different between groups, does this variant associate with this trait. Prediction is a different question. It asks whether a rule built on some samples works on samples it has never seen, and the only honest answer comes from samples it has never seen.

    Omics data break the usual intuitions about this, because there are far more measurements than samples. The TCGA breast cohort distributed with mixOmics is typical and small enough to work with: **150 training samples**, each with 200 mRNA, 184 miRNA and 142 protein measurements, and **70 held-out samples** with the first two layers. The label is the molecular subtype.
    """)


@app.cell
def _(pd):
    from seqlab.projects import p51

    train_x, train_y, test_x, test_y = p51.load_breast(("mrna", "mirna", "protein"))
    paired_x, _, paired_test_x, _ = p51.load_breast(("mrna", "mirna"))
    subtypes = pd.Series(train_y).value_counts()
    return p51, paired_test_x, paired_x, subtypes, test_y, train_x, train_y


@app.cell(hide_code=True)
def _(mo, paired_test_x, subtypes, test_y, train_x):
    mo.vstack([mo.hstack([mo.stat(f"{train_x.shape[0]}", label="training samples"), mo.stat(f"{train_x.shape[1]}", label="measurements each"),
                          mo.stat(f"{len(test_y)}", label="held-out samples"), mo.stat(f"{len(subtypes)}", label="subtypes")], justify="start", gap=2),
        mo.md(f"The subtypes are **{', '.join(f'{k} ({v})' for k, v in subtypes.items())}**. The commonest alone accounts for {subtypes.max() / subtypes.sum():.0%} of the training set, which is the number any reported accuracy has to beat.\n\n"
              f"Note the layers: the training set has {train_x.shape[1]} measurements and the held-out set {paired_test_x.shape[1]}, because the proteins were not measured in the held-out samples. "
              f"A model trained on all three layers cannot be applied to them at all. This is the most common practical reason a published classifier cannot be run on new data, and it is worth checking before any modelling: what will the model be given at the time it has to predict?")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. With more features than samples, fitting is free

    Take the labels and shuffle them, so that no relationship with the measurements can remain. Then fit a logistic regression without regularisation and look at how well it classifies the samples it was fitted on.
    """)


@app.cell
def _(np, train_x, train_y):
    shuffled = np.random.default_rng(0).permutation((train_y == "Basal").astype(int))
    real_label = (train_y == "Basal").astype(int)
    from sklearn.linear_model import LogisticRegression

    in_sample = {name: float(LogisticRegression(alpha=1e-6, max_iter=5000).fit(train_x.to_numpy(float), lab).score(train_x.to_numpy(float), lab))
                 for name, lab in (("the real labels", real_label), ("shuffled labels", shuffled))}
    return (in_sample,)


@app.cell(hide_code=True)
def _(in_sample, mo, ui):
    mo.vstack([mo.md("".join(f"- In-sample accuracy on **{k}**: **{v:.3f}**\n" for k, v in in_sample.items())),
        ui.derivation("Why this had to happen", [
            (r"p = 526 \ \text{features}, \quad n = 150 \ \text{samples}", "There are more directions to move in than there are points to fit."),
            (r"\exists\, w:\ y_i (w^\top x_i) > 0 \ \ \forall i \quad \text{whenever}\ p \ge n", "For points in general position, a separating hyperplane exists as soon as the dimension reaches the sample size. The labels need not mean anything."),
            (r"\text{in-sample error} = 0 \ \Rightarrow\ \text{nothing}", "So a perfect fit on the training samples carries no information at all here. It is a property of the shape of the data, not of the biology."),
            (r"\text{report } \hat{e} = \frac{1}{K}\sum_{k} \text{error on fold } k \ \text{ with the model refitted without fold } k", "Only an estimate on samples the model has never seen says anything, which is what the rest of this notebook is about."),
        ], height=320)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The AUC, from its definition

    Most omics classifiers are reported as an area under the ROC curve, and it is worth knowing what the number is before trusting it. The AUC is exactly the probability that a randomly chosen positive sample scores higher than a randomly chosen negative one, with ties counting a half. That makes it a rank statistic: it does not care about the scores themselves, only their order, so it is unchanged by any monotone rescaling of the model's output.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The area under the curve is a rank sum", [
        (r"\mathrm{AUC} = \Pr(s_i > s_j) + \tfrac12 \Pr(s_i = s_j), \quad i \in \text{positives},\ j \in \text{negatives}", "The definition: how often the model puts a positive above a negative."),
        (r"= \frac{1}{n_1 n_0} \sum_{i \in P} \sum_{j \in N} \left[ \mathbb{1}(s_i > s_j) + \tfrac12 \mathbb{1}(s_i = s_j) \right]", "Count every positive-negative pair. There are n₁n₀ of them."),
        (r"R = \sum_{i \in P} \mathrm{rank}(s_i), \quad \text{ties sharing the average rank}", "Rank all the scores together, lowest first, and add up the ranks of the positives."),
        (r"\mathrm{AUC} = \frac{R - n_1(n_1+1)/2}{n_1 n_0}", "A positive's rank counts the negatives below it plus the positives below it; subtracting the latter leaves the pair count. This is the Mann-Whitney U statistic divided by the number of pairs."),
        (r"\mathrm{se} \approx \sqrt{\frac{\mathrm{AUC}(1-\mathrm{AUC})}{\min(n_1, n_0)}} \ \ \text{(rough)}", "With 30 positives, an AUC near 0.9 carries a standard error of roughly 0.05. Two classifiers differing by 0.02 are not distinguishable at this sample size."),
    ], height=360)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The leak that matters: selecting features outside the fold

    Nobody fits 526 features. The standard recipe picks the most informative ones first. Where that pick happens decides whether the estimate means anything.

    **Outside:** rank all features by their t statistic on all 150 samples, keep the best 20, then cross-validate a classifier on those 20. The held-out fold in each round helped choose the features, so it is not held out.

    **Inside:** do the ranking separately within each fold's training samples, so that each held-out fold is untouched.

    With real labels both give nearly the same answer, which is why the mistake survives. Shuffle the labels and the difference appears.
    """)


@app.cell
def _(p51):
    leak = p51.permutation_leak()
    k_table = p51.k_sweep()
    return k_table, leak


@app.cell(hide_code=True)
def _(C, k_table, leak, mo, np, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax[0].hist(leak.outside, bins=np.linspace(0.3, 0.9, 25), color=C["orange"], alpha=0.85, label="selection outside the folds")
    _ax[0].hist(leak.inside, bins=np.linspace(0.3, 0.9, 25), color=C["blue"], alpha=0.85, label="selection inside the folds")
    _ax[0].axvline(0.5, color="k", ls="--", lw=1)
    _ax[0].set(xlabel="Cross-validated AUC on shuffled labels", ylabel=f"Permutations (of {len(leak)})", title="The same data, the same classifier, no signal"); _ax[0].legend(fontsize=8)
    _ax[1].plot(k_table.k, k_table.outside, "o-", color=C["orange"], lw=2, label="outside the folds")
    _ax[1].plot(k_table.k, k_table.inside, "o-", color=C["blue"], lw=2, label="inside the folds")
    _ax[1].axhline(0.5, color="k", ls="--", lw=1); _ax[1].set_xscale("log")
    _ax[1].set(xlabel="Features kept", ylabel="AUC on shuffled labels", title="How many features you pick changes the damage", xticks=k_table.k, xticklabels=[str(k) for k in k_table.k]); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"Over {len(leak)} shuffles, selecting outside the folds gives a mean AUC of **{leak.outside.mean():.3f}** (from {leak.outside.min():.3f} to {leak.outside.max():.3f}); selecting inside gives **{leak.inside.mean():.3f}** ({leak.inside.min():.3f} to {leak.inside.max():.3f}), which straddles chance as it should. "
        f"**The leak is worth about {leak.outside.mean() - leak.inside.mean():.2f} of AUC on data with no signal whatsoever.** A paper reporting {leak.outside.mean():.2f} has reported nothing.\n\n"
        f"The right panel is the part that surprises people. The damage peaks at **{int(k_table.loc[k_table.outside.idxmax(), 'k'])} features** ({k_table.outside.max():.3f}) and falls away again by {int(k_table.k.max())} features ({k_table.outside.iloc[-1]:.3f}). "
        f"Keeping only a handful hands the classifier exactly the features that happened to match the shuffled labels, and nothing to dilute them; keeping a hundred buries them among features that match nothing. "
        f"So the recipe most often described as careful, a tight panel of a few best markers, leaks the most. On the real labels the same pipeline scores {k_table.real.max():.3f}, which is why nobody notices.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The other leak, which is smaller than its reputation

    The second well-known mistake is choosing the model's settings by the same cross-validation that reports the score. Tune the regularisation strength over eight values, keep the best score, report it. The remedy is a nested loop: choose alpha inside the training part of each outer fold, and let the outer fold judge the whole procedure.

    How much does this one cost? Shuffle the labels again, keep feature selection correctly inside the folds, and compare.
    """)


@app.cell
def _(p51):
    tuning = p51.tuning_leak()
    return (tuning,)


@app.cell(hide_code=True)
def _(C, leak, mo, plt, train_x, tuning):
    _fig, _ax = plt.subplots(figsize=(6.6, 3.5))
    _ax.plot(tuning.permutation, tuning.flat, "o-", color=C["orange"], lw=1.8, label="best of eight alpha values, same CV")
    _ax.plot(tuning.permutation, tuning.nested, "o-", color=C["blue"], lw=1.8, label="nested estimate")
    _ax.axhline(0.5, color="k", ls="--", lw=1)
    _ax.set(xlabel="Shuffle", ylabel="AUC on shuffled labels", title="The tuning leak", ylim=(0.35, 0.85)); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"Mean **{tuning.flat.mean():.3f}** against **{tuning.nested.mean():.3f}**: a leak of about **{tuning.flat.mean() - tuning.nested.mean():.2f}**, against **{leak.outside.mean() - leak.inside.mean():.2f}** for the selection leak, roughly **{(leak.outside.mean() - leak.inside.mean()) / max(tuning.flat.mean() - tuning.nested.mean(), 1e-9):.0f} times smaller**.\n\n"
        f"That is worth knowing in both directions. Nested cross-validation is often presented as the thing that makes an analysis respectable, but with a small grid and the selection already handled it buys little; "
        f"picking the best of eight settings is simply not many chances to get lucky, while picking 20 features out of {train_x.shape[1]} is a great many. Spend the effort where the leak is.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How much does more data buy?

    Subsample the cohort, keeping the class proportions, and recompute an honest cross-validated AUC at each size.
    """)


@app.cell
def _(p51):
    curve = p51.learning_curve("Her2")
    return (curve,)


@app.cell(hide_code=True)
def _(C, curve, mo, plt):
    _fig, _ax = plt.subplots(figsize=(6.6, 3.5))
    _ax.errorbar(curve.n, curve.auc, yerr=curve.spread, fmt="o-", color=C["blue"], lw=2, capsize=4)
    _ax.set(xlabel="Training samples", ylabel="Cross-validated AUC", title="Her2 against the rest", ylim=(0.75, 1.0))
    mo.vstack([_fig, mo.md(f"From {int(curve.n.iloc[0])} samples to {int(curve.n.iloc[-1])}, the AUC moves from {curve.auc.iloc[0]:.3f} to {curve.auc.iloc[-1]:.3f}: most of what this cohort can give has arrived by {int(curve.n.iloc[1])} samples. "
        f"The spread across subsamples tells the more useful story: it falls from {curve.spread.iloc[0]:.3f} to {curve.spread.iloc[-1]:.3f}. At the smallest size, two studies running the same analysis on different halves of the cohort would report AUCs differing by about {2 * curve.spread.iloc[0]:.1f}, "
        f"which is larger than most of the differences that published comparisons of methods argue about.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The held-out samples

    Everything above used cross-validation inside the training cohort. The 70 held-out samples are the real test, and they can only be given the two layers they actually have.
    """)


@app.cell
def _(p51, paired_test_x, paired_x, test_y, train_y):
    from sklearn.linear_model import LogisticRegression as _LR

    held_features = p51.top_k(paired_x.to_numpy(float), (train_y == "Her2").astype(int), 20)
    held_model = _LR(alpha=1.0, max_iter=5000).fit(paired_x.to_numpy(float)[:, held_features], (train_y == "Her2").astype(int))
    held_auc = p51.auc((test_y == "Her2").astype(int), held_model.predict_proba(paired_test_x.to_numpy(float)[:, held_features])[:, 1])
    three_class = _LR(alpha=1.0, max_iter=5000).fit(paired_x.to_numpy(float), train_y)
    three_pred = three_class.predict(paired_test_x.to_numpy(float))
    return held_auc, three_pred


@app.cell(hide_code=True)
def _(held_auc, mo, p51, paired_x, pd, test_y, three_pred, train_y):
    _cm = pd.crosstab(pd.Series(test_y, name="true"), pd.Series(three_pred, name="predicted"))
    mo.vstack([mo.ui.table(_cm.reset_index(), selection=None),
        mo.md(f"Her2 against the rest on the held-out samples: **AUC {held_auc:.3f}**, against {p51.cv_auc(paired_x.to_numpy(float), (train_y == 'Her2').astype(int)):.3f} from cross-validation in the training cohort. Close, as it should be when the cross-validation was done properly.\n\n"
              f"All three subtypes at once: **{(three_pred == test_y).mean():.3f} accuracy**, **{p51.balanced_accuracy(test_y, three_pred):.3f} balanced accuracy**, against a baseline of {max(pd.Series(test_y).value_counts(normalize=True)):.3f} for always answering with the commonest subtype. "
              f"The two accuracy figures agree here because the classes are only mildly unbalanced; with a 95:5 split they would not, and only the balanced figure would be worth reading.\n\n"
              f"Note what this result is not. These subtypes were originally *defined* from expression data, so predicting them from expression is close to circular, and 0.94 here says nothing about predicting an outcome that was measured independently, such as whether a patient responded to treatment. "
              f"The easiest benchmark to beat is one whose labels came from the same measurements.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. A checklist

    Before believing a number, including your own:

    - **What is the baseline?** The commonest class, and the simplest model worth beating.
    - **Where did the features come from?** Every choice made with the labels in view belongs inside the resampling loop: selection, scaling fitted on all samples, normalisation, imputation, batch correction.
    - **How many samples, how many positives?** An AUC from 20 positives has a standard error near 0.1.
    - **Are the samples independent?** Technical replicates, multiple samples from one patient, or sister cell lines in different folds are a leak that no amount of cross-validation detects.
    - **Were the labels derived from the same measurements?** Then the task may be partly circular.
    - **Is the input available at prediction time?** A model using a layer the new samples do not have cannot be used, however good its reported score.
    - **Does the shuffled-label control come out at chance?** It is a cheap sanity check and it catches almost every leak above.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A study ranks 20,000 genes by their association with outcome, keeps the top 50, and then reports a 10-fold cross-validated AUC of 0.78. What is wrong?",
                ["Ten folds are too few for 20,000 genes",
                 "The ranking used every sample, including those in each held-out fold, so the folds are not held out and the 0.78 is inflated",
                 "AUC is the wrong metric for gene expression data",
                 "Nothing, as long as the classifier itself was fitted within each fold"],
                1, "In this notebook the same recipe scored 0.72 on shuffled labels, where the truth is 0.5. The classifier being refitted per fold does not help: the feature list already carries information about every sample."),
        ui.quiz("A classifier separates 150 samples perfectly using 526 measurements. What does that tell you?",
                ["That the signal is very strong",
                 "Essentially nothing: with more features than samples a separating boundary exists for almost any labels, shuffled ones included",
                 "That the model is overfitted and should be regularised, but the fit is still evidence",
                 "That the sample size is adequate"],
                1, "Shuffled labels were also separated perfectly here. A perfect in-sample fit in this regime is a statement about the dimensions of the matrix."),
        ui.quiz("Two pipelines are compared on 60 samples, 30 of them positive: AUC 0.84 against 0.81. What can be concluded?",
                ["The first pipeline is better",
                 "Little: the standard error of each AUC is roughly 0.07 at this size, so a gap of 0.03 is well inside the noise",
                 "The difference is small but real because both used cross-validation",
                 "The comparison needs a formal test, which would show the difference is significant"],
                1, "The rough standard error is sqrt(AUC(1-AUC)/min(n1,n0)). Comparing on the same samples helps a little, but not enough to separate 0.84 from 0.81 with 30 positives."),
        mo.md("## Limits"), ui.limitations("51"),
        mo.accordion({"Exercises": mo.md("""
    1. **The scaling leak.** Standardise every feature using the mean and standard deviation of all 150 samples before cross-validating, and compare with standardising inside each fold. How much does this leak cost on shuffled labels, and why is it so much smaller than the selection leak?
    2. **Dependent samples.** Duplicate each training sample with a little added noise, to imitate technical replicates, and cross-validate without keeping the pairs together. How high does the AUC on shuffled labels go?
    3. **The honest panel.** Using selection inside the folds, find the smallest number of features that keeps the Her2 AUC within 0.02 of the full model, and check how much the chosen feature list changes between folds.
    4. **A harder label.** Build a label that is not derived from expression, for example by splitting the samples on a protein measurement, and repeat the whole analysis. Does the held-out performance resemble the subtype result?
    5. **Permutation as a test.** Use the shuffled-label distribution from `p51.permutation_leak` as a null distribution for the real AUC and compute a permutation p-value. What does the leaking pipeline's null distribution do to that p-value?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form51, view51 = panel.editor("P51")
    view51
    return form51, panel


@app.cell
def _(form51, panel):
    panel.result("P51", form51)


if __name__ == "__main__":
    app.run()
