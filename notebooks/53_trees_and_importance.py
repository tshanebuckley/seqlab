import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="53 Trees and importance")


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
    ui.header("53 · Trees, forests and what a feature importance is worth", 55, [
        "write the impurity and the split rule a decision tree uses, and see it learn an interaction a linear model cannot",
        "understand bagging, the out-of-bag third, and boosting as stagewise fitting",
        "watch one forest score 0.72, 0.57 and 0.49 on the same data under three validation schemes",
        "compare impurity importance with permutation importance, with a column of pure noise as a control",
        "see how much of a top-ten species list survives a change of fold",
    ], ["hmp2_taxonomy", "hmp2_metadata"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Expression data are mostly additive, which is why the penalised linear models of the previous notebook do well on them. Other omics data are not: in a microbiome, what matters is often a threshold (is this organism present at all) or a combination (this one high *and* that one low), and the measurements are compositional, so they are not even on a scale a linear model likes.

    Tree ensembles handle all of that without being told, which is why they dominate microbiome and metagenomic classification. They also come with a feature importance that gets quoted in abstracts, and that is where this notebook ends up.

    The data are the HMP2 inflammatory bowel disease cohort: **1,158 stool samples from 92 people**, 87 species each, labelled Crohn's disease or not. Note the first number against the second.
    """)


@app.cell
def _(pd):
    from seqlab.projects import p53

    abundance, label, subject, site, species = p53.load_microbiome()
    per_person = pd.Series(subject).value_counts()
    return abundance, label, p53, per_person, site


@app.cell(hide_code=True)
def _(abundance, label, mo, per_person, site):
    mo.vstack([mo.hstack([mo.stat(f"{len(label):,}", label="samples"), mo.stat(f"{len(per_person)}", label="people"),
                          mo.stat(f"{abundance.shape[1]}", label="species"), mo.stat(f"{label.mean():.0%}", label="Crohn's disease"),
                          mo.stat(f"{len(set(site))}", label="clinical centres")], justify="start", gap=2),
        mo.md(f"Each person gave a median of **{per_person.median():.0f} samples** (up to {per_person.max()}), collected over a year. "
              f"So the 1,158 rows are not 1,158 independent observations, and a classifier that learns to recognise *people* will look as though it recognises *disease*. Hold that thought until section 4.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What a tree actually does

    A tree asks one question at a time: is this species above or below some abundance? It chooses the question by trying every threshold and keeping the one that makes the two sides as pure as it can.

    Purity is measured by the **Gini impurity**, $1 - \sum_k p_k^2$, which is the probability that two samples drawn at random from a node have different labels. A perfectly mixed two-class node scores 0.5, a pure one scores 0.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Choosing a split", [
        (r"G(S) = 1 - \sum_k p_k^2", "The impurity of a set. For two classes it is 2p(1−p), largest at an even mix."),
        (r"G(S \mid t) = \frac{n_L}{n} G(S_L) + \frac{n_R}{n} G(S_R)", "Split at threshold t and take the weighted impurity of the two sides, so a split that isolates three samples counts for little."),
        (r"\Delta(t) = G(S) - G(S \mid t)", "The decrease. The tree takes the t, over every feature and every midpoint between observed values, that makes this largest."),
        (r"\Delta \ge 0 \quad \text{always}", "Splitting never increases the weighted impurity, because G is concave. So a tree grown without limit reaches zero impurity on its training data, which is one more way of fitting noise perfectly."),
        (r"\text{stop at a depth, a minimum leaf size, or a minimum } \Delta", "All the regularisation a single tree has. Depth is the one that controls what kind of structure it can represent at all."),
    ], height=350)


@app.cell
def _(mo):
    depth_ui = mo.ui.slider(1, 5, step=1, value=1, label="Tree depth", show_value=True)
    depth_ui
    return (depth_ui,)


@app.cell(hide_code=True)
def _(C, depth_ui, mo, np, p53, plt):
    _X, _y = p53._toy(0, 400, 2)
    _tree = p53.tree_fit(_X, _y, max_depth=depth_ui.value)
    _g = np.linspace(-3, 3, 160); _gx, _gy = np.meshgrid(_g, _g)
    _pred = p53.tree_predict(_tree, np.column_stack([_gx.ravel(), _gy.ravel()])).reshape(_gx.shape)
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.9))
    _ax[0].contourf(_gx, _gy, _pred, levels=np.linspace(0, 1, 11), cmap="coolwarm", alpha=0.6)
    _ax[0].scatter(_X[:, 0], _X[:, 1], c=np.where(_y == 1, C["orange"], C["blue"]), s=9, alpha=0.8)
    _ax[0].set(xlabel="Feature 1", ylabel="Feature 2", title=f"Depth {depth_ui.value}: training accuracy {((p53.tree_predict(_tree, _X) > 0.5).astype(int) == _y).mean():.2f}")
    _acc = [((p53.tree_predict(p53.tree_fit(_X, _y, max_depth=d), _X) > 0.5).astype(int) == _y).mean() for d in range(1, 6)]
    _ax[1].plot(range(1, 6), _acc, "o-", color=C["orange"], lw=2); _ax[1].axhline(0.5, color="k", ls="--", lw=0.8)
    _ax[1].set(xlabel="Depth", ylabel="Training accuracy", title="One split is not enough", ylim=(0.45, 1.03))
    mo.vstack([_fig, mo.md(f"The labels here are an exclusive-or of two features: class 1 when exactly one of them is high. **No linear model can represent this at all**, and neither can a tree of depth 1, which manages {_acc[0]:.2f}. "
        f"Depth 2 reaches {_acc[1]:.2f}, because two nested questions make the combination expressible. That is what a tree buys you, and why no amount of regularised regression finds this pattern.\n\n"
        f"The cost is on the right of the same plot: by depth {len(_acc)} the training accuracy is {_acc[-1]:.2f} and the tree is memorising. A single tree is also unstable, in that moving a few samples changes the first split and so every split below it.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. From one tree to a forest

    Bagging fixes the instability by averaging. Draw a bootstrap sample, grow a tree, repeat, and average the predictions. Because each tree sees a different resample the errors are partly independent, and averaging cancels them.

    Two details matter in practice. First, each bootstrap sample leaves out a predictable share of the data, which is free validation: the probability a given sample is missed by a draw of size $n$ is $(1 - 1/n)^n \to e^{-1} \approx 0.368$, so about **a third** of the samples are out of the bag for every tree. Second, a random forest also restricts each split to a random subset of the features, which stops every tree from opening with the same strongest species and makes the trees less alike, which is exactly what averaging needs.

    **Boosting** takes the opposite route: instead of averaging many independent trees, it adds small trees one at a time, each fitted to what the running total still gets wrong.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Boosting as stagewise fitting", [
        (r"F_0(x) = \text{a constant}, \qquad F_m(x) = F_{m-1}(x) + \nu\, h_m(x)", "Build the prediction as a sum of small trees, each scaled by a learning rate ν well below 1."),
        (r"h_m = \arg\min_h \sum_i L\big(y_i,\ F_{m-1}(x_i) + h(x_i)\big)", "Each new tree should reduce the loss given everything added so far. Solving this directly is hard for a general loss."),
        (r"g_i = \left.\frac{\partial L(y_i, F)}{\partial F}\right|_{F = F_{m-1}(x_i)}", "So take the gradient of the loss at the current prediction, sample by sample. For squared error this is just the residual."),
        (r"h_m \approx \arg\min_h \sum_i (-g_i - h(x_i))^2", "Fit the next tree to the negative gradients by least squares: gradient descent, but in the space of functions rather than parameters."),
        (r"\text{small } \nu,\ \text{many trees, shallow } h_m", "Shrinking each step is what keeps the sum from chasing noise. The trees are often depth 3 or less, because the sum, not the tree, carries the complexity."),
    ], height=360)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Three ways to be wrong about the same forest

    Now the data's structure matters. There are three defensible ways to split 1,158 samples from 92 people at 5 centres, and they do not give the same answer.

    1. **Random folds.** Shuffle the samples and split them five ways.
    2. **Each person in one fold.** Every sample from one person goes to the same side, so the model is tested on people it has never seen.
    3. **One centre held out.** Train on four clinical centres, test on the fifth, which is what using the model somewhere else would be like.
    """)


@app.cell
def _(p53):
    cascade = p53.validation_cascade()
    models = p53.model_comparison()
    return cascade, models


@app.cell(hide_code=True)
def _(C, cascade, mo, models, plt):
    _fig, _ax = plt.subplots(figsize=(7.2, 3.4))
    _ax.barh(cascade.scheme, cascade.auc, xerr=cascade.spread, color=[C["orange"], C["blue"], C["grey"]], alpha=0.9, height=0.6)
    _ax.axvline(0.5, color="k", ls="--", lw=1)
    _ax.set(xlabel="AUC, Crohn's disease against not", xlim=(0.4, 0.8), title="The same forest, the same data")
    mo.vstack([_fig, mo.md("".join(f"- **{r.scheme}**: AUC **{r.auc:.3f}** (spread {r.spread:.3f} over {r.parts} parts)\n" for r in cascade.itertuples())),
        mo.md(f"\nRandom folds say **{cascade.auc.iloc[0]:.2f}**, which would be a publishable microbiome classifier. Keeping each person on one side drops it to **{cascade.auc.iloc[1]:.2f}**: the difference, {cascade.auc.iloc[0] - cascade.auc.iloc[1]:.2f} of AUC, is the model recognising people it had already met, since the same person's gut community is far more like itself in May than like anyone else's. "
               f"Holding out a whole centre drops it to **{cascade.auc.iloc[2]:.2f}**, which is chance.\n\n"
               f"That last number is the one that answers the question a clinician would ask. It is not an artefact of this notebook: cross-cohort failure is the well-documented state of microbiome classifiers, and the usual explanation is that each centre differs in population, diet, protocol and sequencing batch, all of which the model happily uses when they are available on both sides of a split.\n\n"
               f"Under the honest split, the models rank as follows: " + ", ".join(f"**{r.model}** {r.auc:.3f}" for r in models.itertuples()) +
               f". The trees beat the linear model, which is the expected ordering for compositional data with thresholds in it, but at these values the ranking is a detail: the ensemble's advantage is {models.auc.max() - models.auc.min():.3f} and the validation scheme's effect was {cascade.auc.iloc[0] - cascade.auc.iloc[2]:.2f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Feature importance, with a control

    A forest will rank every species for you, and that ranking is often the published result. There are two very different ways to produce it.

    **Impurity importance** adds up, over every split on a feature in every tree, how much that split decreased the impurity. It is free, because the numbers are already there from fitting, and it is computed entirely on the training data.

    **Permutation importance** takes the fitted model, shuffles one column of the *held-out* samples, and measures how much the score falls. It asks what the model would lose if that feature carried no information.

    To see the difference, add two columns of invented noise: one continuous and one binary. Both are independent of everything. Neither should rank anywhere.
    """)


@app.cell
def _(p53):
    importance, overlap, always_top = p53.importance_comparison()
    noise_rows = importance[importance.feature.str.startswith("NOISE")]
    ranks = {r.feature: (int(importance.impurity.rank(ascending=False)[importance.feature == r.feature].iloc[0]),
                         int(importance.permutation.rank(ascending=False)[importance.feature == r.feature].iloc[0])) for r in noise_rows.itertuples()}
    return always_top, importance, noise_rows, overlap, ranks


@app.cell(hide_code=True)
def _(C, importance, label, mo, noise_rows, plt, ranks, stats):
    _top = importance.nlargest(12, "impurity")
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    _colours = [C["orange"] if f.startswith("NOISE") else C["blue"] for f in _top.feature]
    _ax[0].barh(range(len(_top))[::-1], _top.impurity, color=_colours, alpha=0.9)
    _ax[0].set_yticks(range(len(_top))[::-1]); _ax[0].set_yticklabels([f[:28] for f in _top.feature], fontsize=7)
    _ax[0].set(xlabel="Impurity importance", title="Top 12 by impurity")
    _ax[1].plot(importance.impurity, importance.permutation, "o", color=C["grey"], ms=4, alpha=0.7)
    for _r in noise_rows.itertuples(): _ax[1].plot(_r.impurity, _r.permutation, "o", color=C["orange"], ms=8)
    _ax[1].axhline(0, color="k", lw=0.8)
    _ax[1].set(xlabel="Impurity importance", ylabel="Permutation importance (held-out people)", title=f"The two measures rank differently (rho {stats.spearmanr(importance.impurity, importance.permutation).statistic:.2f})")
    mo.vstack([_fig, mo.md(f"**The continuous noise column ranks {ranks['NOISE continuous'][0]} of {len(importance)} by impurity importance** and {ranks['NOISE continuous'][1]} by permutation importance. The binary noise column ranks {ranks['NOISE binary'][0]} and {ranks['NOISE binary'][1]}.\n\n"
        f"The mechanism is cardinality. A continuous column offers {len(label) - 1} possible thresholds, so a tree searching greedily will nearly always find one that happens to separate a few samples, and every such split is credited with its impurity decrease on the training data. A binary column offers one threshold and cannot be mined this way. "
        f"So impurity importance rewards features for having many distinct values, not for being informative, and it does so most where the real signal is weakest. Species abundances vary in exactly this way: a species present at a different level in every sample has more thresholds to offer than one that is usually absent.\n\n"
        f"Permutation importance on held-out people is the honest measure, and it puts the noise column where it belongs. It also shows that **{int((importance.permutation <= 0).sum())} of {len(importance)} features carry nothing**: shuffling them does not hurt. The two measures agree only weakly overall.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Would you get the same list again?

    The importance ranking above came from one fold. Refit on each of the five subject-held-out folds and compare the top tens.
    """)


@app.cell(hide_code=True)
def _(always_top, mo, overlap):
    mo.md(f"The top ten by impurity importance shares, on average, **{overlap:.1f} of its 10 members** between any two folds. The species in *every* fold's top ten are **{', '.join(always_top)}**.\n\n"
          f"So roughly four of ten names would change if the cohort had been a different sample of the same patients, and a paper's top-ten table is largely a list of near-ties. The handful that survive every fold are worth attention, and the first of them, *Faecalibacterium prausnitzii*, is the organism most consistently reported as depleted in Crohn's disease across cohorts, which is reassuring about the method even as the classifier itself fails to transfer between centres.\n\n"
          f"That pair of facts is the honest summary of this kind of analysis: **the biology it points to can be real while the predictor it produces is useless outside the cohort it came from.** The two claims are separate and need separate evidence.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What to carry away

    - Trees find thresholds and combinations without being told, which is why they suit microbiome, imaging-derived and other non-additive data better than penalised regression.
    - A forest's apparent accuracy depends more on how you split the data than on which ensemble you choose. Split by the unit you want to generalise to: the person, the centre, the cohort.
    - Never report impurity importance for features of mixed type or cardinality. Use permutation importance on held-out data, with an invented noise feature in the matrix as a control: anything ranked below it is not evidence.
    - Report the stability of a ranking, not only the ranking.
    - A model that cannot transfer between centres can still have identified real biology, and biology identified in one cohort can still fail to predict. Keep the two claims apart.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A microbiome classifier reports AUC 0.72 from 5-fold cross-validation over 1,158 samples. The samples come from 92 people, about 12 each. What is the most likely problem?",
                ["Five folds are too few for 1,158 samples",
                 "Samples from the same person appear in both the training and the test folds, so the model is partly recognising individuals rather than disease",
                 "The AUC should have been computed per person and averaged",
                 "Nothing, as long as the folds were stratified by diagnosis"],
                1, "Keeping each person on one side dropped this exact analysis from 0.72 to 0.57. Gut communities are strongly individual and stable over months, so a repeated sample is nearly a duplicate."),
        ui.quiz("A column of pure Gaussian noise is added to the matrix and ranks in the top ten of 89 by a random forest's impurity importance. Why?",
                ["The noise happens to correlate with the outcome",
                 "A continuous column offers many possible thresholds, and a greedy search credits whichever one best separates the training samples, so impurity importance rewards cardinality",
                 "The forest was not given enough trees",
                 "Impurity importance is only valid for classification, not regression"],
                1, "The binary noise column, with the same information content and one threshold, ranked near the bottom. The difference between them is cardinality alone."),
        ui.quiz("The same forest scores 0.72 on random folds, 0.57 holding out people and 0.49 holding out a clinical centre. Which number should go in the abstract?",
                ["0.72, since it uses the most training data",
                 "Whichever matches how the model would be used: for a new patient at a new centre, 0.49, and the paper should say the classifier does not transfer",
                 "The average of the three",
                 "0.57, as a compromise between optimism and pessimism"],
                1, "A validation scheme is a claim about what the model is for. Reporting the loosest one is reporting the question nobody asked."),
        mo.md("## Limits"), ui.limitations("53"),
        mo.accordion({"Exercises": mo.md("""
    1. **How much is the person worth?** Train on one sample per person, chosen at random, and compare the subject-held-out AUC with the full-data version. How much of the 0.57 comes from having many samples each, and how much from having 92 people?
    2. **Your own forest.** Bag 200 of the `tree_fit` trees here, each on a bootstrap resample with a random subset of features at each tree, and compare with scikit-learn's forest on the subject-held-out split. How many trees before the gain flattens?
    3. **Out-of-bag error.** Compute the out-of-bag estimate for your bagged trees and compare it with the subject-held-out AUC. Which does it resemble, and why should that worry you here?
    4. **A noise control for the real features.** Replace each species in turn with a shuffled copy of itself and recompute the permutation importance. Which species rank below their own shuffled version?
    5. **Transfer, both ways.** For each pair of centres, train on one and test on the other. Is the failure symmetric, or is one centre's model more portable than the others?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form53, view53 = panel.editor("P53")
    view53
    return form53, panel


@app.cell
def _(form53, panel):
    panel.result("P53", form53)


if __name__ == "__main__":
    app.run()
