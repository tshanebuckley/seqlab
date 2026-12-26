import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="42 Multi-omics integration")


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
    ui.header("42 · Multi-omics: combining layers measured on the same samples", 80, [
        "say what question an integration is meant to answer before choosing a method",
        "measure how much two layers agree, with the RV coefficient and a permutation test",
        "combine layers so that none wins by its size, and read joint factors",
        "tell a correlation between layers from a shared response to the design",
        "test whether more layers predict better, without leaking information",
        "test for an interaction between two experimental factors",
    ], ["breast_tcga", "nutrimouse"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    "Multi-omics" means more than one kind of measurement on the **same samples**: DNA, RNA, protein, metabolites, chromatin. Notebook 41 linked genotypes to expression (eQTL), which is one such design. Here the layers are all quantitative tables, samples × features, and the questions are:

    | Question | Method family | Section |
    |---|---|---|
    | Do the layers tell the same story about the samples? | RV coefficient, co-inertia | 2 |
    | What are the main axes of variation, and which layers carry each? | Joint factor models (MFA, MOFA, JIVE) | 3 |
    | Which features of one layer go with which of another? | Cross-correlation, CCA, PLS | 4 |
    | Do more layers predict an outcome better? | Stacked or concatenated classifiers (DIABLO) | 5 |
    | Does the effect of one factor depend on another? | Interaction terms | 6 |

    Most disappointment with multi-omics comes from skipping the first column. "Integrate everything" is not a question.

    ## 1. The data: three layers on 150 breast tumours

    A subset of The Cancer Genome Atlas breast cancer study, as distributed with the mixOmics package: messenger RNA, microRNA and protein (reverse-phase protein arrays) for 150 tumours of three subtypes, and a separate test set of 70 tumours with two of the layers.

    **A caveat that matters throughout:** the package authors kept 200 mRNAs, 184 microRNAs and 142 proteins chosen for their variance. The layers are far smaller and cleaner than raw data, and any feature filter that looked at the subtype labels would bias what follows.
    """)


@app.cell
def _(C, mo, pd):
    from seqlab import omics
    from seqlab.projects import p42

    (blocks, subtype), (test_blocks, test_subtype) = omics.load_breast_tcga()
    B = {k: v.to_numpy() for k, v in blocks.items()}
    sub = subtype.to_numpy()
    SUB_COL = {"LumA": C["blue"], "Her2": C["gold"], "Basal": C["orange"]}
    mo.ui.table(pd.DataFrame([{"layer": k, "features": v.shape[1], "mean": round(float(v.to_numpy().mean()), 2), "SD of all values": round(float(v.to_numpy().std()), 2), "examples": ", ".join(v.columns[:4])} for k, v in blocks.items()]),
                selection=None, show_column_summaries=False, label=f"{len(sub)} tumours: " + ", ".join(f"{k} {v}" for k, v in subtype.value_counts().items()))
    return B, SUB_COL, blocks, omics, p42, sub, test_blocks, test_subtype


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The three layers are on different scales (look at the standard deviations) and have different numbers of features. Both facts will matter.

    First, each layer alone. $\eta^2$ is the share of a component's variance that lies between the subtypes.
    """)


@app.cell(hide_code=True)
def _(B, SUB_COL, np, p42, plt, sub):
    def pca2(X):
        Z = (X - X.mean(0)) / X.std(0); u, s, _ = np.linalg.svd(Z, full_matrices=False)
        return u[:, :2] * s[:2], s[:2] ** 2 / (s ** 2).sum()

    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for _a, (_k, _X) in zip(_ax, B.items()):
        _sc, _ve = pca2(_X)
        for _s, _c in SUB_COL.items(): _a.scatter(_sc[sub == _s, 0], _sc[sub == _s, 1], s=14, color=_c, label=_s)
        _a.set(xlabel=f"PC 1 ({_ve[0]:.0%}), subtype η² = {p42.eta_squared(_sc[:, 0], sub):.2f}", ylabel=f"PC 2 ({_ve[1]:.0%}), η² = {p42.eta_squared(_sc[:, 1], sub):.2f}", title=_k)
    _ax[0].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All three layers separate basal tumours from luminal A, with HER2 tumours between. But they do not weight it equally: in the mRNA layer subtype is the first axis; in the protein layer the first axis is almost unrelated to subtype (η² near 0) and the subtype appears on the second. **Each layer has its own largest source of variation, which need not be the biology you care about.** In protein arrays it is often total protein loading or tissue composition.

    ## 2. Do two layers agree? The RV coefficient

    Two layers have different features, so their columns cannot be compared. But both describe the same samples. For each layer, compute the samples × samples matrix of similarities, $S_A=AA^\top$ (after centring). The **RV coefficient** is the correlation between these two matrices:

    $$
    \mathrm{RV}(A,B)=\frac{\operatorname{tr}(S_AS_B)}{\sqrt{\operatorname{tr}(S_A^2)\operatorname{tr}(S_B^2)}}\in[0,1]
    $$

    It is 1 if the two layers arrange the samples identically (up to rotation and scale), and small if the arrangements are unrelated. "Small" is not zero: with few samples and many features, even random layers have a positive RV. So compare with a **permutation null**: shuffle the samples of one layer, which keeps both layers intact and destroys only their pairing.
    """)


@app.cell
def _(B, mo, np, p42, pd, sub):
    def zscore(X): return (X - X.mean(0)) / X.std(0)

    rng = np.random.default_rng(0)
    rv_rows = []
    for _a, _b in (("mrna", "mirna"), ("mrna", "protein"), ("mirna", "protein")):
        _null = [p42.rv_coefficient(zscore(B[_a]), zscore(B[_b])[rng.permutation(len(sub))]) for _ in range(200)]
        rv_rows.append({"layers": f"{_a} – {_b}", "RV": p42.rv_coefficient(zscore(B[_a]), zscore(B[_b])), "permutation mean": np.mean(_null), "permutation maximum": np.max(_null)})
    rv_table = pd.DataFrame(rv_rows)

    def within(X, groups):
        """Remove the group means: what is left is variation inside the groups."""
        X = X.copy()
        for g in np.unique(groups): X[groups == g] -= X[groups == g].mean(0)
        return X

    rv_table["RV within subtypes"] = [p42.rv_coefficient(zscore(within(B[a], sub)), zscore(within(B[b], sub))) for a, b in (("mrna", "mirna"), ("mrna", "protein"), ("mirna", "protein"))]
    mo.ui.table(rv_table.round(3), selection=None, show_column_summaries=False)
    return rng, within, zscore


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All three pairs agree far more than chance (the largest of 200 permutations is well below each observed value), and mRNA agrees best with microRNA. Note the null is about 0.1, not 0.

    The last column asks a sharper question. Part of the agreement exists only because both layers see the subtypes. Remove the subtype means from both and the RV drops, but stays above the null: the layers also agree about differences between tumours of the same subtype. That is the part an integration can add to what the labels already say.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("What the RV coefficient measures", [
        (r"S_A=AA^{\top},\qquad (S_A)_{ij}=a_i\cdot a_j", "After centring the columns, AAᵀ holds the similarity of every pair of samples in layer A."),
        (r"\langle S_A,S_B\rangle=\operatorname{tr}(S_AS_B)=\sum_{i,j}(a_i\cdot a_j)(b_i\cdot b_j)", "Two layers agree if pairs of samples that are similar in one are similar in the other."),
        (r"\operatorname{tr}(AA^{\top}BB^{\top})=\lVert A^{\top}B\rVert_F^2", "The same number is the sum of all squared covariances between a feature of A and a feature of B."),
        (r"\mathrm{RV}=\frac{\operatorname{tr}(S_AS_B)}{\sqrt{\operatorname{tr}(S_A^2)\operatorname{tr}(S_B^2)}}", "Divide by the sizes: a cosine between the two similarity matrices, from 0 to 1."),
        (r"(AQ)(AQ)^{\top}=AQQ^{\top}A^{\top}=AA^{\top}", "Rotating or rescaling a layer changes nothing. Only the arrangement of the samples counts."),
        (r"E[\mathrm{RV}\mid\text{unrelated}]>0", "Squared covariances are never negative, so unrelated layers still score above zero, more so with few samples. Hence the permutation test."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Joint factors: one set of axes for all layers

    The simplest integration glues the tables side by side and runs a PCA. Two things then decide which layer dominates, and neither is biology:

    - **Scale.** Without standardising features, the layer with the largest numbers wins.
    - **Size.** With standardised features, a layer with ten times the features has ten times the total variance.

    **Multiple factor analysis (MFA)** fixes both: standardise every feature, then divide each layer by its first singular value, so that the strongest direction of every layer has length 1. No layer can dominate the first joint axis by itself. Choose a scaling and compare:
    """)


@app.cell
def _(mo):
    scaling = mo.ui.radio(["None (raw values)", "Each feature to SD 1", "Features to SD 1, then each layer by its first singular value (MFA)"], value="None (raw values)", label="Scaling before joining the layers")
    dup = mo.ui.slider(1, 20, value=1, label="Copies of the protein layer (to see the effect of layer size)", show_value=True)
    mo.vstack([scaling, dup])
    return dup, scaling


@app.cell
def _(B, dup, np, pd, scaling):
    def join(blocks_np, how, copies=1):
        parts = {}
        for name, X in blocks_np.items():
            X = np.hstack([X] * copies) if name == "protein" else X
            Z = X - X.mean(0)
            if not how.startswith("None"): Z = Z / X.std(0, ddof=1)
            if "MFA" in how: Z = Z / np.linalg.svd(Z, compute_uv=False)[0]
            parts[name] = Z
        W = np.hstack(list(parts.values())); u, s, vt = np.linalg.svd(W, full_matrices=False)
        edges = np.cumsum([0] + [z.shape[1] for z in parts.values()])
        explained = pd.DataFrame({name: [((np.outer(u[:, f] * s[f], vt[f, edges[j]:edges[j + 1]])) ** 2).sum() / (Z ** 2).sum() for f in range(4)] for j, (name, Z) in enumerate(parts.items())}, index=[f"Factor {f + 1}" for f in range(4)])
        share = pd.DataFrame({name: [(vt[f, edges[j]:edges[j + 1]] ** 2).sum() for f in range(4)] for j, name in enumerate(parts)}, index=explained.index)
        return u[:, :4] * s[:4], vt, edges, explained, share

    factors, loadings, edges, explained, share = join(B, scaling.value, dup.value)
    return explained, factors, join, share


@app.cell(hide_code=True)
def _(C, SUB_COL, explained, factors, np, p42, plt, share, sub):
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for _s, _c in SUB_COL.items(): _ax[0].scatter(factors[sub == _s, 0], factors[sub == _s, 1], s=14, color=_c, label=_s)
    _ax[0].set(xlabel=f"Factor 1 (subtype η² = {p42.eta_squared(factors[:, 0], sub):.2f})", ylabel=f"Factor 2 (η² = {p42.eta_squared(factors[:, 1], sub):.2f})", title="Samples on the joint factors"); _ax[0].legend(fontsize=8)
    _bottom = np.zeros(4)
    for _k, _c in zip(share.columns, (C["green"], C["blue"], C["purple"])): _ax[1].bar(share.index, share[_k], bottom=_bottom, color=_c, label=_k); _bottom += share[_k].to_numpy()
    _ax[1].set(ylabel="Share of the factor's loadings", title="Who defines each factor?"); _ax[1].legend(fontsize=8, ncols=3, loc="lower center")
    _im = _ax[2].imshow(explained.T * 100, cmap="Blues", vmin=0, vmax=25, aspect="auto"); _ax[2].set_xticks(range(4), explained.index, fontsize=8); _ax[2].set_yticks(range(3), explained.columns)
    for (_i, _j), _v in np.ndenumerate(explained.T.to_numpy()): _ax[2].text(_j, _i, f"{_v:.0%}", ha="center", va="center", fontsize=9, color="white" if _v > 0.14 else "k")
    _ax[2].set_title("Variance of each layer explained by each factor"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With raw values the protein layer, whose numbers are small, supplies about a tenth of factor 1. With MFA scaling its share rises to nearly a third, and the right-hand panel becomes the picture every factor-model paper shows: **which factor is active in which layer**. Factor 1 is shared by all three layers and is the subtype axis. Now add copies of the protein layer: with feature scaling alone, the duplicated layer takes over factor 1 and the subtype separation gets worse; with MFA scaling nothing moves. Duplicating data adds no information, and a good method should not reward it.

    What does factor 1 mean? Look at its strongest features in each layer:
    """)


@app.cell
def _(B, blocks, join, mo, np, pd, sub):
    names = np.concatenate([blocks[k].columns for k in B])
    layer_of = np.concatenate([[k] * B[k].shape[1] for k in B])
    mfa_factors, mfa_loadings, _, _, _ = join(B, "MFA")
    sign = np.sign(mfa_factors[sub == "LumA", 0].mean() - mfa_factors[sub == "Basal", 0].mean())                    # orient: positive = luminal A
    top_load = pd.DataFrame({"layer": layer_of, "feature": names, "loading": mfa_loadings[0] * sign})
    top_table = pd.concat([pd.concat([d.nlargest(4, "loading"), d.nsmallest(4, "loading")]) for _, d in top_load.groupby("layer")]).round(3)
    mo.ui.table(top_table, selection=None, page_size=8, show_column_summaries=False, label="Factor 1: positive = higher in luminal A, negative = higher in basal")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the protein layer the positive end holds the oestrogen receptor (ER-alpha), GATA3 and the androgen receptor; the negative end holds cyclins B1 and E1 and CDK1. The mRNA layer agrees: its negative end is CCNA2, E2F1 and ASPM, all cell-cycle genes. That is textbook breast cancer biology: luminal tumours are hormone-receptor positive, basal tumours proliferate fast. The factor was found without the labels, which is reassuring. It is also not news. A joint factor is most useful when it shows something the labels do not, and that needs checking against clinical or technical covariates, factor by factor.

    ## 4. Feature pairs across layers, and the confounder hiding in them

    A natural next step: which microRNAs correlate with which mRNAs? There are 184 × 200 = 36,800 pairs.
    """)


@app.cell
def _(B, blocks, np, rng, sub, within, zscore):
    r_cross = zscore(B["mirna"]).T @ zscore(B["mrna"]) / len(sub)
    r_within = zscore(within(B["mirna"], sub)).T @ zscore(within(B["mrna"], sub)) / len(sub)
    null_max = [np.abs(zscore(B["mirna"])[rng.permutation(len(sub))].T @ zscore(B["mrna"]) / len(sub)).max() for _ in range(100)]
    best = np.unravel_index(np.abs(r_cross).argmax(), r_cross.shape)
    mi_name, m_name = blocks["mirna"].columns[best[0]], blocks["mrna"].columns[best[1]]
    return best, m_name, mi_name, null_max, r_cross, r_within


@app.cell(hide_code=True)
def _(
    B,
    C,
    SUB_COL,
    best,
    m_name,
    mi_name,
    mo,
    np,
    null_max,
    plt,
    r_cross,
    r_within,
    sub,
):
    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.6)); _b = np.linspace(-0.8, 0.8, 81)
    _ax[0].hist(r_cross.ravel(), bins=_b, color=C["blue"], alpha=0.6, label="All tumours"); _ax[0].hist(r_within.ravel(), bins=_b, histtype="step", color=C["orange"], lw=1.5, label="Within subtypes"); _ax[0].axvline(max(null_max), color="k", ls="--", lw=0.8); _ax[0].axvline(-max(null_max), color="k", ls="--", lw=0.8); _ax[0].set(yscale="log", xlabel="Correlation, microRNA – mRNA", ylabel="Pairs", title="Dashed: largest |r| in 100 permutations"); _ax[0].legend(fontsize=8)
    for _s, _c in SUB_COL.items(): _ax[1].scatter(B["mirna"][sub == _s, best[0]], B["mrna"][sub == _s, best[1]], s=14, color=_c, label=_s)
    _ax[1].set(xlabel=mi_name, ylabel=m_name, title=f"Strongest pair: r = {r_cross[best]:.2f}; within subtypes {r_within[best]:.2f}"); _ax[1].legend(fontsize=8)
    _ax[2].scatter(r_cross.ravel()[::7], r_within.ravel()[::7], s=2, color=C["grey"]); _ax[2].plot([-0.8, 0.8], [-0.8, 0.8], color="k", lw=0.8); _ax[2].set(xlabel="Correlation, all tumours", ylabel="Correlation within subtypes", title="Subtype inflates most strong pairs")
    mo.vstack([_fig, mo.md(f"**{(np.abs(r_cross) > 0.5).sum()}** pairs have |r| > 0.5 across all tumours; none of 100 permutations produced even one (largest |r| by chance: {max(null_max):.2f}). Within subtypes, **{(np.abs(r_within) > 0.5).sum()}** remain.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The correlations are real in the statistical sense: permutation produces nothing like them. But three quarters of the strong pairs fade once subtype is removed. Two features that both differ between subtypes are correlated across a mixed cohort **whether or not one regulates the other**. A network drawn from these correlations is mostly a picture of "basal versus luminal", repeated hundreds of times. And 36,800 tests here become hundreds of millions with full layers.

    The pairs that survive within subtypes are better candidates, and still only candidates: tumour purity, proliferation and batch are further shared causes.

    The same lesson, more starkly, in a designed experiment. **Nutrimouse**: 40 mice, two genotypes (wild type and PPARα-deficient) × five diets, four mice per combination, with 120 liver transcripts and 21 liver fatty acids.
    """)


@app.cell
def _(np, omics, within, zscore):
    gene, lipid, mice = omics.load_nutrimouse()
    G, L = gene.to_numpy(), lipid.to_numpy()
    cell = (mice.genotype.astype(str) + " " + mice.diet.astype(str)).to_numpy()
    r_gl = zscore(G).T @ zscore(L) / len(mice)
    r_gl_within = zscore(within(G, cell)).T @ zscore(within(L, cell)) / len(mice)
    pair = np.unravel_index(np.abs(r_gl).argmax(), r_gl.shape)
    return G, L, cell, gene, lipid, mice, pair, r_gl, r_gl_within


@app.cell(hide_code=True)
def _(G, L, cell, gene, lipid, mice, pair, plt, r_gl, r_gl_within, ui, within):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _diets = sorted(mice.diet.unique()); _dc = dict(zip(_diets, ui.CYCLE))
    for _a, (_x, _y, _t) in zip(_ax, ((G[:, pair[0]], L[:, pair[1]], f"All mice: r = {r_gl[pair]:.2f}"), (within(G, cell)[:, pair[0]], within(L, cell)[:, pair[1]], f"Group means removed: r = {r_gl_within[pair]:.2f}"))):
        for _d in _diets:
            for _g, _m in (("wt", "o"), ("ppar", "^")):
                _s = ((mice.diet == _d) & (mice.genotype == _g)).to_numpy(); _a.scatter(_x[_s], _y[_s], color=_dc[_d], marker=_m, s=28, label=f"{_d}" if _g == "wt" else None)
        _a.set(xlabel=f"{gene.columns[pair[0]]} (transcript)", ylabel=f"{lipid.columns[pair[1]]} (fatty acid)", title=_t)
    _ax[0].legend(fontsize=7, title="Diet (circle: wild type, triangle: PPARα−/−)", title_fontsize=7); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The strongest gene–lipid correlation of the dataset is −0.78 across all mice and about zero once each genotype-diet group is centred. The diets differ in their fatty acids (that is what a diet is), and the liver's genes respond to the diet. Within a group, mice with more of the lipid do not have less of the transcript. The correlation describes the **design**, not a relationship inside animals. Of 2,520 pairs, the number with |r| > 0.7 goes from 11 to 0.

    Neither number is wrong. They answer different questions: "do diets that raise this lipid also change this gene?" (yes) and "among similar animals, do the two vary together?" (no evidence). Say which you mean.

    ## 5. Do more layers predict better?

    A common claim is that combining layers improves prediction. Test it properly: a separate test set, never touched during fitting. The classifier is the simplest one, nearest centroid on standardised features: assign a tumour to the subtype whose average profile is closest.
    """)


@app.cell
def _(B, mo, np, p42, pd, stats, sub, test_blocks, test_subtype):
    def fit_predict(train, labels, test):
        mu, sd = train.mean(0), train.std(0)
        return p42.nearest_centroid((train - mu) / sd, labels, (test - mu) / sd)

    test_sub = test_subtype.to_numpy()
    acc = {}
    for _name, _keys in (("mRNA", ["mrna"]), ("microRNA", ["mirna"]), ("mRNA + microRNA", ["mrna", "mirna"])):
        _tr, _te = np.hstack([B[k] for k in _keys]), np.hstack([test_blocks[k].to_numpy() for k in _keys])
        _pred = fit_predict(_tr, sub, _te); acc[_name] = ((_pred == test_sub).mean(), pd.crosstab(pd.Series(test_sub, name="truth"), pd.Series(_pred, name="predicted")))
    _n = len(test_sub)
    mo.vstack([mo.ui.table(pd.DataFrame([{"layers": k, "test accuracy": round(v[0], 3), "95% interval (binomial)": "{:.2f} to {:.2f}".format(*stats.binom.interval(0.95, _n, v[0])[0:2] / np.array([_n, _n]))} for k, v in acc.items()]), selection=None, show_column_summaries=False),
               mo.md(f"Confusion table for both layers together ({_n} test tumours):"), mo.ui.table(acc["mRNA + microRNA"][1].reset_index(), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    mRNA alone does at least as well as mRNA with microRNA; with 70 test tumours the intervals overlap completely. Adding a weaker layer adds noise as well as signal, and a simple classifier cannot tell them apart. This is the usual finding in careful benchmarks: when one layer already carries the signal, more layers rarely help prediction. Their value is in explanation (which mechanism?), in missing-data robustness, and in questions one layer cannot ask.

    (The protein layer has no test set in this distribution, so it is left out here.)

    ### The mistake that makes everything look good

    With thousands of features, one selects the best ones first. If the selection uses all samples and the accuracy is then estimated by cross-validation, the test folds have already been seen. To show the size of the effect, use labels that are **shuffled**, so that the true accuracy is chance:
    """)


@app.cell
def _(mo):
    n_keep = mo.ui.slider(5, 100, step=5, value=20, label="Features selected", show_value=True)
    n_keep
    return (n_keep,)


@app.cell
def _(B, n_keep, np, p42, sub, zscore):
    X_all = np.hstack([zscore(B[k]) for k in B])
    noise = np.random.default_rng(1).normal(size=(len(sub), 5000))                 # 5,000 features of pure noise, as in a full-size layer

    def cv_leaky(X, y, k, folds, rng):
        chosen = p42.top_features(X, y, k)                                          # selection sees every sample, including future test folds
        order = rng.permutation(len(y)); right = 0
        for f in range(folds):
            test = order[f::folds]; train = np.setdiff1d(order, test)
            right += (p42.nearest_centroid(X[train][:, chosen], y[train], X[test][:, chosen]) == y[test]).sum()
        return right / len(y)

    leak_rows = []
    for _s in range(8):
        _y = np.random.default_rng(_s).permutation(sub)
        leak_rows.append((cv_leaky(noise, _y, n_keep.value, 5, np.random.default_rng(_s)), p42.cross_validate(noise, _y, n_keep.value, 5, np.random.default_rng(_s))))
    leak = np.array(leak_rows)
    real_cv = p42.cross_validate(X_all, sub, n_keep.value, 5, np.random.default_rng(0))
    return leak, real_cv


@app.cell(hide_code=True)
def _(C, leak, mo, np, pd, plt, real_cv, sub):
    _fig, _ax = plt.subplots(figsize=(7.5, 3.2)); _chance = float(((np.bincount(pd.factorize(sub)[0]) / len(sub)) ** 2).sum())
    _ax.scatter(np.zeros(8) + np.linspace(-0.08, 0.08, 8), leak[:, 0], color=C["orange"], s=30); _ax.scatter(np.ones(8) + np.linspace(-0.08, 0.08, 8), leak[:, 1], color=C["blue"], s=30); _ax.axhline(_chance, color="k", ls="--", lw=0.8); _ax.text(1.45, _chance, "guessing in the\nclass proportions", fontsize=7, va="center")
    _ax.set_xticks([0, 1], ["Select on all samples,\nthen cross-validate (wrong)", "Select inside each fold\n(right)"]); _ax.set(ylabel="Cross-validated accuracy", xlim=(-0.5, 1.9), ylim=(0, 1), title="5,000 noise features, shuffled labels: there is nothing to find")
    mo.vstack([_fig, mo.md(f"Selecting first reports **{leak[:, 0].mean():.0%}** accuracy on pure noise; selecting inside each fold reports **{leak[:, 1].mean():.0%}**, which is what guessing gives. For comparison, the real layers with real labels and the correct procedure give {real_cv:.0%}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nothing in the leaky code looks wrong, and the result is a classifier for noise. The rule: **every step that looks at the labels, or is tuned on the result, belongs inside the cross-validation loop**: feature selection, choice of the number of factors, of layer weights, of batch-correction covariates. Multi-omics pipelines have many such steps, so they leak in many places.

    ## 6. Interactions: when the effect of one factor depends on another

    Nutrimouse crosses genotype with diet. Three questions can be asked of every transcript: does genotype matter, does diet matter, and does the diet effect **differ between genotypes**? The third is the interaction, and it is the reason to run a crossed design.

    Two-way analysis of variance splits the total sum of squares:

    $$
    SS_\text{total}=SS_\text{genotype}+SS_\text{diet}+SS_\text{genotype×diet}+SS_\text{within}
    $$

    and each part, divided by its degrees of freedom, is compared with the within-group part by an $F$ test. With 2 × 5 groups of 4, the interaction has $(2-1)(5-1)=4$ degrees of freedom and the error $40-10=30$.
    """)


@app.cell
def _(gene, mice, mo, p42, pd, ui):
    anova = pd.DataFrame([p42.two_way_anova(gene[g].to_numpy(), mice.genotype.to_numpy(), mice.diet.to_numpy()) for g in gene], index=gene.columns, columns=["genotype", "diet", "interaction"])
    anova_q = anova.apply(lambda p: ui.bh(p.to_numpy()))
    gene_pick = mo.ui.dropdown(list(anova.interaction.sort_values().index[:30]), value=anova.interaction.idxmin(), label="Transcript (30 strongest interactions)")
    gene_pick
    return anova, anova_q, gene_pick


@app.cell(hide_code=True)
def _(C, anova, anova_q, gene, gene_pick, mice, mo, np, plt):
    _g = gene_pick.value; _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.6)); _diets = sorted(mice.diet.unique())
    for _gt, _c, _nm in (("wt", C["blue"], "Wild type"), ("ppar", C["orange"], "PPARα−/−")):
        _m = [gene[_g][((mice.genotype == _gt) & (mice.diet == d)).to_numpy()] for d in _diets]
        _ax[0].plot(range(5), [v.mean() for v in _m], "-", color=_c, label=_nm)
        for _i, _v in enumerate(_m): _ax[0].scatter(np.full(len(_v), _i) + (0.06 if _gt == "ppar" else -0.06), _v, color=_c, s=16)
    _ax[0].set_xticks(range(5), _diets); _ax[0].set(xlabel="Diet", ylabel=f"{_g} (log expression)", title=f"{_g}: interaction p = {anova.interaction[_g]:.1e}"); _ax[0].legend(fontsize=8)
    _counts = (anova_q < 0.05).sum(); _ax[1].bar(_counts.index, _counts, color=[C["blue"], C["green"], C["purple"]]); _ax[1].set(ylabel="Transcripts with q < 0.05", title=f"Of {len(anova)} transcripts")
    mo.vstack([_fig, mo.md("**Parallel lines mean no interaction**: the diets shift both genotypes alike. Lines that diverge or cross mean the diet effect depends on the genotype.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The strongest interactions are CYP4A14 and CYP4A10: the fish-oil diet raises them strongly in wild-type mice (the linseed and sunflower diets a little) and no diet moves them in mice lacking PPARα. These are classic target genes of PPARα, a receptor that fatty acids activate. The interaction is the experiment's way of saying "this diet acts through this receptor", which neither main effect alone could show.

    Limits of this analysis: 120 transcripts chosen by the original authors, four mice per group (an interaction needs roughly four times the sample size of a main effect of the same size to reach the same power), and a balanced design, for which the simple sums of squares used here are valid. Unbalanced designs need a regression model with explicit terms (notebook 16's design matrices).

    ## 7. Before you integrate: a checklist

    | Check | Why |
    |---|---|
    | Are the samples truly the same, and correctly paired? | Sample swaps between layers are common. Notebook 14 matched DNA to RNA by genotype |
    | What is each layer's largest source of variation? | It will become a "joint factor" if shared, or noise if not |
    | Do layers share batch structure? | Samples processed together in several assays give factors that are shared and technical |
    | How are missing samples and values handled? | Few studies have every layer for every sample |
    | Is one layer an input of another? | mRNA and protein of one gene correlate less than expected (often 0.4 to 0.6) for real reasons: translation and turnover (notebook 20) |
    | What would count as a negative result? | "The layers agree" and "one layer suffices" are findings |
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("You join an RNA table (20,000 genes) and a metabolite table (200 compounds), standardise every feature and run PCA. The first component will mostly reflect", ["Metabolites", "RNA, because it has 100 times the total variance", "Both equally", "Batch"], 1, "After standardising, each feature has variance 1, so the larger layer dominates. Weight the layers."),
        ui.quiz("A gene and a metabolite correlate at r = 0.8 across samples from two tissues, and at r = 0.0 within each tissue. The honest summary is", ["The gene controls the metabolite", "Both differ between tissues; there is no evidence that they vary together otherwise", "The correlation is an error", "r = 0.4 on average"], 1, "A shared cause (tissue) produces the overall correlation."),
        ui.quiz("A pipeline selects the 50 features most associated with outcome using all patients, then reports 5-fold cross-validated accuracy of 85%. This number is", ["Valid", "Optimistic by an unknown amount, because selection saw the test folds", "Pessimistic", "Valid if the classifier is simple"], 1, "On pure noise this procedure reports far above chance."),
        ui.quiz("In a genotype × diet experiment, a gene rises with diet X in wild type and is flat in the knockout. Which term captures this?", ["Main effect of diet", "Main effect of genotype", "The interaction", "The residual"], 2, "The diet effect depends on genotype: non-parallel lines."),
        mo.md("## Limits"), ui.limitations("42"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Compute the RV coefficient between the first and second half of the mRNA features. Is "agreement between layers" larger or smaller than agreement within a layer?
    2. Add a fourth layer of pure noise (150 × 500). How do the joint factors and the variance table change under each scaling?
    3. Regress subtype out of all layers (use `within`) and rerun the joint factors. What does factor 1 separate now? Look at its loadings.
    4. In section 5, select features with `p42.top_features` on the training set and predict the test set with 5, 20 and 100 features per layer. Does microRNA ever help?
    5. For nutrimouse, test the interaction for the 21 fatty acids. Which lipids respond to diet differently in the two genotypes?
    6. **Real tools:** MOFA2 and MEFISTO (factor models with missing data and several groups), mixOmics (sPLS, DIABLO), `FactoMineR` (MFA), iCluster and SNF (clustering), JIVE; `MultiAssayExperiment` and `muon` (containers that keep samples aligned); limma and `statsmodels` formulas for interactions.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form42, view42 = panel.editor("P42")
    view42
    return (form42,)


@app.cell(hide_code=True)
def _(form42, panel):
    panel.result("P42", form42)


if __name__ == "__main__":
    app.run()
