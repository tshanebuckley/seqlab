import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="42 Chemoinformatics")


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
    ui.header("42 · Chemoinformatics: molecules as data", 55, [
        "turn a structure into numbers: descriptors computed from the graph, and fingerprints of local environments",
        "measure how similar two molecules are, and test whether similar molecules have similar properties",
        "fit and compare property models, from four descriptors to a random forest on fingerprints",
        "evaluate a model on chemistry it has not seen, with a split by scaffold",
    ], ["esol_solubility"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The omics notebooks measure what cells do. Much of what is done *to* cells, in research and in the clinic, is small molecules: drugs, probes, metabolites (notebook 08). Chemoinformatics treats those molecules as data. The questions are familiar from the rest of the course: how to represent the object, how to compare two of them, how to predict a property, and how far a prediction can be trusted.

    The data: the ESOL set (Delaney 2004), 1,128 compounds with their measured solubility in water. Solubility decides whether a compound can be dosed at all, and it is one of the oldest prediction targets in the field. It is given as log S, the base-10 logarithm of the concentration of a saturated solution in mol per litre.
    """)


@app.cell
def _():
    from seqlab.projects import p47

    esol = p47.load_esol(); log_s = esol.logS.to_numpy(); features = p47.describe(esol.smiles)
    return esol, features, log_s, p47


@app.cell(hide_code=True)
def _(esol, log_s, mo, np):
    mo.md(f"**{len(esol):,} molecules.** Solubility runs from {log_s.min():.1f} to {log_s.max():.1f} (median {np.median(log_s):.2f}): thirteen orders of magnitude, from compounds that mix freely with water to ones of which a few micrograms dissolve in a tonne. The structures come as SMILES strings.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A molecule is a graph

    A **SMILES** string writes a molecule as text: atoms as letters, branches in brackets, ring closures as matching digits, lower case for aromatic atoms. `CCO` is ethanol; `c1ccccc1` is benzene. The toolkit RDKit parses the string into a graph with atoms as nodes and bonds as edges, and everything below is computed from that graph. Type a SMILES of your own.
    """)


@app.cell
def _(mo):
    smiles_ui = mo.ui.text(value="Cn1cnc2c1c(=O)n(C)c(=O)n2C", label="SMILES", full_width=True)
    smiles_ui
    return (smiles_ui,)


@app.cell
def _(mo, p47, smiles_ui):
    query = smiles_ui.value.strip(); query_ok = p47.molecule(query) is not None
    mo.stop(not query_ok, mo.md(f"**`{query}` is not a valid SMILES string.** Check that brackets and ring digits are closed."))
    query_features = p47.describe([query]).iloc[0]; query_violations = int(p47.rule_of_five([query_features.mw], [query_features.logp], [query_features.donors], [query_features.acceptors])[0])
    return query, query_features, query_violations


@app.cell(hide_code=True)
def _(mo, p47, query, query_features, query_violations):
    mo.hstack([mo.Html(p47.drawing(query)), mo.md(f"| Descriptor | Value |\n|---|---|\n| Molecular weight | {query_features.mw:.1f} |\n| logP (octanol-water, estimated) | {query_features.logp:.2f} |\n| Hydrogen-bond donors / acceptors | {int(query_features.donors)} / {int(query_features.acceptors)} |\n"
                                                  f"| Rotatable bonds | {int(query_features.rotatable)} |\n| Aromatic atoms | {query_features.aromatic_share:.0%} of heavy atoms |\n| Polar surface area | {query_features.tpsa:.1f} Å² |\n| Rule-of-five violations | {query_violations} |")], justify="start", gap=2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These numbers are **descriptors**: properties computed from the structure with no experiment. logP estimates how a compound divides between an oily phase and water, by adding up contributions of its atoms. Lipinski's **rule of five** is a rule of thumb built on four of them: most drugs taken by mouth have a weight under 500, logP under 5, at most 5 hydrogen-bond donors and at most 10 acceptors.

    ## 2. Solubility from four descriptors

    Delaney's original model predicts log S from logP, molecular weight, rotatable bonds and the share of aromatic atoms, by ordinary least squares.
    """)


@app.cell
def _(features, log_s, np, p47, query_features):
    esol_columns = ["logp", "mw", "rotatable", "aromatic_share"]; coefficients = p47.least_squares(features[esol_columns].to_numpy(), log_s); fitted = coefficients[0] + features[esol_columns].to_numpy() @ coefficients[1:]
    def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
    r_logp = np.corrcoef(features.logp, log_s)[0, 1]; r2_linear = 1 - ((log_s - fitted) ** 2).sum() / ((log_s - log_s.mean()) ** 2).sum(); violations = p47.rule_of_five(features.mw, features.logp, features.donors, features.acceptors)
    query_prediction = coefficients[0] + query_features[esol_columns].to_numpy(float) @ coefficients[1:]
    return (
        coefficients,
        esol_columns,
        fitted,
        query_prediction,
        r2_linear,
        r_logp,
        rmse,
        violations,
    )


@app.cell(hide_code=True)
def _(
    C,
    coefficients,
    features,
    fitted,
    log_s,
    mo,
    plt,
    query_prediction,
    r2_linear,
    r_logp,
    rmse,
    violations,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _ax[0].scatter(features.logp, log_s, s=6, color=C["blue"], alpha=0.5); _ax[0].set(xlabel="logP (estimated)", ylabel="Measured log S", title=f"Greasier molecules dissolve less (r = {r_logp:.2f})")
    _ax[1].scatter(fitted, log_s, s=6, color=C["blue"], alpha=0.5); _l = [log_s.min(), log_s.max()]; _ax[1].plot(_l, _l, color=C["grey"], lw=0.8); _ax[1].set(xlabel="Predicted log S (four descriptors)", ylabel="Measured log S", title=f"R² = {r2_linear:.2f}, typical error {rmse(fitted, log_s):.2f} log units")
    mo.vstack([_fig, mo.md(f"log S = {coefficients[0]:.2f} {coefficients[1]:+.2f}·logP {coefficients[2]:+.4f}·weight {coefficients[3]:+.3f}·rotatable bonds {coefficients[4]:+.2f}·aromatic share. "
                           f"One estimated quantity, logP, already has a correlation of {r_logp:.2f} with measured solubility, and four descriptors explain {r2_linear:.0%} of the variance. The typical error of {rmse(fitted, log_s):.2f} log units is a factor of {10 ** rmse(fitted, log_s):.0f} in concentration. "
                           f"For the molecule you entered, the model predicts log S = **{query_prediction:.2f}**. In this set {(violations == 0).mean():.0%} of molecules violate none of Lipinski's four rules; many are pesticides and industrial chemicals, not drugs.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Fingerprints and similarity

    Descriptors summarise the whole molecule. A **fingerprint** records which local pieces it contains. The Morgan (circular) fingerprint starts with an identifier for each atom (element, number of neighbours, charge, ring membership), then repeatedly replaces each atom's identifier by a hash of its own and its neighbours' identifiers. After *r* rounds an identifier stands for everything within *r* bonds of that atom. Each identifier switches on one position in a vector of fixed length.
    """)


@app.cell
def _(esol, p47, query):
    bits = p47.fingerprints(esol.smiles); similarity = p47.tanimoto(bits, bits); query_bits = p47.fingerprints([query]); query_environments = p47.environments(query); query_similarity = p47.tanimoto(query_bits, bits)[0]
    neighbours = esol.assign(similarity=query_similarity).sort_values("similarity", ascending=False).head(6)[["name", "smiles", "similarity", "logS"]]
    return (
        bits,
        neighbours,
        query_bits,
        query_environments,
        query_similarity,
        similarity,
    )


@app.cell(hide_code=True)
def _(bits, mo, neighbours, np, query_bits, query_environments):
    mo.vstack([mo.md(f"Your molecule switches on **{int(query_bits.sum())}** of {bits.shape[1]:,} positions (the median molecule in the data: {np.median(bits.sum(1)):.0f}). Each stands for one environment:"),
               mo.ui.table(query_environments.sort_values(["radius", "bit"]).reset_index(drop=True), selection=None, page_size=8),
               mo.md("Two molecules are compared by the **Tanimoto similarity** of their fingerprints: positions switched on in both, divided by positions switched on in either. It is 1 for identical sets of environments and 0 for none in common. The most similar molecules in the data to yours:"),
               mo.ui.table(neighbours.assign(similarity=neighbours.similarity.astype(float).round(2), logS=neighbours.logS.round(2)).reset_index(drop=True), selection=None, page_size=6)])


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Tanimoto similarity", [
        (r"A,\ B \subseteq \{1,\dots,2048\}", "The positions switched on in each fingerprint."),
        (r"T(A,B) = \frac{|A\cap B|}{|A\cup B|} = \frac{c}{a + b - c}", "With a and b the number of positions on in each, and c on in both. This is the Jaccard index of notebook 33."),
        (r"T = 1 \iff A = B,\qquad T = 0 \iff A\cap B = \varnothing", "Identical fingerprints do not prove identical molecules: different environments can hash to the same position, and stereochemistry is ignored by default."),
        (r"1 - T \text{ is a metric}", "So it can be used as a distance for clustering and nearest-neighbour search."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The working assumption of medicinal chemistry is the **similar property principle**: similar structures have similar properties. With every pair in the data it can be tested.
    """)


@app.cell
def _(mo):
    cliff_ui = mo.ui.slider(0.5, 0.95, 0.05, value=0.8, label="Call a pair 'similar' at a Tanimoto similarity of at least", show_value=True)
    cliff_ui
    return (cliff_ui,)


@app.cell
def _(cliff_ui, esol, log_s, np, p47, pd, similarity):
    pair_i, pair_j = np.triu_indices(len(esol), 1); pair_similarity = similarity[pair_i, pair_j]; pair_difference = np.abs(log_s[pair_i] - log_s[pair_j])
    edges = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]; by_similarity = pd.DataFrame([dict(similarity=f"{lo:.1f} to {min(hi, 1):.1f}", pairs=int(((pair_similarity >= lo) & (pair_similarity < hi)).sum()), median_difference=np.median(pair_difference[(pair_similarity >= lo) & (pair_similarity < hi)])) for lo, hi in zip(edges[:-1], edges[1:])])
    n_similar = int((pair_similarity >= cliff_ui.value).sum()); n_cliffs = p47.count_cliffs(similarity, log_s, cliff_ui.value, 2.0)
    _c = np.flatnonzero((pair_similarity >= cliff_ui.value) & (pair_difference >= 2)); _c = _c[np.argsort(-pair_similarity[_c])][:5]
    cliff_table = pd.DataFrame(dict(first=esol.name.to_numpy()[pair_i[_c]], log_s_first=log_s[pair_i[_c]], second=esol.name.to_numpy()[pair_j[_c]], log_s_second=log_s[pair_j[_c]], similarity=pair_similarity[_c].astype(float).round(2)))
    return by_similarity, cliff_table, n_cliffs, n_similar


@app.cell(hide_code=True)
def _(C, by_similarity, cliff_table, cliff_ui, mo, n_cliffs, n_similar, plt):
    _fig, _ax = plt.subplots(figsize=(5.6, 3.5)); _ax.bar(range(len(by_similarity)), by_similarity.median_difference, color=C["blue"]); _ax.set_xticks(range(len(by_similarity)), by_similarity.similarity, fontsize=8); _ax.set(xlabel="Tanimoto similarity of the pair", ylabel="Median difference in log S", title="Similar molecules, more similar solubility")
    mo.hstack([_fig, mo.vstack([mo.md(f"The principle holds on average: unrelated pairs differ by a median of {by_similarity.median_difference[0]:.1f} log units, pairs with similarity 0.6 to 0.8 by {by_similarity.median_difference[4]:.1f}. It is far from a law. "
                                      f"Of the **{n_similar:,}** pairs with similarity of at least {cliff_ui.value:.2f}, **{n_cliffs}** differ by two log units or more, a factor of a hundred in solubility. Such pairs are called **activity cliffs**. Some of them:"),
                                mo.ui.table(cliff_table, selection=None, page_size=5),
                                mo.md("A fingerprint records which environments are present, not how many times. Unbranched chains of different length are the clearest case: a chain of nine carbons and one of fourteen contain the same local environments and get the same fingerprint, while every added carbon lowers solubility.")])], widths=[1, 1.5])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Which model, and tested how?

    Three models: the four-descriptor linear model, a random forest on all seven descriptors, and a random forest on the fingerprints. And two ways of holding out a test set.

    - **Random split:** a fifth of the molecules, chosen at random.
    - **Scaffold split:** group molecules by their **scaffold** (the ring systems and the chains linking them, with side groups removed), and hold out whole groups. The test set then contains ring systems the model never saw, which is the situation when a model is applied to a new chemical series.
    """)


@app.cell
def _(
    bits,
    esol,
    esol_columns,
    features,
    log_s,
    np,
    p47,
    pd,
    rmse,
    similarity,
):
    from sklearn.ensemble import RandomForestRegressor

    scaffold = p47.scaffolds(esol.smiles); scaffold_sizes = pd.Series(scaffold).value_counts(); _order = np.random.default_rng(0).permutation(len(esol)); _cut = int(0.8 * len(esol))
    splits = {"Random": (np.sort(_order[:_cut]), np.sort(_order[_cut:])), "Scaffold": p47.scaffold_split(scaffold, 0.2)}; results = []; held_out = {}
    for _name, (_train, _test) in splits.items():
        _lin = p47.least_squares(features.iloc[_train][esol_columns].to_numpy(), log_s[_train]); _p_lin = _lin[0] + features.iloc[_test][esol_columns].to_numpy() @ _lin[1:]
        _p_desc = RandomForestRegressor(200, random_state=0, n_jobs=2).fit(features.iloc[_train], log_s[_train]).predict(features.iloc[_test]); _p_bits = RandomForestRegressor(200, random_state=0, n_jobs=2).fit(bits[_train], log_s[_train]).predict(bits[_test])
        _near = similarity[np.ix_(_test, _train)].max(1); held_out[_name] = dict(test=_test, nearest=_near, linear=_p_lin, descriptors=_p_desc, fingerprints=_p_bits)
        results.append({"split": _name, "test molecules": len(_test), "median similarity to nearest training molecule": np.median(_near), "always the training mean": rmse(log_s[_train].mean(), log_s[_test]), "linear, 4 descriptors": rmse(_p_lin, log_s[_test]),
                        "forest, 7 descriptors": rmse(_p_desc, log_s[_test]), "forest, fingerprints": rmse(_p_bits, log_s[_test])})
    results = pd.DataFrame(results).set_index("split"); model_names = ["always the training mean", "linear, 4 descriptors", "forest, 7 descriptors", "forest, fingerprints"]
    return held_out, model_names, results, scaffold_sizes


@app.cell(hide_code=True)
def _(C, mo, model_names, np, plt, results, scaffold_sizes):
    _fig, _ax = plt.subplots(figsize=(6.6, 3.6)); _x = np.arange(len(model_names))
    _ax.bar(_x - 0.2, results.loc["Random", model_names], 0.4, color=C["grey"], label="Random split"); _ax.bar(_x + 0.2, results.loc["Scaffold", model_names], 0.4, color=C["orange"], label="Scaffold split")
    _ax.set_xticks(_x, ["Training mean", "Linear\n4 descriptors", "Forest\n7 descriptors", "Forest\nfingerprints"], fontsize=8); _ax.set(ylabel="Error on held-out molecules (RMSE, log units)", title="The same models, two ways of testing"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.ui.table(results.round(2).reset_index(), selection=None),
               mo.md(f"Two results. **First, the representation matters more than the algorithm.** On a random split the forest on seven descriptors has an error of {results.loc['Random', 'forest, 7 descriptors']:.2f}, the linear model on four {results.loc['Random', 'linear, 4 descriptors']:.2f}, "
                     f"and the forest on 2,048 fingerprint positions {results.loc['Random', 'forest, fingerprints']:.2f}: worse than four well-chosen numbers. Solubility depends on bulk properties (size, greasiness, polarity) that descriptors state directly and that a list of fragments can only approximate. "
                     f"**Second, the test set decides the answer.** Held out by scaffold, every model is worse: {results.loc['Scaffold', 'forest, 7 descriptors']:.2f} for the best one, {results.loc['Scaffold', 'forest, 7 descriptors'] / results.loc['Random', 'forest, 7 descriptors']:.1f} times its random-split error. "
                     f"On a random split a test molecule's nearest training molecule has a median similarity of {results.loc['Random', 'median similarity to nearest training molecule']:.2f}; on the scaffold split {results.loc['Scaffold', 'median similarity to nearest training molecule']:.2f}. "
                     f"One caution about the scaffold split itself: the largest groups go to training ({scaffold_sizes.iloc[0]} molecules have no ring at all, {scaffold_sizes.iloc[1]} a single benzene ring), so the test set is made of rarer and more complex ring systems. It is harder and also different, and part of the drop reflects that.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How far from the training set?

    A model is asked about molecules unlike anything it was trained on, and gives an answer anyway. The simplest warning signal is the similarity of the query to its nearest training molecule. Does the error grow as that similarity falls?
    """)


@app.cell
def _(held_out, log_s, pd, query_similarity, rmse):
    domain = []
    for _name, _h in held_out.items():
        for _lo, _hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
            _m = (_h["nearest"] >= _lo) & (_h["nearest"] < _hi)
            if _m.sum() >= 5: domain.append({"split": _name, "nearest training similarity": f"{_lo:.1f} to {min(_hi, 1):.1f}", "molecules": int(_m.sum()), "forest, fingerprints": rmse(_h["fingerprints"][_m], log_s[_h["test"]][_m]), "forest, 7 descriptors": rmse(_h["descriptors"][_m], log_s[_h["test"]][_m])})
    domain = pd.DataFrame(domain); _d = domain[domain.split == "Random"]; random_trend = dict(far=_d["forest, fingerprints"].iloc[0], near=_d["forest, fingerprints"].iloc[-1], far_desc=_d["forest, 7 descriptors"].iloc[0], near_desc=_d["forest, 7 descriptors"].iloc[-1])
    _d = domain[domain.split == "Scaffold"]; scaffold_trend = dict(far=_d["forest, fingerprints"].iloc[0], near=_d["forest, fingerprints"].iloc[-1], far_desc=_d["forest, 7 descriptors"].iloc[0], near_desc=_d["forest, 7 descriptors"].iloc[-1])
    query_nearest = float(query_similarity.max())
    return domain, query_nearest, random_trend, scaffold_trend


@app.cell(hide_code=True)
def _(domain, mo, query_nearest, random_trend, scaffold_trend):
    mo.vstack([mo.ui.table(domain.round(2), selection=None, page_size=8),
               mo.md(f"On the random split the fingerprint model's error goes from {random_trend['far']:.2f} for test molecules with no close training neighbour to {random_trend['near']:.2f} for those with one; the descriptor model goes from {random_trend['far_desc']:.2f} to {random_trend['near_desc']:.2f}. "
                     f"On the scaffold split the descriptor model shows the same trend ({scaffold_trend['far_desc']:.2f} to {scaffold_trend['near_desc']:.2f}) and the fingerprint model does not ({scaffold_trend['far']:.2f} to {scaffold_trend['near']:.2f}, with larger errors in between). Distance to the training set is a useful flag and a poor error bar. "
                     f"The molecule you entered has a nearest neighbour in the data at similarity {query_nearest:.2f}.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One more limit sits in the data, not the models. Solubility measurements of the same compound in different laboratories are often quoted to differ by about half a log unit (crystal form, temperature, purity and method all matter). A model cannot be shown to be more accurate than the measurements it is tested against, so an error near 0.6 on this set may already be close to the floor.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two molecules have a Tanimoto similarity of 1.0 on Morgan fingerprints. Which is certain?",
                ["They are the same compound", "They contain the same set of hashed environments at the radius used", "They have the same solubility", "They have the same molecular weight"], 1,
                "Counts, positions, stereochemistry and collisions between hashed environments are not captured. Identical fingerprints are strong evidence of similarity, not identity."),
        ui.quiz("A random forest on 2,048 fingerprint positions predicts solubility worse than a linear model on four descriptors. The most likely reason is that",
                ["random forests cannot do regression", "solubility is governed by bulk properties that the descriptors state directly and fragments only approximate", "the fingerprints are too short", "the linear model overfits"], 1,
                "The representation should match the physics of the property. For binding to a protein pocket, where particular groups matter, fingerprints usually do better."),
        ui.quiz("A model has an error of 0.6 on a random split and 1.0 on a scaffold split. Which number describes its use on a new chemical series?",
                ["0.6", "Closer to 1.0", "Their mean", "Neither can be known"], 1,
                "A new series means new scaffolds. A random split leaves close analogues of every test molecule in the training set."),
        ui.quiz("Two analogues with similarity 0.9 differ a hundredfold in solubility. This is",
                ["a measurement error by definition", "an activity cliff: a small structural change with a large effect, which similarity-based reasoning cannot anticipate", "impossible", "evidence the fingerprint is wrong"], 1,
                "Cliffs are real and common. They are where nearest-neighbour reasoning fails and where the chemistry is most informative."),
        mo.md("## Limits"), ui.limitations("47"),
        mo.accordion({"Exercises": mo.md("""
    1. Compute the fingerprints with radius 1 and radius 3. How do the number of activity cliffs and the forest's error change?
    2. Add the count of each halogen (F, Cl, Br, I) as descriptors. Does the descriptor forest improve on the scaffold split?
    3. Predict each test molecule's solubility as the mean of its three most similar training molecules. How does this compare with the forests on both splits?
    4. Find the eleven compounds that appear twice in the data (same canonical SMILES from RDKit). How much do their two measurements differ?
    5. Build a scaffold split that assigns groups to train and test at random instead of by size. Is the drop in performance as large?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form47, view47 = panel.editor("P47")
    view47
    return (form47,)


@app.cell(hide_code=True)
def _(form47, panel):
    panel.result("P47", form47)


if __name__ == "__main__":
    app.run()
