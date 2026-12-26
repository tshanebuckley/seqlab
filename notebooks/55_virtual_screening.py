import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="48 Virtual screening")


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
    ui.header("55 · Virtual screening: ranking a library before you test it", 55, [
        "state the problem as a ranking, and measure it where it matters: the top of the list",
        "rank a library by similarity to known actives, and see how much the choice of actives matters",
        "train a model that uses the inactives as well, and compare the two approaches across assays",
        "count discoveries by scaffold rather than by compound",
        "turn a ranking into a decision about how many compounds to test",
    ], ["muv_screens", "tox21_screens"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 54 predicted a property of a molecule. Screening asks something narrower and more practical: given a library of a hundred thousand compounds and the budget to test a few hundred, **which ones?** The question is not "is this molecule active?" but "put the library in order, best first", and the only part of the order that matters is the top.

    Two sets of real screens:

    - **MUV** (Rohrer and Baumann 2009): seventeen assays from PubChem, each with about thirty confirmed actives among fifteen thousand molecules. The inactives were deliberately chosen to be spread out in chemical space and to resemble the actives in simple properties, so that a method cannot win by noticing that actives are bigger or greasier. These are the hard case, and close to the real one.
    - **Tox21**: twelve toxicity assays on eight thousand compounds, where 3% to 16% are active. The easy case.
    """)


@app.cell
def _(mo):
    from seqlab.projects import p55, p54

    assay_ui = mo.ui.dropdown(["MUV-846", "MUV-832", "MUV-852", "MUV-548", "MUV-466", "NR-AR", "NR-AhR", "SR-MMP"], value="MUV-846", label="Assay")
    assay_ui
    return assay_ui, p55


@app.cell
def _(assay_ui, np, p55):
    screen = p55.load_assay(assay_ui.value); active = screen["active"]; bits = screen["fingerprints"]; scaffold = screen["scaffold"]; n_molecules = len(active); n_active = int(active.sum())
    actives_index = np.flatnonzero(active == 1); n_scaffolds = len(set(scaffold[actives_index]))
    return (
        active,
        actives_index,
        bits,
        n_active,
        n_molecules,
        n_scaffolds,
        scaffold,
    )


@app.cell(hide_code=True)
def _(active, assay_ui, mo, n_active, n_molecules, n_scaffolds):
    mo.md(f"**{assay_ui.value}: {n_molecules:,} molecules, {n_active} active** ({active.mean():.2%}). The actives fall into **{n_scaffolds} distinct scaffolds**, so there are fewer independent discoveries than there are active compounds. "
          f"Screening the whole library at random, the first active would appear after about {int(1 / active.mean())} tests.\n\n"
          "*The first run of this notebook fits the models of sections 3 and 4 and keeps the results next to the downloaded data; it takes a few minutes. Later runs read them back.*")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Ranking by similarity to what is known

    The oldest method, and still the first thing anyone tries. Take a few known actives as queries and score every library molecule by its largest Tanimoto similarity to any of them (notebook 54). It assumes the similar-property principle, whose limits that notebook measured.
    """)


@app.cell
def _(mo):
    n_query_ui = mo.ui.slider(1, 10, 1, value=5, label="Known actives used as queries", show_value=True)
    n_query_ui
    return (n_query_ui,)


@app.cell
def _(active, actives_index, assay_ui, bits, n_molecules, n_query_ui, np, p55):
    runs = p55.similarity_runs(assay_ui.value, n_query_ui.value, 20); query = np.random.default_rng(0).choice(actives_index, n_query_ui.value, replace=False); rest = np.setdiff1d(np.arange(n_molecules), query)
    sim_score = p55.similarity_search(bits[rest], bits[query]); sim_curve = p55.hit_curve(sim_score, active[rest]); random_curve = np.arange(len(rest) + 1) * active[rest].mean()
    return random_curve, rest, runs, sim_curve, sim_score


@app.cell(hide_code=True)
def _(C, active, mo, n_query_ui, np, plt, random_curve, rest, runs, sim_curve):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); _x = np.arange(len(sim_curve)) / len(rest)
    _ax[0].plot(_x * 100, sim_curve, color=C["blue"], label="Ranked by similarity"); _ax[0].plot(_x * 100, random_curve, color=C["grey"], ls="--", label="Random order"); _ax[0].set(xscale="log", xlabel="Share of the library screened (%, log scale)", ylabel="Actives found", title=f"Hit curve, {n_query_ui.value} queries"); _ax[0].legend(fontsize=8)
    _ax[1].hist(runs.ef_1, bins=14, color=C["blue"]); _ax[1].axvline(1, color="k", lw=0.8); _ax[1].set(xlabel="Enrichment in the top 1%", ylabel="Choices of query set", title=f"20 different query sets (median {runs.ef_1.median():.0f}×)")
    _half = int(np.argmax(sim_curve >= active[rest].sum() / 2))
    mo.vstack([_fig, mo.md(f"**Enrichment** is the share of actives in the top slice divided by their share in the whole library. Here the top 1% of the ranking holds **{runs.ef_1.mean():.0f} times** more actives than a random 1% would, and the top 0.1% **{runs.ef_01.mean():.0f} times**. "
                           f"Finding half the actives takes {_half:,} tests instead of {len(rest) // 2:,}.\n\n"
                           f"**But the spread is large.** Across 20 query sets drawn from the same actives, enrichment at 1% ranges from {runs.ef_1.min():.0f} to {runs.ef_1.max():.0f}. Which actives happen to be known decides how well the search does, and in a real campaign there is only one query set. "
                           f"A single published enrichment number, from one query set on one assay, says little.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Measures that look at the top

    The AUC of notebook 50 averages over the whole ranking, and a screen only ever sees the top of it. Two measures that weigh the top more heavily:
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Enrichment, BEDROC and why AUC is the wrong summary", [
        (r"\mathrm{EF}_{f} = \frac{\text{share of actives in the top } f}{\text{share of actives overall}}", "Enrichment factor: how many times better than random the top slice is. Capped at 1/f, so EF at 1% can never exceed 100."),
        (r"\mathrm{AUC} = P(\text{random active ranks above random inactive})", "Every pair counts equally, so moving an active from rank 9,000 to 5,000 helps as much as moving one from rank 50 to rank 10."),
        (r"\mathrm{BEDROC}_\alpha \propto \frac{1}{m}\sum_{i=1}^{m} e^{-\alpha r_i / n}", "Each active contributes a weight that decays with its rank; α = 20 means the top 5% carries most of the weight."),
        (r"\mathrm{BEDROC} = 1 \text{ at chance}", "Here scaled so that actives spread evenly give 1. The number has no units of tests and is best used to compare methods on the same assay."),
    ])


@app.cell
def _(active, np, p55, pd, rest, sim_score):
    from scipy.stats import rankdata
    def auc_of(score, labels): r = rankdata(score); n1 = labels.sum(); return float((r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(labels) - n1)))
    _rng = np.random.default_rng(3); random_score = _rng.random(len(rest))
    measures = pd.DataFrame([dict(ranking=name, auc=auc_of(s, active[rest]), ef_1=p55.enrichment(s, active[rest], 0.01), ef_5=p55.enrichment(s, active[rest], 0.05), bedroc=p55.bedroc(s, active[rest], 20.0))
                             for name, s in (("Similarity to known actives", sim_score), ("Random order", random_score))])
    return auc_of, measures, random_score


@app.cell(hide_code=True)
def _(measures, mo):
    mo.vstack([mo.ui.table(measures.round(2).rename(columns=dict(auc="AUC", ef_1="enrichment, top 1%", ef_5="enrichment, top 5%", bedroc="BEDROC (α = 20)")), selection=None),
               mo.md(f"The AUC of the similarity ranking is {measures.auc[0]:.2f}, which sounds moderate. Its enrichment at 1% is {measures.ef_1[0]:.0f}, which is the useful statement: a hundred tests from the top of this list instead of a hundred at random. "
                     "A ranking can have a respectable AUC and nothing at the top, which is why screening papers report enrichment or BEDROC and treat AUC as a secondary number.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Using the inactives

    A similarity search uses only the actives. A screen also produces tens of thousands of molecules known to be inactive, and a classifier can use both. The comparison below trains a random forest on the fingerprints with five-fold cross-validation, so every molecule is scored by a model that never saw it.
    """)


@app.cell
def _(auc_of, p55, pd):
    comparison = []
    for _name in ["MUV-846", "MUV-832", "MUV-548", "MUV-466", "NR-AR", "NR-AhR"]:
        _y = p55.load_assay(_name)["active"]; _p = p55.model_scores(_name)
        comparison.append(dict(assay=_name, molecules=len(_y), actives=int(_y.sum()), hit_rate=_y.mean(), similarity_ef=p55.similarity_runs(_name, 5, 20).ef_1.mean(), model_ef=p55.enrichment(_p, _y, 0.01), model_auc=auc_of(_p, _y)))
    comparison = pd.DataFrame(comparison)
    return (comparison,)


@app.cell(hide_code=True)
def _(C, comparison, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(6.4, 3.4)); _x = np.arange(len(comparison))
    _ax.bar(_x - 0.2, comparison.similarity_ef, 0.4, color=C["grey"], label="Similarity to 5 known actives"); _ax.bar(_x + 0.2, comparison.model_ef, 0.4, color=C["blue"], label="Random forest, cross-validated")
    _ax.axhline(1, color="k", lw=0.8); _ax.set_xticks(_x, comparison.assay, rotation=30, ha="right", fontsize=8); _ax.set(ylabel="Enrichment in the top 1%", title="Six real screens"); _ax.legend(fontsize=8)
    mo.vstack([_fig, mo.ui.table(comparison.assign(hit_rate=comparison.hit_rate.map("{:.1%}".format), similarity_ef=comparison.similarity_ef.round(1), model_ef=comparison.model_ef.round(1), model_auc=comparison.model_auc.round(2)).rename(columns=dict(hit_rate="hit rate", similarity_ef="enrichment, similarity", model_ef="enrichment, model", model_auc="model AUC")), selection=None),
               mo.md(f"The model wins on every assay here, by a factor of {(comparison.model_ef / comparison.similarity_ef).min():.1f} to {(comparison.model_ef / comparison.similarity_ef).max():.1f}. Two cautions before reading too much into that.\n\n"
                     f"**The comparison is not fair.** Cross-validation gives the model all thirty actives minus those in its test fold; the similarity search gets five. In a real campaign before any screening, five is closer to the truth, and the model has nothing to train on at all. The model's numbers describe a later stage: a screen has been run, and the question is which further compounds to order.\n\n"
                     f"**Enrichment depends on how rare actives are.** Enrichment at 1% cannot exceed 100, and on the Tox21 assays, where {comparison.hit_rate.iloc[-1]:.0%} of molecules are active, it cannot exceed about {1 / comparison.hit_rate.iloc[-1]:.0f}. Enrichment factors from screens with different hit rates are not comparable.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Counting discoveries, not compounds

    Actives come in families. Twenty analogues of one scaffold are one discovery, and a ranking that fills its top with them has done less than it appears.
    """)


@app.cell
def _(active, assay_ui, np, p55, pd, random_score, rest, scaffold, sim_score):
    model_score = p55.model_scores(assay_ui.value)
    rows = []
    for _name, _s, _y, _sc in (("Similarity", sim_score, active[rest], scaffold[rest]), ("Model (cross-validated)", model_score, active, scaffold), ("Random order", random_score, active[rest], scaffold[rest])):
        for _f in (0.001, 0.01, 0.05):
            _k = max(1, int(round(_f * len(_y)))); _top = np.argsort(-_s, kind="stable")[:_k]; _found, _total = p55.scaffold_hits(_s, _y, _sc, _f)
            rows.append(dict(ranking=_name, fraction=f"top {_f:.1%}", molecules_tested=_k, actives_found=int(_y[_top].sum()), scaffolds_found=_found, of_scaffolds=_total))
    discoveries = pd.DataFrame(rows)
    return discoveries, model_score


@app.cell(hide_code=True)
def _(discoveries, mo, n_query_ui):
    mo.vstack([mo.ui.table(discoveries, selection=None, page_size=9),
               mo.md(f"At the top 1% the similarity ranking finds {discoveries.actives_found[1]} actives from {discoveries.scaffolds_found[1]} scaffolds, out of {discoveries.of_scaffolds[1]} scaffolds among all the actives. "
                     f"(the similarity rows are scored on the library without its {n_query_ui.value} query compounds, which is why their scaffold total is lower). "
                     "The gap between the two counts is the price of searching by similarity: it finds more of what is already known. A library search is often run twice, once for the best compounds and once with a diversity constraint, to keep the second kind of result.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How many to test?

    A ranking becomes a decision when it meets a budget. The hit curve answers directly: screen the top *k* and expect *h(k)* actives.
    """)


@app.cell
def _(mo):
    budget_ui = mo.ui.slider(steps=[50, 100, 200, 500, 1000, 2000, 5000], value=500, label="Compounds you can test", show_value=True)
    budget_ui
    return (budget_ui,)


@app.cell
def _(active, budget_ui, model_score, n_molecules, p55, rest, sim_curve):
    k = min(budget_ui.value, len(rest)); found_sim = int(sim_curve[k]); found_model = int(p55.hit_curve(model_score, active)[min(budget_ui.value, n_molecules)]); found_random = active[rest].mean() * k
    cost_per_test = 20; total_actives = int(active[rest].sum())
    return (
        cost_per_test,
        found_model,
        found_random,
        found_sim,
        k,
        total_actives,
    )


@app.cell(hide_code=True)
def _(
    C,
    active,
    cost_per_test,
    found_model,
    found_random,
    found_sim,
    k,
    mo,
    model_score,
    np,
    p55,
    plt,
    rest,
    sim_curve,
    total_actives,
):
    _fig, _ax = plt.subplots(figsize=(5.8, 3.5)); _k = np.arange(0, min(5000, len(rest)) + 1)
    _ax.plot(_k, sim_curve[_k], color=C["blue"], label="Similarity"); _ax.plot(_k, p55.hit_curve(model_score, active)[_k], color=C["orange"], label="Model"); _ax.plot(_k, _k * active[rest].mean(), color=C["grey"], ls="--", label="Random order")
    _ax.axvline(k, color="k", lw=0.8); _ax.set(xlabel="Compounds tested, best first", ylabel="Actives found", title="What a budget buys"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.md(f"Testing **{k:,}** compounds from the top of the similarity ranking finds **{found_sim}** of the {total_actives} actives; from the model's ranking, {found_model}; at random, {found_random:.1f}. "
                           f"At a nominal £{cost_per_test} per compound tested, that is £{k * cost_per_test:,} for {found_sim} hits, against £{int(len(rest) / 2 * cost_per_test):,} to reach half of them by testing the library in a random order.\n\n"
                           "Three things this arithmetic leaves out. The library has to exist and be purchasable (notebook 54's ZINC-style catalogues). A confirmed active is the start of a project, not its end: potency, selectivity, solubility and toxicity come next, and most hits fail. "
                           "And the actives here were **defined by the same assay** the ranking is scored against, so a compound that would have been active but was never tested counts as a miss for the method and a blank in the data.")], widths=[1, 1.3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What this does not cover

    - **Docking.** Where a protein structure is known (notebook 04 fetches them), a physics-based score can rank compounds without any known actives. It is slower, needs a good structure and a sensible binding site, and its enrichment is usually in the same range as a ligand-based model when actives are available.
    - **Decoys.** Benchmarks built by pairing actives with property-matched decoys (DUD-E and relatives) flatter methods that learn the property difference. MUV was built to avoid exactly that, which is why its numbers look worse and are more honest.
    - **Everything after the hit.** Screening finds starting points. Optimising one into a compound that works in an animal is where most of the time and failure lies.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A virtual screening method reports an AUC of 0.80 and an enrichment at 1% of 2. What does that combination mean?",
                ["The method is good", "Actives are ranked above inactives on average, but almost none are at the very top, which is the only part a screen uses", "The AUC must be wrong", "The library is too small"], 1,
                "AUC weighs all ranks equally. A method can push actives into the top half without putting any in the top 1%."),
        ui.quiz("Enrichment at 1% is 20 on an assay with a 0.2% hit rate and 4 on one with a 15% hit rate. Which method is better?",
                ["The first", "Cannot be compared: enrichment at 1% is capped at 100 in the first case and at about 7 in the second", "The second", "They are equal"], 1,
                "The maximum possible enrichment is 1/f or 1/hit rate, whichever is smaller. Enrichment must be compared within an assay."),
        ui.quiz("A similarity search run with 20 different sets of five known actives gives enrichments from 5 to 40. What follows for a published single number?",
                ["It is reliable", "It is one draw from a wide distribution; the choice of query compounds matters as much as the method", "The method is useless", "More queries always help"], 1,
                "Which actives happen to be known is often the largest source of variation in a benchmark."),
        ui.quiz("A ranking's top 1% contains 8 actives from 3 scaffolds; another's contains 6 actives from 6 scaffolds. Which is more valuable to a project?",
                ["The first, more actives", "Usually the second: six independent starting points beat three families", "They are equal", "Cannot say without the AUC"], 1,
                "Analogues of one hit add little information. Scaffold counts are the better measure of discovery."),
        mo.md("## Limits"), ui.limitations("55"),
        mo.accordion({"Exercises": mo.md("""
    1. Rank by the **mean** similarity to the queries instead of the maximum. Does enrichment improve or fall, and why?
    2. Score the library with the seven descriptors of notebook 54 and a logistic model. How much enrichment comes from properties alone on a MUV assay, and on a Tox21 assay?
    3. Split one assay by scaffold rather than at random for the cross-validation. How much does the model's enrichment drop?
    4. Take the actives of MUV-846 as queries for MUV-832. What enrichment do you get, and what does it say about assay-specific chemistry?
    5. Plot enrichment at 1% against the number of queries from 1 to 20. Where does it level off?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form55, view55 = panel.editor("P55")
    view55
    return (form55,)


@app.cell(hide_code=True)
def _(form55, panel):
    panel.result("P55", form55)


if __name__ == "__main__":
    app.run()
