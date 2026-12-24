import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A07 Evolutionary trees")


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
    return C, data, io, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A07 · Which animal gave us the virus? Building trees", 65, [
        "turn sequences into distances, and distances into a tree",
        "know when UPGMA is wrong and neighbour joining is right",
        "score a tree by parsimony and label its internal nodes",
        "build a real tree of 34 Zika genomes and read it against the outbreak",
    ], ["zika_genomes", "zika_meta"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. From sequences to distances

    A tree has lengths on its branches, and the distance between two leaves is the sum along the path between them. Turn
    that round: given all pairwise distances, can you recover the tree?

    If the distances come from a real tree with no noise they are **additive**, and `additive_phylogeny` (BA7C) rebuilds
    the tree exactly. The trick is to peel off one leaf at a time using its **limb length**, which the distances alone
    determine:
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Limb length", [
        (r"d_{i,j}=d_{i,x}+\ell_j+\,d_{x,k}\ \text{is wrong in general}", "If i and k are on the same side of j's attachment point, the limb cancels out."),
        (r"\ell_j\le\frac{d_{i,j}+d_{j,k}-d_{i,k}}{2}", "Both paths to j use the limb once; the path from i to k does not use it at all."),
        (r"\ell_j=\min_{i,k}\frac{d_{i,j}+d_{j,k}-d_{i,k}}{2}", "Equality holds exactly when i and k lie on opposite sides of the attachment point."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. UPGMA and neighbour joining

    With real data the distances are never additive, so no tree fits exactly and the methods differ in what they assume.

    - **UPGMA** (BA7D) repeatedly joins the closest pair and puts the new node halfway. That assumes a **molecular clock**:
      every lineage changes at the same rate, so all leaves end up the same distance from the root.
    - **Neighbour joining** (BA7E) subtracts each leaf's average distance to everything else before choosing the pair. A
      lineage that is simply fast no longer attracts partners, and no clock is assumed.
    """)


@app.cell
def _(mo):
    rate = mo.ui.slider(1.0, 6.0, step=0.5, value=3.0, label="One lineage evolves this many times faster", show_value=True)
    rate
    return (rate,)


@app.cell
def _(mo, rate):
    from seqlab.algo.ch07 import leaf_distances, neighbor_joining, small_parsimony, unrooted_parsimony, upgma

    #  ((A,B),(C,D)) with A on a long branch
    _true = {0: {4: 2.0 * rate.value}, 1: {4: 2.0}, 4: {0: 2.0 * rate.value, 1: 2.0, 6: 1.0}, 2: {5: 2.0}, 3: {5: 2.0}, 5: {2: 2.0, 3: 2.0, 6: 1.0}, 6: {4: 1.0, 5: 1.0}}
    clock_D = [[int(round(x)) for x in row] for row in leaf_distances(4, _true)]
    _names = ["A (fast)", "B", "C", "D"]

    def _partners(tree, n):
        """Which leaves each method puts together first."""
        pairs = []
        for u in tree:
            if u >= n:
                kids = [v for v in tree[u] if v < n]
                if len(kids) == 2: pairs.append(tuple(sorted(kids)))
        return pairs
    upgma_pairs, nj_pairs = _partners(upgma(4, clock_D), 4), _partners(neighbor_joining(4, clock_D), 4)
    mo.vstack([mo.md(f"True tree: **(A,B)** and **(C,D)**, with A's branch {rate.value}× longer.\n\nDistances: `{clock_D}`"),
               mo.hstack([mo.stat(" and ".join(f"({_names[a].split()[0]},{_names[b].split()[0]})" for a, b in upgma_pairs) or "—", label="UPGMA joins"),
                          mo.stat(" and ".join(f"({_names[a].split()[0]},{_names[b].split()[0]})" for a, b in nj_pairs) or "—", label="Neighbour joining joins")], justify="start", gap=2),
               mo.callout("Both recover the true grouping." if upgma_pairs == nj_pairs == [(0, 1), (2, 3)] else
                          "UPGMA now puts the fast lineage with the wrong partner, while neighbour joining still gets it right. This is long-branch attraction, and it is why nobody builds a serious tree with UPGMA.",
                          kind="success" if upgma_pairs == nj_pairs == [(0, 1), (2, 3)] else "warn")])
    return neighbor_joining, small_parsimony


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A real tree: Zika, 2013 to 2016

    The 2015-16 Zika epidemic in the Americas was traced by sequencing. Here are 34 genomes with their collection place.

    Aligning 34 genomes of 10 kb with the table of A05 would take hours, so we use a distance that needs no alignment:
    the fraction of 14-letter words two genomes share. The Jaccard index turns into a distance by the same correction
    that turns observed differences into evolutionary distance in a substitution model.
    """)


@app.cell
def _(data, io, neighbor_joining, np, pd):
    _zika = {k: v.upper() for k, v in io.read_fasta(data.fetch("zika_genomes")).items()}
    meta = pd.read_csv(data.fetch("zika_meta"), sep="\t").set_index("strain")
    K = 14
    _words = [{s[i:i + K] for i in range(len(s) - K + 1) if "N" not in s[i:i + K]} for s in _zika.values()]
    names = list(_zika)
    D = np.zeros((len(names), len(names)))
    for _i in range(len(names)):
        for _j in range(_i):
            _jac = len(_words[_i] & _words[_j]) / len(_words[_i] | _words[_j])
            _p = 1 - (2 * _jac / (1 + _jac)) ** (1 / K) if _jac else 0.75                      # fraction of positions that differ
            D[_i, _j] = D[_j, _i] = round(-3 / 4 * np.log(max(1 - 4 / 3 * _p, 1e-9)) * 1e4)    # Jukes-Cantor, in units of 1e-4
    usable = np.array([len(s) - s.count("N") for s in _zika.values()])
    complete = usable > 10_000
    zika_tree = neighbor_joining(len(names), D.astype(int).tolist())
    f"{len(names)} genomes, distances from {K}-mer sharing, tree built in one call. Distances range from {int(D[D > 0].min())} to {int(D.max())} (units of 1e-4 substitutions per site)."
    return D, complete, meta, names, usable, zika_tree


@app.cell(hide_code=True)
def _(C, D, meta, names, np, plt, zika_tree):
    def _layout(tree, leaves, D):
        """Leaves get rows; a node's row is the mean of its children. x is the distance from one arbitrary leaf."""
        far = max(range(leaves), key=lambda i: sum(D[i])); seen, stack = {far: 0.0}, [far]
        while stack:
            u = stack.pop()
            for v, w in tree[u].items():
                if v not in seen: seen[v] = seen[u] + max(w, 0); stack.append(v)
        y, nxt = {}, [0]

        def walk(u, parent):
            kids = [v for v in tree[u] if v != parent]
            if not kids: y[u] = nxt[0]; nxt[0] += 1; return y[u]
            y[u] = float(np.mean([walk(v, u) for v in kids])); return y[u]
        walk(far, None); return seen, y


    def draw_tree(tree, which, D, title):
        x, y = _layout(tree, len(which), D); region = {n: (meta.loc[n, "region"] if n in meta.index else "?") for n in which}
        colors = dict(zip(sorted(set(region.values())), [C["blue"], C["orange"], C["green"], C["purple"], C["gold"]]))
        fig, ax = plt.subplots(figsize=(9, 0.23 * len(which) + 1.6))
        for u in tree:
            for v in tree[u]:
                if u < v: ax.plot([x[u], x[u], x[v]], [y[u], y[v], y[v]], color=C["grey"], lw=0.9)
        for i, n in enumerate(which):
            ax.plot(x[i], y[i], "o", ms=5, color=colors[region[n]]); ax.text(x[i] + 3, y[i], f"{n}  {meta.loc[n, 'date'][:4] if n in meta.index else ''}", va="center", fontsize=7)
        for r, c in colors.items(): ax.plot([], [], "o", color=c, label=r)
        ax.set(xlabel="Relative distance (1e-4 substitutions per site)", yticks=[], xlim=(-10, max(x.values()) * 1.7), title=title)
        ax.legend(fontsize=8, loc="lower right"); ax.spines["left"].set_visible(False); return fig

    draw_tree(zika_tree, names, D, "All 34 genomes. Neighbour joining is unrooted: this is drawn from an arbitrary leaf, so read groupings, not direction.")
    return (draw_tree,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the groups against what is known about the epidemic:

    - The genomes from **French Polynesia, 2013** sit with those from **Singapore and Thailand**, away from the American
      ones. Zika circulated in the Pacific and Southeast Asia before the American epidemic.
    - **Singapore** forms a tight cluster of its own: a separate introduction, not part of the American outbreak.
    - Within the Americas, **Colombia, Venezuela and Panama** group together, and the Central American genomes
      (Honduras, Guatemala, Nicaragua) form another group. Geography survives in the sequence.
    - Genomes from the **USA** sit next to Caribbean ones, as travel-associated cases should.

    None of that used the dates or the places: they only coloured the picture afterwards. What the tree cannot tell you
    is the direction of spread, because neighbour joining produces an **unrooted** tree. Rooting it needs an outgroup or
    the collection dates, which is what Nextstrain does with this very dataset.

    ### But look at the longest branches first

    Three genomes sit far out on their own. Before believing that they are unusual viruses, check something duller.
    """)


@app.cell(hide_code=True)
def _(C, D, complete, names, np, plt, usable):
    _fig, _ax = plt.subplots(figsize=(7, 3.2)); _mean = D.sum(1) / (len(names) - 1)
    _ax.scatter(usable[complete] / 1e3, _mean[complete], s=22, color=C["blue"], label="Nearly complete")
    _ax.scatter(usable[~complete] / 1e3, _mean[~complete], s=40, color=C["orange"], marker="X", label="Incomplete")
    for _i in np.argsort(-_mean)[:3]: _ax.annotate(names[_i], (usable[_i] / 1e3, _mean[_i]), xytext=(6, -3), textcoords="offset points", fontsize=8)
    _ax.set(xlabel="Bases that are not N (kb)", ylabel="Mean distance to the other genomes", title=f"Correlation {np.corrcoef(usable, _mean)[0, 1]:.2f}")
    _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(complete, mo):
    mo.callout(mo.md(f"""**The longest branches belong to the least complete genomes.** A genome with 3,500 ambiguous bases shares fewer exact 14-mers with everything, so the distance to every other genome grows, and neighbour joining answers with a long branch.

    It is not a quirk of k-mers. Any distance computed over positions that are missing in one sequence has the same problem, and the fix is the usual one: use only sites present in both, or drop sequences below a completeness threshold.

    Here are the **{int(complete.sum())} genomes with more than 10 kb of real sequence**, rebuilt."""), kind="warn")


@app.cell(hide_code=True)
def _(D, complete, draw_tree, names, neighbor_joining, np):
    _idx = np.flatnonzero(complete); _names2 = [names[i] for i in _idx]; _D2 = D[np.ix_(_idx, _idx)]
    draw_tree(neighbor_joining(len(_names2), _D2.astype(int).tolist()), _names2, _D2, f"{len(_names2)} genomes with more than 10 kb of sequence")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The long branches are gone and the groups are the same. A tree that changes this much when you remove bad data was
    telling you about the data, not about the viruses.

    ## 4. Parsimony: trees from characters, not distances

    Distances throw information away. **Parsimony** keeps the sequences: given a tree shape, label the internal nodes so
    that the total number of changes along the branches is as small as possible. That is Sankoff's algorithm, and it is
    exactly the dynamic programming of A05 run over a tree instead of a grid: cost of each letter at each node from the
    leaves up, then a choice from the root down.
    """)


@app.cell
def _(mo):
    pars_in = mo.ui.text_area("4\n4->CAAATCCC\n4->ATTGCGAC\n5->CTGCGCTG\n5->ATGGACGA\n6->4\n6->5", label="Leaves and tree (the book's example)", rows=7)
    pars_in
    return (pars_in,)


@app.cell
def _(mo, pars_in, small_parsimony):
    _n, *_rows = [l.strip() for l in pars_in.value.splitlines() if l.strip()]
    _edges, _leaves = [], []
    for _l in _rows:
        _u, _v = (x.strip() for x in _l.split("->"))
        if _v.isdigit(): _edges.append((int(_u), int(_v)))
        else: _leaves.append(_v); _edges.append((int(_u), len(_leaves) - 1))
    pars_score, pars_labels = small_parsimony(int(_n), _edges, _leaves)
    mo.vstack([mo.md(f"**{pars_score} changes** over the whole tree. The reconstructed ancestral sequences:"),
               mo.md("```\n" + "\n".join(f"node {u}: {s}" for u, s in sorted(pars_labels.items()) if u >= len(_leaves)) + "\n```"),
               mo.md("```\n" + "\n".join(f"{pars_labels[u]} -> {pars_labels[v]}: {sum(a != b for a, b in zip(pars_labels[u], pars_labels[v]))}" for u, v in _edges) + "\n```")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Parsimony has a known weakness, and it is the same one UPGMA has: when two lineages change fast, their shared
    *changes* look like shared ancestry. Modern work uses likelihood or Bayesian models (RAxML, IQ-TREE, BEAST) which
    model the rate of change directly, but they all compute the same kind of sum over a tree.

    ## 5. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick07 = bench.picker(7)
    pick07
    return bench, pick07


@app.cell
def _(bench, pick07):
    form07, view07 = bench.editor(pick07.value)
    view07
    return (form07,)


@app.cell
def _(bench, form07, pick07):
    bench.result(pick07.value, form07)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A neighbour-joining tree has a branch of length −0.3. What does that mean?",
                ["A bug", "The distances do not fit any tree exactly, and the algebra can give a negative length", "The sequences are identical", "The matrix is not symmetric"], 1,
                "Negative branches are a signal that the data are not additive. Most software sets them to zero and says so."),
        ui.quiz("Why does the Zika tree here use k-mer distances rather than alignment?",
                ["They are more accurate", "34 × 10 kb alignments would take hours in Python, and the tree only needs distances", "Alignment cannot handle viruses", "To avoid gaps"], 1,
                "It is a practical shortcut; a real analysis aligns first (MAFFT) and then uses a substitution model."),
        mo.md("## Limits"), ui.limitations("A07"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Build the Zika tree with UPGMA as well. Which groups change, and does the Oceania clade still sit at the base?
    2. Change K from 10 to 20 in the distance. At which k do the distances stop separating close genomes?
    3. Remove the Jukes-Cantor correction and use the raw difference. How does the tree change for the most distant pairs, and why?
    4. **Real tools:** MAFFT and IQ-TREE or RAxML, BEAST for dated trees, Nextstrain for the whole pipeline this example came from.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A07

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A07.py` and marked with `pixi run grade A07`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA07, viewA07 = panel.editor("A07")
    viewA07
    return (formA07,)


@app.cell(hide_code=True)
def _(formA07, panel):
    panel.result("A07", formA07)


if __name__ == "__main__":
    app.run()
