import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="34 Perturb-seq")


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
    ui.header("35 · Perturb-seq: a CRISPR screen read out cell by cell", 55, [
        "assign guide RNAs to cells and see what the threshold decides",
        "check whether a knockout shows in the target's own RNA",
        "use non-targeting guides to test the test before trusting any discovery",
        "recover a signalling pathway from the similarity of knockout effects",
        "show that many cells carrying a guide are not perturbed, and what that does to effect sizes",
    ], ["perturbseq_thp1"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 43 covered pooled CRISPR screens, where the readout is one number per guide (how many cells survive), and worked out the power of a single-cell screen on simulated data. Here is a real one.

    In **Perturb-seq** a pool of cells is infected with a library of guide RNAs so that most cells receive one guide. Each cell is then sequenced: its transcriptome, and the guide it carries. Every cell is a small experiment, and the cells with non-targeting guides are the controls, grown in the same dish.

    The data are from Papalexi et al. 2021: THP-1 cells (a human monocyte line) stimulated with interferon-γ, with Cas9 knockouts of 26 genes thought to regulate the immune checkpoint protein PD-L1. This copy ships with the `sceptre` software; it keeps all 20,729 cells and 110 guides, and 299 of the genes.
    """)


@app.cell
def _():
    from seqlab.projects import p35

    screen = p35.load_screen(); genes = screen["genes"]; guides = screen["guides"]; guide_target = screen["guide_target"]; targets = sorted(set(guide_target) - {p35.CONTROL})
    top_share = screen["guide_counts"].max(1) / screen["guide_counts"].sum(1); n_seen = (screen["guide_counts"] > 0).sum(1)
    return genes, guide_target, guides, n_seen, p35, screen, targets, top_share


@app.cell(hide_code=True)
def _(genes, guide_target, guides, mo, np, p35, screen, targets):
    mo.md(f"**{len(screen['counts']):,} cells**, {len(genes)} genes, **{len(guides)} guides**: three or four against each of {len(targets)} genes, and {int((guide_target == p35.CONTROL).sum())} non-targeting ones. "
          f"A cell has a median of {np.median(screen['total']):.0f} counts over the kept genes and {np.median(screen['guide_counts'].sum(1)):.0f} guide counts. The cells come from {len(set(screen['replicate']))} replicate cultures.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Which guide is in which cell?

    The guide library is sequenced with the transcriptome, so guide counts carry the same ambient noise as any droplet data (notebook 29): free guide molecules end up in droplets with cells that never carried them.
    """)


@app.cell
def _(mo):
    threshold_ui = mo.ui.slider(1, 30, 1, value=5, label="Counts needed to call a guide present", show_value=True)
    threshold_ui
    return (threshold_ui,)


@app.cell
def _(guide_target, np, p35, pd, screen, threshold_ui):
    assigned_at = p35.assign_guides(screen["guide_counts"], threshold_ui.value); n_present = (screen["guide_counts"] >= threshold_ui.value).sum(1)
    guide = p35.assign_guides(screen["guide_counts"], 5); has_guide = guide >= 0; target = np.where(has_guide, guide_target[np.maximum(guide, 0)], ""); control = target == p35.CONTROL
    cells_per_target = pd.Series(target[has_guide]).value_counts()
    return (
        assigned_at,
        cells_per_target,
        control,
        guide,
        has_guide,
        n_present,
        target,
    )


@app.cell(hide_code=True)
def _(
    C,
    assigned_at,
    cells_per_target,
    control,
    has_guide,
    mo,
    n_present,
    n_seen,
    np,
    p35,
    plt,
    threshold_ui,
    top_share,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5))
    _ax[0].hist(top_share, bins=40, color=C["blue"]); _ax[0].set(xlabel="Share of a cell's guide counts from its top guide", ylabel="Cells", title="One guide dominates in most cells")
    _k = np.arange(0, 6); _ax[1].bar(_k, [(np.minimum(n_present, 5) == k).mean() for k in _k], color=[C["grey"], C["blue"]] + [C["orange"]] * 4); _ax[1].set_xticks(_k, ["0", "1", "2", "3", "4", "5+"]); _ax[1].set(xlabel=f"Guides with at least {threshold_ui.value} counts", ylabel="Share of cells", title="Guides called per cell")
    mo.vstack([_fig, mo.md(f"If any count at all meant presence, only {(n_seen == 1).mean():.0%} of cells would have a single guide, and the median cell would have {np.median(n_seen):.0f}. But the top guide holds a median of {np.median(top_share):.0%} of a cell's guide counts: the rest is background. "
                           f"At a threshold of **{threshold_ui.value}** counts, **{(assigned_at >= 0).mean():.0%}** of cells have exactly one guide, {(n_present == 0).mean():.0%} have none and {(n_present > 1).mean():.0%} have several (two cells in one droplet, or a cell infected twice). "
                           f"The rest of the notebook uses a threshold of 5 and only cells with one guide: {int(has_guide.sum()):,} cells, of which {int(control.sum()):,} carry a non-targeting guide and a median of {cells_per_target.drop(p35.CONTROL).median():.0f} carry a guide against each target gene.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Did the knockout reach the RNA?

    Cas9 cuts DNA. The repair leaves small insertions or deletions, which usually destroy the protein. The RNA may or may not disappear: a broken transcript is often degraded, but not always. Nine of the target genes are among the kept genes, so their own RNA can be checked.
    """)


@app.cell
def _(control, genes, p35, pd, screen, target, targets):
    L = p35.log_normalise(screen["counts"], screen["total"]); on_target = []
    for _t in [t for t in targets if t in set(genes)]:
        _j = list(genes).index(_t); _a = target == _t
        on_target.append(dict(target=_t, cells=int(_a.sum()), rna_relative_to_control=(screen["counts"][_a, _j].sum() / screen["total"][_a].sum()) / (screen["counts"][control, _j].sum() / screen["total"][control].sum()),
                              detected_in_knockout=(screen["counts"][_a, _j] > 0).mean(), detected_in_control=(screen["counts"][control, _j] > 0).mean()))
    on_target = pd.DataFrame(on_target).sort_values("rna_relative_to_control").reset_index(drop=True)
    return L, on_target


@app.cell(hide_code=True)
def _(mo, on_target):
    mo.vstack([mo.ui.table(on_target.assign(rna_relative_to_control=on_target.rna_relative_to_control.map("{:.2f}".format), detected_in_knockout=on_target.detected_in_knockout.map("{:.0%}".format), detected_in_control=on_target.detected_in_control.map("{:.0%}".format)), selection=None, page_size=10),
               mo.md(f"Every target's RNA is lower in its knockout cells, but by very different amounts: {on_target.target[0]} falls to {on_target.rna_relative_to_control[0]:.0%} of the control level and {on_target.target[1]} to {on_target.rna_relative_to_control[1]:.0%}, "
                     f"while {int((on_target.rna_relative_to_control > 0.55).sum())} of the {len(on_target)} keep more than 55%. With a knockout, a modest drop in RNA does not mean the knockout failed, and it does not show that it worked. "
                     "(With CRISPR interference, which blocks transcription, the target's RNA is the direct readout.)")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Test the test first

    Before asking what the knockouts do, ask whether the test can be trusted. The experiment contains its own answer: nine guides that target nothing. Compare the cells of one non-targeting guide with the cells of the other eight, for every gene. Nothing is different, so a correct test returns uniform p-values: 5% below 0.05, 0.1% below 0.001.

    Two common tests on the same log-normalised values: Welch's t-test and the Mann-Whitney rank test.
    """)


@app.cell
def _(L, control, guide, guide_target, np, p35, pd, screen, stats):
    controls = np.flatnonzero(guide_target == p35.CONTROL); tested = (screen["counts"][control] > 0).mean(0) >= 0.02
    null_t = p35.control_pvalues(L, guide, controls)[:, tested].ravel()
    null_rank = np.stack([stats.mannwhitneyu(L[guide == c], L[control & (guide != c)], axis=0).pvalue for c in controls])[:, tested].ravel()
    calibration = pd.DataFrame({name: {"tests": len(p), "below 0.05": (p < 0.05).mean(), "below 0.01": (p < 0.01).mean(), "below 0.001": (p < 0.001).mean(), "smallest p": p.min()} for name, p in (("Welch t-test", null_t), ("Mann-Whitney", null_rank))}).T
    return calibration, null_rank, null_t, tested


@app.cell(hide_code=True)
def _(C, calibration, mo, np, null_rank, null_t, plt):
    _fig, _ax = plt.subplots(figsize=(4.6, 4)); _e = -np.log10((np.arange(len(null_t)) + 0.5) / len(null_t))
    _ax.plot(_e, -np.log10(np.sort(null_t)), ".", color=C["orange"], ms=4, label="Welch t-test"); _ax.plot(_e, -np.log10(np.sort(null_rank)), ".", color=C["blue"], ms=4, label="Mann-Whitney"); _ax.plot([0, _e.max()], [0, _e.max()], color=C["grey"], lw=0.8)
    _ax.set(xlabel="Expected −log10 p", ylabel="Observed −log10 p", title="Non-targeting against non-targeting"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.vstack([mo.ui.table(calibration.assign(**{c: calibration[c].map("{:.2%}".format) for c in ("below 0.05", "below 0.01", "below 0.001")}, **{"smallest p": calibration["smallest p"].map("{:.1e}".format)}).astype({"tests": int}).reset_index(names="test"), selection=None),
               mo.md(f"Over {len(null_t):,} comparisons in which nothing differs, the t-test gives p < 0.001 in **{(null_t < 0.001).mean():.2%}** of cases, {(null_t < 0.001).mean() / 0.001:.0f} times too often; the rank test in {(null_rank < 0.001).mean():.2%}. "
                     f"Near 0.05 both look acceptable ({(null_t < 0.05).mean():.1%} and {(null_rank < 0.05).mean():.1%}). The problem is in the tail, which is exactly where discoveries are made once thousands of tests are corrected for. "
                     "The values are mostly zeros with a few counts, far from the bell shape the t-test assumes, and a handful of cells with high counts can produce a tiny p-value. "
                     "This check costs nothing and is specific to the data at hand. The sections below use the rank test. The `sceptre` method, which these data ship with, goes further: it models the counts with the cell's depth and replicate as covariates and gets its p-values by resampling which cells carry the guide.")])], widths=[1, 1.5])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What each knockout does
    """)


@app.cell
def _(
    L,
    control,
    genes,
    guide,
    guide_target,
    np,
    p35,
    pd,
    stats,
    target,
    targets,
    tested,
    ui,
):
    effects = pd.DataFrame({t: p35.effect_profile(L, target == t, control) for t in targets}, index=genes); p_rank = pd.DataFrame({t: stats.mannwhitneyu(L[target == t], L[control], axis=0).pvalue for t in targets}, index=genes)
    changed = pd.Series({t: int((ui.bh(p_rank[t].to_numpy()[tested]) < 0.05).sum()) for t in targets}).sort_values(ascending=False); quiet = changed[changed <= 2]
    guide_agreement = {}
    for _t in targets:
        _g = [i for i in np.flatnonzero(guide_target == _t) if (guide == i).sum() >= 30]; _e = np.array([p35.effect_profile(L, guide == i, control) for i in _g])
        guide_agreement[_t] = np.corrcoef(_e)[np.triu_indices(len(_g), 1)].mean() if len(_g) > 1 else np.nan
    guide_agreement = pd.Series(guide_agreement)
    return changed, effects, guide_agreement, quiet


@app.cell(hide_code=True)
def _(C, changed, guide_agreement, mo, plt, quiet, targets, tested):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8)); _ax[0].bar(range(len(changed)), changed, color=C["blue"]); _ax[0].set_xticks(range(len(changed)), changed.index, rotation=90, fontsize=7); _ax[0].set(ylabel=f"Genes changed (of {int(tested.sum())}, 5% FDR)", title="A few knockouts do a lot, most do nothing visible")
    _ax[1].scatter(changed, guide_agreement[changed.index], color=C["blue"], s=22)
    for _t in changed.index[:6]: _ax[1].annotate(_t, (changed[_t], guide_agreement[_t]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    _ax[1].set(xlabel="Genes changed", ylabel="Mean correlation between guides of one target", title="Independent guides agree where there is an effect")
    mo.vstack([_fig, mo.md(f"{changed.index[0]}, {changed.index[1]}, {changed.index[2]} and {changed.index[3]} each change {changed.iloc[3]} to {changed.iloc[0]} of the {int(tested.sum())} tested genes. **{len(quiet)} of the {len(targets)} knockouts change two genes or fewer.** "
                           "For those, the data cannot say whether the gene does not matter in these cells, the guides did not cut, or the affected genes are among the thousands not kept in this copy. "
                           f"The guides are the replicates that matter. Each target has three or four guides with different sequences, and therefore different off-target sites. Where a knockout has an effect, its guides give the same profile "
                           f"(mean correlation {guide_agreement[changed.index[:4]].mean():.2f} for the top four); where it has none, they do not ({guide_agreement[quiet.index].mean():.2f} for the quiet ones). An effect seen with one guide only is suspect.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. A pathway from the data

    Each knockout has a profile: its effect on every gene. If two genes work in the same pathway, removing either should do the same thing, so their profiles should correlate. No prior knowledge goes in.
    """)


@app.cell
def _(changed, effects, np, tested):
    active = list(changed.index[changed >= 10]); profile_r = effects.loc[tested, active].corr()
    from scipy.cluster import hierarchy
    order = [active[i] for i in hierarchy.leaves_list(hierarchy.linkage(effects.loc[tested, active].T.to_numpy(), "average", metric="correlation"))]; profile_r = profile_r.loc[order, order]
    _m = profile_r.to_numpy().copy(); np.fill_diagonal(_m, np.nan); partners = {t: profile_r.columns[np.nanargmax(_m[i])] for i, t in enumerate(order)}
    block = [t for t in order if np.nanmax(_m[order.index(t)]) > 0.8]; block_r = profile_r.loc[block, block].to_numpy()[np.triu_indices(len(block), 1)]
    return block, block_r, order, profile_r


@app.cell(hide_code=True)
def _(block, block_r, mo, order, plt, profile_r):
    _fig, _ax = plt.subplots(figsize=(5.2, 4.4)); _im = _ax.imshow(profile_r, cmap="RdBu_r", vmin=-1, vmax=1); _ax.set_xticks(range(len(order)), order, rotation=90, fontsize=8); _ax.set_yticks(range(len(order)), order, fontsize=8)
    for _i in range(len(order)):
        for _j in range(len(order)): _ax.text(_j, _i, f"{profile_r.iloc[_i, _j]:.1f}", ha="center", va="center", fontsize=6, color="w" if abs(profile_r.iloc[_i, _j]) > 0.6 else "k")
    _ax.set_title("Correlation between knockout profiles", fontsize=10); _fig.colorbar(_im, ax=_ax, shrink=0.8)
    mo.hstack([_fig, mo.md(f"One block stands out: **{', '.join(block)}**, with correlations between {block_r.min():.2f} and {block_r.max():.2f}. These are the two chains of the interferon-γ receptor, the kinase bound to it and the transcription factor it activates: "
                           "the textbook interferon-γ pathway. The cells were stimulated with interferon-γ, and cutting the signal at any of these points leaves them in the same unstimulated state. "
                           f"The screen was never told that these genes belong together.\n\nThe other active knockouts ({', '.join(t for t in order if t not in block)}) resemble the block much less: their largest correlation with a member of it is {max(profile_r.loc[t, block].max() for t in order if t not in block):.2f}. "
                           "Grouping perturbations by the similarity of their effects is how large screens (thousands of genes) assign unknown genes to pathways.")], widths=[1, 1.1])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Not every cell with a guide is perturbed

    A guide in a cell does not guarantee a knockout. Cas9 may not have cut, or the repair may have left the reading frame intact, or only one of the gene's copies was hit. To see this cell by cell, build a **pathway score**: take the 30 genes that respond most to one knockout of the block, and sum them with their effects as weights. Scale it so that control cells sit at 0 and that knockout's cells at 1.

    The weights come from the JAK2 knockout, so JAK2 cells are not a fair test of the score. The other three members of the block are: no cell of theirs was used to build it.
    """)


@app.cell
def _(L, control, effects, mo, p35, target, targets):
    score = p35.pathway_score(L, effects["JAK2"].to_numpy(), control, target == "JAK2", 30); cut = 0.5
    score_ui = mo.ui.dropdown([t for t in ["IFNGR1", "IFNGR2", "STAT1", "IRF1", "STAT2", "ATF2", "JAK2"] if t in targets], value="IFNGR1", label="Knockout")
    score_ui
    return cut, score, score_ui


@app.cell
def _(
    L,
    control,
    cut,
    effects,
    genes,
    guide,
    guide_target,
    guides,
    np,
    pd,
    score,
    score_ui,
    target,
):
    by_guide = pd.DataFrame([dict(guide=guides[i], target=guide_target[i], cells=int((guide == i).sum()), median_score=np.median(score[guide == i]), responding=(score[guide == i] > cut).mean()) for i in range(len(guides)) if guide_target[i] in ("IFNGR1", "IFNGR2", "STAT1") and (guide == i).sum() >= 30])
    responding = {t: (score[target == t] > cut).mean() for t in ("IFNGR1", "IFNGR2", "STAT1")}; false_rate = (score[control] > cut).mean()
    _a = target == score_ui.value; _gene = effects["JAK2"].abs().idxmax(); _j = list(genes).index(_gene)
    diluted = dict(gene=_gene, all_cells=L[_a, _j].mean() - L[control, _j].mean(), responding_only=L[_a & (score > cut), _j].mean() - L[control, _j].mean(), share=(score[_a] > cut).mean())
    return by_guide, diluted, false_rate, responding


@app.cell(hide_code=True)
def _(
    C,
    by_guide,
    control,
    cut,
    diluted,
    mo,
    np,
    plt,
    score,
    score_ui,
    target,
):
    _fig, _ax = plt.subplots(figsize=(6.2, 3.6)); _b = np.linspace(-1.5, 2.5, 41)
    _ax.hist(score[control], bins=_b, density=True, color=C["grey"], alpha=0.75, label="Non-targeting guide"); _ax.hist(score[target == score_ui.value], bins=_b, density=True, color=C["orange"], alpha=0.65, label=f"{score_ui.value} guide"); _ax.axvline(cut, color="k", ls="--", lw=0.8)
    _ax.set(xlabel="Interferon-γ pathway score (0 = control, 1 = JAK2 knockout)", ylabel="Density", title=f"{score_ui.value}: {diluted['share']:.0%} of guided cells beyond the dashed line"); _ax.legend(fontsize=8)
    mo.hstack([_fig, mo.ui.table(by_guide.assign(median_score=by_guide.median_score.round(2), responding=by_guide.responding.map("{:.0%}".format)), selection=None, page_size=12)], widths=[1.2, 1])


@app.cell(hide_code=True)
def _(by_guide, cut, diluted, false_rate, mo, responding, score_ui):
    mo.md(f"The cells with a guide against a pathway gene form two groups: one at the knockout position and one that sits with the controls. Taking a score above {cut} as responding, "
          f"**{responding['IFNGR1']:.0%}** of IFNGR1-guided cells, {responding['IFNGR2']:.0%} of IFNGR2-guided and {responding['STAT1']:.0%} of STAT1-guided cells respond, against {false_rate:.0%} of control cells. Between {1 - max(responding.values()):.0%} and {1 - min(responding.values()):.0%} of the guided cells are **escapers**. "
          f"Guides differ: among those against the receptor, the share of responding cells runs from {by_guide.responding[by_guide.target != 'STAT1'].min():.0%} to {by_guide.responding[by_guide.target != 'STAT1'].max():.0%}.\n\n"
          f"Escapers dilute every estimate. For the selected knockout ({score_ui.value}), the most responsive gene, {diluted['gene']}, changes by {diluted['all_cells']:.2f} (log scale) averaged over all guided cells and by {diluted['responding_only']:.2f} in the responding cells alone. "
          "The first number describes the experiment (guide efficiency included), the second is closer to what losing the gene does. Methods such as Mixscape, introduced with these data, classify cells in this way before estimating effects. "
          "One caution: selecting cells by a score and then measuring the genes in that score is circular, so the second number is an upper bound and a clean estimate needs held-out genes or held-out cells.")


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Most cells show counts for three or four different guides. The sensible reading is that",
                ["each cell was infected several times", "one guide is real and the others are background, so a count threshold or a mixture model is needed", "the guides recombined", "the library is contaminated"], 1,
                "The top guide holds most of the counts. Free guide RNA in the suspension adds a few counts of others, as ambient RNA does for genes."),
        ui.quiz("Comparing one non-targeting guide with the others gives p < 0.001 ten times more often than expected. What does this say?",
                ["That guide has an off-target effect", "The test is miscalibrated on these data, and discoveries made with it at small p-values include too many false ones", "The data are too small", "Nothing, since 5% are below 0.05"], 1,
                "With nine guides and hundreds of genes all showing the excess, the test is at fault. The tail matters because multiple-testing thresholds live there."),
        ui.quiz("A knockout changes many genes with guide 1 and nothing with guides 2 to 4, which have similar cell numbers. The cautious conclusion is",
                ["guide 1 is the only efficient guide", "an off-target effect of guide 1 until shown otherwise", "the gene is essential", "average the four guides"], 1,
                "Both are possible, but independent guides share the on-target site and not the off-target ones. Agreement between guides is the evidence for an on-target effect."),
        ui.quiz("30% of the cells carrying a guide are not perturbed. The average effect over all guided cells then",
                ["is unbiased", "underestimates the effect of losing the gene, by about 30%", "overestimates it", "has the wrong sign"], 1,
                "The average mixes perturbed cells with cells that behave like controls. It measures effect times efficiency."),
        mo.md("## Limits"), ui.limitations("35"),
        mo.accordion({"Exercises": mo.md("""
    1. Move the guide threshold to 1 and to 20 and rerun section 4 for JAK2. How do the number of cells and the number of changed genes move?
    2. Repeat the calibration check within one replicate at a time. Is the t-test better behaved when replicate is held fixed?
    3. Replace the rank test by a permutation test: shuffle which control cells are called "guide c" 1,000 times, with the mean difference as statistic. Is it calibrated in the tail?
    4. Build the pathway score from the IFNGR1 knockout instead and score the JAK2 cells. Do you get a similar share of escapers?
    5. Estimate the effect of the STAT1 knockout on PSMB9 from the responding cells, choosing those cells with a score that leaves PSMB9 out. How much of the difference between the two estimates in section 6 survives?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form35, view35 = panel.editor("P35")
    view35
    return (form35,)


@app.cell(hide_code=True)
def _(form35, panel):
    panel.result("P35", form35)


if __name__ == "__main__":
    app.run()
