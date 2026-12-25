import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A11 Peptides from spectra")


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
    ui.header("A11 · Was T. rex a big chicken? Matching spectra to proteomes", 55, [
        "turn a peptide into a vector and a spectrum into a path problem",
        "find the best peptide for a spectrum, and the best match in a whole proteome",
        "work out how surprising a match is, and why that question decides everything",
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The claim, and why it needed statistics

    In 2007 a group reported collagen peptides from a 68-million-year-old *Tyrannosaurus rex* bone, and said they
    resembled chicken. The data were a handful of mass spectra matched against a protein database. The argument that
    followed was not about chemistry: it was about whether matches that good happen by chance, given how many peptides a
    database contains.

    This chapter builds the matching, and then the statistics that decide whether a match means anything.

    ## 2. Peptides and spectra as vectors

    A peptide becomes a **binary vector**: as long as its total mass, with a 1 at the mass of every prefix (BA11C).
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch11 import MASS, align_modified, identify_peptide, peptide_vector, score, search_spectra, sequence_peptide, spectral_dictionary_probability, spectral_dictionary_size, vector_to_peptide, exact_dictionary_probability

    pep = mo.ui.text("GAS", label="A short peptide")
    pep
    return (
        MASS,
        align_modified,
        exact_dictionary_probability,
        identify_peptide,
        pep,
        peptide_vector,
        score,
        sequence_peptide,
        spectral_dictionary_size,
        vector_to_peptide,
    )


@app.cell
def _(MASS, mo, np, pep, peptide_vector, vector_to_peptide):
    _p = "".join(c for c in pep.value.upper() if c in MASS) or "GAS"
    vec = peptide_vector(_p)
    _pre = np.cumsum([MASS[a] for a in _p])
    mo.vstack([mo.md(f"**{_p}**, prefix masses `{list(_pre)}`, total {_pre[-1]} Da. Its vector has {len(vec)} entries and {sum(vec)} ones:"),
               mo.md("`" + " ".join(map(str, vec)) + "`"),
               mo.md(f"Reading it back gives `{vector_to_peptide(vec)}`, which is the same peptide up to the pairs that share a mass (I/L, K/Q).")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A real spectrum becomes a vector of the same shape, but with a **score** at each mass instead of a 0 or 1: large
    where a fragment was seen, negative where one was expected and missing. Finding the peptide is then: choose a path
    from 0 to the end, stepping by amino acid masses, that collects the largest total (BA11E). That is the longest path
    in a graph, which A05 already solved.
    """)


@app.cell
def _(mo):
    noise11 = mo.ui.dictionary({"len": mo.ui.slider(3, 9, value=5, label="Peptide length", show_value=True),
                                "noise": mo.ui.slider(0, 12, value=6, label="Noise in the spectrum", show_value=True)})
    mo.hstack(list(noise11.values()), justify="start", gap=2)
    return (noise11,)


@app.cell
def _(mo, noise11, np, peptide_vector, score, sequence_peptide):
    _rng = np.random.default_rng(4)
    hidden_peptide = "".join(_rng.choice(list("GASPVTCILNDKQEMHFRYW"), noise11.value["len"]))
    spectral = [int(_rng.integers(5, 13)) if v else int(_rng.integers(-noise11.value["noise"], 4)) for v in peptide_vector(hidden_peptide)]
    best_peptide = sequence_peptide(spectral)
    mo.vstack([mo.hstack([mo.stat(hidden_peptide, label="The peptide that made the spectrum"), mo.stat(best_peptide, label="Best-scoring peptide"),
                          mo.stat(f"{score(best_peptide, spectral)} vs {score(hidden_peptide, spectral)}", label="Scores")], justify="start", gap=2),
               mo.callout("The right peptide, up to I/L and K/Q." if score(best_peptide, spectral) == score(hidden_peptide, spectral) else
                          "The noise makes a different peptide score higher. No search can recover the right one from this spectrum.", kind="success" if score(best_peptide, spectral) == score(hidden_peptide, spectral) else "warn")])
    return best_peptide, hidden_peptide, spectral


@app.cell(hide_code=True)
def _(
    C,
    MASS,
    best_peptide,
    hidden_peptide,
    np,
    peptide_vector,
    plt,
    spectral,
):
    _fig, _ax = plt.subplots(figsize=(10, 2.8)); _x = np.arange(1, len(spectral) + 1)
    _ax.bar(_x, spectral, color=[C["blue"] if v else C["light"] for v in peptide_vector(hidden_peptide)], width=1.0)
    _p1 = np.cumsum([MASS[a] for a in best_peptide])
    _ax.plot(_p1, [spectral[i - 1] for i in _p1], "o", color=C["orange"], ms=7, mfc="none", label="Prefix masses of the best peptide")
    _ax.axhline(0, color="k", lw=0.8); _ax.set(xlabel="Mass (Da)", ylabel="Score", title="Blue bars: masses that the true peptide explains"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Searching a proteome

    In practice you do not sequence from nothing: you have a database of proteins and want the best-matching piece
    (BA11F). Slide a window whose total mass equals the spectrum's, and score it.
    """)


@app.cell
def _(mo, np):
    _rng2 = np.random.default_rng(11)
    PROTEOME = "".join(_rng2.choice(list("GASPVTCILNDKQEMHFRYW"), 20_000))
    plant_at = int(_rng2.integers(0, len(PROTEOME) - 10)); planted_peptide = PROTEOME[plant_at:plant_at + 8]
    hits = mo.ui.slider(0, 14, value=7, label="Noise in this spectrum", show_value=True)
    hits
    return PROTEOME, hits, plant_at, planted_peptide


@app.cell
def _(
    MASS,
    PROTEOME,
    hits,
    identify_peptide,
    mo,
    np,
    peptide_vector,
    plant_at,
    planted_peptide,
    score,
):
    _rng3 = np.random.default_rng(5)
    proteome_spectrum = [int(_rng3.integers(5, 13)) if v else int(_rng3.integers(-hits.value, 4)) for v in peptide_vector(planted_peptide)]
    found_peptide = identify_peptide(proteome_spectrum, PROTEOME)
    all_scores = []
    for _i in range(len(PROTEOME)):                                                 # every window whose total mass fits the spectrum
        _m = 0
        for _j in range(_i, min(_i + 25, len(PROTEOME))):
            _m += MASS[PROTEOME[_j]]
            if _m == len(proteome_spectrum): all_scores.append(score(PROTEOME[_i:_j + 1], proteome_spectrum))
            if _m >= len(proteome_spectrum): break
    all_scores = np.array([s for s in all_scores if s is not None])
    true_score = score(planted_peptide, proteome_spectrum)
    mo.hstack([mo.stat(planted_peptide, label=f"Planted at position {plant_at}"), mo.stat(found_peptide, label="Best in the proteome"),
               mo.stat(f"{score(found_peptide, proteome_spectrum)}", label="Its score"),
               mo.stat(f"{len(all_scores)}", label="Windows of the right mass", caption=f"in {len(PROTEOME):,} residues"),
               mo.stat(f"{int(np.median(all_scores))}", label="Median score of those")], justify="start", gap=1.5)
    return all_scores, proteome_spectrum, true_score


@app.cell(hide_code=True)
def _(C, all_scores, plt, true_score):
    _fig, _ax = plt.subplots(figsize=(8, 3)); _ax.hist(all_scores, bins=30, color=C["light"], label="Every window of the right total mass")
    _ax.axvline(true_score, color=C["orange"], lw=2, label=f"The planted peptide ({true_score})")
    _ax.set(xlabel="Score against the spectrum", ylabel="Windows", title="A score means nothing until you see this distribution"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. How surprising is a match?

    That histogram is the whole point. A score of 20 is excellent if nothing else exceeds 10, and meaningless if a
    thousand random peptides reach 20 too.

    The chapter computes this exactly rather than by shuffling. The **spectral dictionary** of a spectrum is the set of
    all peptides of the right mass scoring at least some threshold (BA11H), and its **probability** is the chance that a
    random peptide falls inside it (BA11I). Both come from one table: the number of ways, or the probability, of
    reaching mass i with score t. The probability is for a random string of amino acids starting at one position, and already
    includes the chance that some prefix has the right mass. So multiply it by the number of positions searched and you
    have the number of hits chance alone would give. The first box below compares that prediction with what this
    simulated proteome actually contains: move the threshold to 10 or 20 and they should roughly agree.

    One detail: the book's table, which Rosalind follows, keeps only scores from 0 to a maximum, and so leaves out peptides
    whose running score dips below zero. The counts below use that table; the probabilities use an exact version.
    """)


@app.cell
def _(mo):
    thr = mo.ui.slider(5, 80, step=5, value=40, label="Score threshold", show_value=True)
    thr
    return (thr,)


@app.cell
def _(
    PROTEOME,
    all_scores,
    exact_dictionary_probability,
    mo,
    proteome_spectrum,
    spectral_dictionary_size,
    thr,
    true_score,
):
    dict_size = spectral_dictionary_size(proteome_spectrum, thr.value, 90)
    dict_prob = exact_dictionary_probability(proteome_spectrum, thr.value)             # includes the chance of having the right mass at all
    mo.hstack([mo.stat(f"{dict_size:,}", label="Peptides scoring ≥ threshold", caption="of the right total mass"),
               mo.stat(f"{dict_prob:.1e}", label="Probability for a random peptide"),
               mo.stat(f"{dict_prob * len(PROTEOME):.2g}", label="Expected chance hits here", caption=f"observed: {int((all_scores >= thr.value).sum()) - int(true_score >= thr.value)}, not counting the planted one"),
               mo.stat(f"{dict_prob * 2e7:.2g}", label="Expected in a whole proteome", caption="about 2 × 10⁷ residues")], justify="start", gap=1.5)


@app.cell(hide_code=True)
def _(
    C,
    exact_dictionary_probability,
    mo,
    pd,
    plt,
    proteome_spectrum,
    true_score,
):
    _ts = list(range(10, int(true_score) + 8, 5))
    dictionary_curve = pd.DataFrame([{"threshold": _t, "expected in 2e7 residues": exact_dictionary_probability(proteome_spectrum, _t) * 2e7} for _t in _ts])
    _fig, _ax = plt.subplots(figsize=(7.5, 3))
    _ax.semilogy(dictionary_curve.threshold, dictionary_curve["expected in 2e7 residues"].clip(lower=1e-12), "o-", color=C["blue"])
    _ax.axhline(1, color=C["orange"], ls="--"); _ax.axvline(true_score, color=C["green"], ls=":", label=f"Score of the real match ({true_score})")
    _ax.set(xlabel="Score threshold", ylabel="Expected chance hits in a proteome", title="Below the dashed line, a hit is worth reporting"); _ax.legend(fontsize=8)
    _cross = next((int(r.threshold) for r in dictionary_curve.itertuples() if getattr(r, "_2") < 1), None)
    mo.vstack([_fig, mo.md(f"A proteome of 2 × 10⁷ residues throws up a chance match at score {_cross} about once. The real match scores **{true_score}**, which chance would produce "
                           f"**{exact_dictionary_probability(proteome_spectrum, int(true_score)) * 2e7:.2g}** times. That gap is what makes an identification believable, "
                           "and it is the same reasoning as the p-value of notebook 01 and the FDR of notebook 16: a score, a null distribution, and a count of how many hits chance alone would give.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Back to the dinosaur. With a handful of spectra and a large database, the question is whether the reported matches
    clear this bar, and that depends on the size of the database searched, on the quality of the spectra, and on whether
    contaminating modern protein could produce the same peptides. The original claim and the criticism of it both turn on
    that calculation rather than on the biology.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From a score to a probability", [
        (r"\vec P_j=1 \text{ if } j \text{ is a prefix mass of the peptide, else } 0", "A peptide becomes a vector with a 1 at each of its prefix masses."),
        (r"\text{Score}(P,S)=\vec P\cdot\vec S=\sum_{j}\vec P_j\,s_j", "Its score against a spectral vector is the sum of the spectrum's values at those masses."),
        (r"\text{size}(i,t)=\sum_{a}\text{size}\left(i-m_a,\ t-s_i\right)", "How many peptides of mass i score exactly t? Remove the last amino acid a: a shorter mass, and a score lower by the value at i."),
        (r"\text{prob}(i,t)=\sum_{a}\tfrac{1}{20}\,\text{prob}\left(i-m_a,\ t-s_i\right)", "The same recurrence with each amino acid weighted 1/20 gives the probability that a random peptide does so."),
        (r"p=\sum_{t\ge \text{threshold}}\text{prob}(m,t)", "The chance that a random peptide of the right mass scores at least as well as the match."),
        (r"E[\text{chance hits}]=p\times\#\{\text{positions in the proteome}\}", "A small p is not enough: multiply by how many places were tried. This is the number to judge a match by."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Modifications

    Real peptides are modified: phosphate adds 80 Da, oxidation 16, and so on. A modification shifts every prefix mass
    after it, so an unmodified search misses the peptide entirely. **Spectral alignment** (BA11J) allows up to k shifts of
    any size, which is a third dimension in the table: amino acids used, mass reached, modifications spent.
    """)


@app.cell
def _(mo):
    mod_pep = mo.ui.text("GASPV", label="Peptide"); mod_k = mo.ui.slider(0, 3, value=1, label="Modifications allowed", show_value=True)
    mo.hstack([mod_pep, mod_k], justify="start", gap=2)
    return mod_k, mod_pep


@app.cell
def _(MASS, align_modified, mo, mod_k, mod_pep, np, peptide_vector):
    _base = "".join(c for c in mod_pep.value.upper() if c in MASS) or "GASPV"
    _rng4 = np.random.default_rng(9); _v = peptide_vector(_base); _shift = int(_rng4.integers(6, 20)); _cut = int(_rng4.integers(1, len(_base)))
    _mass_before = sum(MASS[a] for a in _base[:_cut])
    _true_vec = _v[:_mass_before] + [0] * _shift + _v[_mass_before:]
    modified_spectrum = [int(_rng4.integers(5, 13)) if x else int(_rng4.integers(-4, 3)) for x in _true_vec]
    modified_best = align_modified(_base, modified_spectrum, mod_k.value)
    mo.vstack([mo.md(f"A modification of **+{_shift} Da** was put after position {_cut} of `{_base}`. Searching with at most {mod_k.value} modification(s) gives:"),
               mo.md(f"## `{modified_best}`" if modified_best else "## no answer"),
               mo.callout("Found it." if modified_best and f"+{_shift}" in modified_best else
                          "With no modification allowed, the peptide's total mass does not match the spectrum's length, so **no alignment exists at all** and the search returns nothing. That is the honest answer, and it is why an unmodified search misses modified peptides entirely rather than scoring them poorly." if not modified_best else
                          "The search placed the shift elsewhere; with this much noise several placements score equally.",
                          kind="success" if modified_best and f"+{_shift}" in modified_best else "warn")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick11 = bench.picker(11)
    pick11
    return bench, pick11


@app.cell
def _(bench, pick11):
    form23, view23 = bench.editor(pick11.value)
    view23
    return (form23,)


@app.cell
def _(bench, form23, pick11):
    bench.result(pick11.value, form23)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A peptide-spectrum match scores 14, and the spectral dictionary probability at 14 is 3e-9. The database has 2e7 positions. How many such hits would chance give?",
                ["None, the match is certain", "About 0.06, so the match is worth reporting", "About 60", "It cannot be computed"], 1,
                "3e-9 × 2e7 = 0.06 expected hits. Multiplying the per-peptide probability by the size of the search is the whole idea."),
        ui.quiz("Why does allowing modifications make a search less reliable, not just slower?",
                ["It uses more memory", "Every extra shift lets more random peptides fit, so the null distribution moves right", "The masses become wrong", "Prefixes are no longer unique"], 1,
                "Any search with more freedom finds better-looking matches by chance, and the threshold has to rise to compensate."),
        mo.md("## Limits"), ui.limitations("A11"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Raise the noise in section 2 until the right peptide is lost. At what point does the best score stop belonging to the truth?
    2. Plot the dictionary probability against the peptide's total mass. Why do longer peptides give more convincing matches?
    3. Implement BA11G and run it on several spectra at once. How does the threshold interact with the number of spectra searched?
    4. **Real tools:** MSFragger, Comet, MaxQuant, Percolator for rescoring, and target-decoy searching for the FDR.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A11

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A11.py` and marked with `pixi run grade A11`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA11, viewA11 = panel.editor("A11")
    viewA11
    return (formA11,)


@app.cell(hide_code=True)
def _(formA11, panel):
    panel.result("A11", formA11)


if __name__ == "__main__":
    app.run()
