import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A04 Antibiotic sequencing")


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
    ui.header("A04 · How do we sequence an antibiotic? Brute force, tamed", 55, [
        "read a peptide from the masses of its fragments",
        "see why branch and bound turns an impossible search into an easy one",
        "handle a noisy spectrum with a leaderboard, and find non-standard amino acids with the convolution",
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A different kind of sequencing

    Most antibiotics made by bacteria are peptides, but not the kind a ribosome makes. Tyrocidine and gramicidin are
    **cyclic** and contain amino acids that no genetic code spells, so you cannot read them off DNA. What you can do is
    smash many copies in a mass spectrometer and weigh the pieces.

    A cyclic peptide of n amino acids has n(n−1) fragments, plus the empty one and the whole. The list of their masses is
    the **theoretical spectrum**. The puzzle runs backwards: given the masses, find the peptide.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch04 import MASS, MASSES, convolution, convolution_sequencing, cyclic_score, cyclic_spectrum, cyclopeptide_sequencing, leaderboard_sequencing, linear_spectrum

    peptide_in = mo.ui.text("NQEL", label="A peptide (one letter per amino acid)")
    peptide_in
    return (
        MASS,
        MASSES,
        convolution,
        cyclic_score,
        cyclic_spectrum,
        cyclopeptide_sequencing,
        leaderboard_sequencing,
        linear_spectrum,
        peptide_in,
    )


@app.cell
def _(MASS, cyclic_spectrum, linear_spectrum, mo, peptide_in):
    _p = "".join(c for c in peptide_in.value.upper() if c in MASS) or "NQEL"
    cyclic, linear = cyclic_spectrum(_p), linear_spectrum(_p)
    mo.vstack([mo.md(f"**{_p}**, mass {sum(MASS[a] for a in _p)} Da. Its cyclic spectrum has {len(cyclic)} masses and its linear spectrum {len(linear)}:"),
               mo.md(f"cyclic: `{' '.join(map(str, cyclic))}`\n\nlinear: `{' '.join(map(str, linear))}`"),
               mo.md(f"The difference is the {len(cyclic) - len(linear)} fragments that wrap around the end, such as the piece `{_p[-1] + _p[0]}`.")])
    return cyclic, linear


@app.cell(hide_code=True)
def _(C, cyclic, linear, plt):
    _fig, _ax = plt.subplots(figsize=(9, 2.4)); _ax.vlines(cyclic, 0, 1, color=C["blue"]); _ax.vlines(linear, 0, -1, color=C["orange"])
    _ax.set(xlabel="Mass (Da)", yticks=[-0.5, 0.5], ylim=(-1.3, 1.3)); _ax.set_yticklabels(["linear", "cyclic"]); _ax.axhline(0, color="k", lw=0.8); _ax.set_title("Every fragment is one line"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Why brute force fails, and what to do instead

    With 18 distinct masses, there are $18^n$ peptides of length n: 34 million at n = 6, and $10^{12}$ at n = 10.

    The saving idea is that a **prefix of the answer is itself consistent**. Every fragment of a shorter peptide is also
    a fragment of the full one, so if a partial peptide produces a mass that the spectrum does not contain, no extension
    of it can ever be right. Grow peptides one amino acid at a time and throw away the ones that already fail.
    """)


@app.cell
def _(mo):
    bb = mo.ui.slider(3, 6, value=4, label="Length of the hidden peptide", show_value=True)
    bb
    return (bb,)


@app.cell
def _(
    MASS,
    MASSES,
    bb,
    cyclic_spectrum,
    cyclopeptide_sequencing,
    linear_spectrum,
    mo,
    np,
    pd,
):
    _rng = np.random.default_rng(bb.value)
    hidden = "".join(_rng.choice(list("GASPVTCILNDKQEMHFRYW"), bb.value))
    _spectrum = cyclic_spectrum(hidden); _have = {m for m in _spectrum}
    _grow, _rows = [[]], []
    while _grow:
        _grow = [p + [a] for p in _grow for a in MASSES]
        _before = len(_grow)
        _grow = [p for p in _grow if sum(p) <= max(_spectrum) and set(linear_spectrum(p)) <= _have]
        _rows.append({"length": len(_grow[0]) if _grow else len(_rows) + 1, "all extensions": _before, "survive the check": len(_grow), "without pruning": 18 ** (len(_rows) + 1)})
    branch_table = pd.DataFrame(_rows)
    _found = cyclopeptide_sequencing(_spectrum)
    mo.vstack([mo.md(f"The hidden peptide was **{hidden}** (masses `{'-'.join(str(MASS[a]) for a in hidden)}`). Branch and bound finds **{len(_found)}** peptides with exactly this spectrum, all rotations or reflections of it."),
               mo.ui.table(branch_table, selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The last column is the search that never finishes; the one before it is the search that does. Nothing clever is going
    on: a check that a growing answer is still possible, applied early.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Taming the search", [
        (r"|\text{Cyclospectrum}|=n(n-1)+2", "A cyclic peptide of n amino acids has n(n − 1) sub-peptides, plus the empty one and the whole."),
        (r"\#\{\text{peptides of mass } m\}\approx k\,C^{\,m}", "The number of candidates grows exponentially with the mass, so listing them all is hopeless."),
        (r"\text{branch: } P\to P+a\quad\text{for each of the 18 masses } a", "Grow candidates one amino acid at a time."),
        (r"\text{bound: keep } P \text{ only if } \text{LinearSpectrum}(P)\subseteq\text{Spectrum}", "A peptide whose own pieces are not all in the spectrum can never be extended to the answer. Drop it at once."),
        (r"\text{Score}(P)=|\text{Spectrum}(P)\cap\text{Spectrum}|", "Real spectra have missing and false masses, so demand agreement, not containment."),
        (r"\text{keep the best } N \text{ candidates, with ties}", "The leaderboard: a heuristic. It is fast and can lose the right answer."),
        (r"\text{count } s_i-s_j \text{ for all pairs},\quad 57\le s_i-s_j\le200", "Convolution: frequent differences between masses are the amino acids actually present, including unusual ones."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Real spectra are noisy

    A real spectrometer misses fragments and adds peaks that belong to nothing. Now no peptide matches exactly, so
    "consistent" has to become "scores well", and the pruning rule becomes a **leaderboard**: keep the best N partial
    peptides at each round, with ties.
    """)


@app.cell
def _(mo):
    noise = mo.ui.dictionary({
        "miss": mo.ui.slider(0.0, 0.5, step=0.05, value=0.15, label="Fragments missed", show_value=True),
        "false": mo.ui.slider(0.0, 0.5, step=0.05, value=0.15, label="False peaks added", show_value=True),
        "N": mo.ui.slider(5, 100, step=5, value=25, label="Leaderboard size N", show_value=True),
    })
    mo.hstack(list(noise.values()), justify="start", gap=1.5)
    return (noise,)


@app.cell
def _(
    MASS,
    cyclic_score,
    cyclic_spectrum,
    leaderboard_sequencing,
    mo,
    noise,
    np,
):
    TYROCIDINE = "VKLFPWFNQY"                                                    # tyrocidine B1, the book's example
    _rng2 = np.random.default_rng(1); _true = cyclic_spectrum(TYROCIDINE)
    _kept = [m for m in _true if m in (0, max(_true)) or _rng2.random() > noise.value["miss"]]
    _junk = [int(_rng2.integers(57, max(_true))) for _ in range(int(len(_true) * noise.value["false"]))]
    noisy_spectrum = sorted(_kept + _junk)
    _found2 = leaderboard_sequencing(noise.value["N"], noisy_spectrum)
    _as_text = "-".join(map(str, _found2))
    truth_masses = [MASS[a] for a in TYROCIDINE]
    _rot = any(_found2 == truth_masses[i:] + truth_masses[:i] or _found2 == (truth_masses[i:] + truth_masses[:i])[::-1] for i in range(len(truth_masses)))
    mo.vstack([mo.md(f"Tyrocidine B1 is **{TYROCIDINE}**, masses `{'-'.join(map(str, truth_masses))}`, total {sum(truth_masses)} Da. "
                     f"From a spectrum of {len(noisy_spectrum)} masses ({len(_true) - len(_kept)} missing, {len(_junk)} false) the leaderboard returns `{_as_text}`."),
               mo.callout("The right peptide, up to rotation and direction." if _rot else
                          f"Not the right peptide. Its score against the spectrum is {cyclic_score(_found2, noisy_spectrum)}, against {cyclic_score(truth_masses, noisy_spectrum)} for the true one — "
                          + ("so the search lost it: raise N." if cyclic_score(_found2, noisy_spectrum) < cyclic_score(truth_masses, noisy_spectrum) else "so the noise made a wrong peptide fit better. No search can fix that."),
                          kind="success" if _rot else "warn")])
    return noisy_spectrum, truth_masses


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two different failures hide behind one wrong answer, and the message above separates them:

    - **The search lost the peptide.** A larger N keeps it. This is the price of trimming.
    - **The data prefer the wrong peptide.** Then the method is working correctly and the experiment is not good enough.

    Telling these apart is worth doing for any method with a beam width, a candidate list or a cut-off.

    ## 4. The convolution: finding unexpected amino acids

    Cyclic antibiotics contain amino acids outside the standard twenty. If you only ever extend by the usual masses, you
    cannot find them. But the differences between masses in the spectrum are themselves fragment masses, and the common
    ones are the amino acids that are actually there.
    """)


@app.cell
def _(C, MASS, MASSES, convolution, mo, noisy_spectrum, pd, plt, truth_masses):
    _conv = convolution(noisy_spectrum)
    _counts = pd.Series(_conv).value_counts()
    _counts = _counts[(_counts.index >= 57) & (_counts.index <= 200)]
    _fig, _ax = plt.subplots(figsize=(9, 2.8)); _ax.bar(_counts.index, _counts.values, width=1.6, color=[C["blue"] if m in MASSES else C["orange"] for m in _counts.index])
    for _m in _counts.index[:8]: _ax.annotate({v: k for k, v in sorted(MASS.items())}.get(_m, "?"), (_m, _counts[_m]), ha="center", va="bottom", fontsize=8)
    _ax.set(xlabel="Difference between two masses (Da)", ylabel="Times seen", title="Blue: a standard amino acid mass. Orange: not one.")
    mo.vstack([_fig, mo.md(f"The ten most frequent differences are `{', '.join(map(str, _counts.index[:10]))}`. Tyrocidine's own amino acids are `{', '.join(map(str, sorted(set(truth_masses))))}`.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `convolution_sequencing` (BA4I) takes the top M differences as its alphabet and runs the leaderboard with them, so it
    can propose residues outside the standard twenty. Tyrocidines do contain one, ornithine. The spectra here are simulated.

    ## 5. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick04 = bench.picker(4)
    pick04
    return bench, pick04


@app.cell
def _(bench, pick04):
    form04, view04 = bench.editor(pick04.value)
    view04
    return (form04,)


@app.cell
def _(bench, form04, pick04):
    bench.result(pick04.value, form04)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why does the growing search compare partial peptides by their LINEAR score, not the cyclic one?",
                ["It is faster to compute", "A partial peptide is not a cycle yet, so its wrap-around fragments do not exist", "The cyclic score is always larger", "To avoid ties"], 1,
                "Scoring a prefix as if it were circular would count fragments the real molecule cannot produce."),
        ui.quiz("A spectrum of a 10-residue peptide has 92 masses instead of 92 = 10 × 9 + 2. Two masses are equal. This means",
                ["An error in the machine", "Two different fragments weigh the same", "The peptide is linear", "A missing fragment"], 1,
                "Mass is all you measure: I and L are identical at 113, K and Q at 128, and different pieces can coincide."),
        mo.md("## Limits"), ui.limitations("A04"),
        mo.accordion({"Exercises": mo.md(r"""
    1. At miss = 0.3 and false = 0.3, find the smallest N that still recovers tyrocidine. Run it a few times: is the answer stable?
    2. Add a fake amino acid of mass 110 into tyrocidine and see whether `convolution_sequencing` finds it.
    3. BA4D counts peptides of a given mass. Plot the count against the mass from 100 to 1,500 on a log axis. What is the growth rate?
    4. **Real tools:** Mascot, SEQUEST, MaxQuant, OpenMS; for cyclic peptides, CycloNovo and Dereplicator.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A04

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A04.py` and marked with `pixi run grade A04`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA04, viewA04 = panel.editor("A04")
    viewA04
    return (formA04,)


@app.cell(hide_code=True)
def _(formA04, panel):
    panel.result("A04", formA04)


if __name__ == "__main__":
    app.run()
