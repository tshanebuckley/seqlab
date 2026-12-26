import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="36 Proteomics II")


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
    ui.header("36 · Proteomics II: modifications, isobaric labels and data-independent acquisition", 70, [
        "say what a variable modification costs a database search",
        "find the fragment ions that tell two modification sites apart, and score the evidence",
        "explain isobaric labelling and why its ratios are compressed",
        "measure precursor purity in a real scan",
        "explain how data-independent acquisition trades simple spectra for complete sampling",
    ], ["purity_mzml", "bsa_fasta"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 35 identified unmodified peptides one precursor at a time and quantified them without labels. Three extensions carry most of today's proteomics: **post-translational modifications** (what state is the protein in?), **isobaric labels** such as TMT (many samples in one run) and **data-independent acquisition**, DIA (no stochastic precursor picking). Each solves one problem of notebook 35 and brings its own.

    The modification and DIA sections use simulated spectra, clearly marked; the precursor-purity section uses a real scan.

    ## 1. Modifications multiply the search

    A modification changes a residue's mass: phosphate adds 79.96633 to serine, threonine or tyrosine; acetyl 42.01057 to lysine; oxidation 15.99491 to methionine. A search engine told to *allow* a modification must try every combination of modified sites on every peptide.
    """)


@app.cell
def _(mo):
    from seqlab.projects import p36, p35

    bsa_peptides = p35.digest(p35.bsa(), 1, 6, 30)
    mod_ui = mo.ui.dictionary({"res": mo.ui.dropdown({"Phosphorylation (S, T, Y)": "STY", "Oxidation (M)": "M", "Both": "STYM", "Acetylation (K)": "K"}, value="Phosphorylation (S, T, Y)", label="Variable modification"), "max": mo.ui.slider(0, 5, value=3, label="Most modified sites per peptide", show_value=True)})
    mo.hstack(list(mod_ui.values()), justify="start", gap=2)
    return bsa_peptides, mod_ui, p35, p36


@app.cell(hide_code=True)
def _(C, bsa_peptides, mod_ui, np, p36, plt):
    _forms = np.array([p36.modified_forms(p, mod_ui.value["res"], mod_ui.value["max"]) for p in bsa_peptides]); _fig, _ax = plt.subplots(figsize=(8, 2.9))
    _ax.plot(range(6), [sum(p36.modified_forms(p, mod_ui.value["res"], k) for p in bsa_peptides) / len(bsa_peptides) for k in range(6)], "o-", color=C["blue"]); _ax.plot(mod_ui.value["max"], _forms.sum() / len(bsa_peptides), "o", color=C["orange"], ms=11); _ax.set(yscale="log", xlabel="Most modified sites per peptide", ylabel="Candidates per peptide (mean)", title=f"{len(bsa_peptides)} tryptic peptides of serum albumin become {_forms.sum():,} candidates")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A larger search space has three costs. Random matches get better (more candidates per spectrum), so the score needed for a given false discovery rate rises, and true identifications near the threshold are lost. Modified forms of one peptide share most of their fragments, so some decoys are not independent of targets. And search time grows. This is why searches allow a few chosen modifications, and why "open" searches that allow any mass shift need their own statistics.

    ## 2. Which site? Site-determining ions

    Finding *that* a peptide is phosphorylated is easier than finding *where*. Two candidate sites give spectra that are identical except for the fragments that contain one site and not the other.
    """)


@app.cell
def _(mo):
    site_ui = mo.ui.dictionary({"pep": mo.ui.text("LVNESTEFAK", label="Peptide"), "a": mo.ui.slider(0, 12, value=4, label="Candidate site A (0-based)", show_value=True), "b": mo.ui.slider(0, 12, value=5, label="Candidate site B", show_value=True),
                                "found": mo.ui.slider(0, 100, step=10, value=70, label="True fragments detected (%, simulated)", show_value=True), "noise": mo.ui.slider(0, 80, step=5, value=20, label="Noise peaks (simulated)", show_value=True)})
    mo.hstack([mo.vstack([site_ui["pep"], site_ui["found"], site_ui["noise"]]), mo.vstack([site_ui["a"], site_ui["b"]])], justify="start", gap=3)
    return (site_ui,)


@app.cell(hide_code=True)
def _(C, mo, np, p35, p36, plt, site_ui):
    _pep = "".join(c for c in site_ui.value["pep"].upper() if c in p35.MONO) or "LVNESTEFAK"; _a, _b = sorted((min(site_ui.value["a"], len(_pep) - 1), min(site_ui.value["b"], len(_pep) - 1)))
    if _a == _b: _b = min(_a + 1, len(_pep) - 1); _a = _b - 1
    _fa, _fb = p36.fragments(_pep, _a), p36.fragments(_pep, _b); _det = p36.site_determining_ions(_pep, _a, _b); _r = np.random.default_rng(0)
    _true = np.array([v for v in _fa.values() if _r.random() < site_ui.value["found"] / 100]); _spec = np.sort(np.r_[_true, _r.uniform(100, max(_fa.values()) + 50, site_ui.value["noise"])])       # the truth is site A
    _match = lambda ions: sum(np.abs(_spec - m).min() <= 0.02 for m in ions) if len(_spec) else 0
    _ka, _kb = _match([_fa[i] for i in _det]), _match([_fb[i] for i in _det]); _p = min(1, len(_spec) * 0.04 / (max(_fa.values()) - 50)); _sa, _sb = p36.localisation_score(len(_det), _ka, _p), p36.localisation_score(len(_det), _kb, _p)
    _fig, _ax = plt.subplots(figsize=(11, 3)); _ax.vlines(_spec, 0, 1, color=C["light"], lw=0.8)
    for _nm in _det: _ax.vlines(_fa[_nm], 0, 1.25, color=C["blue"], lw=1.5); _ax.text(_fa[_nm], 1.28, _nm, ha="center", fontsize=7, color=C["blue"]); _ax.vlines(_fb[_nm], 0, -0.25, color=C["orange"], lw=1.5); _ax.text(_fb[_nm], -0.4, _nm, ha="center", fontsize=7, color=C["orange"])
    _ax.set(xlabel="m/z", yticks=[], ylim=(-0.55, 1.5), title=f"{_pep}: the {len(_det)} site-determining ions. Blue (above): if the phosphate is on {_pep[_a]}{_a + 1}. Orange (below): if on {_pep[_b]}{_b + 1}"); _ax.spines[["left"]].set_visible(False)
    mo.vstack([_fig, mo.hstack([mo.stat(f"{_ka} of {len(_det)}", label=f"Matched, site {_pep[_a]}{_a + 1}", caption=f"score {_sa:.0f}"), mo.stat(f"{_kb} of {len(_det)}", label=f"Matched, site {_pep[_b]}{_b + 1}", caption=f"score {_sb:.0f}"), mo.stat(f"{_sa - _sb:+.0f}", label="Difference", caption="about 20 or more is usually taken as localised")], justify="start", gap=2),
               mo.md(f"Grey: a simulated spectrum in which the phosphate is truly on {_pep[_a]}{_a + 1}. The score is −10·log10 of the chance of that many matches among {len(_det)} ions when a random peak hits with probability {_p:.3f}.")])


@app.cell(hide_code=True)
def _(mo, np, stats, ui):
    loc_map, _view = ui.formula_map({
        "tail": dict(tex=r"P=\sum_{i=\tangle{k}}^{\tangle{n}}\binom{\tangle{n}}{i}\,\tangle{p}^{\,i}\,(1-\tangle{p})^{\tangle{n}-i}", symbol="P", fn=lambda n, k, p: float(stats.binom.sf(min(k, n) - 1, n, p)), label="chance of k or more random matches"),
        "score": dict(tex=r"\text{score}=-10\log_{10}\use{tail}", symbol="s", fn=lambda tail: float(-10 * np.log10(max(tail, 1e-300))), label="localisation score"),
    }, dict(n=ui.num(8, 1, 30, 1, "n", "site-determining ions"), k=ui.num(6, 0, 30, 1, "k", "of them matched"), p=ui.num(0.05, 0.005, 0.5, 0.005, "p", "chance that a random peak matches", 3)))
    mo.vstack([mo.md("**The score, term by term.** It is a binomial tail on a log scale: every 10 points is a factor of ten in the chance of doing that well by accident. Try n = 2 and k = 2, the case of neighbouring sites: the best possible score is 26, and one missed ion drops it to 10."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the two candidate sites apart: more ions separate them. Put them on neighbouring residues, as in the default: a single b ion and a single y ion carry all the evidence. Lower the share of detected fragments or add noise, and the difference between the two scores shrinks to nothing. Then the honest report is "one phosphate on S5 or T6", not a site. Many published site lists report the best-scoring site without that test; stretches of neighbouring serines and threonines are where they go wrong.

    ## 3. Isobaric labels and ratio compression

    Label-free comparison runs each sample separately, and every run misses different peptides (notebook 35). **Isobaric tags** (TMT, iTRAQ) solve this: peptides of each sample get a chemical tag; the tags of all samples have the same total mass, so the same peptide from ten samples behaves as one ion, selected and fragmented together. On fragmentation each tag releases a **reporter ion** of a different mass, and the reporter intensities give the amounts in the ten samples. No missing values within a set, and ten samples in the time of one.

    The weakness is in the phrase "selected together". The instrument isolates a window about one m/z unit wide, and everything in it is fragmented. Other peptides in the window add their reporters to yours. Since most peptides do not change between samples, the contamination pulls every ratio towards 1:

    $$
    \text{observed ratio}=\frac{p\cdot r+(1-p)}{p+(1-p)}=p\,r+(1-p)
    $$

    where $r$ is the true ratio and $p$ the **purity**: the share of the isolated signal that belongs to your peptide.
    """)


@app.cell(hide_code=True)
def _(mo, np, ui):
    tmt_map, _view = ui.formula_map({
        "obs": dict(tex=r"r_{obs}=\tangle{p}\cdot\tangle{r}+(1-\tangle{p})", fn=lambda p, r: p * r + (1 - p), label="ratio the reporters show"),
        "lfc": dict(tex=r"\log_2 r_{obs}=\log_2(\use{obs})", symbol=r"\log_2 r_{obs}", fn=lambda obs: float(np.log2(obs)), label="on the log scale"),
    }, dict(p=ui.num(0.7, 0, 1, 0.01, "p", "purity", 2), r=ui.num(4.0, 0.1, 20, 0.1, "r", "true ratio", 1)))
    mo.vstack([mo.md("**Drag the purity down.** A true four-fold change (log2 = 2) at 70% purity reads as about three-fold. Note that compression is not a constant factor: it depends on each peptide's neighbours."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Purity in a real scan

    Purity can be measured from the MS1 scan taken just before: of all signal inside the isolation window, how much is the target and its isotope peaks? One real MS1 scan and the five precursors the instrument picked from it:
    """)


@app.cell
def _(mo, p36):
    ms1_mz, ms1_int, precursors = p36.load_purity_scans()
    width_ui = mo.ui.slider(0.2, 3, step=0.1, value=1.0, label="Isolation half-width (m/z)", show_value=True)
    pick_ui = mo.ui.slider(0, len(precursors) - 1, value=1, label="Precursor", show_value=True)
    mo.hstack([pick_ui, width_ui], justify="start", gap=2)
    return ms1_int, ms1_mz, pick_ui, precursors, width_ui


@app.cell(hide_code=True)
def _(C, mo, ms1_int, ms1_mz, np, p36, pd, pick_ui, plt, precursors, width_ui):
    _m, _z = precursors[pick_ui.value]; _w = width_ui.value; _sel = np.abs(ms1_mz - _m) <= _w + 1.5; _k = np.arange(-6, 12); _iso = _m + _k * 1.00335 / _z
    _own = (np.abs(ms1_mz[:, None] - _iso[None]) / _iso[None] * 1e6 <= 10).any(1); _in = np.abs(ms1_mz - _m) <= _w; _fig, _ax = plt.subplots(figsize=(10, 3))
    _ax.axvspan(_m - _w, _m + _w, color=C["gold"], alpha=0.18, label="Isolation window"); _ax.vlines(ms1_mz[_sel & ~_own], 0, ms1_int[_sel & ~_own], color=C["orange"], lw=1.6, label="Other ions"); _ax.vlines(ms1_mz[_sel & _own], 0, ms1_int[_sel & _own], color=C["blue"], lw=2.2, label="Target and its isotopes")
    _ax.set(xlabel="m/z", ylabel="Intensity", title=f"Precursor {_m:.3f}, charge {_z}"); _ax.legend(fontsize=8)
    _pur = [p36.precursor_purity(ms1_mz, ms1_int, m, z, _w) for m, z in precursors]
    mo.vstack([_fig, mo.ui.table(pd.DataFrame({"precursor m/z": [round(m, 3) for m, _ in precursors], "charge": [z for _, z in precursors], "purity": np.round(_pur, 2), "a true 4-fold change would read as": [f"{p36.compressed_ratio(4, p):.1f}-fold" for p in _pur]}), selection=None, show_column_summaries=False),
               mo.md("The window width is set here, not read from the file. Real instruments use about ±0.4 to ±1.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In one scan, purity runs from complete to about half. A narrower window helps and costs signal. Other remedies: a second round of isolation and fragmentation (MS3, "SPS"), which removes most interference at the cost of speed and sensitivity; gas-phase separation by ion mobility; and filtering out low-purity spectra. Reported TMT fold changes are lower bounds in size, and comparisons of fold changes between proteins are not safe.

    Tags also contain isotopic impurities: each channel leaks a few percent into its neighbours. The manufacturer's table for the reagent batch gives the matrix, and solving a small linear system removes the leak (a task in the project).

    A further limit: more samples than tags need several sets, and each set identifies different peptides, so missing values return **between sets**, together with a batch effect per set. A common reference sample in every set is the standard remedy.

    ## 4. Data-independent acquisition

    Data-dependent acquisition (notebook 35) picks the strongest precursors, which differ from run to run. DIA picks nothing: it steps through wide windows (say 25 m/z units each) covering the whole range, fragmenting **everything** in each, and repeats the cycle every few seconds. Every peptide is fragmented in every cycle, in every run: far fewer missing values, and quantification from fragment signals over time.

    The cost is that each spectrum is a mixture of all peptides in the window. Identification turns the search around: for each peptide in a library, extract the chromatograms of its expected fragments and ask whether they **rise and fall together** at the expected retention time.
    """)


@app.cell
def _(mo):
    dia_ui = mo.ui.dictionary({"others": mo.ui.slider(0, 40, value=12, label="Other peptides in the same window (simulated)", show_value=True), "amount": mo.ui.slider(0, 100, step=5, value=100, label="Target amount relative to the others (%)", show_value=True)})
    mo.hstack(list(dia_ui.values()), justify="start", gap=2)
    return (dia_ui,)


@app.cell
def _(dia_ui, np, p35):
    def simulate_dia(n_others, amount, seed=0, cycles=60):
        """Fragment chromatograms in one DIA window: a target peptide eluting at cycle 30, and other peptides at random times (simulated)."""
        r = np.random.default_rng(seed); t = np.arange(cycles); target = np.sort(p35.fragment_mz("LVNELTEFAK"))[4:14]; shape = lambda c, w: np.exp(-0.5 * ((t - c) / w) ** 2)
        signal = {round(m, 2): amount / 100 * r.uniform(0.3, 1) * shape(30, 3) for m in target}
        for _ in range(n_others):
            centre, width = r.uniform(0, cycles), r.uniform(2, 4)
            for m in r.uniform(200, 1200, 12): signal[round(m, 2)] = signal.get(round(m, 2), 0) + r.uniform(0.3, 1) * shape(centre, width)
            if r.random() < 0.3: m = r.choice(target); signal[round(m, 2)] = signal[round(m, 2)] + r.uniform(0.2, 0.8) * shape(centre, width)      # now and then, interference on one of the target's own fragments
        return t, {m: v + r.normal(0, 0.02, cycles) for m, v in signal.items()}, [round(m, 2) for m in target]

    dia_t, dia_signal, dia_target = simulate_dia(dia_ui.value["others"], dia_ui.value["amount"])
    dia_x = np.array([dia_signal[m] for m in dia_target]); dia_corr = np.corrcoef(dia_x[:, 22:39])
    return dia_corr, dia_signal, dia_t, dia_target, dia_x


@app.cell(hide_code=True)
def _(C, dia_corr, dia_signal, dia_t, dia_target, dia_x, np, plt):
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.4)); _all = np.array(list(dia_signal.values())); _ax[0].vlines(list(dia_signal), 0, _all[:, 30], color=C["light"], lw=0.8); _ax[0].vlines(dia_target, 0, dia_x[:, 30], color=C["blue"], lw=1.8); _ax[0].set(xlabel="m/z", ylabel="Intensity", title=f"One spectrum at the target's apex: {len(dia_signal)} fragment masses")
    for _row in dia_x: _ax[1].plot(dia_t, _row, lw=1)
    _ax[1].axvspan(22, 38, color=C["gold"], alpha=0.15); _ax[1].set(xlabel="Cycle (time)", ylabel="Intensity", title="Chromatograms of the target's 10 fragments")
    _med = np.median(dia_corr, axis=1); _ax[2].bar(range(len(_med)), _med, color=[C["blue"] if v > 0.7 else C["orange"] for v in _med]); _ax[2].axhline(0.7, color="k", ls="--", lw=0.8); _ax[2].set(xlabel="Fragment", ylabel="Median correlation with the other fragments", ylim=(-0.5, 1.05), title=f"{(_med > 0.7).sum()} of {len(_med)} fragments co-elute")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In a single spectrum (left) the target's fragments are ten masses among more than a hundred, and nothing marks them as belonging together. Over time (middle) they share one peak shape, which is the evidence. Fragments that carry interference from another peptide (orange, right) have a different shape and are left out of the quantification. Raise the number of other peptides, or lower the target's amount: the co-elution evidence fades, and with it the identification.

    What DIA changes in practice: the identification statistics now rest on a score built from co-elution, retention time and fragment ratios, with decoys made for the library; results depend on the library (measured, or predicted from sequence by a neural network); and "no missing values" partly becomes "values reported for signals that are noise", so check how a tool fills in what it did not confidently detect.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Allowing phosphorylation on S, T and Y in a search will, at a fixed false discovery rate,", ["Always increase identifications", "Raise the score threshold, so some unmodified peptides near the threshold are lost", "Not change unmodified identifications", "Remove the need for decoys"], 1, "More candidates per spectrum means better random matches."),
        ui.quiz("A phosphopeptide has candidate sites on neighbouring residues S5 and T6. How many b ions can distinguish them?", ["None", "One: b5", "All of them", "Five"], 1, "Only the b ion that ends between the two sites contains one and not the other."),
        ui.quiz("A protein's TMT ratio between two conditions is 1.8. The true ratio is most likely", ["Exactly 1.8", "At least 1.8: co-isolated peptides compress ratios towards 1", "Smaller than 1.8", "Unrelated"], 1, "Interference adds equal signal to both channels."),
        ui.quiz("In DIA, the main evidence that a set of fragment signals comes from one peptide is that they", ["Have the right masses", "Rise and fall together at the expected retention time", "Are the most intense", "Appear in the MS1 scan"], 1, "Masses alone match by chance in a mixed spectrum; co-elution does not."),
        mo.md("## Limits"), ui.limitations("36"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For the BSA peptides, how many candidates does a search with phosphorylation (up to 3) and oxidation (up to 2) together have? Why is it more than the sum?
    2. For the peptide `TSPSYSPTSPSYSPTSPSK`, list all pairs of candidate sites that are separated by only two site-determining ions.
    3. A protein is quantified from five peptides with purities 0.9, 0.8, 0.6, 0.5 and 0.3 and a true ratio of 4. What does the median of the observed ratios say? What would you weight by?
    4. In the DIA simulation, halve the window (half as many other peptides). How much lower can the target's amount go before fewer than six fragments co-elute?
    5. Make a decoy for the DIA target by shuffling its sequence, and score its fragments in the same simulated data. How often does a decoy reach six co-eluting fragments?
    6. **Real tools:** MaxQuant and FragPipe (PTM-Shepherd, open search); PTMProphet, Ascore, phosphoRS; MSstatsTMT, `TMTpro` correction tables; DIA-NN, Spectronaut, OpenSWATH, Skyline; Prosit and MS2PIP for predicted libraries.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form36, view36 = panel.editor("P36")
    view36
    return (form36,)


@app.cell(hide_code=True)
def _(form36, panel):
    panel.result("P36", form36)


if __name__ == "__main__":
    app.run()
