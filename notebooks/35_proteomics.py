import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="35 Proteomics by mass spectrometry",
)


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
    return C, data, io, mo, np, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("35 · Proteomics: identifying and quantifying proteins by mass spectrometry", 90, [
        "follow a protein from digestion to a spectrum, and compute every mass on the way",
        "read an mzML file and tell MS1 from MS2",
        "identify peptides by matching spectra to a sequence database",
        "control false identifications with decoys",
        "go from peptide intensities to protein fold changes, and handle missing values honestly",
        "test for differences with few replicates, on a spike-in experiment where the truth is known",
    ], ["bsa_mzml", "bsa_fasta", "cptac_peptides"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sequencing counts molecules of nucleic acid. Proteins cannot be amplified or read base by base, so proteomics weighs them instead. The usual experiment ("bottom-up", "shotgun") has five steps:

    1. **Digest** the proteins into peptides with trypsin.
    2. **Separate** the peptides by liquid chromatography (LC): each leaves the column at its retention time.
    3. **Ionise** them and measure mass-to-charge ratios ($m/z$) of the intact peptides: an **MS1** scan.
    4. **Select** one peptide ion, break it, and measure the fragments: an **MS2** scan. The fragments reveal the sequence.
    5. **Match** MS2 spectra to peptides from a protein database; **quantify** from MS1 intensity.

    Algorithm notebooks A04 and A11 treat the idealised versions of steps 4 and 5. Here we do them on real spectra.

    ## 1. Masses

    A peptide's mass is the sum of its residues plus one water (the two chain ends). Mass spectrometers resolve isotopes, so we use **monoisotopic** masses: every atom as its lightest isotope.

    $$
    M=\sum_i m(\text{residue}_i)+m(\mathrm{H_2O}),\qquad \frac{m}{z}=\frac{M+z\,m_p}{z}
    $$

    with $m_p=1.007276$ the mass of a proton and $z$ the charge. A peptide of 1,500 Da appears at 1501.007 with one charge, 751.007 with two and 501.007 with three.
    """)


@app.cell
def _(mo):
    from seqlab.projects import p35

    peptide_in = mo.ui.text("LVNELTEFAK", label="Peptide")
    charge_in = mo.ui.slider(1, 4, value=2, label="Charge z", show_value=True)
    mo.hstack([peptide_in, charge_in], justify="start", gap=2)
    return charge_in, p35, peptide_in


@app.cell(hide_code=True)
def _(C, charge_in, mo, np, p35, peptide_in, plt, stats):
    _pep = "".join(ch for ch in peptide_in.value.upper() if ch in p35.MONO) or "PEPTIDE"; _M = p35.peptide_mass(_pep); _z = charge_in.value; _mz = (_M + _z * p35.PROTON) / _z
    _nC = sum(dict(G=2, A=3, S=3, P=5, V=5, T=4, C=5, L=6, I=6, N=4, D=4, Q=5, K=6, E=5, M=5, H=6, F=9, R=6, Y=9, W=11)[a] for a in _pep); _lam = _nC * 0.0107
    _fig, _ax = plt.subplots(figsize=(8.5, 2.7)); _k = np.arange(5); _h = stats.poisson.pmf(_k, _lam + 0.0037 * len(_pep) * 1.3)
    _ax.vlines(_mz + _k * 1.00335 / _z, 0, _h / _h.max(), color=C["blue"], lw=2.5); _ax.set(xlabel="m/z", ylabel="Relative intensity", title=f"{_pep}, charge {_z}: isotope peaks are {1.00335 / _z:.3f} apart", xlim=(_mz - 0.6, _mz + 4.4 / _z + 0.4))
    mo.vstack([mo.hstack([mo.stat(f"{_M:.4f}", label="Monoisotopic mass (Da)"), mo.stat(f"{_mz:.4f}", label=f"m/z at charge {_z}"), mo.stat(str(_nC), label="Carbon atoms")], justify="start", gap=2), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Isotopes give the charge away.** About 1.07% of carbon is ¹³C, one neutron heavier. A peptide with 50 carbons has a 42% chance of containing at least one, so each peptide appears as a cluster of peaks one neutron apart: $1.00335/z$ on the $m/z$ axis. Peaks 0.5 apart mean charge 2; 0.33 apart, charge 3. (The figure approximates the cluster with a Poisson distribution of heavy atoms.)

    **Accuracy** is quoted in parts per million: $\text{ppm}=10^6\,(m_\text{observed}-m_\text{theory})/m_\text{theory}$. At $m/z$ 750, 10 ppm is 0.0075.

    Note that cysteine is given as 160.03065, not 103.00919: samples are treated with iodoacetamide, which adds 57.02146 to every cysteine. A search that forgets this finds no cysteine-containing peptide.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mz_map, _view = ui.formula_map({
        "mz": dict(tex=r"\frac{m}{z}=\frac{\tangle{mass}+\tangle{z}\cdot 1.007276}{\tangle{z}}", symbol=r"m/z", fn=lambda mass, z: (mass + z * 1.007276) / z, label="where the peptide appears"),
        "iso": dict(tex=r"\Delta_{\text{isotope}}=\frac{1.00335}{\tangle{z}}", symbol=r"\Delta", fn=lambda z: 1.00335 / z, label="spacing of its isotope peaks"),
        "ppm": dict(tex=r"\text{ppm}=10^6\cdot\frac{\tangle{obs}-\use{mz}}{\use{mz}}", symbol=r"\text{ppm}", fn=lambda obs, mz: 1e6 * (obs - mz) / mz, label="error of an observed peak"),
    }, dict(mass=ui.num(1162.6234, 500, 3000, 0.0001, "M", "neutral mass (LVNELTEFAK)", 4), z=ui.num(2, 1, 4, 1, "z", "charge"), obs=ui.num(582.3300, 200, 1500, 0.0005, r"m_{obs}", "observed m/z", 4)))
    mo.vstack([mo.md("**From mass to peak to error.** Drag the observed value until the error is within 10 ppm. Then change the charge: the same peak is now far off, which is why the charge must be read from the isotope spacing first."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Digestion

    Trypsin cuts after lysine (K) and arginine (R), but not before proline. This makes peptides of convenient size that end in a basic residue, which holds a charge. Digestion is not perfect, so searches allow one or two **missed cleavages**.
    """)


@app.cell
def _(mo, p35):
    bsa = p35.bsa()
    missed_in = mo.ui.slider(0, 2, value=1, label="Missed cleavages allowed", show_value=True)
    missed_in
    return bsa, missed_in


@app.cell(hide_code=True)
def _(C, bsa, missed_in, np, p35, plt):
    _all = p35.digest(bsa, missed_in.value, 1, 200); _ok = p35.digest(bsa, missed_in.value, 6, 30); _len = np.array([len(p) for p in _all]); _cov = np.zeros(len(bsa), bool)
    for _p in _ok:
        _i = bsa.find(_p)
        while _i >= 0: _cov[_i:_i + len(_p)] = True; _i = bsa.find(_p, _i + 1)
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.1)); _ax[0].hist(_len, bins=np.arange(0, 62, 2), color=C["sky"]); _ax[0].axvspan(6, 30, color=C["orange"], alpha=0.15, label="Usually observable: 6 to 30 residues"); _ax[0].set(xlabel="Peptide length", ylabel="Peptides", title=f"{len(_all)} tryptic peptides of serum albumin"); _ax[0].legend(fontsize=8)
    _ax[1].fill_between(np.arange(len(bsa)), _cov, step="mid", color=C["blue"]); _ax[1].set(xlabel="Residue", yticks=[], title=f"{_cov.mean():.0%} of the protein lies in observable peptides")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Short peptides are not unique and long ones fly badly. With no missed cleavage, the stretches that fall into such peptides are invisible; set the slider to 0 to see them. Allowing missed cleavages covers them on paper, at the price of a larger search space. On paper is the important phrase: section 5 shows how much of this protein is actually identified.

    ## 3. A real run: what is in an mzML file

    mzML is the open format for mass-spectrometry data: XML with the peak lists stored as base64-encoded, often compressed, binary arrays. `io.read_mzml` decodes it in about forty lines. The file is a small LC-MS/MS run of a digest containing bovine serum albumin (BSA), from the OpenMS teaching material.
    """)


@app.cell
def _(data, io, mo, np):
    spectra = list(io.read_mzml(data.fetch("bsa_mzml")))
    ms1 = [s for s in spectra if s["level"] == 1]; ms2 = [s for s in spectra if s["level"] == 2]
    tic = np.array([s["intensity"].sum() for s in ms1]); rt1 = np.array([s["rt"] for s in ms1]) / 60
    mo.md(f"{len(ms1)} MS1 and {len(ms2)} MS2 spectra over {rt1.min():.0f} to {rt1.max():.0f} minutes. A typical MS1 scan has {int(np.median([len(s['mz']) for s in ms1]))} peaks, a typical MS2 scan {int(np.median([len(s['mz']) for s in ms2]))}.")
    return ms1, ms2, rt1, spectra, tic


@app.cell
def _(ms1, tic, ui):
    scan_pick, _scan_view = ui.play("MS1 scan (press play to watch the peptides come off the column)", len(ms1) - 1, value=int(tic.argmax()), step=2, ms=220)
    _scan_view
    return (scan_pick,)


@app.cell(hide_code=True)
def _(C, ms1, np, plt, rt1, scan_pick, tic):
    _s = ms1[int(scan_pick.value["value"])]; _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.4)); _ax[0].plot(rt1, tic, color=C["blue"], lw=0.9); _ax[0].axvline(_s["rt"] / 60, color=C["orange"]); _ax[0].set(xlabel="Retention time (min)", ylabel="Total ion current", title="Chromatogram")
    _ax[1].vlines(_s["mz"], 0, _s["intensity"], color=C["blue"], lw=0.7); _ax[1].set(xlabel="m/z", ylabel="Intensity", title=f"MS1 scan at {_s['rt'] / 60:.1f} min: intact peptides")
    _top = _s["mz"][_s["intensity"].argmax()]; _w = (_s["mz"] > _top - 1.2) & (_s["mz"] < _top + 3.2); _ax[2].vlines(_s["mz"][_w], 0, _s["intensity"][_w], color=C["blue"], lw=2); _d = np.diff(_s["mz"][_w][_s["intensity"][_w] > 0.1 * _s["intensity"][_w].max()])
    _ax[2].xaxis.set_major_locator(plt.MaxNLocator(4)); _ax[2].ticklabel_format(useOffset=False); _ax[2].set(xlabel="m/z", title=f"Zoom on the tallest peak ({_top:.3f})" + (f": spacing {np.median(_d):.3f}, so z ≈ {1.00335 / np.median(_d):.0f}" if len(_d) else "")); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The instrument repeats a cycle: one MS1 scan, then it picks the strongest ions, isolates each and fragments it (MS2). This is **data-dependent acquisition** (DDA). Its weakness is built in: which ions get picked depends on what else elutes at that moment, so a peptide identified in one run may be missed in the next. That is the origin of missing values in section 6.

    ## 4. Fragment spectra and peptide identification

    Collisions break a peptide mostly at its peptide bonds. A break after residue $i$ gives a **b ion** (the left piece) and a **y ion** (the right piece, which keeps the water):

    $$
    b_i=\sum_{j\le i}m_j+m_p,\qquad y_{n-i}=\sum_{j>i}m_j+m(\mathrm{H_2O})+m_p
    $$

    Neighbouring b ions differ by one residue mass, so a complete ladder spells the sequence. Real spectra have gaps and extra peaks, so instead of reading the sequence we ask the reverse question: **of all peptides in the database with the right total mass, whose predicted fragments match this spectrum best?**
    """)


@app.cell
def _(bsa, mo, ms2, p35, spectra):
    psm = p35.search(spectra, bsa, seed=0)
    psm_target = psm[psm.kind == "target"].sort_values("score", ascending=False)
    mo.md(f"Of {len(ms2)} MS2 spectra, **{len(psm)}** have a precursor mass within 10 ppm of a BSA or decoy peptide (carbamidomethylated cysteine, up to one missed cleavage). The rest come from other molecules in the sample: this file is not pure BSA, and we search one protein only.")
    return (psm_target,)


@app.cell
def _(mo, psm_target):
    psm_pick = mo.ui.slider(0, len(psm_target) - 1, value=0, label="Peptide-spectrum match (best first)", show_value=True)
    psm_pick
    return (psm_pick,)


@app.cell(hide_code=True)
def _(C, mo, np, p35, plt, psm_pick, psm_target, spectra):
    _r = psm_target.iloc[psm_pick.value]; _s = spectra[int(_r.spectrum)]; _pep = _r.peptide; _pre = np.cumsum([p35.MONO[a] for a in _pep]); _b = _pre[:-1] + p35.PROTON; _y = _pre[-1] - _pre[:-1] + p35.WATER + p35.PROTON
    _keep = np.argsort(-_s["intensity"])[:60]; _mz, _in = _s["mz"][_keep], _s["intensity"][_keep] / _s["intensity"].max(); _fig, _ax = plt.subplots(figsize=(11.5, 3.6)); _ax.vlines(_mz, 0, _in, color=C["light"], lw=1)
    for _ions, _col, _nm in ((_b, C["blue"], "b"), (_y, C["orange"], "y")):
        for _i, _t in enumerate(_ions):
            _d = np.abs(_mz - _t)
            if _d.min() <= 0.5: _j = _d.argmin(); _ax.vlines(_mz[_j], 0, _in[_j], color=_col, lw=1.8); _ax.text(_mz[_j], _in[_j] + 0.02, f"{_nm}{_i + 1 if _nm == 'b' else len(_pep) - _i - 1}", ha="center", fontsize=7, color=_col)
    _ax.set(xlabel="m/z", ylabel="Relative intensity", ylim=(0, 1.15), title=f"{_pep}  (charge {int(_r.charge)}, precursor m/z {_r.mz:.3f}, {_r.rt / 60:.1f} min): {int(_r.score)} of {2 * (len(_pep) - 1)} fragments matched within 0.5")
    mo.vstack([_fig, mo.md("Blue: b ions (from the left). Orange: y ions (from the right). Grey: unexplained peaks. Tryptic peptides end in K or R, which holds the charge, so the y series is usually the stronger one.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Our score is the simplest possible: the number of predicted b and y ions with a peak nearby, among the 60 strongest peaks. Real search engines weight by intensity, model several charge states and neutral losses, and convert the result into a probability, but the idea is this one.

    ## 5. How many identifications are wrong? Decoys

    Every spectrum gets a best match, right or wrong. To learn how often random matches reach a given score, search a **decoy** database of sequences that do not exist, alongside the real one. Here each tryptic peptide is shuffled, keeping its last residue: same mass, same composition, wrong sequence.

    A wrong match is equally likely to fall on a target or a decoy. So the decoys above a threshold estimate the false targets above it:

    $$
    \widehat{\text{FDR}}(c)=\frac{\#\{\text{decoys with score}\ge c\}}{\#\{\text{targets with score}\ge c\}}
    $$
    """)


@app.cell
def _(mo):
    decoy_seed = mo.ui.slider(0, 9, value=0, label="Decoy shuffle (random seed)", show_value=True)
    decoy_seed
    return (decoy_seed,)


@app.cell
def _(bsa, decoy_seed, np, p35, spectra):
    psm_run = p35.search(spectra, bsa, seed=decoy_seed.value)
    t_scores, d_scores = psm_run.score[psm_run.kind == "target"].to_numpy(), psm_run.score[psm_run.kind == "decoy"].to_numpy()
    cutoff = p35.fdr_threshold(t_scores, d_scores, 0.05)
    accepted = psm_run[(psm_run.kind == "target") & (psm_run.score >= (cutoff if cutoff is not None else 99))]
    covered = np.zeros(len(bsa), bool)
    for _p in accepted.peptide.unique(): covered[bsa.find(_p):bsa.find(_p) + len(_p)] = True
    return accepted, covered, cutoff, d_scores, t_scores


@app.cell(hide_code=True)
def _(C, accepted, covered, cutoff, d_scores, mo, np, plt, t_scores):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.4)); _b = np.arange(0, max(t_scores.max(), 1) + 2) - 0.5
    _ax[0].hist([t_scores, d_scores], bins=_b, color=[C["blue"], C["orange"]], label=[f"Target ({len(t_scores)})", f"Decoy ({len(d_scores)})"]); _ax[0].set(xlabel="Matched fragments", ylabel="Spectra", title="Best match per spectrum"); _ax[0].legend(fontsize=8)
    if cutoff is not None: _ax[0].axvline(cutoff - 0.5, color="k", ls="--")
    _c = np.arange(0, t_scores.max() + 1); _ax[1].plot(_c, [(d_scores >= c).sum() / max((t_scores >= c).sum(), 1) * 100 for c in _c], "o-", color=C["purple"]); _ax[1].axhline(5, color="k", ls="--", lw=0.8); _ax[1].set(xlabel="Score threshold", ylabel="Estimated FDR (%)", title="Decoys / targets above the threshold")
    mo.vstack([_fig, mo.md(f"At 5% FDR the threshold is **{cutoff}** matched fragments: **{len(accepted)}** spectra, **{accepted.peptide.nunique()}** distinct BSA peptides, covering **{covered.mean():.0%}** of the protein." if cutoff is not None else "No threshold reaches 5% FDR with this shuffle."),
               mo.accordion({"Accepted peptides": mo.ui.table(accepted.groupby("peptide").agg(spectra=("score", "size"), best=("score", "max"), minutes=("rt", lambda r: round(r.mean() / 60, 1))).reset_index().sort_values("best", ascending=False), selection=None, page_size=8, show_column_summaries=False)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the seed. The threshold and the number of accepted peptides change, because the estimate rests on a handful of decoys. With one protein and a hundred spectra, a 5% FDR is decided by one or two decoy matches. Real searches use whole proteomes and tens of thousands of spectra, which is what makes the estimate stable.

    Three things decoys do not fix:

    - **The database decides what can be found.** A peptide that is not in it (a variant, a modification you did not ask for, a contaminant such as keratin or the trypsin itself) is either missed or forced onto the best wrong answer.
    - **FDR at one level is not FDR at the next.** 1% wrong spectra becomes more than 1% wrong peptides and far more wrong proteins, because true matches pile onto the same proteins while false ones scatter. Each level needs its own control.
    - **Peptides are not proteins.** A peptide shared by several proteins or isoforms says only that one of them is present ("protein inference"). Results are reported for protein *groups*.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why counting decoys estimates the errors", [
        (r"\text{best match of a spectrum}\in\{\text{correct},\ \text{random}\}", "Every spectrum gets a best match. It is either the true peptide or the best of many wrong ones."),
        (r"P(\text{random match is a decoy})=P(\text{random match is a target})=\tfrac12", "Decoys have the same number, masses and composition as targets, so a wrong match falls on either with equal chance."),
        (r"\#\{\text{false targets}\ge c\}\approx\#\{\text{decoys}\ge c\}=D(c)", "So the decoys above a threshold count the false targets above it."),
        (r"\widehat{\text{FDR}}(c)=\frac{D(c)}{T(c)}", "Divide by all targets above the threshold."),
        (r"q(s)=\min_{c\le s}\widehat{\text{FDR}}(c)", "The q-value of a match: the smallest FDR at which it would still be accepted."),
        (r"\frac{\text{sd}(D)}{D}\approx\frac{1}{\sqrt{D}}", "D is a count. With 4 decoys the estimate is uncertain by half; with 400, by 5%. Small searches cannot have precise FDRs."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Quantification: a spike-in experiment

    Identification says what is there. Most questions are about how much, and how it changes. In **label-free quantification** the amount of a peptide is the area under its MS1 peak as it elutes.

    The CPTAC study 6 dataset is a benchmark with a known answer: the same yeast lysate in every sample, plus 48 human proteins (UPS1) spiked in at different concentrations. We compare the two lowest concentrations, 0.25 and 0.74 fmol per microlitre (samples 6A and 6B), a threefold step, three runs each. Every yeast protein is unchanged by construction; every UPS protein should be up by about $\log_2 3\approx1.6$.
    """)


@app.cell
def _(mo):
    from seqlab import omics

    pep, pep_protein, pep_ups = omics.load_cptac()
    runs_a, runs_b = [c for c in pep if c.startswith("6A")], [c for c in pep if c.startswith("6B")]
    mo.md(f"{len(pep):,} peptides × {pep.shape[1]} runs (log2 intensities from MaxQuant). {pep_ups.sum()} peptides belong to spiked human proteins. **{pep.isna().mean().mean():.0%}** of all values are missing.")
    return pep, pep_protein, pep_ups, runs_a, runs_b


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Missing values are not missing at random
    """)


@app.cell(hide_code=True)
def _(C, np, pep, pep_ups, plt, runs_a, runs_b):
    _mean = pep.mean(1); _nmiss = pep.isna().sum(1); _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.5)); _bins = np.linspace(_mean.min(), _mean.max(), 14); _mid = (_bins[:-1] + _bins[1:]) / 2
    _ax[0].plot(_mid, [pep[(_mean >= a) & (_mean < b)].isna().mean().mean() * 100 for a, b in zip(_bins[:-1], _bins[1:])], "o-", color=C["blue"]); _ax[0].set(xlabel="Mean log2 intensity when observed", ylabel="Values missing (%)", title="Weak peptides go missing")
    _ma, _mb = pep[runs_a].isna().sum(1), pep[runs_b].isna().sum(1); _w = 0.38
    for _j, (_sel, _nm, _c) in enumerate(((~pep_ups, "Yeast", C["grey"]), (pep_ups, "UPS (spiked)", C["orange"]))):
        _ax[1].bar(np.arange(7) + (_j - 0.5) * _w, [((_ma - _mb)[_sel] == k).mean() * 100 for k in range(-3, 4)], _w, color=_c, label=_nm)
    _ax[1].set_xticks(range(7), [str(k) for k in range(-3, 4)]); _ax[1].set(xlabel="Missing in the low condition minus missing in the high", ylabel="Peptides (%)", title="Spiked peptides vanish at low dose"); _ax[1].legend(fontsize=8)
    _ax[2].boxplot([pep[c].dropna() for c in pep], tick_labels=[c.replace("_", "\n") for c in pep], patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k"), showfliers=False); _ax[2].set(ylabel="log2 intensity", title="Runs differ in overall level"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A value is missing mostly because the signal was too weak to be picked or detected. So missingness carries information: a spiked peptide that is seen three times at the high dose and never at the low one is strong evidence of a change, and it is exactly the peptide a "complete cases only" analysis throws away. Filling the gaps with zeros or with the column mean is worse: zeros invent enormous fold changes, means erase real ones. There is no neutral choice. Here we keep peptides seen at least twice in each condition, and state what that loses.

    ### From peptides to proteins

    1. **Filter**: at least two values per condition.
    2. **Normalise**: subtract each run's median, assuming most proteins do not change (true here by construction; notebook 16 discusses when it fails).
    3. **Summarise**: a protein's value in a run is the median of its peptides' values.
    4. **Test** each protein.
    """)


@app.cell
def _(mo, pep, pep_protein, pep_ups, runs_a, runs_b):
    keep_pep = (pep[runs_a].notna().sum(1) >= 2) & (pep[runs_b].notna().sum(1) >= 2)
    norm = pep[keep_pep] - pep[keep_pep].median()
    prot = norm.groupby(pep_protein[keep_pep]).median()
    prot = prot[(prot[runs_a].notna().sum(1) >= 2) & (prot[runs_b].notna().sum(1) >= 2)]
    prot_ups = prot.index.str.contains("ups", case=False)
    lost_ups = pep_protein[pep_ups].nunique() - prot_ups.sum()
    mo.md(f"{keep_pep.sum():,} peptides pass the filter, giving **{len(prot):,} proteins**, of which **{prot_ups.sum()}** are spiked. {lost_ups} spiked proteins with at least one identified peptide were lost to the filter.")
    return prot, prot_ups


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Testing with three against three

    An ordinary t-test estimates each protein's variance from four degrees of freedom. Some variances come out tiny by chance and produce huge t-values; others come out large and hide real effects. The remedy is the one from notebook 16: **borrow strength across proteins.** Shrink each variance towards the typical one:

    $$
    \tilde s_g^2=\frac{d_0 s_0^2+d_g s_g^2}{d_0+d_g},\qquad \tilde t_g=\frac{\bar x_{B}-\bar x_{A}}{\tilde s_g\sqrt{1/n_A+1/n_B}}\sim t_{d_0+d_g}
    $$

    $s_0^2$ is the typical variance and $d_0$ says how many observations that prior knowledge is worth.
    """)


@app.cell
def _(mo):
    d0 = mo.ui.slider(0, 20, value=4, label="Prior degrees of freedom d₀ (0 = ordinary t-test)", show_value=True)
    d0
    return (d0,)


@app.cell
def _(d0, np, prot, runs_a, runs_b, stats, ui):
    n_a, n_b = prot[runs_a].notna().sum(1), prot[runs_b].notna().sum(1); dfree = n_a + n_b - 2
    lfc = prot[runs_b].mean(1) - prot[runs_a].mean(1)
    var = ((n_a - 1) * prot[runs_a].var(1) + (n_b - 1) * prot[runs_b].var(1)) / dfree
    shrunk = (d0.value * var.median() + dfree * var) / (d0.value + dfree)
    tstat = lfc / np.sqrt(shrunk * (1 / n_a + 1 / n_b))
    pval = 2 * stats.t.sf(np.abs(tstat), dfree + d0.value)
    qval = ui.bh(pval)
    hits = qval < 0.05
    return hits, lfc, pval, var


@app.cell(hide_code=True)
def _(C, hits, lfc, mo, np, plt, prot_ups, pval, var):
    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.7)); _ax[0].scatter(lfc[~prot_ups], -np.log10(pval[~prot_ups]), s=5, color=C["light"], label="Yeast (unchanged)"); _ax[0].scatter(lfc[prot_ups], -np.log10(pval[prot_ups]), s=20, color=C["orange"], label="UPS (spiked)")
    _ax[0].scatter(lfc[hits], -np.log10(pval[hits]), s=46, facecolors="none", edgecolors="k", lw=0.8, label="q < 0.05"); _ax[0].axvline(np.log2(3), color=C["orange"], ls=":", lw=1); _ax[0].set(xlabel="log2 fold change (high / low)", ylabel="−log10 p", title="Volcano plot"); _ax[0].legend(fontsize=7)
    _ax[1].hist([lfc[~prot_ups], lfc[prot_ups]], bins=np.linspace(-2.5, 3.5, 40), density=True, color=[C["grey"], C["orange"]], label=["Yeast", "UPS"]); _ax[1].axvline(np.log2(3), color=C["orange"], ls=":"); _ax[1].axvline(0, color="k", lw=0.6); _ax[1].set(xlabel="log2 fold change", ylabel="Density", title=f"Median: yeast {np.median(lfc[~prot_ups]):+.2f}, UPS {np.median(lfc[prot_ups]):+.2f}"); _ax[1].legend(fontsize=8)
    _ax[2].scatter(np.sqrt(var[~prot_ups]), np.abs(lfc[~prot_ups]), s=5, color=C["light"]); _ax[2].scatter(np.sqrt(var[prot_ups]), np.abs(lfc[prot_ups]), s=20, color=C["orange"]); _ax[2].set(xscale="log", xlabel="Standard deviation of the protein (log scale)", ylabel="|log2 fold change|", title="Small variances make small changes 'significant'")
    mo.vstack([_fig, mo.hstack([mo.stat(f"{(hits & prot_ups).sum()} of {prot_ups.sum()}", label="Spiked proteins found (q < 0.05)"), mo.stat(str((hits & ~prot_ups).sum()), label="Yeast proteins wrongly called"), mo.stat(f"{(hits & ~prot_ups).sum() / max(hits.sum(), 1):.0%}", label="Observed false discovery share")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Set $d_0$ to 0, the ordinary t-test: with three against three, only 4 of the 29 spiked proteins survive the multiple-testing correction. At 4 it is 14, still with no yeast protein. At 20 it is 26, but three yeast proteins join them: a strong prior makes the test behave as if every protein had the same variance, and the noisy ones slip through. The prior is a choice too; limma estimates it from the spread of the variances themselves. Because the truth is known here, the false discovery share can be *observed* instead of estimated, which is the whole value of a spike-in benchmark.

    Two more observations. The spiked proteins' fold changes fall a little short of the design value (dotted line): intensities are compressed, because the weakest peptides, the ones with the biggest ratios, are the ones that went missing or sit on background. And only about half of the spiked proteins that passed the filter are found: three replicates give little power for a threefold change in a noisy protein. This benchmark is also kind: one background, no biological variation. Real samples vary far more.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two isotope peaks of a peptide are 0.334 apart on the m/z axis. Its charge is", ["1", "2", "3", "4"], 2, "The neutron mass difference 1.00335 divided by z: 1.00335 / 3 = 0.334."),
        ui.quiz("A search finds no peptide containing cysteine. The most likely reason is", ["The protein has no cysteine", "The search did not include the carbamidomethyl modification the sample preparation added", "Cysteine does not ionise", "The decoys were wrong"], 1, "Alkylation adds 57.02 Da to every cysteine. Without it the masses are off."),
        ui.quiz("At a threshold, 400 target and 8 decoy matches pass. The estimated FDR among targets is", ["0.2%", "2%", "8%", "20%"], 1, "8 / 400. Decoys estimate how many targets are wrong."),
        ui.quiz("A peptide is seen in all three treated runs and in no control run. The best description is", ["No information, exclude it", "Probably a real increase from below the detection limit, which a complete-case analysis discards", "A fold change of infinity", "An instrument error"], 1, "Missingness depends on intensity, so the pattern is evidence. How to use it is a modelling choice."),
        mo.md("## Limits"), ui.limitations("35"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Search with cysteine at 103.00919 (no modification): change `p35.MONO["C"]` and rerun the search cell. How many identifications are lost? Restore it afterwards.
    2. Widen the precursor tolerance to 50 ppm. Do targets or decoys gain more?
    3. Replace the count score by the summed intensity of matched peaks. Does target-decoy separation improve?
    4. Summarise proteins by the mean, or by the three most intense peptides. Does the result of section 6 change?
    5. Replace missing values by each run's minimum before filtering. How many spiked proteins are found now, and how many yeast proteins?
    6. **Real tools:** ProteoWizard `msconvert`; MaxQuant, FragPipe (MSFragger), Comet, Sage; Percolator; DIA-NN and Spectronaut for data-independent acquisition; MSstats, limma, DEP, msqrob2 and QFeatures for statistics; pyOpenMS, pyteomics.
    """)})])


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
