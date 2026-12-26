import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="38 Metabolomics")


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
    return C, data, io, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("39 · Metabolomics: small molecules, quality control and honest statistics", 80, [
        "say why identifying a metabolite is harder than identifying a peptide",
        "go from an accurate mass to candidate formulas, and count how many remain",
        "recognise isotopes, adducts and fragments of one compound in real LC-MS data",
        "judge a study by its quality-control samples, and correct dilution and batch effects",
        "avoid counting repeated measurements of one animal as independent",
    ], ["metab_mzml", "mtbls79"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Metabolites are the small molecules of the cell: sugars, amino acids, lipids, nucleotides, and thousands of others. Metabolomics measures them with the same instrument as proteomics (notebook 35), but the problem is different in kind.

    | | Transcript or peptide | Metabolite |
    |---|---|---|
    | Template | The genome predicts every sequence | None. Chemistry, diet, microbes and drugs all contribute |
    | Building blocks | 4 bases, 20 amino acids, in a chain | Any arrangement of C, H, N, O, P, S, … |
    | Fragment spectrum | Predictable ladder (b and y ions) | Hard to predict; matched against libraries of standards |
    | Typical result | Most features identified | Most features **not** identified |

    So this notebook has two halves. First: what one compound looks like in the data, and how far mass alone gets you. Second: how to get trustworthy numbers from hundreds of unnamed features, where the statistics are familiar but the sources of error are new.

    ## 1. From an accurate mass to a formula

    Every isotope has a mass that is not a whole number: ¹H is 1.007825, ¹²C exactly 12, ¹⁴N 14.003074, ¹⁶O 15.994915. So molecules with the same nominal mass differ in the decimals, and an accurate mass narrows down the formula. How far depends on the accuracy, in parts per million.

    Glucose, C₆H₁₂O₆, weighs 180.06339. Enter any mass and tolerance, and count the formulas of C, H, N and O that fit:
    """)


@app.cell
def _(mo):
    mass_in = mo.ui.number(50, 900, value=180.06339, step=0.00001, label="Neutral monoisotopic mass")
    ppm_in = mo.ui.slider(1, 100, value=5, label="Tolerance (ppm)", show_value=True)
    mo.hstack([mass_in, ppm_in], justify="start", gap=2)
    return mass_in, ppm_in


@app.cell
def _(mass_in, np, pd, ppm_in):
    def formulas(mass, ppm, max_n=6):
        """All C, H, N, O formulas within the tolerance that obey two simple valence rules."""
        c, n, o = np.meshgrid(np.arange(1, int(mass // 12) + 1), np.arange(max_n + 1), np.arange(int(mass // 15.994915) + 1), indexing="ij")
        rest = mass - 12 * c - 14.003074 * n - 15.994915 * o
        h = np.rint(rest / 1.007825).astype(int)
        found = 12 * c + 1.007825 * h + 14.003074 * n + 15.994915 * o
        ok = (h >= 0) & (np.abs(found - mass) / mass * 1e6 <= ppm) & (h <= 2 * c + n + 2) & ((h + n) % 2 == 0)      # not more H than a saturated chain; H + N even
        out = pd.DataFrame(dict(C=c[ok], H=h[ok], N=n[ok], O=o[ok], mass=found[ok])); out["ppm"] = (out.mass - mass) / mass * 1e6
        out["formula"] = ["".join(f"{e}{k if k > 1 else ''}" for e, k in zip("CHNO", r) if k) for r in out[["C", "H", "N", "O"]].to_numpy()]
        return out.reindex(out.ppm.abs().sort_values().index)[["formula", "mass", "ppm"]]

    candidates = formulas(mass_in.value, ppm_in.value)
    return candidates, formulas


@app.cell(hide_code=True)
def _(C, candidates, formulas, mass_in, mo, np, plt, ppm_in):
    _m = np.array([100, 200, 300, 400, 500, 600, 700]); _fig, _ax = plt.subplots(figsize=(7.5, 3.1))
    for _p, _c in ((1, C["blue"]), (5, C["green"]), (20, C["orange"])): _ax.plot(_m, [len(formulas(m + 0.05 * m / 100, _p)) for m in _m], "o-", color=_c, label=f"{_p} ppm")
    _ax.set(yscale="log", xlabel="Mass", ylabel="Candidate formulas (C, H, N, O only)", title="Mass alone stops working as molecules grow"); _ax.legend(fontsize=8)
    mo.vstack([mo.md(f"**{len(candidates)}** formula(s) within {ppm_in.value} ppm of {mass_in.value}:"), mo.ui.table(candidates.round(5), selection=None, page_size=5, show_column_summaries=False), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At 5 ppm glucose's mass has one CHNO formula. Raise the tolerance, or the mass, or allow sulphur and phosphorus, and the number grows quickly. And a formula is still not a molecule: C₆H₁₂O₆ is glucose, fructose, galactose, mannose and many more **isomers**, with identical mass. Telling them apart needs retention time and fragment spectra compared with an authentic standard.

    ## 2. One compound, many signals

    A molecule is not seen as itself but as an ion, and usually as several:

    - **Adducts.** In positive mode it picks up a proton, $[M+H]^+$, or a sodium, potassium or ammonium ion. $[M+Na]^+$ lies 21.98194 above $[M+H]^+$.
    - **Isotopes.** With $n$ carbons, the peak one neutron heavier (+1.00335) has about $n\times1.1\%$ of the height of the first.
    - **In-source fragments.** Some molecules lose water (−18.01056) or other pieces before they are measured.

    All of these leave the column **at the same moment**, because they are the same compound. That is how they are recognised and grouped. The file is a short LC-MS run from the OpenMS teaching material.
    """)


@app.cell
def _(data, io, mo, np, pd):
    lc = [s for s in io.read_mzml(data.fetch("metab_mzml")) if s["level"] == 1]
    lc_rt = np.array([s["rt"] for s in lc])

    def xic(mz, ppm=10):
        """Extracted ion chromatogram: intensity within a mass window, scan by scan."""
        return np.array([s["intensity"][np.abs(s["mz"] - mz) / mz * 1e6 <= ppm].sum() for s in lc])

    base_tic = np.array([s["intensity"].sum() for s in lc])
    strongest = pd.Series(np.concatenate([s["intensity"] for s in lc])).groupby(np.round(np.concatenate([s["mz"] for s in lc]), 2)).sum().sort_values(ascending=False)
    target_mz = mo.ui.dropdown({f"{m:.2f}": float(m) for m in strongest.index[:12]}, value=f"{strongest.index[0]:.2f}", label="Feature (the 12 strongest m/z values)")
    target_mz
    return base_tic, lc, lc_rt, target_mz, xic


@app.cell(hide_code=True)
def _(C, base_tic, lc, lc_rt, mo, np, pd, plt, target_mz, xic):
    _x0 = xic(target_mz.value, 30); _apex = int(_x0.argmax()); _s = lc[_apex]; _mz0 = _s["mz"][np.abs(_s["mz"] - target_mz.value) < 0.02]; _i0 = _s["intensity"][np.abs(_s["mz"] - target_mz.value) < 0.02]; _mono = float(_mz0[_i0.argmax()])
    _rel = {"M+1 isotope (+1.00335)": 1.00335, "M+2 isotope (+2.0067)": 2.0067, "sodium instead of proton (+21.98194)": 21.98194, "potassium instead of proton (+37.95588)": 37.95588, "water lost (−18.01056)": -18.01056, "water gained (+18.01056)": 18.01056}
    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.5)); _ax[0].plot(lc_rt, base_tic, color=C["light"], label="All ions"); _ax0 = _ax[0].twinx(); _ax0.plot(lc_rt, xic(_mono), color=C["blue"]); _ax0.set_yticks([]); _ax[0].set(xlabel="Retention time (s)", ylabel="Total ion current", title=f"m/z {_mono:.4f} elutes at {lc_rt[_apex]:.0f} s")
    _w = (_s["mz"] > _mono - 0.6) & (_s["mz"] < _mono + 3.4); _ax[1].vlines(_s["mz"][_w], 0, _s["intensity"][_w] / _i0.max(), color=C["blue"], lw=2.2); _ax[1].set(xlabel="m/z", ylabel="Relative intensity", title="Isotope pattern at the apex")
    _rows = []; _main = xic(_mono); _win = slice(max(_apex - 12, 0), _apex + 13)
    for _nm, _d in _rel.items():
        _xx = xic(_mono + _d); _r = np.corrcoef(_main[_win], _xx[_win])[0, 1] if _xx[_win].std() > 0 else np.nan
        _rows.append({"signal": _nm, "m/z": round(_mono + _d, 4), "height relative to the main peak": round(_xx[_apex] / _main[_apex], 4), "co-elution (correlation of peak shapes)": round(float(_r), 2) if np.isfinite(_r) else None})
        if _xx[_apex] > 0.005 * _main[_apex]: _ax[2].plot(lc_rt[_win], _xx[_win] / _xx[_win].max(), lw=1.2, label=_nm.split(" (")[0])
    _ax[2].plot(lc_rt[_win], _main[_win] / _main[_win].max(), color="k", lw=2, label="Main peak"); _ax[2].set(xlabel="Retention time (s)", ylabel="Scaled intensity", title="Related masses above 0.5% of the main peak"); _ax[2].legend(fontsize=7, loc="upper left")
    _m1 = _rows[0]["height relative to the main peak"]
    mo.vstack([_fig, mo.ui.table(pd.DataFrame(_rows), selection=None, show_column_summaries=False), mo.md(f"The M+1 peak has **{_m1:.1%}** of the main peak's height, which suggests about **{_m1 * 0.9893 / 0.0107:.0f} carbon atoms** (a little too many, since ¹⁵N, ²H and ¹⁷O also add to M+1). A related signal counts only if its height is not negligible **and** its peak has the same shape and time. A mass that matches but elutes elsewhere is another compound.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For the strongest feature (427.30) the mass 18.0106 lower is present with about 8% of its height and the same peak shape: the same compound having lost water. Software that does not group such signals reports one metabolite as several "features", all perfectly correlated, which inflates the apparent number of findings in every later test. We do not know what this compound is, and mass alone will not tell us.
    """)


@app.cell(hide_code=True)
def _(base_tic, lc, mo, ui):
    lc_scan, _view = ui.play("Scan (press play to run the chromatography)", len(lc) - 1, value=int(base_tic.argmax()), step=2, ms=220)
    mo.vstack([mo.md("**Play the run.** Each scan is one mass spectrum; compounds appear, peak and fade as they leave the column. Notice how few scans a compound lasts, and how many peaks share a scan."), _view])
    return (lc_scan,)


@app.cell(hide_code=True)
def _(C, base_tic, lc, lc_rt, lc_scan, np, plt):
    _k = int(lc_scan.value["value"]); _s = lc[_k]; _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.3), gridspec_kw=dict(width_ratios=[1, 1.5]))
    _ax[0].plot(lc_rt, base_tic, color=C["blue"], lw=1); _ax[0].axvline(lc_rt[_k], color=C["orange"]); _ax[0].set(xlabel="Retention time (s)", ylabel="Total ion current", title=f"Scan {_k} at {lc_rt[_k]:.0f} s")
    _ax[1].vlines(_s["mz"], 0, _s["intensity"], color=C["blue"], lw=0.8)
    for _q in np.argsort(-_s["intensity"])[:3]: _ax[1].text(_s["mz"][_q], _s["intensity"][_q], f"{_s['mz'][_q]:.3f}", fontsize=7, ha="center", va="bottom")
    _ax[1].set(xlabel="m/z", ylabel="Intensity", xlim=(200, 800), ylim=(0, None), title=f"{len(_s['mz'])} peaks"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A study and its quality control

    Now a complete experiment: MetaboLights study MTBLS79 (Kirwan and colleagues, 2014), designed as a benchmark for data quality. Heart tissue of 10 cows and 10 sheep was extracted, and each extract was measured repeatedly by direct-infusion mass spectrometry (no chromatography) in eight batches. Between the biological samples, a **pooled QC sample**, a mixture of all extracts, was injected again and again.

    The QC sample is the key idea of this field. It is the same material every time, so **any variation among QC measurements is technical**. That gives each feature its own measured precision, shows drift and batch effects directly, and provides the reference for correcting them.
    """)


@app.cell
def _(mo, pd):
    from seqlab import omics
    from seqlab.projects import p39

    raw, meta = omics.load_mtbls79()
    is_qc = (meta.group == "QC").to_numpy(); batch = meta.batch.to_numpy()
    design = pd.crosstab(meta.batch, meta.group).rename(columns=dict(C="cow", S="sheep", QC="pooled QC"))
    mo.vstack([mo.md(f"{raw.shape[0]} measurements × {raw.shape[1]:,} features (named by m/z). {meta.animal[~is_qc].nunique()} animals, measured {int((~is_qc).sum() / meta.animal[~is_qc].nunique())} times each on average. {raw.isna().mean().mean():.0%} of values are missing."),
               mo.ui.table(design.reset_index(), selection=None, show_column_summaries=False, label="Measurements per batch")])
    return batch, is_qc, meta, p39, raw


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The design is balanced: every batch contains both species and QC samples. Notebook 14 showed what happens otherwise.

    ### Three corrections, in order

    1. **Dilution.** Samples differ in total amount. Dividing by the total signal fails when a few large features change. **Probabilistic quotient normalisation (PQN)** divides each sample by the *median* of its feature-wise ratios to a reference spectrum, which a minority of changing features cannot move.
    2. **Batch.** Within each batch, divide every feature by its level in that batch's QC samples (relative to all QC samples).
    3. **Filter.** Keep features whose relative standard deviation among QC samples, $\text{RSD}=100\,s/\bar x$, is below a limit. A feature that cannot be measured reproducibly in identical material cannot show biology.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why the median quotient is robust", [
        (r"x_{ij}=d_i\,c_{ij}", "Observed intensity is true concentration times a dilution factor of the sample."),
        (r"q_{ij}=\frac{x_{ij}}{r_j}=d_i\,\frac{c_{ij}}{r_j}", "Divide by a reference spectrum r, such as the median QC sample."),
        (r"\frac{c_{ij}}{r_j}\approx 1\ \text{for most } j", "Most metabolites do not differ much from the reference."),
        (r"\hat d_i=\operatorname{median}_j\,q_{ij}", "So the median quotient estimates the dilution. Features that truly differ are outliers the median ignores."),
        (r"\tilde x_{ij}=x_{ij}/\hat d_i", "Divide the sample by its estimated dilution."),
    ])


@app.cell
def _(batch, is_qc, mo, np, p39, pd, raw):
    pqn_data = p39.pqn(raw, raw[is_qc].median())
    corrected = p39.batch_correct(pqn_data, batch, is_qc)
    stages = {"Raw": raw, "After PQN": pqn_data, "After PQN and batch correction": corrected}
    qc_rsd = pd.DataFrame({k: p39.rsd(v[is_qc]) for k, v in stages.items()})

    def pca_scores(X):
        """Log, fill the gaps with feature medians, centre, and take two principal components."""
        L = np.log2(X); L = L.fillna(L.median()); Z = (L - L.mean()).to_numpy()
        u, s, _ = np.linalg.svd(Z, full_matrices=False)
        return u[:, :2] * s[:2], s[:2] ** 2 / (s ** 2).sum()

    def eta2(v, g):
        return 1 - sum(((v[g == k] - v[g == k].mean()) ** 2).sum() for k in np.unique(g)) / ((v - v.mean()) ** 2).sum()

    stage_pick = mo.ui.radio(list(stages), value="Raw", label="Stage", inline=True)
    rsd_limit = mo.ui.slider(5, 50, value=20, label="QC RSD limit (%)", show_value=True)
    mo.hstack([stage_pick, rsd_limit], justify="start", gap=3)
    return corrected, eta2, pca_scores, qc_rsd, rsd_limit, stage_pick, stages


@app.cell(hide_code=True)
def _(
    C,
    batch,
    eta2,
    is_qc,
    meta,
    mo,
    np,
    pca_scores,
    plt,
    qc_rsd,
    rsd_limit,
    stage_pick,
    stages,
):
    _X = stages[stage_pick.value]; _sc, _ve = pca_scores(_X); _fig, _ax = plt.subplots(1, 3, figsize=(14, 3.9)); _bio = ~is_qc
    _ax[0].hist([qc_rsd[k].dropna().clip(upper=80) for k in stages], bins=np.arange(0, 84, 4), histtype="step", lw=1.6, color=[C["grey"], C["blue"], C["green"]], label=[f"{k}: median {qc_rsd[k].median():.1f}%" for k in stages]); _ax[0].axvline(rsd_limit.value, color="k", ls="--", lw=1); _ax[0].set(xlabel="RSD among QC samples (%)", ylabel="Features", title="Precision of every feature"); _ax[0].legend(fontsize=7)
    _mk = {"C": ("o", "Cow"), "S": ("s", "Sheep"), "QC": ("*", "Pooled QC")}; _cm = plt.get_cmap("viridis", 8)
    for _g, (_m, _nm) in _mk.items():
        _sel = (meta.group == _g).to_numpy(); _ax[1].scatter(_sc[_sel, 0], _sc[_sel, 1], c=batch[_sel], cmap=_cm, vmin=1, vmax=8, marker=_m, s=70 if _g == "QC" else 18, edgecolors="k" if _g == "QC" else "none", linewidths=0.6, label=_nm)
    _ax[1].set(xlabel=f"PC 1 ({_ve[0]:.0%})", ylabel=f"PC 2 ({_ve[1]:.0%})", title=f"{stage_pick.value}: colour is batch"); _ax[1].legend(fontsize=7)
    _qcl = np.log2(_X[is_qc]).mean(1); _ax[2].scatter(meta.order[is_qc], _qcl - _qcl.mean(), c=batch[is_qc], cmap=_cm, vmin=1, vmax=8, s=28); _ax[2].axhline(0, color="k", lw=0.6); _ax[2].set(xlabel="Injection order", ylabel="QC sample: mean log2 intensity, centred", title="The same sample, measured 38 times", ylim=(-1.2, 1.2))
    _n = (qc_rsd[stage_pick.value] < rsd_limit.value).sum(); _spread = _sc[is_qc].std(0).mean() / _sc[_bio].std(0).mean()
    mo.vstack([_fig, mo.hstack([mo.stat(f"{qc_rsd[stage_pick.value].median():.1f}%", label="Median QC RSD"), mo.stat(f"{_n:,}", label=f"Features with QC RSD < {rsd_limit.value}%"), mo.stat(f"{eta2(_sc[_bio, 0], meta.group[_bio].to_numpy()):.2f}", label="Species share of PC 1"), mo.stat(f"{eta2(_sc[_bio, 1], batch[_bio]):.2f}", label="Batch share of PC 2"), mo.stat(f"{_spread:.2f}", label="QC spread / sample spread")], justify="start", gap=1.5)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Step through the stages. In the raw data the QC samples, which should be one point, are smeared out and ordered by batch; the second principal component is mostly batch. PQN removes the dilution differences. Batch correction pulls the QC samples together, roughly halves the median RSD, and more than doubles the number of features precise enough to keep. The first component is species at every stage: a strong biological difference survives poor data, and a subtle one would not.

    **Why the QC cluster is not proof.** The batch correction *uses* the QC samples, so their tight cluster afterwards is partly by construction. The honest evidence is in the samples that were not used: the batch share of PC 2 among biological samples falls too, though not to zero. Leftover batch effects are the rule.

    ## 4. Species differences, and the unit of replication

    Each animal was measured about seven times. Those 134 measurements are not 134 independent observations of "cow versus sheep". They are **20 animals**. Repeated measurements of one extract tell you about the instrument, not about the variation between animals, which is the variation the conclusion depends on.
    """)


@app.cell
def _(corrected, is_qc, meta, np, p39, pd, qc_rsd, rsd_limit, stats, ui):
    keep = qc_rsd["After PQN and batch correction"] < rsd_limit.value
    clean = corrected.loc[~is_qc, keep.to_numpy()]; clean_meta = meta[~is_qc]
    logc = np.log2(clean)
    species_run = clean_meta.group.to_numpy()
    p_runs = stats.ttest_ind(logc[species_run == "C"], logc[species_run == "S"], nan_policy="omit").pvalue           # every measurement as a replicate
    q_animals = p39.species_test(clean, clean_meta)                                                                  # animal means, 10 against 10
    q_runs = pd.Series(ui.bh(np.asarray(p_runs)), index=clean.columns)
    animal_mean = logc.groupby(clean_meta.animal.to_numpy()).mean()
    diff = animal_mean[animal_mean.index.str.startswith("S")].mean() - animal_mean[animal_mean.index.str.startswith("C")].mean()
    return animal_mean, clean_meta, diff, keep, logc, q_animals, q_runs


@app.cell(hide_code=True)
def _(
    C,
    animal_mean,
    clean_meta,
    diff,
    keep,
    logc,
    mo,
    np,
    plt,
    q_animals,
    q_runs,
):
    _within = logc.groupby(clean_meta.animal.to_numpy()).std().mean(); _between = animal_mean.groupby(animal_mean.index.str[0]).std().mean(); _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    _ax[0].scatter(_within, _between, s=4, color=C["light"]); _l = [0.02, 2]; _ax[0].plot(_l, _l, color="k", lw=0.8); _ax[0].set(xscale="log", yscale="log", xlabel="SD between repeat measurements of one animal", ylabel="SD between animals of one species", title=f"Animals differ more than repeats ({(_between > _within).mean():.0%} of features)")
    _ax[1].scatter(diff, -np.log10(q_animals.clip(lower=1e-30)), s=5, color=np.where(q_animals < 0.05, C["orange"], C["light"])); _ax[1].set(xlabel="log2 (sheep / cow)", ylabel="−log10 q (animals as units)", title="Volcano plot")
    _ax[2].bar(["Measurements\nas replicates", "Animals\nas replicates"], [(q_runs < 0.05).sum(), (q_animals < 0.05).sum()], color=[C["orange"], C["blue"]]); _ax[2].set(ylabel="Features with q < 0.05", title=f"Of {keep.sum():,} features")
    mo.vstack([_fig, mo.md(f"Treating measurements as replicates calls **{(q_runs < 0.05).sum():,}** features different; with animals as the unit it is **{(q_animals < 0.05).sum():,}**. The difference, {(q_runs < 0.05).sum() - (q_animals < 0.05).sum():,} features, is confidence that the data do not support.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is **pseudoreplication**, and it is the commonest statistical error in the field, because technical replicates are cheap and animals or patients are not. The left panel shows why it matters: for most features animals of the same species differ from each other more than repeat measurements do. Averaging the repeats is the simplest correct analysis; a mixed model with a random effect per animal is the general one.

    Even the correct number is large, as it should be: these are two species, with different diets. Almost any comparison of two species finds differences. And "feature" is not "metabolite": section 2 showed that one compound gives several features, and most of these have no name.

    ## 5. How sure is an identification?

    The Metabolomics Standards Initiative defined four levels, and papers should say which they claim:

    | Level | Evidence | Typical wording |
    |---|---|---|
    | 1. Identified | Two independent properties (such as retention time and fragment spectrum) match an authentic standard run in the same laboratory | "glucose" |
    | 2. Putatively annotated | Fragment spectrum matches a library, no standard run | "putative glucose" |
    | 3. Putative class | Characteristic of a compound class | "a hexose" |
    | 4. Unknown | A reproducible signal | "m/z 203.0526 at 61 s" |

    A mass match to a database (what section 1 does) is weaker than level 2. Pathway analyses built on mass matches inherit all of that uncertainty.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Two features have m/z 181.0707 and 203.0526 and identical peak shapes at the same retention time. The likeliest explanation is", ["Two metabolites that happen to co-elute", "[M+H]+ and [M+Na]+ of one compound (difference 21.9819)", "An isotope pair", "Two isomers"], 1, "Sodium instead of a proton adds 21.98194, and one compound gives one peak shape."),
        ui.quiz("A feature's M+1 peak is 13% of its monoisotopic peak. About how many carbons does it have?", ["6", "24", "20", "40"], 1, "0.13 × 0.9893 / 0.0107 ≈ 12."),
        ui.quiz("After batch correction the QC samples cluster tightly. What does that show?", ["The batch effect is gone from all samples", "Little by itself: the correction used the QC samples; check samples that were not used", "The species differ", "The data are normalised"], 1, "A method always looks good on the data it was fitted to."),
        ui.quiz("Five mice per group, each measured in triplicate. For a t-test between groups, n per group is", ["15", "5", "3", "30"], 1, "The mouse is the unit. Triplicates reduce measurement noise in each mouse's value."),
        mo.md("## Limits"), ui.limitations("39"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Add sulphur (31.972071) and phosphorus (30.973762) to `formulas`, allowing up to two of each. How many candidates does glucose's mass have now at 5 ppm?
    2. In section 2, choose the feature 445.31. Does it share a peak with 427.30 (a water apart)? What does the retention time say?
    3. Replace PQN by division by the total signal. Does the median QC RSD change? When would the two differ strongly?
    4. Correct for batch using the median of the *biological* samples of each batch instead of the QC samples. What assumption does that need, and when is it false?
    5. Fit, per feature, a straight line to the QC samples against injection order within each batch and divide it out. Is that better than one factor per batch?
    6. **Real tools:** XCMS, MZmine, MS-DIAL, OpenMS (peak picking and alignment); CAMERA (grouping adducts and isotopes); pmp, statTarget, QC-RLSC and SERRF (QC-based correction); SIRIUS and CSI:FingerID, GNPS, MassBank, HMDB, METLIN (annotation); MetaboAnalyst; `lme4` for mixed models.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form39, view39 = panel.editor("P39")
    view39
    return (form39,)


@app.cell(hide_code=True)
def _(form39, panel):
    panel.result("P39", form39)


if __name__ == "__main__":
    app.run()
