import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="30 LC-MS feature finding")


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
    return C, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("30 · LC-MS feature finding and run alignment", 60, [
        "turn the peaks of an LC-MS run into mass traces and features",
        "measure a chromatographic peak: apex, width, area",
        "compare your feature list with an established tool, and explain the differences",
        "group isotope peaks that belong to one compound",
        "align the retention times of two runs with a fit that mismatches cannot distort",
    ], ["metab_mzml", "metab_mzml_2", "metab_features_1", "metab_features_2"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebooks 35 and 38 started from tables that software had already made. This notebook makes such a table. An LC-MS run is a stack of spectra, one every second or so. A compound appears as a peak at one $m/z$ that rises and falls over a few scans. **Feature finding** means: find those three-dimensional bumps (mass, time, intensity) and report each as one row. Every later number depends on it, and it is the step most people never look at.

    The data are two short runs from the OpenMS teaching material, with the feature lists that OpenMS itself produced, which we use as a reference.
    """)


@app.cell
def _(mo, np):
    from seqlab.projects import p39

    scans, rt = p39.load_run("metab_mzml")
    reference = p39.openms_features("metab_features_1")
    n_peaks = sum(len(s["mz"]) for s in scans)
    mo.md(f"{len(scans)} MS1 scans, one every {np.median(np.diff(rt)):.1f} s, with **{n_peaks:,}** centroided peaks in all. OpenMS reports **{len(reference)}** features for this run.")
    return p39, reference, rt, scans


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Mass traces

    A peak of the same compound in the next scan has almost the same $m/z$, within the instrument's accuracy. Link peaks across consecutive scans when they agree within a few ppm, and a **mass trace** forms. Two settings decide everything:

    - the **mass tolerance**: too tight splits one trace into pieces, too wide merges neighbours;
    - the **minimum length**: noise peaks appear in one or two scans, compounds in many.
    """)


@app.cell
def _(mo):
    trace_ui = mo.ui.dictionary({"ppm": mo.ui.slider(1, 50, value=10, label="Mass tolerance (ppm)", show_value=True), "scans": mo.ui.slider(1, 15, value=5, label="Minimum length (scans)", show_value=True),
                                 "height": mo.ui.slider(3, 6, step=0.5, value=4, label="Minimum apex height (log10)", show_value=True)})
    mo.hstack(list(trace_ui.values()), justify="start", gap=2)
    return (trace_ui,)


@app.cell
def _(np, p39, reference, rt, scans, trace_ui):
    traces = p39.build_traces(scans, ppm=trace_ui.value["ppm"], min_scans=trace_ui.value["scans"], min_height=10 ** trace_ui.value["height"])
    found = np.array([(np.average(a["mz"], weights=a["intensity"]), rt[a["scans"][int(np.argmax(a["intensity"]))]], max(a["intensity"])) for a in traces]).reshape(-1, 3)
    found_recall = p39.recall(found, reference) if len(found) else 0.0
    return found, found_recall, traces


@app.cell(hide_code=True)
def _(C, found, found_recall, np, plt, reference, rt, scans):
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4)); _every = np.concatenate([np.c_[np.full(len(s["mz"]), t), s["mz"], s["intensity"]] for s, t in zip(scans, rt)]); _strong = _every[_every[:, 2] > 3e4]
    _ax[0].scatter(_strong[:, 0], _strong[:, 1], s=0.3, color=C["light"]); _ax[0].scatter(reference[:, 1], reference[:, 0], s=22, facecolors="none", edgecolors=C["orange"], lw=0.9, label=f"OpenMS features ({len(reference)})"); _ax[0].set(xlabel="Retention time (s)", ylabel="m/z", title="Every peak above 30,000 (grey): a run seen from above", ylim=(200, 800)); _ax[0].legend(fontsize=8)
    _ax[1].scatter(found[:, 1], found[:, 0], s=3, color=C["blue"], label=f"Your traces ({len(found):,})"); _ax[1].scatter(reference[:, 1], reference[:, 0], s=22, facecolors="none", edgecolors=C["orange"], lw=0.9); _ax[1].set(xlabel="Retention time (s)", title=f"{found_recall:.0%} of the OpenMS features have a trace within 10 ppm and 20 s", ylim=(200, 800)); _ax[1].legend(fontsize=8)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the sliders. With a minimum length of 1, every noise peak is a "feature" and the recall is perfect and worthless. With a long minimum, short peaks are lost. Recall is only half of a comparison: the other half is how much else you report.

    ## 2. One peak, measured

    A trace becomes a feature by measuring its peak. The apex gives the retention time and height; the width at half height says how sharp the chromatography is; the **area** under the curve is the usual measure of amount, because it does not depend on where exactly a scan fell on the peak.
    """)


@app.cell
def _(mo):
    trace_pick = mo.ui.slider(0, 40, value=0, label="Trace (the 41 highest)", show_value=True)
    trace_pick
    return (trace_pick,)


@app.cell(hide_code=True)
def _(C, found, mo, np, p39, plt, rt, scans, trace_pick, traces):
    _order = np.argsort(-found[:, 2])[:41]; _a = traces[_order[min(trace_pick.value, len(_order) - 1)]]; _mz = np.average(_a["mz"], weights=_a["intensity"]); _x = p39.extract_chromatogram(scans, _mz, 10); _ap = _a["scans"][int(np.argmax(_a["intensity"]))]
    _lo, _hi = p39.half_height_bounds(_x, _ap); _w = slice(max(_ap - 25, 0), _ap + 26); _base = np.median(_x[_w]); _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.3))
    _ax[0].plot(rt[_w], _x[_w], "o-", color=C["blue"], ms=3); _ax[0].fill_between(rt[_lo:_hi + 1], _x[_lo:_hi + 1], color=C["sky"], alpha=0.6); _ax[0].axhline(_x[_ap] / 2, color="k", ls=":", lw=0.8); _ax[0].set(xlabel="Retention time (s)", ylabel="Intensity", title=f"m/z {_mz:.4f}")
    _ax[1].plot(rt[_a["scans"]], (np.array(_a["mz"]) - _mz) / _mz * 1e6, "o", color=C["purple"], ms=3); _ax[1].axhline(0, color="k", lw=0.6); _ax[1].set(xlabel="Retention time (s)", ylabel="Mass error of each point (ppm)", title="The mass wanders a little from scan to scan")
    mo.vstack([_fig, mo.hstack([mo.stat(f"{rt[_ap]:.0f} s", label="Apex"), mo.stat(f"{_x[_ap]:.2e}", label="Height"), mo.stat(f"{rt[_hi] - rt[_lo]:.1f} s", label="Width at half height", caption=f"{_hi - _lo + 1} scans"), mo.stat(f"{p39.peak_area(rt, _x, _lo, _hi):.2e}", label="Area at half height"), mo.stat(f"{np.std((np.array(_a['mz']) - _mz) / _mz * 1e6):.1f} ppm", label="Mass spread")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A peak only a few scans wide is measured coarsely: with a scan every 1.2 seconds, a peak 5 seconds wide has four points, and its apex and area depend on where those points fell. Faster scanning or slower chromatography buys precision. The right panel shows why the tolerance of section 1 cannot be zero.

    ## 3. Against OpenMS: what differs, and why
    """)


@app.cell
def _(np, p39, reference, rt, scans):
    default_features = p39.find_features(scans, rt)
    hit = np.array([np.any((np.abs(default_features[:, 0] - m) / m * 1e6 <= 10) & (np.abs(default_features[:, 1] - t) <= 20)) for m, t in reference[:, :2]])
    is_isotope = np.array([np.any((np.abs(default_features[:, 0] - (m - 1.00335)) < 0.005) & (np.abs(default_features[:, 1] - t) <= 5) & (default_features[:, 2] > h)) for m, t, h in default_features])
    ours_in_reference = np.array([np.any((np.abs(reference[:, 0] - m) / m * 1e6 <= 10) & (np.abs(reference[:, 1] - t) <= 20)) for m, t in default_features[:, :2]])
    return default_features, hit, is_isotope, ours_in_reference


@app.cell(hide_code=True)
def _(
    C,
    default_features,
    hit,
    is_isotope,
    mo,
    np,
    ours_in_reference,
    plt,
    reference,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.4)); _b = np.linspace(5, 10.2, 27)
    _ax[0].hist([np.log10(reference[hit, 2]), np.log10(reference[~hit, 2])], bins=_b, stacked=True, color=[C["blue"], C["orange"]], label=[f"Found by us ({hit.sum()})", f"Missed ({(~hit).sum()})"]); _ax[0].set(xlabel="OpenMS feature intensity (log10)", ylabel="Features", title="Which OpenMS features we miss"); _ax[0].legend(fontsize=8)
    _ax[1].hist([np.log10(default_features[ours_in_reference, 2]), np.log10(default_features[~ours_in_reference & is_isotope, 2]), np.log10(default_features[~ours_in_reference & ~is_isotope, 2])], bins=np.linspace(4, 9.6, 29), stacked=True, color=[C["blue"], C["gold"], C["light"]],
                label=[f"Also an OpenMS feature ({ours_in_reference.sum()})", f"Isotope peak of a stronger trace ({(~ours_in_reference & is_isotope).sum()})", f"Other ({(~ours_in_reference & ~is_isotope).sum()})"]); _ax[1].set(xlabel="Apex height of our traces (log10)", ylabel="Traces", title="What our extra traces are"); _ax[1].legend(fontsize=7)
    mo.vstack([_fig, mo.md(f"With default settings we report **{len(default_features):,}** traces and recover **{hit.mean():.0%}** of OpenMS's {len(reference)} features. OpenMS reports {len(reference)}; we report {len(default_features) / len(reference):.0f} times as many.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two lists answer different questions. OpenMS reports **compounds**: it groups the isotope peaks of one molecule into one feature, demands a peak shape, and filters hard. Our list is **traces**: each isotope peak is its own row, and so is every long-lived background ion and every stretch of chemical noise that stays above the threshold. Neither is wrong, but only one is a table you would do statistics on.

    The lesson generalises. Two feature finders, or one with two settings, give tables that differ by large factors, and papers rarely report the settings. When a result depends on features near the detection limit, it depends on the feature finder.

    ## 4. Aligning two runs

    The same compound leaves the column at slightly different times in different runs, as the column ages and the temperature drifts. Before features of two runs can be matched, the retention times must be aligned. The idea: pair features by mass, look at their time differences, and fit a smooth correction.
    """)


@app.cell
def _(default_features, mo, np, p39):
    scans2, rt2 = p39.load_run("metab_mzml_2")
    features2 = p39.find_features(scans2, rt2)

    def pair_by_mass(A, B, ppm=5, window=60):
        """Pairs of retention times of features with the same mass, where exactly one partner lies within the time window."""
        out = []
        for m, t, _ in A:
            c = np.flatnonzero((np.abs(B[:, 0] - m) / m * 1e6 <= ppm) & (np.abs(B[:, 1] - t) <= window))
            if len(c) == 1: out.append((t, B[c[0], 1]))
        return np.array(out)

    real_pairs = pair_by_mass(default_features, features2)
    real_shift = real_pairs[:, 1] - real_pairs[:, 0]
    warp = mo.ui.dictionary({"shift": mo.ui.slider(-30, 30, value=15, label="Shift added to run 2 (s, simulated)", show_value=True), "stretch": mo.ui.slider(0.95, 1.05, step=0.01, value=1.03, label="Stretch added to run 2 (simulated)", show_value=True)})
    mo.vstack([mo.md(f"**The real pair of runs.** {len(real_pairs)} features pair up by mass. Their median time difference is **{np.median(real_shift):+.1f} s**, and half of them agree within {np.median(np.abs(real_shift - np.median(real_shift))):.1f} s: "
                     "these two runs are already aligned, so there is nothing to correct. To see alignment work, add a known distortion to run 2 and recover it:"), mo.hstack(list(warp.values()), justify="start", gap=2)])
    return features2, pair_by_mass, warp


@app.cell
def _(default_features, features2, np, p39, pair_by_mass, warp):
    warped = features2.copy(); warped[:, 1] = warp.value["stretch"] * features2[:, 1] + warp.value["shift"]
    pairs = pair_by_mass(default_features, warped, window=90)
    ols = np.polyfit(pairs[:, 0], pairs[:, 1], 1); robust = p39.fit_alignment(pairs[:, 0], pairs[:, 1])
    return ols, pairs, robust


@app.cell(hide_code=True)
def _(C, mo, np, ols, pairs, plt, robust, rt, warp):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.5)); _x = np.array([rt.min(), rt.max()]); _d = pairs[:, 1] - pairs[:, 0]
    _ax[0].scatter(pairs[:, 0], _d, s=6, color=C["grey"]); _ax[0].plot(_x, (warp.value["stretch"] - 1) * _x + warp.value["shift"], color="k", lw=2.5, alpha=0.4, label="Truth (what was added)"); _ax[0].plot(_x, (ols[0] - 1) * _x + ols[1], "--", color=C["orange"], label="Least squares"); _ax[0].plot(_x, (robust[0] - 1) * _x + robust[1], color=C["blue"], label="Robust fit")
    _ax[0].set(xlabel="Retention time in run 1 (s)", ylabel="Run 2 minus run 1 (s)", title=f"{len(pairs)} pairs matched by mass"); _ax[0].legend(fontsize=8)
    _after = (pairs[:, 1] - robust[1]) / robust[0] - pairs[:, 0]; _ax[1].hist([np.clip(_d, -60, 60), np.clip(_after, -60, 60)], bins=np.linspace(-60, 60, 41), color=[C["light"], C["blue"]], label=["Before", "After the robust correction"]); _ax[1].set(xlabel="Time difference of the pairs (s)", ylabel="Pairs"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md(f"Added: stretch {warp.value['stretch']:.2f}, shift {warp.value['shift']:+d} s. Least squares estimates {ols[0]:.3f} and {ols[1]:+.1f} s; the robust fit {robust[0]:.3f} and {robust[1]:+.1f} s.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pairs matched by mass alone include wrong ones: different compounds with nearly the same mass, far apart in time. They scatter widely, and least squares bends towards them. Here the mismatches are not a few stray points: around 300 to 350 seconds, where many compounds leave the column together, wrong pairs outnumber right ones. A fit that only down-weights outliers fails too. The fit used here (RANSAC) looks for the line that the largest number of pairs agree on within 3 seconds, and ignores the rest. Real drift is not a straight line, so real tools fit a smooth curve (LOESS, or a warping function) the same way, and they iterate: align, re-match with a narrower window, align again.
    """)


@app.cell(hide_code=True)
def _(mo, np, ui):
    ransac_map, _view = ui.formula_map({
        "one": dict(tex=r"P(\text{both pairs right})=\tangle{w}^2", symbol="P_1", fn=lambda w: w * w, label="one draw of two pairs is all correct"),
        "any": dict(tex=r"P(\text{success})=1-(1-\use{one})^{\tangle{k}}", symbol="P", fn=lambda one, k: 1 - (1 - one) ** k, label="at least one of k draws is"),
        "need": dict(tex=r"k_{99\%}=\frac{\ln 0.01}{\ln(1-\use{one})}", symbol="k_{99\%}", fn=lambda one: float(np.log(0.01) / np.log(1 - one)) if 0 < one < 1 else 1.0, label="draws needed to be 99% sure"),
    }, dict(w=ui.num(0.5, 0.05, 0.95, 0.05, "w", "share of correct pairs", 2), k=ui.num(500, 1, 2000, 1, "k", "draws")))
    mo.vstack([mo.md("**How many random draws does RANSAC need?** A line needs two pairs, and a draw is useful only if both are correct matches. Lower the share of correct pairs to 0.1: the fit used here makes 500 draws, which is still enough."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What alignment cannot do: if two compounds change their elution **order** between runs, no monotone correction can match them, and features with the same mass close in time (isomers) can be swapped silently.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A feature finder with a minimum trace length of one scan recovers 100% of a reference list. This shows that", ["It is the best setting", "Recall without the number of other things reported is meaningless", "The reference is wrong", "The instrument is very accurate"], 1, "Reporting everything always contains the truth."),
        ui.quiz("Why is peak area usually preferred over peak height as a measure of amount?", ["It is larger", "It depends less on where the scans happened to fall on the peak and on peak broadening", "It needs no baseline", "It is faster to compute"], 1, "Height changes with peak width and with scan timing; area is conserved."),
        ui.quiz("Our trace list is 20 times longer than the OpenMS feature list for the same run. The main reason is", ["OpenMS misses most compounds", "Traces are not compounds: isotope peaks, background ions and noise all form traces", "Our mass tolerance is too tight", "The runs differ"], 1, "Grouping and filtering turn traces into features."),
        ui.quiz("Features paired by mass show a dense diagonal band and a scatter of points far from it. For the alignment you should", ["Fit all points by least squares", "Fit the band robustly; the scatter is mismatched pairs", "Discard the run", "Widen the mass tolerance"], 1, "Mismatches are not noise around the line; they are a different population."),
        mo.md("## Limits"), ui.limitations("39"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Set the mass tolerance to 2 ppm. Do traces split? Look at the right panel of section 2 to see why.
    2. Group traces into isotope patterns: for each trace, look for partners at +1.00335 and +2.0067 with the same apex time. How many groups remain, and how does that compare with OpenMS's number?
    3. Estimate a signal-to-noise ratio for each trace (apex over the median of the chromatogram around it) and filter on it. Can you approach OpenMS's list from above?
    4. Add a curved distortion to run 2 (for example 0.0001 · (t − 400)²). How badly does the straight-line fit do, and what would you fit instead?
    5. Match features of the two real runs after alignment and compare their heights. How reproducible is intensity between runs?
    6. **Real tools:** OpenMS (FeatureFinderMetabo, MapAlignerPoseClustering), XCMS (centWave, obiwarp), MZmine, MS-DIAL; for proteomics the same step is done by MaxQuant, FragPipe (IonQuant) and DIA-NN.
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
