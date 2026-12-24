import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="08 Isoforms, splicing, fusions")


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
    ui.header("08 · Isoforms, splicing, polyadenylation, fusions and circRNA", 80, [
        "resolve ambiguous reads with expectation-maximisation, the engine of Salmon, kallisto and RSEM",
        "draw a sashimi plot and estimate percent spliced in (PSI) with honest uncertainty",
        "recognise the five splicing event types, and test for differential splicing between groups",
        "spot alternative polyadenylation, fusions and circular RNA from read evidence",
    ], ["chrX_gtf", "splice_ERR188383", "splice_ERR188428", "splice_ERR188454", "splice_ERR204916"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The problem: which isoform did this read come from?

    Isoforms share exons, so most reads fit several of them. Let $\theta_t$ be the fraction of fragments from transcript $t$, and let read class $c$ be compatible with a set of transcripts. EM guesses, splits, and improves:

    - **E step:** split each ambiguous class in proportion to the current guess: $\ \hat n_{ct}=n_c\dfrac{\theta_t/\tilde\ell_t}{\sum_{u\in c}\theta_u/\tilde\ell_u}$
    - **M step:** re-estimate the abundances: $\ \theta_t=\dfrac{\sum_c\hat n_{ct}}{\sum_c n_c}$

    The effective length $\tilde\ell_t$ is the number of positions where a fragment could start, and $n_1\dots n_4$ are the reads in each class. Edit the matrix: rows are read classes, columns are isoforms, 1 means compatible.
    """)


@app.cell
def _(mo):
    compat = mo.ui.matrix([[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0]], min_value=0, max_value=1, step=1, row_labels=["Class 1", "Class 2", "Class 3", "Class 4"], column_labels=["Isoform A", "Isoform B", "Isoform C"], label="Compatibility")
    class_n = mo.ui.array([mo.ui.number(0, 5000, value=v, label=f"n{i + 1}") for i, v in enumerate([600, 500, 250, 200])])
    eff_len = mo.ui.array([mo.ui.number(100, 10000, value=v, label=f"Length {n}") for n, v in zip("ABC", [1000, 2000, 1500])])
    mo.hstack([compat, mo.vstack(list(class_n)), mo.vstack(list(eff_len))], justify="start", gap=3)
    return class_n, compat, eff_len


@app.cell
def _(class_n, compat, eff_len, np):
    def em_isoforms(M, n, length, iters=200):
        M, n, length = np.asarray(M, float), np.asarray(n, float), np.asarray(length, float)
        theta = np.full(M.shape[1], 1 / M.shape[1]); hist = [theta]
        for _ in range(iters):
            w = M * theta / length
            s = w.sum(1, keepdims=True)
            share = np.divide(w, s, out=np.zeros_like(w), where=s > 0)      # E step: split each class
            theta = (share * n[:, None]).sum(0); theta = theta / max(theta.sum(), 1e-12)   # M step
            hist.append(theta)
        return np.array(hist), share

    em_path, em_share = em_isoforms(compat.value, class_n.value, eff_len.value)
    return (em_path,)


@app.cell
def _(ui):
    em_step, _view = ui.play("EM iteration", 100, ms=150)
    _view
    return (em_step,)


@app.cell(hide_code=True)
def _(eff_len, em_path, em_step, np, plt, ui):
    _it = int(em_step.value["value"]); _t = em_path[_it]; _tpm = _t / np.array(eff_len.value); _tpm = _tpm / _tpm.sum(); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1.5, 1])
    for _i, _n in enumerate("ABC"): _ax[0].plot(em_path[:101, _i], color=ui.CYCLE[_i], ls=["-", "--", "-."][_i], label=f"Isoform {_n}"); _ax[0].plot(_it, _t[_i], "o", color=ui.CYCLE[_i])
    _ax[0].set(xlabel="Iteration", ylabel="Fraction of fragments θ", ylim=(-0.02, 1.02), title="Estimates converge from equal shares"); _ax[0].legend()
    _ax[1].bar([f"Isoform {n}" for n in "ABC"], _tpm * 100, color=ui.CYCLE[:3]); _ax[1].set(ylabel="Share of molecules (%)", title=f"After {_it} iterations, length-corrected"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.callout(mo.md("Make two columns identical (say A and B) **and** give them the same effective length. EM still returns numbers, but the split between those two never moves from its starting value. They are **not identifiable**. If their lengths differ, EM hands everything to the shorter one, which is no more trustworthy. Only junction reads or long reads can separate them. Salmon and kallisto report bootstrap uncertainty for this reason."), kind="warn")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Real junction reads

    RNA-seq from four lymphoblastoid cell lines, aligned with STAR to a piece of the X chromosome (positions are relative to that piece). A spliced read has an `N` in its CIGAR string: the intron it jumps.
    """)


@app.cell
def _(data, io):
    from collections import Counter

    SAMPLES = ["ERR188383", "ERR188428", "ERR188454", "ERR204916"]
    rna = {s: [r for r in io.read_bam(data.fetch("splice_" + s)) if not (r.is_unmapped or r.is_secondary)] for s in SAMPLES}
    junctions = {s: Counter(j for r in rs for j in r.junctions()) for s, rs in rna.items()}
    gtf = io.read_gtf(data.fetch("chrX_gtf"))
    f"{sum(map(len, rna.values())):,} reads, {len(set().union(*junctions.values()))} distinct junctions"
    return Counter, SAMPLES, gtf, junctions, rna


@app.cell
def _(SAMPLES, mo):
    EVENTS = {"FLNA, 24 nt exon": ((3345845, 3348023), (3348047, 3348206), (3345845, 3348206), "FLNA"), "NONO, 57 nt exon": ((2260462, 2261137), (2261194, 2267369), (2260462, 2267369), "NONO")}
    event = mo.ui.dropdown(list(EVENTS), value="FLNA, 24 nt exon", label="Cassette exon")
    which = mo.ui.multiselect(SAMPLES, value=SAMPLES, label="Samples")
    mo.hstack([event, which], justify="start", gap=2)
    return EVENTS, event, which


@app.cell(hide_code=True)
def _(C, Counter, EVENTS, event, gtf, junctions, mo, np, plt, rna, which):
    mo.stop(not which.value, mo.callout("Pick at least one sample.", kind="warn"))
    _j1, _j2, _sk, _gene = EVENTS[event.value]; _lo, _hi = _sk[0] - 350, _sk[1] + 350; _cov = np.zeros(_hi - _lo); _jc = Counter()
    for _s in which.value:
        _jc.update({j: n for j, n in junctions[_s].items() if _lo <= j[0] and j[1] <= _hi})
        for _r in rna[_s]:
            if _r.pos < _hi and _r.end > _lo:
                for _a, _, _n in _r.blocks(): _cov[max(0, _a - _lo):max(0, _a + _n - _lo)] += 1
    _fig, (_a1, _a2) = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, height_ratios=[4, 1]); _x = np.arange(_lo, _hi); _a1.fill_between(_x, _cov, color=C["sky"], lw=0); _top = _cov.max()
    for _k, (_j, _n) in enumerate(sorted(_jc.items())):
        if _n < 2: continue
        _col = C["orange"] if _j == _sk else C["blue"] if _j in (_j1, _j2) else C["grey"]; _m = np.linspace(0, 1, 60); _h = _top * (0.55 if _j == _sk else 0.3); _y = 4 * _m * (1 - _m) * _h + _top * 0.12; _a1.plot(_j[0] + _m * (_j[1] - _j[0]), _y, color=_col, lw=0.8 + np.log2(_n) / 2); _a1.text((_j[0] + _j[1]) / 2, _y.max(), str(_n), ha="center", va="bottom", color=_col, fontweight="bold")
    _a1.set(ylabel="Read depth", ylim=(0, _top * 1.1), title=f"{event.value}: orange skips the exon, blue includes it"); _g = gtf[(gtf.gene_name == _gene) & (gtf.feature == "exon") & (gtf.end > _lo) & (gtf.start < _hi)]
    for _i, (_tid, _tx) in enumerate(_g.groupby("transcript_id")):
        _a2.plot([_lo, _hi], [_i, _i], color=C["grey"], lw=0.5)
        for _e in _tx.itertuples(): _a2.plot([max(_e.start, _lo), min(_e.end, _hi)], [_i, _i], color=C["black"], lw=5, solid_capstyle="butt")
    _a2.set(yticks=[], xlabel="Position in the chrX subset", ylabel="Transcripts"); _a2.margins(y=0.2); _a2.ticklabel_format(style="plain", useOffset=False, axis="x"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. PSI: percent spliced in

    Including the exon produces **two** junctions, skipping produces **one**. Average the inclusion side so both isoforms count once per molecule:

    $$\hat\psi=\frac{(I_1+I_2)/2}{(I_1+I_2)/2+S}$$

    With a flat $\text{Beta}(1,1)$ prior, the posterior is $\text{Beta}(1+\bar I,\ 1+S)$. With 12 informative reads the interval is wide, and that is the honest answer.
    """)


@app.cell
def _(EVENTS, SAMPLES, event, junctions, pd, stats):
    _j1, _j2, _sk, _ = EVENTS[event.value]
    psi = pd.DataFrame([{"sample": s, "I1": junctions[s][_j1], "I2": junctions[s][_j2], "skip": junctions[s][_sk]} for s in SAMPLES] + [{"sample": "All pooled", "I1": sum(junctions[s][_j1] for s in SAMPLES), "I2": sum(junctions[s][_j2] for s in SAMPLES), "skip": sum(junctions[s][_sk] for s in SAMPLES)}])
    _inc = (psi.I1 + psi.I2) / 2
    _post = stats.beta(1 + _inc, 1 + psi["skip"])
    psi["PSI"], psi["low"], psi["high"] = _post.mean(), _post.ppf(0.025), _post.ppf(0.975)
    return (psi,)


@app.cell(hide_code=True)
def _(C, np, plt, psi):
    _fig, _ax = plt.subplots(figsize=(7, 2.9)); _y = np.arange(len(psi))[::-1]; _ax.errorbar(psi.PSI, _y, xerr=[psi.PSI - psi.low, psi.high - psi.PSI], fmt="o", color=C["blue"], capsize=3); _ax.set_yticks(_y, [f"{r.sample} ({r.I1}+{r.I2} in, {r.skip} out)" for r in psi.itertuples()]); _ax.set(xlabel="PSI, posterior mean and 95% interval", xlim=(0, 1)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How deep must you go?

    Two groups with PSI $\psi_1$ and $\psi_2$, $m$ informative reads each. Only a few percent of a gene's reads cross any one junction, so $m$ is much smaller than the gene's count.
    """)


@app.cell
def _(mo):
    ds = mo.ui.dictionary({"p1": mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="PSI in group 1", show_value=True), "p2": mo.ui.slider(0.05, 0.95, step=0.05, value=0.7, label="PSI in group 2", show_value=True), "rho": mo.ui.slider(0, 0.2, step=0.01, value=0.03, label="Biological spread ρ", show_value=True), "reps": mo.ui.slider(2, 10, value=3, label="Replicates", show_value=True)})
    mo.hstack([mo.vstack([ds["p1"], ds["p2"]]), mo.vstack([ds["rho"], ds["reps"]])], justify="start", gap=3)
    return (ds,)


@app.cell(hide_code=True)
def _(C, ds, np, plt, stats):
    _m = np.logspace(0.5, 3.5, 100); _v = ds.value; _f = lambda p: p * (1 - p) * (1 + (_m - 1) * _v["rho"]) / _m / _v["reps"]; _se = np.sqrt(_f(_v["p1"]) + _f(_v["p2"])); _pw = stats.norm.sf(1.96 - abs(_v["p1"] - _v["p2"]) / _se)
    _fig, _ax = plt.subplots(figsize=(7, 3)); _ax.semilogx(_m, _pw, color=C["purple"]); _ax.axhline(0.8, color=C["grey"], lw=1, ls="--"); _ax.set(xlabel="Informative reads per sample", ylabel="Power at p < 0.05", ylim=(0, 1.02), title="Beta-binomial variance: more reads stop helping once ρ dominates"); _ax.set_xticks([10, 100, 1000], ["10", "100", "1,000"]); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The five event types

    PSI is always *reads supporting one form / all informative reads*. What counts as informative depends on the event. Choose one.
    """)


@app.cell
def _(mo):
    ev_type = mo.ui.dropdown(["Skipped exon", "Alternative 5' splice site", "Alternative 3' splice site", "Mutually exclusive exons", "Retained intron"], value="Skipped exon", label="Event")
    ev_type
    return (ev_type,)


@app.cell(hide_code=True)
def _(C, ev_type, mo, np, plt):
    _E = {"Skipped exon": ([(0, 2), (4, 5), (7, 9)], [(2, 4, "I₁"), (5, 7, "I₂")], [(2, 7, "S")], r"\frac{(I_1+I_2)/2}{(I_1+I_2)/2+S}", "The most common type in human."),
     "Alternative 5' splice site": ([(0, 2), (2, 3), (7, 9)], [(3, 7, "I")], [(2, 7, "S")], r"\frac{I}{I+S}", "Two donors, one acceptor. The exon ends in two places."),
     "Alternative 3' splice site": ([(0, 2), (6, 7), (7, 9)], [(2, 6, "I")], [(2, 7, "S")], r"\frac{I}{I+S}", "One donor, two acceptors. Shifts of only 3 nt are common, and aligners easily confuse them."),
     "Mutually exclusive exons": ([(0, 1.5), (3, 4), (5.5, 6.5), (8, 9)], [(1.5, 3, "A₁"), (4, 8, "A₂")], [(1.5, 5.5, "B₁"), (6.5, 8, "B₂")], r"\frac{A_1+A_2}{A_1+A_2+B_1+B_2}", "One exon or the other, never both. Both forms make two junctions, so no halving is needed."),
     "Retained intron": ([(0, 3), (3, 6), (6, 9)], [], [(3, 6, "S")], r"\frac{D}{D+S}", "No junction marks retention. The evidence is depth D inside the intron, which pre-mRNA and genomic DNA also create.")}
    _ex, _inc, _skp, _f, _n = _E[ev_type.value]; _fig, _ax = plt.subplots(figsize=(8, 2.4)); _ax.plot([0, 9], [0, 0], color=C["black"], lw=1)
    _alt = {"Skipped exon": [1], "Alternative 5' splice site": [1], "Alternative 3' splice site": [1], "Mutually exclusive exons": [1, 2], "Retained intron": [1]}[ev_type.value]
    for _i, (_a, _b) in enumerate(_ex): _ax.fill_between([_a, _b], -0.35, 0.35, color=(C["orange"] if _i == 2 and len(_alt) == 2 else C["sky"]) if _i in _alt else C["black"], lw=0)
    for _set, _c, _s in ((_inc, C["blue"], 1), (_skp, C["orange"], -1)):
        for _a, _b, _l in _set: _m = np.linspace(0, 1, 50); _ax.plot(_a + _m * (_b - _a), _s * (0.35 + 3.2 * _m * (1 - _m)), color=_c, lw=2); _ax.text((_a + _b) / 2, _s * 1.33, _l, ha="center", va="center", color=_c, fontweight="bold")
    if ev_type.value == "Retained intron": _ax.text(4.5, 0.62, "D = read depth in the intron", ha="center", color=C["blue"], fontweight="bold")
    _ax.set(xlim=(-0.2, 9.2), ylim=(-1.6, 1.6)); _ax.axis("off"); mo.vstack([_fig, mo.md(rf"$$\psi={_f}$$" + "\n\n" + _n)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Find them in the real data

    Two junctions that share one end but not the other are an alternative choice. The strand tells which end is the donor (5' splice site), and the exon models tell a shifted splice site from a completely different exon.
    """)


@app.cell
def _(Counter, gtf, junctions, mo, pd):
    pooled = sum(junctions.values(), Counter())
    _ex = gtf[gtf.feature == "exon"]; gene_span = _ex.groupby("gene_name").agg(lo=("start", "min"), hi=("end", "max"), strand=("strand", "first"))
    def _same_exon(a, b): return bool(((_ex.start <= min(a, b)) & (_ex.end >= max(a, b))).any())
    _rows = []
    for _shared in (0, 1):
        _by = {}
        for _j, _n in pooled.items():
            if _n >= 3: _by.setdefault(_j[_shared], []).append(_j)
        for _js in _by.values():
            for _x, _y in zip(sorted(_js), sorted(_js)[1:]):
                _g = gene_span[(gene_span.lo <= _x[0]) & (gene_span.hi >= max(_x[1], _y[1])) & (gene_span.index != "Y_RNA")]
                if not len(_g): continue
                _o = 1 - _shared; _donor_shared = (_shared == 0) == (_g.strand.iloc[0] == "+"); _near = abs(_x[_o] - _y[_o]) <= 200 and _same_exon(_x[_o], _y[_o])      # 200 nt: a rule of thumb
                _kind = ("Alternative 3' splice site" if _donor_shared else "Alternative 5' splice site") if _near else "Different exon (skipping, first or last exon)"
                _rows.append((_g.index[0], _kind, abs(_x[_o] - _y[_o]), pooled[_x], pooled[_y], f"{_x[0]}-{_x[1]}", f"{_y[0]}-{_y[1]}"))
    alt_events = pd.DataFrame(_rows, columns=["gene", "type", "shift (nt)", "reads 1", "reads 2", "junction 1", "junction 2"]).sort_values(["type", "shift (nt)"]).reset_index(drop=True)
    mo.ui.table(alt_events, selection=None, page_size=8, show_column_summaries=False)
    return gene_span, pooled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Look for *DDX3X*, whose two acceptors lie 3 nt apart and add or drop a single amino acid. None of the pairs here is a clear mutually exclusive event.

    **Retained introns** need depth instead of junctions. For each intron with enough spliced reads we take a *low* quantile of its depth. A real retained intron is covered from end to end, while a small unannotated exon or a repeat covers only part of it.
    """)


@app.cell
def _(mo):
    ir_q = mo.ui.slider(0.0, 0.5, step=0.05, value=0.2, label="Quantile of intron depth used as D", show_value=True)
    ir_q
    return (ir_q,)


@app.cell
def _(gene_span, gtf, ir_q, np, pd, pooled, rna):
    _L = int(max(r.end for rs in rna.values() for r in rs)) + 1; _d = np.zeros(_L + 1)
    for _rs in rna.values():
        for _r in _rs:
            for _a, _, _n in _r.blocks(): _d[_a] += 1; _d[_a + _n] -= 1
    pooled_depth = np.cumsum(_d)
    _exs = gtf[gtf.feature == "exon"][["start", "end"]].drop_duplicates().to_numpy()
    _rows = []
    for (_a, _b), _n in pooled.items():
        _in = np.arange(_a + 5, _b - 5)
        if _n < 15 or len(_in) < 50: continue
        _hit = _exs[(_exs[:, 1] > _a) & (_exs[:, 0] < _b)]                               # annotated exons that touch this intron
        if ((_hit[:, 0] > _a) | (_hit[:, 1] < _b)).any(): continue                       # another exon lies inside: depth would be ambiguous
        _g = gene_span[(gene_span.lo <= _a) & (gene_span.hi >= _b) & (gene_span.index != "Y_RNA")]; _D = np.quantile(pooled_depth[_in], ir_q.value)
        _rows.append((_g.index[0] if len(_g) else "?", _a, _b, _b - _a, _n, pooled_depth[_in].mean(), (pooled_depth[_in] > 0).mean(), _D / (_D + _n)))
    introns = pd.DataFrame(_rows, columns=["gene", "start", "end", "length", "spliced reads", "mean depth", "fraction covered", "retention"]).sort_values(["retention", "fraction covered"], ascending=False).reset_index(drop=True)
    return (introns,)


@app.cell(hide_code=True)
def _(C, introns, mo, plt):
    _fig, _ax = plt.subplots(figsize=(7, 3)); _ax.semilogx(introns["spliced reads"], introns["fraction covered"] * 100, ".", color=C["blue"]); _ax.set(xlabel="Spliced reads across the intron", ylabel="Intron covered by any read (%)", ylim=(-3, 103), title=f"{len(introns)} introns; {(introns.retention > 0.05).sum()} with retention above 5%")
    for _r in introns.sort_values("fraction covered", ascending=False).head(3).itertuples(): _ax.annotate(_r.gene, (_r[5], _r[7] * 100), xytext=(6, 3), textcoords="offset points", fontsize=8, style="italic")
    mo.vstack([_fig, mo.ui.table(introns.round(3), selection=None, page_size=5, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **No intron here is retained.** Most have no read at all, and the best covered ones (short introns in *RPL10* and *RBM3*) hold about one read against 50 to 110 spliced ones. That is what well-made poly(A) RNA should look like.

    Pre-mRNA changes the picture. Below, a simulated intron: a fraction of finished mRNA retains it, and a fraction of all molecules is unfinished pre-mRNA, which contains *every* intron.
    """)


@app.cell
def _(mo):
    irs = mo.ui.dictionary({"ret": mo.ui.slider(0, 0.6, step=0.05, value=0.1, label="True retention in finished mRNA", show_value=True), "pre": mo.ui.slider(0, 0.6, step=0.05, value=0.3, label="Pre-mRNA share (high in rRNA-depleted RNA)", show_value=True)})
    mo.hstack([irs["ret"], irs["pre"]], justify="start", gap=2)
    return (irs,)


@app.cell(hide_code=True)
def _(C, irs, np, plt):
    _rng = np.random.default_rng(5); _r0, _p0 = irs["ret"].value, irs["pre"].value; _x = np.arange(900); _in = (_x >= 300) & (_x < 600); _un = _p0 + (1 - _p0) * _r0; _y = _rng.poisson(100 * np.where(_in, _un, 1.0)); _D = np.median(_y[_in]); _S = _rng.poisson(100 * (1 - _un), 200).mean(); _obs = _D / max(_D + _S, 1e-9); _bg = _p0
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3), width_ratios=[1.7, 1]); _ax[0].fill_between(_x, _y, color=C["light"], lw=0, step="mid"); _ax[0].axvspan(300, 600, color=C["orange"], alpha=0.2, label="Intron"); _ax[0].set(xlabel="Position", ylabel="Depth"); _ax[0].legend(loc="upper left"); _ax[1].bar(["True", "Measured", "Corrected"], [_r0, _obs, np.clip((_obs - _bg) / (1 - _bg), 0, 1)], color=[C["black"], C["orange"], C["green"]]); _ax[1].set(ylabel="Retention", ylim=(0, 1), title="Corrected with the gene's other introns"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (This panel uses the median depth, since the simulated intron has no hidden exons, and a low quantile would read too low.) Set the true retention to 0: the measured value equals the pre-mRNA share. The green bar subtracts it, using the depth of the gene's *other* introns as the background. This is why tools compare each intron with its neighbours in the same gene.

    ## 5. A differential splicing test

    Does PSI differ between two groups? Pooling all reads and using Fisher's test treats reads as replicates. That is the same mistake as treating cells as replicates in notebook 09. Instead each sample $j$ gets its own PSI, scattered around the group mean:

    $$I_j\mid\psi_j\sim\text{Binom}(n_j,\psi_j),\qquad\psi_j\sim\text{Beta}\ \text{with mean }\mu_g\text{ and intra-sample correlation }\rho$$

    We compare two models, one mean for everybody ($\mu_1=\mu_2$) or one per group, with a **likelihood-ratio test**:

    $$\Lambda=2\left[\ell(\hat\mu_1,\hat\mu_2)-\ell(\hat\mu)\right]\ \sim\ \chi^2_1\ \text{ if nothing changes}$$

    A few replicates cannot give a $\rho$ for each event, so we estimate one shared $\rho$ from the scatter of replicates across all events (the logic of dispersion sharing in notebook 07).
    """)


@app.cell
def _(np, stats):
    from scipy.special import gammaln

    def bb_loglik(k, n, p, rho):
        """Beta-binomial log-likelihood, up to a constant that cancels in the ratio."""
        t = 1 / rho - 1; a, b = p * t, (1 - p) * t
        return gammaln(k + a) + gammaln(n - k + b) - gammaln(n + t) + gammaln(t) - gammaln(a) - gammaln(b)

    def shared_rho(k, n, group):
        """How much more do replicates scatter than binomial sampling allows? One value for all events."""
        num = den = 0.0
        for g in np.unique(group):
            kk, nn = k[:, group == g], n[:, group == g]; N = np.maximum(nn.sum(1), 1); p = kk.sum(1) / N; v = p * (1 - p); seen = nn > 0
            ok = (v > 0.02) & (seen.sum(1) > 1)
            x2 = ((kk - nn * p[:, None]) ** 2 / np.maximum(nn, 1) / np.maximum(v, 1e-9)[:, None]).sum(1)
            num += (x2 - (seen.sum(1) - 1))[ok].sum(); den += ((nn - 1) * (1 - nn / N[:, None]) * seen).sum(1)[ok].sum()
        return float(np.clip(num / max(den, 1e-9), 1e-4, 0.5))

    def splicing_test(k, n, group, rho):
        """Likelihood-ratio test per event. The best mean is found on a grid."""
        grid = np.linspace(0.002, 0.998, 250)
        best = lambda cols: bb_loglik(k[:, cols, None], n[:, cols, None], grid, rho).sum(1).max(1)
        lr = 2 * (best(group == 0) + best(group == 1) - best(group >= 0))
        return stats.chi2.sf(np.maximum(lr, 0), 1)

    return gammaln, shared_rho, splicing_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Try it where the truth is known

    2,000 simulated events, of which 10% truly change.
    """)


@app.cell
def _(mo):
    dsim = mo.ui.dictionary({"reps": mo.ui.slider(2, 10, value=3, label="Replicates per group", show_value=True), "depth": mo.ui.slider(5, 200, step=5, value=40, label="Informative reads per sample", show_value=True), "rho": mo.ui.slider(0.0, 0.2, step=0.01, value=0.05, label="Replicate spread ρ", show_value=True), "eff": mo.ui.slider(0.05, 0.5, step=0.05, value=0.3, label="True change in PSI", show_value=True)})
    mo.hstack([mo.vstack([dsim["reps"], dsim["depth"]]), mo.vstack([dsim["rho"], dsim["eff"]])], justify="start", gap=3)
    return (dsim,)


@app.cell
def _(dsim, np, pd, shared_rho, splicing_test, ui):
    def simulate_splicing(reps, depth, rho, eff, events=2000, frac=0.1, seed=0):
        rng = np.random.default_rng(seed); g = np.repeat([0, 1], reps); changed = rng.random(events) < frac; t = 1 / max(rho, 1e-4) - 1
        a = rng.uniform(0.05, 0.95, events); sign = np.where(a > 0.5, -1, 1); b = np.where(changed, np.clip(a + sign * eff, 0.02, 0.98), a)
        mu = np.where(g == 0, a[:, None], b[:, None]); n = rng.poisson(rng.gamma(2, depth / 2, (events, 1)), (events, 2 * reps)); k = rng.binomial(n, rng.beta(mu * t, (1 - mu) * t)); keep = (n >= 3).all(1)
        return k[keep], n[keep], g, changed[keep]

    _k, _n, _g, ds_truth = simulate_splicing(**dsim.value)
    ds_rho = shared_rho(_k, _n, _g)
    _psi = lambda c: _k[:, c].sum(1) / _n[:, c].sum(1)
    ds_res = pd.DataFrame({"dPSI": _psi(_g == 1) - _psi(_g == 0), "p": splicing_test(_k, _n, _g, ds_rho), "p_pooled": splicing_test(_k, _n, _g, 1e-4)})
    ds_res["FDR"], ds_res["FDR_pooled"] = ui.bh(ds_res.p), ui.bh(ds_res.p_pooled)
    return ds_res, ds_rho, ds_truth


@app.cell
def _(mo):
    dpsi_cut = mo.ui.slider(0, 0.4, step=0.05, value=0.1, label="Minimum |ΔPSI|", show_value=True)
    dpsi_cut
    return (dpsi_cut,)


@app.cell(hide_code=True)
def _(C, dpsi_cut, ds_res, ds_rho, ds_truth, mo, np, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True, sharex=True); _st = []
    for _a, _p, _f, _t in [(_ax[0], "p_pooled", "FDR_pooled", "Reads as replicates"), (_ax[1], "p", "FDR", f"Beta-binomial, estimated ρ = {ds_rho:.3f}")]:
        _y = -np.log10(np.maximum(ds_res[_p], 1e-30)); _c = (ds_res[_f] < 0.05) & (ds_res.dPSI.abs() >= dpsi_cut.value); _a.scatter(ds_res.dPSI[~_c], _y[~_c], s=5, color=C["light"], label="Not called"); _m = _c & ds_truth; _a.scatter(ds_res.dPSI[_m], _y[_m], s=9, color=C["blue"], label="Called, truly changed"); _m = _c & ~ds_truth; _a.scatter(ds_res.dPSI[_m], _y[_m], s=16, marker="x", color=C["orange"], label="Called, false"); _a.set(xlabel="Change in PSI", title=_t); _st.append((_t.split(",")[0], int(_c.sum()), (_c & ~ds_truth).sum() / max(1, _c.sum()), (_c & ds_truth).sum() / max(1, ds_truth.sum())))
    _ax[0].set_ylabel("-log10 p"); _ax[1].legend(*_ax[0].get_legend_handles_labels(), fontsize=8, loc="upper center"); mo.vstack([_fig, mo.hstack([mo.stat(f"{n:,}", label=f"Called at FDR 5%: {t.lower()}", caption=f"{f:.0%} are false, {w:.0%} of true changes found") for t, n, f, w in _st], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Now the real data: two against two

    Two samples are from British (GBR) and two from Yoruba (YRI) donors. LeafCutter's idea avoids naming events at all: junctions that share a splice site form a **cluster**, and the test asks whether the *mix* of junctions in a cluster differs. The beta-binomial becomes a **Dirichlet-multinomial** with one proportion per junction, and the test has (junctions − 1) degrees of freedom.
    """)


@app.cell
def _(
    SAMPLES,
    gammaln,
    gene_span,
    junctions,
    np,
    pd,
    pooled,
    shared_rho,
    stats,
    ui,
):
    from scipy.optimize import minimize

    def junction_clusters(counts, min_reads=5):
        """Group junctions that share a donor or an acceptor."""
        js = [j for j, n in counts.items() if n >= min_reads]; group = {j: {j} for j in js}
        for i, a in enumerate(js):
            for b in js[:i]:
                if (a[0] == b[0] or a[1] == b[1]) and group[a] is not group[b]:
                    m = group[a] | group[b]
                    for j in m: group[j] = m
        return sorted({tuple(sorted(m)) for m in group.values() if len(m) > 1})

    def dm_fit(Y, rho):
        """Best Dirichlet-multinomial log-likelihood for samples (rows) sharing one set of proportions."""
        t = 1 / rho - 1; N = Y.sum(1)
        def nll(z):
            z = np.r_[z, 0.0]; p = np.exp(z - z.max()); p = np.clip(p / p.sum(), 1e-6, None)
            return -(gammaln(t) - gammaln(N + t) + (gammaln(Y + p * t) - gammaln(p * t)).sum(1)).sum()
        q = Y.sum(0) + 0.5; return -minimize(nll, np.log(q[:-1] / q[-1]), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-8)).fun

    def cluster_test(Y, labels, rho):
        lr = 2 * (dm_fit(Y[labels == 0], rho) + dm_fit(Y[labels == 1], rho) - dm_fit(Y, rho)); return stats.chi2.sf(max(lr, 0), Y.shape[1] - 1)

    clusters = junction_clusters(pooled)
    cl_counts = [np.array([[junctions[s][j] for j in c] for s in SAMPLES]) for c in clusters]
    _grp = np.array([0, 0, 1, 1])
    _k = np.array([y[:, i] for y in cl_counts for i in range(y.shape[1])]); _n = np.array([y.sum(1) for y in cl_counts for i in range(y.shape[1])])
    real_rho = max(shared_rho(_k, _n, _grp), 0.005)                                    # a small floor: a handful of clusters says little about ρ
    _name = lambda c: next(iter(gene_span[(gene_span.lo <= c[0][0]) & (gene_span.hi >= c[-1][1]) & (gene_span.index != "Y_RNA")].index), "?")
    cluster_res = pd.DataFrame([{"gene": _name(c), "junctions": len(c), "reads GBR": " / ".join(map(str, y[:2].sum(0))), "reads YRI": " / ".join(map(str, y[2:].sum(0))), "largest change": np.abs(y[:2].sum(0) / y[:2].sum() - y[2:].sum(0) / y[2:].sum()).max(), "p": cluster_test(y, _grp, real_rho)} for c, y in zip(clusters, cl_counts)])
    cluster_res["FDR"] = ui.bh(cluster_res.p); cluster_res = cluster_res.sort_values("p").reset_index(drop=True)
    swapped_p = [[cluster_test(y, np.array(l), real_rho) for y in cl_counts] for l in ([0, 1, 0, 1], [0, 1, 1, 0])]
    return cluster_res, clusters, real_rho, swapped_p


@app.cell(hide_code=True)
def _(cluster_res, clusters, mo, real_rho, swapped_p):
    mo.vstack([mo.md(f"**{len(clusters)} clusters, ρ = {real_rho:.3f}. {(cluster_res.FDR < 0.05).sum()} significant at FDR 5%.** Smallest p-value: {cluster_res.p.min():.2g} for the real groups, against {min(swapped_p[0]):.2g} and {min(swapped_p[1]):.2g} when the samples are regrouped so that each group mixes both populations."), mo.ui.table(cluster_res.round(4), selection=None, page_size=8, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read this as a demonstration of the method, not as biology. These files hold about 8,100 reads per sample. Two against two is the smallest possible design, and only two other groupings exist to check against. "Nothing significant" here means **too little data to tell**, not "no difference". Use the simulator above to see what a study would need.

    In practice, report the change in PSI together with the FDR. With great depth, a shift of 2 points becomes significant without mattering.

    ## 6. Other read signatures (simulated)

    Choose an event and see the evidence that a detection tool looks for.
    """)


@app.cell
def _(mo):
    sig = mo.ui.tabs({
        "Alternative polyadenylation": mo.md("A gene uses a **proximal** (short 3' UTR) or **distal** (long 3' UTR) site. In standard RNA-seq you see a *step* in 3' UTR coverage. The best breakpoint minimises the squared error of a two-level fit; the usage of the distal site is (level after) / (level before)."),
        "Fusion": mo.md("Two genes joined by a rearrangement give **spanning pairs** (one mate in each gene) and **split reads** (one read across the joint). Real joints usually coincide with exon boundaries. Random chimeras from template switching do not, and they scatter."),
        "circRNA": mo.md("Back-splicing joins a downstream donor to an upstream acceptor, so the two halves of the read align in **reversed order**. Only the reads across this back-splice junction are proof. All others look like ordinary mRNA."),
    })
    sig


@app.cell
def _(mo):
    apa = mo.ui.slider(0, 1, step=0.05, value=0.35, label="APA: fraction of transcripts using the distal site", show_value=True)
    sigdepth = mo.ui.slider(5, 200, step=5, value=60, label="Depth", show_value=True)
    mo.hstack([apa, sigdepth], justify="start", gap=2)
    return apa, sigdepth


@app.cell(hide_code=True)
def _(C, apa, np, plt, sigdepth):
    _rng = np.random.default_rng(3); _L = 2000; _site = 800; _mean = np.where(np.arange(_L) < _site, 1.0, apa.value) * sigdepth.value; _y = np.convolve(_rng.poisson(np.maximum(_mean, 0.01) / 5, _L), np.ones(50) / 10, "same")
    _cs, _c2 = np.cumsum(_y), np.cumsum(_y**2); _k = np.arange(50, _L - 50); _sse = (_c2[_k] - _cs[_k] ** 2 / (_k + 1)) + (_c2[-1] - _c2[_k] - (_cs[-1] - _cs[_k]) ** 2 / (_L - _k - 1)); _bp = _k[_sse.argmin()]; _u1, _u2 = _y[:_bp].mean(), _y[_bp:].mean()
    _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.4)); _ax[0].fill_between(range(_L), _y, color=C["light"]); _ax[0].plot([0, _bp, _bp, _L], [_u1, _u1, _u2, _u2], color=C["orange"], lw=2); _ax[0].axvline(_site, color=C["blue"], ls=":"); _ax[0].set(xlabel="Position in 3' UTR", ylabel="Coverage", title=f"APA: site at {_bp}, distal use {_u2 / _u1:.2f}")
    _n = max(4, sigdepth.value // 4); _a, _b = _rng.uniform(0, 1, _n), _rng.uniform(1.3, 2.3, _n); _ax[1].axvspan(0, 1, color=C["blue"], alpha=0.12); _ax[1].axvspan(1.3, 2.3, color=C["orange"], alpha=0.12)
    for _i in range(_n): _sp = _i % 3 == 0; _ax[1].plot([1 - 0.05 * _rng.random() - 0.02 if _sp else _a[_i], 1.3 + 0.05 * _rng.random() + 0.02 if _sp else _b[_i]], [_i, _i], color=C["black"] if _sp else C["grey"], lw=1.6 if _sp else 0.8, marker="s", ms=3)
    _ax[1].set(xticks=[0.5, 1.8], xticklabels=["Gene A", "Gene B"], yticks=[], title="Fusion: split reads (black)"); _t = np.linspace(0, 2 * np.pi, 200); _ax[2].plot(np.cos(_t), np.sin(_t), color=C["light"], lw=10)
    for _i in range(9): _s = _rng.uniform(0, 2 * np.pi); _w = np.linspace(_s, _s + 0.7, 30); _cross = any(abs(((v - np.pi / 2 + np.pi) % (2 * np.pi)) - np.pi) < 0.03 for v in _w); _r = 1.18 + 0.07 * (_i % 4); _ax[2].plot(_r * np.cos(_w), _r * np.sin(_w), color=C["orange"] if _cross else C["grey"], lw=2.5)
    _w = np.linspace(np.pi / 2 - 0.35, np.pi / 2 + 0.35, 30); _ax[2].plot(1.5 * np.cos(_w), 1.5 * np.sin(_w), color=C["orange"], lw=2.5); _ax[2].plot([0, 0], [0.88, 1.62], color=C["black"], lw=1.5); _ax[2].text(0, 0, "back-splice\njunction at top", ha="center", va="center", fontsize=9); _ax[2].set_aspect("equal"); _ax[2].axis("off"); _ax[2].set_title("circRNA: only orange reads are proof"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Draw a splice graph

    Exons are nodes and junctions are arrows. Every path from the first to the last exon is a possible isoform. **Click one exon, then another, to add a junction. Click a junction to remove it.** Dragging only moves the exons.
    """)


@app.cell
def _(mo):
    from wigglystuff import EdgeDraw

    EXONS = ["E1", "E2", "E3", "E4", "E5"]
    splice_graph = mo.ui.anywidget(EdgeDraw(names=EXONS, height=300, width=560, links=[("E1", "E2"), ("E2", "E3"), ("E1", "E3"), ("E3", "E4"), ("E4", "E5"), ("E3", "E5")]))
    splice_graph
    return EXONS, splice_graph


@app.cell(hide_code=True)
def _(EXONS, mo, np, pd, splice_graph):
    _j = sorted({(l["source"], l["target"]) for l in splice_graph.value["links"] if l["source"] < l["target"]}); _paths = []
    def _walk(p):
        if p[-1] == EXONS[-1]: _paths.append(p)
        for a, b in _j:
            if a == p[-1]: _walk(p + [b])
    _walk([EXONS[0]])
    if _paths:
        _M = np.array([[int((a, b) in set(zip(p, p[1:]))) for p in _paths] for a, b in _j]); _rk = np.linalg.matrix_rank(_M); _t = pd.DataFrame(_M, index=[f"{a}→{b}" for a, b in _j], columns=["-".join(p) for p in _paths]).rename_axis("junction").reset_index()
        _msg = "Junction counts alone can tell all of them apart." if _rk == len(_paths) else f"Junction counts give only {_rk} independent equations for {len(_paths)} unknown abundances: many different mixtures fit equally well."
        _out = mo.vstack([mo.callout(mo.md(f"**{len(_paths)} isoforms, {len(_j)} junctions, rank {_rk}.** {_msg}"), kind="success" if _rk == len(_paths) else "warn"), mo.ui.table(_t, selection=None, show_column_summaries=False)])
    else: _out = mo.callout("No path leads from E1 to E5. Add a junction. Only junctions that point to a later exon count.", kind="neutral")
    _out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two skippable exons already give four isoforms and only three independent equations. A single read that covers both choices, or a long read, adds the missing one.

    ### Novel transcripts and long reads

    Assemblers such as StringTie build a **splice graph** (exons as nodes, junctions as edges) and choose a small set of paths that explains the coverage. Junctions far apart on the transcript are never seen in the same short read, so with $k$ independent cassette exons there are $2^k$ possible isoforms
    and only $k$ PSI values to constrain them. Long reads see each molecule end to end. Their own trap is **truncation**: a 5'-incomplete read looks like a new, shorter isoform. Require support for the start site (CAGE) before believing it.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A cassette exon has 30 and 26 reads on its two inclusion junctions and 14 on the skipping junction. PSI is about", ["0.80", "0.67", "0.50", "0.88"], 1, "Mean inclusion is 28, so 28 / (28 + 14) = 0.67. Using 56 / 70 = 0.80 would count each inclusion molecule twice."),
        ui.quiz("Which library is unsuitable for circRNA discovery?", ["rRNA-depleted total RNA", "RNase R treated RNA", "Poly(A)-selected RNA", "Random-primed total RNA"], 2, "Circles have no poly(A) tail, so selection removes them."),
        ui.quiz("You pool three replicates per group and run Fisher's exact test on junction reads. What goes wrong?", ["Nothing, pooling adds power", "Differences between replicates are mistaken for a group effect", "PSI is biased upward", "Junction reads are counted twice"], 1, "Reads from one sample share that sample's PSI. Pooling hides the spread between samples, so p-values become far too small."),
        mo.md("## Limits"), ui.limitations("08"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Write down the log-likelihood $\sum_c n_c\log\sum_{t\in c}\theta_t/\tilde\ell_t$ and confirm it rises at every EM step.
    2. Find another junction pair that shares a donor (`junctions["ERR188383"]`) and compute its PSI.
    3. **Real tools:** Salmon, kallisto, RSEM; rMATS, MAJIQ, LeafCutter, SUPPA2; DaPars, STAR-Fusion, Arriba, CIRCexplorer; IsoQuant, Bambu, FLAIR for long reads.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form08, view08 = panel.editor("P08")
    view08
    return (form08,)


@app.cell(hide_code=True)
def _(form08, panel):
    panel.result("P08", form08)


if __name__ == "__main__":
    app.run()
