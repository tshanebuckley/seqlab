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
    ui.header("08 · Isoforms, splicing, polyadenylation, fusions and circRNA", 60, [
        "resolve ambiguous reads with expectation-maximisation, the engine of Salmon, kallisto and RSEM",
        "draw a sashimi plot and estimate percent spliced in (PSI) with honest uncertainty",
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
def _(mo):
    em_step = mo.ui.slider(0, 100, value=0, label="EM iteration", show_value=True)
    em_step
    return (em_step,)


@app.cell(hide_code=True)
def _(eff_len, em_path, em_step, np, plt, ui):
    _t = em_path[em_step.value]; _tpm = _t / np.array(eff_len.value); _tpm = _tpm / _tpm.sum(); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1.5, 1])
    for _i, _n in enumerate("ABC"): _ax[0].plot(em_path[:101, _i], color=ui.CYCLE[_i], ls=["-", "--", "-."][_i], label=f"Isoform {_n}"); _ax[0].plot(em_step.value, _t[_i], "o", color=ui.CYCLE[_i])
    _ax[0].set(xlabel="Iteration", ylabel="Fraction of fragments θ", ylim=(-0.02, 1.02), title="Estimates converge from equal shares"); _ax[0].legend()
    _ax[1].bar([f"Isoform {n}" for n in "ABC"], _tpm * 100, color=ui.CYCLE[:3]); _ax[1].set(ylabel="Share of molecules (%)", title=f"After {em_step.value} iterations, length-corrected"); _fig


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
    ## 4. Other read signatures (simulated)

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
    ### Novel transcripts and long reads

    Assemblers such as StringTie build a **splice graph** (exons as nodes, junctions as edges) and choose a small set of paths that explains the coverage. Junctions far apart on the transcript are never seen in the same short read, so with $k$ independent cassette exons there are $2^k$ possible isoforms
    and only $k$ PSI values to constrain them. Long reads see each molecule end to end. Their own trap is **truncation**: a 5'-incomplete read looks like a new, shorter isoform. Require support for the start site (CAGE) before believing it.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A cassette exon has 30 and 26 reads on its two inclusion junctions and 14 on the skipping junction. PSI is about", ["0.80", "0.67", "0.50", "0.88"], 1, "Mean inclusion is 28, so 28 / (28 + 14) = 0.67. Using 56 / 70 = 0.80 would count each inclusion molecule twice."),
        ui.quiz("Which library is unsuitable for circRNA discovery?", ["rRNA-depleted total RNA", "RNase R treated RNA", "Poly(A)-selected RNA", "Random-primed total RNA"], 2, "Circles have no poly(A) tail, so selection removes them."),
        mo.md("## Limits"), ui.limitations("08"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Write down the log-likelihood $\sum_c n_c\log\sum_{t\in c}\theta_t/\tilde\ell_t$ and confirm it rises at every EM step.
    2. Find another junction pair that shares a donor (`junctions["ERR188383"]`) and compute its PSI.
    3. **Real tools:** Salmon, kallisto, RSEM; rMATS, MAJIQ, LeafCutter, SUPPA2; DaPars, STAR-Fusion, Arriba, CIRCexplorer; IsoQuant, Bambu, FLAIR for long reads.
    """)})])


if __name__ == "__main__":
    app.run()
