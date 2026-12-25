import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="13 Hi-C and genome folding")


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
    ui.header("13 · Hi-C: how the genome folds", 50, [
        "balance a contact matrix with ICE and check it against published weights",
        "fit the contact-decay curve and relate it to polymer models",
        "find A/B compartments with an eigenvector and TADs with an insulation score",
        "watch TAD boundaries fade when CTCF is removed, in real data",
    ], ["hic_neurons", "hic_untreated", "hic_auxin"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The contact matrix

    Hi-C cuts chromatin, joins DNA ends that lie close together in the nucleus, and sequences the joints. Entry $C_{ij}$ counts read pairs linking bins $i$ and $j$. Below: mouse cortical neurons at 1 Mb resolution, raw counts.

    Some bins get more reads just because they have more cut sites, better mappability or friendlier GC content. If each bin has a bias $b_i$, then $C_{ij}=b_ib_jT_{ij}$. **ICE balancing** assumes every bin should have the same total number of contacts, and repeats:

    $$b_i\leftarrow b_i\cdot\frac{\sum_j W_{ij}}{\text{mean}},\qquad W_{ij}=\frac{C_{ij}}{b_ib_j}$$
    """)


@app.cell
def _(mo, ui):
    CHROMS = [f"chr{i}" for i in range(1, 20)]
    hic_chrom = mo.ui.dropdown(CHROMS, value="chr2", label="Chromosome")
    ice_n, _view = ui.play("Balancing iterations", 30, ms=700)
    mo.vstack([hic_chrom, _view])
    return hic_chrom, ice_n


@app.cell
def _(data, hic_chrom, ice_n, io, np):
    def ice(C0, iters):
        """Iterative correction. Bins with very low coverage are masked. Returns the matrix, biases and the spread of row sums."""
        A = C0.copy(); np.fill_diagonal(A, 0); A[np.arange(len(A) - 1), np.arange(1, len(A))] = 0; A[np.arange(1, len(A)), np.arange(len(A) - 1)] = 0
        cov = A.sum(0); good = cov > 0.2 * np.median(cov[cov > 0]); A[~good] = 0; A[:, ~good] = 0
        b = np.ones(len(A)); spread = []
        for _ in range(iters + 1):
            W = A / np.outer(b, b); s = W.sum(0); s = np.where(good, s / s[good].mean(), 1); spread.append(s[good].std())
            if _ < iters: b *= np.sqrt(s)                             # square root: a damped, steadier update
        b[~good] = np.nan
        return A / np.outer(b, b), b, spread

    raw_m, _ = io.read_cool(data.fetch("hic_neurons"), hic_chrom.value)
    published, _ = io.read_cool(data.fetch("hic_neurons"), hic_chrom.value, "weight")
    balanced, bias, ice_spread = ice(raw_m, int(ice_n.value["value"]))
    return balanced, ice, ice_spread, published, raw_m


@app.cell(hide_code=True)
def _(C, balanced, ice, ice_n, ice_spread, np, plt, published, raw_m):
    from matplotlib.colors import LogNorm
    _fig, _ax = plt.subplots(1, 3, figsize=(12.5, 3.9), width_ratios=[1.15, 1.15, 1]); _show = [np.where(raw_m > 0, raw_m, np.nan), np.where(balanced > 0, balanced, np.nan)]
    for _a, _m, _t in zip(_ax, _show, ["Raw counts", f"After {int(ice_n.value['value'])} iterations"]): _im = _a.imshow(_m, cmap="magma_r", norm=LogNorm(np.nanquantile(_m, 0.02), np.nanquantile(_m, 0.995))); _a.set(title=_t, xlabel="Mb", ylabel="Mb"); _fig.colorbar(_im, ax=_a, shrink=0.8)
    _ref = ice(raw_m, 40)[2]; _ax[2].semilogy(_ref, color=C["light"]); _ax[2].semilogy(ice_spread, "o-", ms=3, color=C["blue"]); _pw = np.sqrt(1 / np.where(published.sum(0) > 0, 1, np.nan)); _ax[2].set(xlabel="Iteration", ylabel="Spread of row sums (sd / mean)", title="Balancing converges"); _fig


@app.cell(hide_code=True)
def _(data, hic_chrom, ice, mo, np, raw_m):
    import h5py
    with h5py.File(data.fetch("hic_neurons"), "r") as _h:
        _i = [c.decode() for c in _h["chroms/name"][:]].index(hic_chrom.value); _a, _b = _h["indexes/chrom_offset"][_i], _h["indexes/chrom_offset"][_i + 1]; _w = _h["bins/weight_cis"][_a:_b]
    _full = ice(raw_m, 40)[1]; _ok = np.isfinite(_w) & np.isfinite(_full)
    mo.md(f"**Check:** the correlation between our weights (1/bias, 40 iterations) and the weights stored in the file by the `cooler` software is **{np.corrcoef(1 / _full[_ok], _w[_ok])[0, 1]:.3f}**.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Contacts decay with distance

    The nearer two loci are along the chromosome, the more often they touch. Averaging each diagonal gives $P(s)$, which often follows a power law, $P(s)\propto s^{-\alpha}$. Polymer physics predicts $\alpha=1.5$ for an equilibrium globule at short range (a random walk) and $\alpha\approx1$ for a fractal globule. We fit a straight line on log-log axes.
    """)


@app.cell
def _(mo):
    ps_range = mo.ui.range_slider(1, 100, value=[2, 10], label="Fit range (Mb)", show_value=True)
    ps_range
    return (ps_range,)


@app.cell
def _(ice, np, ps_range, raw_m):
    _B = ice(raw_m, 30)[0]; _B = np.where(np.isfinite(_B), _B, 0); _good = _B.sum(0) > 0
    def decay(m, good):
        p = [m.diagonal(d)[good[d:] & good[:len(good) - d]].mean() if (good[d:] & good[:len(good) - d]).any() else np.nan for d in range(len(m))]; return np.array(p)
    ps = decay(_B, _good); _s = np.arange(ps_range.value[0], ps_range.value[1] + 1); _s = _s[(_s < len(ps)) & (_s >= 2)]; _s = _s[ps[_s] > 0]
    ps_fit = np.polyfit(np.log10(_s), np.log10(ps[_s]), 1) if len(_s) > 2 else (np.nan, np.nan)
    return decay, ps, ps_fit


@app.cell(hide_code=True)
def _(C, hic_chrom, np, plt, ps, ps_fit, ps_range):
    _x = np.arange(2, len(ps)); _fig, _ax = plt.subplots(figsize=(6.5, 3.6)); _ax.loglog(_x, ps[2:], color=C["blue"], label=hic_chrom.value); _z = np.array(ps_range.value, float).clip(2); _ax.loglog(_z, 10 ** np.polyval(ps_fit, np.log10(_z)), color=C["orange"], lw=2.5, ls="--", label=f"Fit: α = {-ps_fit[0]:.2f}"); _ax.set(xlabel="Distance s (Mb)", ylabel="Contact frequency P(s)"); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The slope depends on the range you fit, so a single exponent does not identify a polymer model.

    ## 3. Compartments: divide out distance, then find the main pattern

    Dividing by the expected value at each distance leaves $O/E_{ij}=C_{ij}/P(|i-j|)$. What remains looks like a plaid. Correlating its rows sharpens it, and the first eigenvector $v$ of the correlation matrix splits bins into two groups that prefer their own kind: **A** (active, gene-rich) and **B** (inactive).

    Its sign is arbitrary: $v$ and $-v$ are equally good. You need outside information, such as GC content or gene density, to say which side is A.
    """)


@app.cell
def _(mo):
    comp_src = mo.ui.dropdown({"Untreated ES cells (100 kb)": "hic_untreated", "CTCF removed (100 kb)": "hic_auxin"}, value="Untreated ES cells (100 kb)", label="Mouse chr1")
    flip = mo.ui.switch(label="Flip the sign")
    mo.hstack([comp_src, flip], justify="start", gap=2)
    return comp_src, flip


@app.cell
def _(comp_src, data, decay, flip, io, np):
    def observed_expected(m):
        good = m.sum(0) > 0.2 * np.median(m.sum(0)[m.sum(0) > 0]); e = decay(m, good); d = np.abs(np.subtract.outer(np.arange(len(m)), np.arange(len(m))))
        with np.errstate(divide="ignore", invalid="ignore"): oe = m / e[d]
        oe[~good] = np.nan; oe[:, ~good] = np.nan; return oe, good

    def coarsen(m, k):
        n = len(m) // k * k; return m[:n, :n].reshape(n // k, k, n // k, k).sum((1, 3))

    _m100, _ = io.read_cool(data.fetch(comp_src.value), "chr1")
    oe500, good500 = observed_expected(coarsen(_m100, 5))
    _x = np.clip(np.nan_to_num(oe500[np.ix_(good500, good500)], nan=1.0), 0, np.nanquantile(oe500, 0.99)); corr500 = np.corrcoef(_x)
    _w, _v = np.linalg.eigh(corr500); ev1 = np.full(len(oe500), np.nan); ev1[good500] = _v[:, -1] * np.sqrt(_w[-1]) * (-1 if flip.value else 1)
    corr_full = np.full(oe500.shape, np.nan); corr_full[np.ix_(good500, good500)] = corr500
    return corr_full, ev1, observed_expected, oe500


@app.cell(hide_code=True)
def _(C, corr_full, ev1, np, oe500, plt):
    _fig, _ax = plt.subplots(2, 2, figsize=(10, 6), height_ratios=[4, 1], sharex=True); _e = [0, len(ev1) / 2, len(ev1) / 2, 0]
    _im = _ax[0, 0].imshow(np.log2(oe500 + 1e-3), cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=_e, aspect="auto"); _ax[0, 0].set(title="Observed / expected (log2)", ylabel="Mb"); _fig.colorbar(_im, ax=_ax[0, 0]); _im = _ax[0, 1].imshow(corr_full, cmap="RdBu_r", vmin=-0.8, vmax=0.8, extent=_e, aspect="auto"); _ax[0, 1].set(title="Correlation of rows"); _fig.colorbar(_im, ax=_ax[0, 1])
    _x = np.arange(len(ev1)) / 2
    for _k in (0, 1): _ax[1, _k].fill_between(_x, np.nan_to_num(ev1), where=np.nan_to_num(ev1) > 0, color=C["orange"], step="mid", lw=0); _ax[1, _k].fill_between(_x, np.nan_to_num(ev1), where=np.nan_to_num(ev1) < 0, color=C["blue"], step="mid", lw=0); _ax[1, _k].set(xlabel="chr1 position (Mb)")
    _ax[1, 0].set_ylabel("Eigenvector 1"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. TADs: the insulation score

    A topologically associating domain is a stretch of chromatin that mostly contacts itself. Slide a square along the diagonal and average the contacts **across** each point:

    $$I(i)=\log_2\frac{\text{mean of }C_{ab},\ a\in[i-w,i),\ b\in(i,i+w]}{\text{chromosome average}}$$

    Few contacts cross a boundary, so boundaries are local minima. Depth relative to the neighbourhood is the boundary strength.

    The experiment (Nora et al. 2017, GSE98671): mouse ES cells in which **CTCF** can be destroyed by adding auxin. If CTCF makes TAD boundaries, they should weaken.
    """)


@app.cell
def _(mo):
    tad = mo.ui.dictionary({"w": mo.ui.slider(2, 20, value=5, label="Window w (100 kb bins)", show_value=True), "strength": mo.ui.slider(0.05, 1, step=0.05, value=0.2, label="Minimum boundary strength", show_value=True)})
    tad_pos = mo.ui.slider(5, 185, step=1, value=60, label="View centre (Mb)", show_value=True, full_width=True)
    mo.vstack([mo.hstack([tad["w"], tad["strength"]], justify="start", gap=2), tad_pos])
    return tad, tad_pos


@app.cell
def _(data, io, np, tad):
    unt, _ = io.read_cool(data.fetch("hic_untreated"), "chr1"); aux, _ = io.read_cool(data.fetch("hic_auxin"), "chr1")
    aux = aux * (unt.sum() / aux.sum())

    def insulation(m, w):
        good = m.sum(0) > 0; out = np.full(len(m), np.nan)
        for i in range(w, len(m) - w):
            if good[i - w:i + w + 1].mean() > 0.8: out[i] = m[i - w:i, i + 1:i + w + 1].mean()
        out[out <= 0] = np.nan
        return np.log2(out / np.nanmean(out))

    def boundaries(ins, w, min_strength):
        from scipy.signal import find_peaks
        x = -np.nan_to_num(ins, nan=np.nanmax(ins)); pk, prop = find_peaks(x, prominence=min_strength, wlen=6 * w); return pk[np.isfinite(ins[pk])], prop["prominences"][np.isfinite(ins[pk])]

    ins_unt, ins_aux = insulation(unt, tad["w"].value), insulation(aux, tad["w"].value)
    b_unt, s_unt = boundaries(ins_unt, tad["w"].value, tad["strength"].value); b_aux, s_aux = boundaries(ins_aux, tad["w"].value, tad["strength"].value)
    return aux, b_aux, b_unt, ins_aux, ins_unt, unt


@app.cell(hide_code=True)
def _(C, aux, b_aux, b_unt, ins_aux, ins_unt, np, plt, tad_pos, unt):
    _c = tad_pos.value * 10; _lo, _hi = max(0, _c - 50), min(len(unt), _c + 50); _x = np.arange(_lo, _hi) / 10; _fig, _ax = plt.subplots(2, 2, figsize=(10.5, 6), height_ratios=[3.4, 1], sharex=True); _vm = np.nanquantile(unt[_lo:_hi, _lo:_hi], 0.97) + 1e-9
    for _k, (_m, _i, _b, _t) in enumerate([(unt, ins_unt, b_unt, "Untreated"), (aux, ins_aux, b_aux, "CTCF removed, 2 days")]):
        _ax[0, _k].imshow(_m[_lo:_hi, _lo:_hi], cmap="Reds", vmin=0, vmax=_vm, extent=[_lo / 10, _hi / 10, _hi / 10, _lo / 10], aspect="auto"); _ax[0, _k].set_title(_t); _ax[1, _k].plot(_x, ins_unt[_lo:_hi], color=C["light"], lw=2, label="Untreated"); _ax[1, _k].plot(_x, _i[_lo:_hi], color=C["blue"] if _k == 0 else C["orange"]); _s = _b[(_b >= _lo) & (_b < _hi)]; _ax[1, _k].plot(_s / 10, _i[_s], "v", color=C["black"], ms=5); _ax[1, _k].set(xlabel="chr1 position (Mb)", ylim=(min(np.nanmin(ins_unt[_lo:_hi]), np.nanmin(ins_aux[_lo:_hi])) - 0.2, None))
    _ax[0, 0].set_ylabel("Mb"); _ax[1, 0].set_ylabel("Insulation"); _fig


@app.cell(hide_code=True)
def _(
    C,
    aux,
    b_aux,
    b_unt,
    ins_aux,
    ins_unt,
    mo,
    np,
    observed_expected,
    plt,
    unt,
):
    def _pile(m, bs, w=10):
        oe, _ = observed_expected(m); return np.nanmean([oe[b - w:b + w + 1, b - w:b + w + 1] for b in bs if w <= b < len(m) - w], axis=0)
    _P = [np.log2(_pile(m, b_unt)) for m in (unt, aux)]; _d = [np.array([np.nanmean(np.r_[i[b - 5:b - 2], i[b + 3:b + 6]]) - i[b] for b in b_unt if 5 < b < len(i) - 6]) for i in (ins_unt, ins_aux)]; _fig, _ax = plt.subplots(1, 3, figsize=(11.5, 3.4), width_ratios=[1, 1.15, 1])
    for _k, _t in enumerate(["Untreated", "CTCF removed"]): _im = _ax[_k].imshow(_P[_k], cmap="RdBu_r", vmin=-0.5, vmax=0.5, extent=[-1, 1, 1, -1]); _ax[_k].set(title=_t, xlabel="Mb from boundary")
    _fig.colorbar(_im, ax=_ax[1], label="log2 O/E", shrink=0.8); _ok = np.isfinite(_d[0]) & np.isfinite(_d[1]); _ax[2].scatter(_d[0][_ok], _d[1][_ok], s=10, color=C["purple"]); _l = [0, np.nanmax(_d[0])]; _ax[2].plot(_l, _l, color="k", lw=0.8); _ax[2].set(xlabel="Dip depth, untreated", ylabel="Dip depth, CTCF removed", title=f"Median {np.median(_d[0][_ok]):.2f} → {np.median(_d[1][_ok]):.2f}")
    mo.vstack([mo.md(f"**Average over {len(b_unt)} untreated boundaries.** With the same settings, {len(b_aux)} boundaries are found after CTCF removal."), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dips are shallower without CTCF: points fall below the diagonal. A caution about *regression to the mean*: we picked boundaries for being deep in the untreated sample, so they would look somewhat shallower in **any** second sample. A fair test picks boundaries in an independent replicate.

    Now switch the compartment plot above between the two samples. Compartments barely change, although the track may come out upside down (that arbitrary sign again; use the flip switch). That was the paper's key finding: TADs depend on CTCF, compartments do not.

    ## 5. Resolution and loops

    Halving the bin size splits the same reads over **four** times as many pixels. To keep the count per pixel, resolution must scale as $\text{depth}\propto 1/(\text{bin size})^2$.
    Loop callers (HiCCUPS) compare each pixel with its local surroundings using a Poisson test, just as MACS does along one dimension.
    """)


@app.cell
def _(mo):
    hd = mo.ui.dictionary({"reads": mo.ui.slider(7, 10, step=0.1, value=8.5, label="log10 valid read pairs", show_value=True), "dist": mo.ui.slider(50, 2000, step=50, value=300, label="Loop length (kb)", show_value=True), "enr": mo.ui.slider(1.2, 5, step=0.1, value=2, label="Loop enrichment", show_value=True)})
    mo.hstack([hd["reads"], hd["dist"], hd["enr"]], justify="start", gap=2)
    return (hd,)


@app.cell(hide_code=True)
def _(C, hd, np, plt, stats):
    _r = np.array([1, 2, 5, 10, 25, 50, 100.0]); _G = 3.1e6; _n = 10 ** hd["reads"].value * 0.6; _sm = np.arange(10, 1e5, 10.0); _norm = (1 / _sm).sum() * 10; _lam = _n * (1 / hd["dist"].value) / _norm * _r * (_r / _G)      # 60% cis pairs, P(s) ~ 1/s
    _crit = stats.poisson.isf(1e-5, _lam); _pw = stats.poisson.sf(_crit, _lam * hd["enr"].value); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.2)); _ax[0].loglog(_r, _lam, "o-", color=C["blue"]); _ax[0].axhline(10, color=C["grey"], ls="--"); _ax[0].set(xlabel="Bin size (kb)", ylabel="Expected pairs per pixel", title=f"At {hd['dist'].value} kb distance"); _ax[1].semilogx(_r, _pw, "o-", color=C["green"]); _ax[1].set(xlabel="Bin size (kb)", ylabel="P(detect a loop at p < 1e-5)", ylim=(-0.02, 1.05), title="Assumes the loop fills the pixel")
    for _a in _ax: _a.set_xticks([1, 5, 10, 25, 100], ["1", "5", "22", "25", "100"])
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The power curve is optimistic at large bins: a real loop is a point of roughly 10-20 kb, so its enrichment is diluted in a 100 kb pixel.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("You want to go from 10 kb to 5 kb bins at the same quality. How many more reads do you need?", ["The same", "2x", "4x", "8x"], 2, "Each pixel covers a quarter of the area."),
        ui.quiz("Your compartment track is the mirror image of a colleague's. The most likely reason is", ["Different biology", "The sign of an eigenvector is arbitrary", "Bad balancing", "Different depth"], 1, "Orient it with GC content or gene density."),
        mo.md("## Limits"), ui.limitations("25"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Call boundaries in the *auxin* sample and compare their depth in *untreated*. Is the effect of the regression-to-the-mean warning visible?
    2. Build a copy number gain into the raw matrix (multiply one block of rows and columns by 1.5). What does ICE do to it? Why is that a problem in cancer?
    3. **Real tools:** pairtools, cooler, cooltools, HiGlass, Juicer, HiCExplorer, Mustache, FitHiChIP.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form25, view25 = panel.editor("P25")
    view25
    return (form25,)


@app.cell(hide_code=True)
def _(form25, panel):
    panel.result("P25", form25)


if __name__ == "__main__":
    app.run()
