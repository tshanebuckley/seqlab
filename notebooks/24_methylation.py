import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="12 DNA methylation")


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
    return C, data, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("12 · DNA methylation: bisulfite and enzymatic sequencing", 45, [
        "follow a sequence through bisulfite conversion and back",
        "estimate methylation with uncertainty, and correct for incomplete conversion",
        "explain why a beta-binomial test beats Fisher's exact test when replicates vary",
        "smooth neighbouring CpGs and call differentially methylated regions",
    ], ["rrbs_test1", "rrbs_test2", "rrbs_ctrl1", "rrbs_ctrl2", "cpg_islands"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Conversion turns chemistry into sequence

    Bisulfite changes unmethylated cytosine into uracil, read as **T**. Methylated cytosine stays **C**. EM-seq reaches the same readout with enzymes and damages DNA less.
    Type a sequence. Lower-case `c` means methylated.
    """)


@app.cell
def _(mo):
    bis_seq = mo.ui.text("ACcGGTCAcGTTCCGAcGA", label="Top strand", full_width=True)
    bis_conv = mo.ui.slider(0.8, 1, step=0.005, value=1.0, label="Conversion efficiency", show_value=True)
    mo.vstack([bis_seq, bis_conv])
    return bis_conv, bis_seq


@app.cell(hide_code=True)
def _(bis_conv, bis_seq, mo, np):
    _rng = np.random.default_rng(0); _s = "".join(b for b in bis_seq.value if b in "ACGTc"); _lines = []
    for _ in range(6): _lines.append("".join("T" if (b == "C" and _rng.random() < bis_conv.value) else b.upper() for b in _s))
    _mark = "".join("|" if b == "c" else "." if b == "C" else " " for b in _s)
    mo.md(f"```\nreference  {_s.upper()}\n           {_mark}      | methylated C   . unmethylated C\n" + "\n".join(f"read {i + 1}     {r}" for i, r in enumerate(_lines)) + "\n```\nA `C` in a read under `.` is a conversion failure. It looks exactly like methylation.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two consequences:

    - **Alignment.** Reads no longer match the genome. Bismark converts all C to T in both reads and genome, aligns in this three-letter alphabet, then looks up the original bases.
    - **Bias.** With conversion rate $c$, an unmethylated C is read as C with probability $1-c$. If the true level is $\beta$, the observed level is $\beta_{obs}=\beta+(1-\beta)(1-c)$, so

    $$\hat\beta=\max\left(0,\ \frac{\beta_{obs}-(1-c)}{c}\right)$$

    You measure $c$ with unmethylated lambda phage DNA spiked into the library. A 98% conversion makes truly unmethylated sites look 2% methylated. That matters little at promoters, but a lot for rare non-CpG methylation.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    conv_map, _view = ui.formula_map({
        "obs": dict(tex=r"\beta_{obs}=\tangle{beta}+(1-\tangle{beta})(1-\tangle{c})", fn=lambda beta, c: beta + (1 - beta) * (1 - c), label="what you measure"),
        "hat": dict(tex=r"\hat\beta=\frac{\use{obs}-(1-\tangle{chat})}{\tangle{chat}}", fn=lambda obs, chat: (obs - (1 - chat)) / chat, label="corrected estimate"),
    }, dict(beta=ui.num(0.02, 0, 1, 0.01, r"\beta", "true methylation", 2), c=ui.num(0.98, 0.8, 1, 0.005, "c", "true conversion rate", 3), chat=ui.num(0.98, 0.8, 1, 0.005, r"\hat c", "conversion you assumed", 3)))
    mo.vstack([mo.md("**Drag the numbers.** Set the true methylation to 0.02 and assume a slightly wrong conversion rate. The error is as large as the signal."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Real data

    Reduced-representation bisulfite sequencing (RRBS) of chromosome 21: two *test* and two *control* samples from the methylKit package. RRBS digests DNA at `CCGG` sites, so it is rich in CpG islands and covers few CpGs elsewhere.
    """)


@app.cell
def _(data, mo, np, pd):
    _names = {"rrbs_test1": "test1", "rrbs_test2": "test2", "rrbs_ctrl1": "ctrl1", "rrbs_ctrl2": "ctrl2"}
    cpg = {}
    for _k, _v in _names.items():
        _d = pd.read_csv(data.fetch(_k), sep="\t"); _d["meth"] = np.rint(_d.coverage * _d.freqC / 100).astype(int); cpg[_v] = _d.set_index("base")
    islands = pd.read_csv(data.fetch("cpg_islands"), sep="\t", header=None, names=["chrom", "start", "end", "name"]).query("chrom == 'chr21'")
    min_cov = mo.ui.slider(1, 50, value=10, label="Minimum coverage per CpG", show_value=True)
    min_cov
    return cpg, islands, min_cov


@app.cell(hide_code=True)
def _(C, cpg, min_cov, np, plt, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for _i, (_k, _d) in enumerate(cpg.items()): _e = _d[_d.coverage >= min_cov.value]; _ax[0].hist(_e.freqC, bins=25, histtype="step", lw=1.6, color=ui.CYCLE[_i], ls=["-", "--", "-", "--"][_i], label=f"{_k}: {len(_e):,} CpGs"); _ax[1].hist(np.log10(_d.coverage), bins=30, histtype="step", lw=1.6, color=ui.CYCLE[_i], ls=["-", "--", "-", "--"][_i])
    _ax[0].set(xlabel="Methylation (%)", ylabel="CpGs", title="Two-peaked: mostly off or on"); _ax[0].legend(fontsize=8); _ax[1].axvline(np.log10(min_cov.value), color=C["black"], ls=":"); _ax[1].set(xlabel="log10 coverage", ylabel="CpGs", title="Coverage; very high values suggest PCR copies"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The file already contains only CpGs with at least 10 reads. Coverage limits precision: with 10 reads and 5 methylated, a 95% interval runs from about 0.23 to 0.77.

    ## 3. Testing one CpG

    Fisher's exact test pools reads and asks if two proportions differ. It treats reads as independent, but reads from one individual share that individual's methylation level. The **beta-binomial** adds this layer:

    $$\beta_j\sim\text{Beta}(\mu,\phi),\quad m_j\mid\beta_j\sim\text{Binom}(n_j,\beta_j)\ \Rightarrow\ \operatorname{Var}(m_j)=n_j\mu(1-\mu)\left[1+(n_j-1)\phi\right]$$

    $\phi$ is the correlation between reads from the same sample. It plays the role that dispersion $\alpha$ plays in RNA-seq. Below, simulated CpGs with **no true difference**.
    """)


@app.cell
def _(mo):
    bb = mo.ui.dictionary({"phi": mo.ui.slider(0, 0.3, step=0.01, value=0.05, label="Between-sample spread φ", show_value=True), "n": mo.ui.slider(5, 200, step=5, value=40, label="Coverage", show_value=True), "reps": mo.ui.slider(2, 10, value=3, label="Samples per group", show_value=True)})
    mo.hstack([bb["phi"], bb["n"], bb["reps"]], justify="start", gap=2)
    return (bb,)


@app.cell
def _(bb, np, stats):
    def two_group_tests(m, n, group, phi):
        """Pooled binomial z-test, and a Wald test with beta-binomial variance (φ known or shared across CpGs)."""
        out = []
        for use_phi in (0.0, phi):
            w = n / (1 + (n - 1) * use_phi)                                      # effective number of reads per sample
            p = [(w[:, g] * m[:, g] / n[:, g]).sum(1) / w[:, g].sum(1) for g in (group == 0, group == 1)]
            pbar = np.clip((w * m / n).sum(1) / w.sum(1), 0.5 / n.sum(1), 1 - 0.5 / n.sum(1))
            se = np.sqrt(pbar * (1 - pbar) * (1 / w[:, group == 0].sum(1) + 1 / w[:, group == 1].sum(1)))
            out.append(2 * stats.norm.sf(np.abs(p[1] - p[0]) / se))
        return out

    _rng = np.random.default_rng(0); _R = bb["reps"].value; _g = np.repeat([0, 1], _R); _mu = _rng.uniform(0.2, 0.8, 4000); _phi = max(bb["phi"].value, 1e-6); _s = 1 / _phi - 1
    _n = np.full((4000, 2 * _R), bb["n"].value); _m = _rng.binomial(_n, _rng.beta(_mu[:, None] * _s, (1 - _mu[:, None]) * _s, (4000, 2 * _R)))
    p_binom, p_bb = two_group_tests(_m, _n, _g, _phi)
    return p_bb, p_binom, two_group_tests


@app.cell(hide_code=True)
def _(C, np, p_bb, p_binom, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
    for _a, _p, _t, _c in [(_ax[0], p_binom, "Reads as independent", C["orange"]), (_ax[1], p_bb, "Beta-binomial", C["green"])]: _a.hist(_p, bins=20, range=(0, 1), color=_c); _a.axhline(200, color="k", ls="--", lw=1); _a.set(xlabel="p-value (no true difference)", title=f"{_t}: {np.mean(_p < 0.05):.0%} below 0.05")
    _ax[0].set_ylabel("CpGs"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Effective coverage is $n/(1+(n-1)\phi)$. As $n\to\infty$ it approaches $1/\phi$. With $\phi=0.05$, a thousand reads from one sample are worth at most 20 independent ones.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why depth cannot replace samples", [
        (r"\operatorname{Var}(m)=n\mu(1-\mu)\left[1+(n-1)\phi\right]", "Beta-binomial variance of the methylated count."),
        (r"\operatorname{Var}\left(\frac mn\right)=\frac{\mu(1-\mu)}{n}\left[1+(n-1)\phi\right]", "Divide by n² to get the variance of the estimated level."),
        (r"\frac{\mu(1-\mu)}{n_{eff}}=\frac{\mu(1-\mu)}{n}\left[1+(n-1)\phi\right]", "Ask which plain binomial sample would be just as precise."),
        (r"n_{eff}=\frac{n}{1+(n-1)\phi}", "Solve for the effective number of independent reads."),
        (r"\lim_{n\to\infty}n_{eff}=\frac1\phi", "Endless depth is worth at most 1/φ reads."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Test and control, CpG by CpG and by region

    We keep CpGs covered in all four samples, estimate one shared $\phi$ from the replicates (method of moments), test each CpG, then combine neighbours. Neighbouring CpGs are strongly correlated, so smoothing them adds real information. The kernel-weighted mean borrows from CpGs within bandwidth $h$:

    $$\tilde\beta(x)=\frac{\sum_k K\left(\frac{x_k-x}{h}\right)m_k}{\sum_k K\left(\frac{x_k-x}{h}\right)n_k}$$
    """)


@app.cell
def _(cpg, min_cov, mo, np, two_group_tests, ui):
    _common = sorted(set.intersection(*[set(d.index[d.coverage >= min_cov.value]) for d in cpg.values()]))
    mo.stop(len(_common) < 20, mo.callout("Fewer than 20 CpGs pass in all samples. Lower the coverage cut-off.", kind="warn"))
    cpg_pos = np.array(_common); M = np.column_stack([cpg[s].meth.loc[_common] for s in cpg]).astype(float); N = np.column_stack([cpg[s].coverage.loc[_common] for s in cpg]).astype(float)
    grp = np.array([1, 1, 0, 0])                                                     # test = 1, control = 0
    # Moment estimate of φ: how much more do replicates differ than binomial sampling allows?
    _num, _den = 0.0, 0.0
    for _g in (0, 1):
        _m, _n = M[:, grp == _g], N[:, grp == _g]; _p = _m.sum(1) / _n.sum(1); _v = _p * (1 - _p); _ok = _v > 0.02
        _x2 = (((_m - _n * _p[:, None]) ** 2) / (_n * _v[:, None] + 1e-12))[_ok]; _num += (_x2.sum(1) - 1).sum(); _den += (((_n - 1).mean(1))[_ok]).sum()
    phi_hat = float(np.clip(_num / _den, 1e-4, 0.5))
    delta = (M[:, grp == 1].sum(1) / N[:, grp == 1].sum(1) - M[:, grp == 0].sum(1) / N[:, grp == 0].sum(1)) * 100
    p_naive, p_cpg = two_group_tests(M, N, grp, phi_hat); q_cpg = ui.bh(p_cpg); q_naive = ui.bh(p_naive)
    return M, N, cpg_pos, delta, grp, p_cpg, phi_hat, q_cpg, q_naive


@app.cell(hide_code=True)
def _(C, M, N, cpg, delta, np, p_cpg, phi_hat, plt, q_cpg, q_naive):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _b = M / N * 100
    _im = _ax[0].imshow(np.corrcoef(_b.T), vmin=0.7, vmax=1, cmap="Blues"); _ax[0].set_xticks(range(4), list(cpg)); _ax[0].set_yticks(range(4), list(cpg)); _ax[0].set_title("Correlation between samples")
    for (_i, _j), _v in np.ndenumerate(np.corrcoef(_b.T)): _ax[0].text(_j, _i, f"{_v:.2f}", ha="center", va="center", color="white" if _v > 0.9 else "black")
    _sig = (q_cpg < 0.05) & (np.abs(delta) > 20); _ax[1].scatter(delta, -np.log10(np.maximum(p_cpg, 1e-20)), s=8, color=C["light"]); _ax[1].scatter(delta[_sig], -np.log10(np.maximum(p_cpg[_sig], 1e-20)), s=12, color=C["orange"], label=f"{_sig.sum()} CpGs, FDR 5% and over 20 points"); _ax[1].set(xlabel="Test minus control (percentage points)", ylabel="-log10 p", title=f"Shared φ = {phi_hat:.3f}; ignoring it would give {((q_naive < 0.05) & (np.abs(delta) > 20)).sum()} CpGs"); _ax[1].legend(fontsize=8, loc="upper center"); _fig


@app.cell
def _(cpg_pos, delta, mo, np):
    bandwidth = mo.ui.slider(20, 2000, step=20, value=200, label="Smoothing bandwidth h (bp)", show_value=True)
    _reg = np.split(np.arange(len(cpg_pos)), np.flatnonzero(np.diff(cpg_pos) > 3000) + 1); regions = sorted([r for r in _reg if len(r) >= 10], key=lambda r: -abs(delta[r].mean()))
    region = mo.ui.dropdown({f"chr21:{cpg_pos[r[0]]:,}-{cpg_pos[r[-1]]:,} ({len(r)} CpGs, mean {delta[r].mean():+.0f})": i for i, r in enumerate(regions[:25])}, value=f"chr21:{cpg_pos[regions[0][0]]:,}-{cpg_pos[regions[0][-1]]:,} ({len(regions[0])} CpGs, mean {delta[regions[0]].mean():+.0f})", label="Region")
    mo.hstack([region, bandwidth], justify="start", gap=2)
    return bandwidth, region, regions


@app.cell(hide_code=True)
def _(C, M, N, bandwidth, cpg_pos, grp, islands, np, plt, region, regions):
    _r = regions[region.value]; _x = cpg_pos[_r]; _lo, _hi = _x[0] - 100, _x[-1] + 100; _g = np.linspace(_x[0], _x[-1], 200); _fig, _ax = plt.subplots(figsize=(9.5, 3.6))
    for _k, _c, _l, _m in [(1, C["orange"], "Test", "o"), (0, C["blue"], "Control", "s")]:
        _ms, _ns = M[_r][:, grp == _k], N[_r][:, grp == _k]; _w = np.exp(-0.5 * ((_g[:, None] - _x) / bandwidth.value) ** 2); _ax.plot(_g, (_w @ _ms.sum(1)) / (_w @ _ns.sum(1)) * 100, color=_c, lw=2, label=f"{_l}, smoothed")
        for _j in range(2): _ax.scatter(_x, _ms[:, _j] / _ns[:, _j] * 100, s=14, marker=_m, color=_c, alpha=0.5)
    for _i in islands[(islands.end > _lo) & (islands.start < _hi)].itertuples(): _ax.plot([max(_i.start, _lo), min(_i.end, _hi)], [-6, -6], color=C["green"], lw=6, solid_capstyle="butt")
    _ax.plot([], [], color=C["green"], lw=6, label="CpG island"); _ax.set(xlabel="chr21 position (hg18)", ylabel="Methylation (%)", ylim=(-10, 105), xlim=(_lo, _hi)); _ax.ticklabel_format(style="plain", useOffset=False, axis="x"); _ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.15)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calling regions

    A simple region caller: join neighbouring CpGs with the same direction, and combine their z-scores with Stouffer's method, $Z=\sum z_i/\sqrt n$. Neighbours are correlated, so this Z is too optimistic. Permuting sample labels is the honest check, but with 2 against 2 there are only 3 distinct splits. **Two replicates per group cannot give a convincing region-level p-value.**
    """)


@app.cell
def _(mo):
    max_gap = mo.ui.slider(50, 1000, step=50, value=300, label="Largest gap inside a region (bp)", show_value=True)
    min_cpgs = mo.ui.slider(2, 15, value=4, label="Fewest CpGs", show_value=True)
    mo.hstack([max_gap, min_cpgs], justify="start", gap=2)
    return max_gap, min_cpgs


@app.cell
def _(
    M,
    N,
    cpg_pos,
    delta,
    grp,
    islands,
    max_gap,
    min_cpgs,
    np,
    pd,
    phi_hat,
    stats,
    two_group_tests,
):
    def call_regions(z, gap, k):
        brk = np.flatnonzero((np.diff(cpg_pos) > gap) | (np.sign(z[1:]) != np.sign(z[:-1]))) + 1
        rows = [(cpg_pos[r[0]], cpg_pos[r[-1]], len(r), z[r].sum() / np.sqrt(len(r)), delta[r].mean()) for r in np.split(np.arange(len(z)), brk) if len(r) >= k]
        return pd.DataFrame(rows, columns=["start", "end", "CpGs", "Z", "mean difference"])

    def z_for(labels):
        p = two_group_tests(M, N, labels, phi_hat)[1]; d = M[:, labels == 1].sum(1) / N[:, labels == 1].sum(1) - M[:, labels == 0].sum(1) / N[:, labels == 0].sum(1)
        return np.sign(d) * stats.norm.isf(np.clip(p / 2, 1e-30, 0.5))

    dmr = call_regions(z_for(grp), max_gap.value, min_cpgs.value).sort_values("Z", key=np.abs, ascending=False)
    dmr["in CpG island"] = [bool(((islands.end > a) & (islands.start < b)).any()) for a, b in zip(dmr.start, dmr.end)]
    swap = [call_regions(z_for(np.array(l)), max_gap.value, min_cpgs.value).Z.abs().to_numpy() for l in ([1, 0, 1, 0], [1, 0, 0, 1])]
    return dmr, swap


@app.cell(hide_code=True)
def _(dmr, mo, swap):
    _t = 4; mo.vstack([mo.md(f"**{(dmr.Z.abs() > _t).sum()} regions** with |Z| > {_t} for the real labels. With the two swapped labelings: **{(swap[0] > _t).sum()}** and **{(swap[1] > _t).sum()}**."), mo.ui.table(dmr.round(2), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A CpG shows 50% methylation at a site where the person carries a C>T variant on one chromosome. The likely truth is", ["Half of the cells are methylated", "The remaining C allele is methylated, and the T allele is a variant, not conversion", "Conversion failed", "The site is hydroxymethylated"], 1, "A genomic T reads exactly like a converted C. Filter known variants, or check the opposite strand."),
        ui.quiz("Coverage is 1,000x but you have one sample per group, and φ = 0.05. The effective number of independent reads per sample is about", ["1,000", "200", "28", "1"], 2, "n / (1 + (n - 1)φ) = 1000 / 51 ≈ 20."),
        mo.md("## Limits"), ui.limitations("24"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Estimate $\phi$ separately for CpGs inside and outside islands. Is one shared value reasonable?
    2. Whole blood is a mix of cell types with different methylation. Use the deconvolution idea of notebook 16 to explain how age or disease could change bulk methylation without changing any cell.
    3. **Real tools:** Bismark, bwa-meth; MethylDackel; methylKit, DSS, dmrseq, BSmooth; modkit for Nanopore.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form24, view24 = panel.editor("P24")
    view24
    return (form24,)


@app.cell(hide_code=True)
def _(form24, panel):
    panel.result("P24", form24)


if __name__ == "__main__":
    app.run()
