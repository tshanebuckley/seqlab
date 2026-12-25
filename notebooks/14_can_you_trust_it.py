import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="17 Can you trust this result?")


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
    ui.header("17 · Can you trust this result? Coverage, strand, batch and sample checks", 80, [
        "downsample real data to see which conclusions survive",
        "measure how evenly a library covers its target",
        "recount one library under three strand settings, and spot strand-biased variants",
        "recognise batch effects, and know when nothing can fix them",
        "detect wrong sex labels, swapped samples and contamination",
    ], ["na12878_bam", "na12878_ref", "na12878_truth", "na12878_bed", "airway_counts", "airway_meta", "gene_annotation", "yeast_rnaseq_r1", "yeast_rnaseq_r2", "yeast_genome", "yeast_gtf", "geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar", "geuvadis_expr", "geuvadis_cov"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A sensitivity analysis asks: **would I say the same thing if this one choice or accident had gone differently?** This notebook takes data you already know and stresses them.

    ## 1. Coverage: downsample and see what survives

    Throw away reads at random and repeat the analysis. If the answer is stable at half the depth, you had enough. If it is still climbing at full depth, you did not. This needs no model, only your own data.

    ### Variants

    We reuse the NA12878 reads and the Bayesian caller from notebook 06, keep each read with probability $f$, and score against Genome in a Bottle. Ten random draws at each depth show the luck involved.
    """)


@app.cell
def _(data, io, np, pd):
    _f = data.fetch_many("na12878_bam", "na12878_ref", "na12878_truth", "na12878_bed")
    START = 10_000_000
    ref_seq = io.read_fasta(_f["na12878_ref"])["chr20"][START:START + 100_000].upper()
    _code = np.full(256, 4); _code[[65, 67, 71, 84]] = range(4); ref_code = _code[np.frombuffer(ref_seq.encode(), np.uint8)]
    _P, _B, _E, _S, _R = [], [], [], [], []                       # one entry per aligned base: position, base, error rate, strand, read
    for _i, _r in enumerate(io.read_bam(_f["na12878_bam"])):
        if _r.is_unmapped or _r.is_secondary or _r.is_duplicate or _r.mapq < 20: continue
        _b = _code[np.frombuffer(_r.seq.encode(), np.uint8)]
        for _rs, _qs, _n in _r.blocks():
            _p = np.arange(_rs, _rs + _n) - START; _q = _r.qual[_qs:_qs + _n].astype(float); _ok = (_p >= 0) & (_p < 100_000) & (_q >= 13) & (_b[_qs:_qs + _n] < 4)
            _P.append(_p[_ok]); _B.append(_b[_qs:_qs + _n][_ok]); _E.append(10 ** (-np.minimum(_q[_ok], 40) / 10)); _S.append(np.full(_ok.sum(), _r.is_reverse)); _R.append(np.full(_ok.sum(), _i))
    obs = {k: np.concatenate(v) for k, v in dict(pos=_P, base=_B, err=_E, rev=_S, read=_R).items()}
    depth_wgs = np.bincount(obs["pos"], minlength=100_000)
    _t = io.read_vcf(_f["na12878_truth"]); _t = _t[(_t.ref.str.len() == 1) & (_t.alt.str.len() == 1)]
    confident = np.zeros(100_000, bool)
    for _a, _b in pd.read_csv(_f["na12878_bed"], sep="\t", header=None).iloc[:, 1:3].to_numpy() - START: confident[max(_a, 0):max(_b, 0)] = True
    truth_n = np.zeros(100_000, int); _k = _t.pos.to_numpy() - START; _ok = (_k >= 0) & (_k < 100_000); truth_n[_k[_ok]] = _t.n_alt.to_numpy()[_ok]; truth_n[~confident] = 0
    f"{len(obs['pos']):,} bases, mean depth {depth_wgs.mean():.0f}x; truth: {(truth_n == 1).sum()} heterozygous and {(truth_n == 2).sum()} homozygous SNVs"
    return START, confident, depth_wgs, obs, ref_code, ref_seq, truth_n


@app.cell
def _(confident, depth_wgs, np, obs, pd, ref_code, truth_n):
    # Only positions where at least two bases disagree with the reference can ever become calls
    _alt = obs["base"] != ref_code[obs["pos"]]
    candidate = np.bincount(obs["pos"][_alt], minlength=100_000) >= 2
    cand_obs = {k: v[candidate[obs["pos"]]] for k, v in obs.items()}

    def call_variants(o, theta=1e-3, min_qual=30):
        """Best non-reference base, then P(genotype | reads), as in notebook 06. Returns 0, 1 or 2 alternative alleles per position."""
        cnt = np.bincount(o["pos"] * 4 + o["base"], minlength=400_000).reshape(-1, 4); cnt[np.arange(100_000), np.minimum(ref_code, 3)] = -1; alt = cnt.argmax(1)
        is_ref, is_alt = o["base"] == ref_code[o["pos"]], o["base"] == alt[o["pos"]]
        pr, pa = np.where(is_ref, 1 - o["err"], o["err"] / 3), np.where(is_alt, 1 - o["err"], o["err"] / 3)
        L = np.stack([np.bincount(o["pos"], np.log(x), 100_000) for x in (pr, (pr + pa) / 2, pa)], 1) + np.log([1 - 1.5 * theta, theta, theta / 2])
        qual = -10 / np.log(10) * (L[:, 0] - np.logaddexp.reduce(L, axis=1)); n = np.bincount(o["pos"], minlength=100_000)
        return np.where((qual >= min_qual) & (n >= 3) & confident, L.argmax(1), 0), alt, qual

    _rng = np.random.default_rng(0); _nr = obs["read"].max() + 1; _rows = []
    for _fr in (1, 0.6, 0.4, 0.25, 0.15, 0.1, 0.06, 0.03):
        for _ in range(10 if _fr < 1 else 1):
            _keep = (_rng.random(_nr) < _fr)[cand_obs["read"]]; _g, _, _ = call_variants({k: v[_keep] for k, v in cand_obs.items()})
            _rows.append((_fr * depth_wgs.mean(), ((_g > 0) & (truth_n == 1)).sum() / (truth_n == 1).sum(), ((_g > 0) & (truth_n == 2)).sum() / (truth_n == 2).sum(), ((_g > 0) & (truth_n == 0)).sum()))
    down_var = pd.DataFrame(_rows, columns=["depth", "het", "hom", "false calls"])
    return call_variants, cand_obs, down_var


@app.cell(hide_code=True)
def _(C, down_var, plt):
    _g = down_var.groupby("depth"); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for _c, _col, _l, _m in (("hom", C["blue"], "Homozygous", "o-"), ("het", C["orange"], "Heterozygous", "s--")): _ax[0].fill_between(_g[_c].min().index, _g[_c].min(), _g[_c].max(), color=_col, alpha=0.15); _ax[0].plot(_g[_c].mean().index, _g[_c].mean(), _m, color=_col, label=_l)
    _ax[0].set(xscale="log", xlabel="Depth after downsampling", ylabel="True variants found", ylim=(0, 1.04), title="Bands: range over 10 random draws"); _ax[0].legend(loc="lower right"); _ax[1].plot(_g["false calls"].mean().index, _g["false calls"].mean(), "o-", color=C["purple"]); _ax[1].set(xscale="log", xlabel="Depth after downsampling", ylabel="False calls in 100 kb", ylim=(0, None), title="Errors that depth does not cure")
    for _a in _ax: _a.set_xticks([2, 5, 10, 20, 50], ["2", "5", "22", "20", "50"]); _a.minorticks_off()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Homozygous variants survive to lower depth, because every read shows them. Heterozygotes fail first, since half of the reads look normal. Nothing changes above roughly 20x here, so for *these easy regions* more depth is wasted. False calls even **increase** with depth: a systematic error seen by more reads looks more convincing. Repeats need more depth or longer reads, and somatic variants far more depth.

    ### Differential expression: reads or donors?

    The airway experiment has four paired donors. We thin the counts, and separately drop donors. The reference is the full data. (A quick moderated paired t-test on log counts stands in for DESeq2, because we run it dozens of times.)
    """)


@app.cell
def _(data, np, pd, stats, ui):
    from itertools import combinations

    airway = pd.read_csv(data.fetch("airway_counts"), index_col=0); airway_meta = pd.read_csv(data.fetch("airway_meta"), index_col=0).loc[airway.columns]
    _don = airway_meta.celltype.to_numpy(); _dex = (airway_meta.dex == "treated").to_numpy(); DONORS = sorted(set(_don))
    trt_col, ctl_col = [int(np.flatnonzero((_don == d) & _dex)[0]) for d in DONORS], [int(np.flatnonzero((_don == d) & ~_dex)[0]) for d in DONORS]

    def log_norm(X):
        s = np.exp(np.median((l := np.log(X[(X > 0).all(1)])) - l.mean(1, keepdims=True), axis=0)); return np.log2(X / s + 0.5)

    def paired_test(X, which, d0=4):
        """Paired differences per donor, with variances pulled toward the median gene. Returns adjusted p-values (1 = not testable)."""
        cols = [trt_col[i] for i in which] + [ctl_col[i] for i in which]; k = len(which); keep = (X[:, cols] >= 10).sum(1) >= k; q = np.ones(len(X))
        Y = log_norm(X[np.ix_(keep, cols)]); D = Y[:, :k] - Y[:, k:]; v = D.var(1, ddof=1); vm = (d0 * np.median(v) + (k - 1) * v) / (d0 + k - 1)
        q[keep] = ui.bh(2 * stats.t.sf(np.abs(D.mean(1)) / np.sqrt(vm / k), d0 + k - 1)); return q

    _X = airway.to_numpy(); _rng = np.random.default_rng(0); full_hits = paired_test(_X, (0, 1, 2, 3)) < 0.05; _rows = []
    for _fr in (1, 0.5, 0.25, 0.1, 0.05, 0.02):
        _T = _rng.binomial(_X, _fr) if _fr < 1 else _X
        for _k in (2, 3, 4):
            for _w in combinations(range(4), _k): _h = paired_test(_T, _w) < 0.05; _rows.append((_fr * _X.sum(0).mean() / 1e6, _k, (_h & full_hits).sum() / full_hits.sum(), _h.sum()))
    down_de = pd.DataFrame(_rows, columns=["reads", "donors", "recovered", "called"]).groupby(["donors", "reads"], as_index=False).mean()
    return DONORS, airway, airway_meta, down_de, log_norm


@app.cell(hide_code=True)
def _(C, down_de, mo, plt):
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    for _k, _c, _m in ((4, C["blue"], "o-"), (3, C["orange"], "s--"), (2, C["green"], "^:")): _d = down_de[down_de.donors == _k]; _ax.plot(_d.reads, _d.recovered * 100, _m, color=_c, label=f"{_k} donors")
    _ax.set(xscale="log", xlabel="Counted reads per sample (millions)", ylabel="Of the full-data hits, found (%)", ylim=(0, 104)); _ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "22", "20"]); _ax.minorticks_off(); _ax.legend()
    _v = down_de.set_index(["donors", "reads"]).recovered; _r = sorted(down_de.reads)[::-1]
    mo.vstack([_fig, mo.md(f"**Same budget, two designs.** Four donors at half depth recover **{_v[(4, sorted(set(_r))[-2])]:.0%}** of the hits. Two donors at full depth recover **{_v[(2, max(_r))]:.0%}**. Both use the same number of reads.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The curve for four donors is still rising at full depth: weakly expressed genes keep appearing. That is typical, and it is why "how many genes are significant" is a poor way to compare two studies of different depth.

    A caveat: hits found with fewer donors are measured against the full data, which contain those same donors. So the agreement shown is a best case.

    ## 2. Is the coverage even?

    Two libraries with the same mean depth can differ hugely if one wastes its reads on a few places. Three standard views:
    """)


@app.cell(hide_code=True)
def _(C, depth_wgs, np, plt, ref_code, ref_seq, stats):
    _gcw = 200; _n = len(ref_seq) // _gcw; _gc = np.isin(ref_code[:_n * _gcw], [1, 2]).reshape(_n, _gcw).mean(1) * 100; _d = depth_wgs[:_n * _gcw].reshape(_n, _gcw).mean(1); _fig, _ax = plt.subplots(1, 3, figsize=(12.5, 3.6)); _ax[0].scatter(_gc, _d / _d.mean(), s=7, color=C["light"]); _b = np.arange(25, 70, 5); _y = [np.median((_d / _d.mean())[(_gc >= a) & (_gc < a + 5)]) if ((_gc >= a) & (_gc < a + 5)).sum() > 2 else np.nan for a in _b]; _ax[0].plot(_b + 2.5, _y, "o-", color=C["orange"], label="Median"); _ax[0].axhline(1, color="k", lw=0.8); _ax[0].set(xlabel="GC content of 200 bp windows (%)", ylabel="Depth / mean", title="GC bias"); _ax[0].legend()
    _x = np.arange(0, 100); _ax[1].plot(_x, [(depth_wgs >= i).mean() * 100 for i in _x], color=C["blue"], label="Observed"); _ax[1].plot(_x, stats.poisson.sf(_x - 1, depth_wgs.mean()) * 100, "--", color=C["grey"], label="Perfectly random (Poisson)"); _ax[1].set(xlabel="Depth of at least", ylabel="Bases covered (%)", title=f"Breadth: {(depth_wgs >= 30).mean():.1%} at 30x"); _ax[1].legend(fontsize=8); _s = np.sort(depth_wgs); _l = np.cumsum(_s) / _s.sum(); _g = np.linspace(0, 1, len(_s)); _ax[2].plot(_g * 100, _l * 100, color=C["blue"], label=f"Observed, Gini {1 - 2 * np.trapezoid(_l, _g):.2f}"); _ax[2].plot([0, 100], [0, 100], "k--", lw=0.8, label="Perfectly even"); _ax[2].set(xlabel="Bases, least covered first (%)", ylabel="Share of all reads (%)", title="Lorenz curve"); _ax[2].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this genome GC-rich windows get somewhat less depth. PCR amplifies them poorly, and PCR-free libraries reduce the problem. The breadth curve falls earlier than the Poisson ideal: real coverage is always lumpier than chance. In exome data all three get far worse.

    ## 3. Strand

    ### One real library, three settings

    Now the yeast RNA-seq from notebook 02, mapped to the genome with a small numpy mapper (`seqlab.align`). We count each read pair for genes on chromosome I. A pair that overlaps two genes is ambiguous and dropped, **unless its strand decides**.
    """)


@app.cell
def _(data, io, pd):
    from seqlab import align

    yeast_genome = {k: v.upper() for k, v in io.read_fasta(data.fetch("yeast_genome")).items()}
    _ix = align.GenomeIndex(yeast_genome)                          # the whole genome, so that reads from gene copies elsewhere are not forced onto chromosome I
    _p = align.map_pairs(_ix, data.fetch("yeast_rnaseq_r1"), data.fetch("yeast_rnaseq_r2")); _on = _ix.names.index("I") == _p["chrom"]
    _g = io.read_gtf(data.fetch("yeast_gtf"), ("exon",)); yg = _g[_g.chrom == "I"].groupby("gene_id").agg(name=("gene_name", "first"), start=("start", "min"), end=("end", "max"), strand=("strand", "first")).sort_values("start")
    frag_s, frag_e, frag_rev = _p["start"][_on], _p["end"][_on], _p["read1_reverse"][_on]
    overlap = (yg.start.to_numpy()[None] < frag_e[:, None]) & (yg.end.to_numpy()[None] > frag_s[:, None]); _plus = (yg.strand == "+").to_numpy()

    def count_genes(setting):
        """reverse: read 1 is antisense (dUTP). forward: read 1 is sense. unstranded: ignore the strand."""
        m = overlap if setting == "unstranded" else overlap & (_plus[None] == (frag_rev if setting == "reverse" else ~frag_rev)[:, None])
        n = m.sum(1); return (m & (n == 1)[:, None]).sum(0), (n == 1).mean(), (n > 1).mean(), (n == 0).mean()
    strand_res = {s: count_genes(s) for s in ("reverse", "unstranded", "forward")}
    strand_tab = pd.DataFrame({s: r[0] for s, r in strand_res.items()}, index=yg.name.fillna(yg.index.to_series())).assign(strand=yg.strand.to_numpy())
    return frag_e, frag_rev, frag_s, overlap, strand_res, strand_tab, yg


@app.cell
def _(mo):
    strand_set = mo.ui.radio({"Reverse (correct: dUTP)": "reverse", "Unstranded": "unstranded", "Forward (wrong way round)": "forward"}, value="Unstranded", label="Compare the correct setting with", inline=True)
    strand_set
    return (strand_set,)


@app.cell(hide_code=True)
def _(C, np, plt, strand_res, strand_set, strand_tab):
    _s = strand_set.value; _t = strand_tab[(strand_tab.reverse >= 5) | (strand_tab[_s] >= 5)]; _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.9)); _ax[0].plot([1, 1e4], [1, 1e4], color="k", lw=0.8); _ax[0].scatter(_t.reverse + 1, _t[_s] + 1, s=18, color=C["blue"]); _ax[0].set(xscale="log", yscale="log", xlabel="Pairs per gene, correct setting (+1)", ylabel=f"Pairs, {_s} (+1)", title="Each dot is a gene"); _dv = np.abs(np.log2((_t[_s] + 1) / (_t.reverse + 1))) * np.log10(_t[["reverse", _s]].max(axis=1) + 1)
    for _n in (_dv.nlargest(3).index if _s != "reverse" else []): _ax[0].annotate(_n, (_t.reverse[_n] + 1, _t[_s][_n] + 1), xytext=(6, -10), textcoords="offset points", fontsize=8, style="italic")
    _k = ["reverse", "unstranded", "forward"]; _bot = np.zeros(3)
    for _j, _l, _c in ((1, "Counted for one gene", C["blue"]), (2, "Ambiguous, dropped", C["orange"]), (3, "No gene", C["light"])): _v = np.array([strand_res[x][_j] for x in _k]) * 100; _ax[1].bar(["Reverse\n(correct)", "Unstranded", "Forward\n(wrong)"], _v, bottom=_bot, color=_c, label=_l); _bot += _v
    _ax[1].set(ylabel="Read pairs (%)", title="Fate of the pairs"); _ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3); _fig


@app.cell(hide_code=True)
def _(mo, strand_tab):
    _c = strand_tab.loc["CDC19"]; _w = strand_tab.assign(gain=strand_tab.forward - strand_tab.reverse).nlargest(1, "gain"); mo.md(f"""
    **CDC19**, the busiest gene here, has {_c.reverse:,} pairs with the correct setting and {_c.unstranded:,} when counted as unstranded. A gene model on the opposite strand overlaps it, so most of its pairs become ambiguous. With the forward setting it falls to {_c.forward:,}, and those reads are handed to its antisense neighbour `{_w.index[0]}`, which jumps from {_w.reverse.iloc[0]:,} to {_w.forward.iloc[0]:,}.

    The silent danger is the last bar. Pairs still get counted, just for the wrong genes, so no error message appears. **Always look at the fraction assigned under each setting before you trust a count table.**""")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Coverage along the gene

    With the correct strand, how evenly are genes covered from 5' to 3'? Each gene gets equal weight, so *CDC19* does not dominate.
    """)


@app.cell(hide_code=True)
def _(C, frag_e, frag_rev, frag_s, np, overlap, plt, yg):
    _m = overlap & ((yg.strand == "+").to_numpy()[None] == frag_rev[:, None]); _u = _m.sum(1) == 1; _prof = []
    for _i, _r in enumerate(yg.itertuples()):
        _f = _m[:, _i] & _u
        if _f.sum() < 20 or _r.end - _r.start < 500: continue
        _c = np.zeros(_r.end - _r.start + 1)
        for _a, _b in zip(np.clip(frag_s[_f] - _r.start, 0, None), np.minimum(frag_e[_f] - _r.start, _r.end - _r.start)): _c[_a] += 1; _c[_b] -= 1
        _c = np.cumsum(_c)[:-1]; _c = _c if _r.strand == "+" else _c[::-1]; _q = np.array([x.mean() for x in np.array_split(_c, 50)]); _prof.append(_q / _q.mean())
    body_prof = np.array(_prof); _x = np.arange(50) * 2 + 1; _fig, _ax = plt.subplots(figsize=(7, 3.1)); _lo, _md, _hi = np.percentile(body_prof, [25, 50, 75], axis=0); _ax.fill_between(_x, _lo, _hi, color=C["sky"], alpha=0.35, label="Middle half of genes"); _ax.plot(_x, _md, color=C["blue"], label=f"Median of {len(body_prof)} genes"); _ax.axhline(1, color="k", lw=0.8); _ax.set(xlabel="Position in the coding sequence, 5' to 3' (%)", ylabel="Relative coverage", ylim=(0, None), title=f"3' third / 5' third = {_md[-17:].mean() / _md[:17].mean():.2f}"); _ax.legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A ratio near 1 means little 3' bias. Degraded RNA with poly(A) selection would push it well above 1 (notebook 15). Compare it *between samples*: one outlier is a warning about RNA quality.

    ### Strand bias in variant calls

    DNA is sequenced from both strands. A true variant should appear on forward and reverse reads in the same proportion as the reference allele. If the alternative allele comes only from one direction, think of a damaged base, a misaligned read end or a sequencing quirk. Two usual scores:

    - **FS**: $-10\log_{10}p$ from Fisher's exact test on the table below. Its weakness: at high depth, tiny harmless imbalances become "significant".
    - **SOR**: a symmetric odds ratio, $\ln\left(R+\tfrac1R\right)+\ln\dfrac{\min(r_f,r_r)}{\max(r_f,r_r)}-\ln\dfrac{\min(a_f,a_r)}{\max(a_f,a_r)}$ with $R=\dfrac{r_fa_r}{r_ra_f}$ (add 1 to every count). It measures size, not significance.

    GATK's suggested hard filters for SNVs flag FS above 60 or SOR above 3. Edit the table:
    """)


@app.cell
def _(mo):
    sb = mo.ui.matrix([[20, 18], [14, 1]], min_value=0, max_value=500, step=1, row_labels=["Reference allele", "Alternative allele"], column_labels=["Forward", "Reverse"], label="Reads")
    sb
    return (sb,)


@app.cell
def _(mo, np, sb, stats):
    def strand_scores(t):
        fs = max(0.0, -10 * np.log10(max(stats.fisher_exact(np.asarray(t, int))[1], 1e-300)))
        (rf, rr), (af, ar) = np.asarray(t, float) + 1; R = rf * ar / (rr * af)
        return fs, np.log(R + 1 / R) + np.log(min(rf, rr) / max(rf, rr)) - np.log(min(af, ar) / max(af, ar))
    _fs, _sor = strand_scores(sb.value)
    mo.hstack([mo.stat(f"{_fs:.1f}", label="FS", caption="flag above 60"), mo.stat(f"{_sor:.2f}", label="SOR", caption="flag above 3"), mo.callout("Strand biased" if _fs > 60 or _sor > 3 else "Not flagged", kind="warn" if _fs > 60 or _sor > 3 else "success")], justify="start", gap=2)
    return (strand_scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Set the table to 500, 500 and 500, 250: FS passes its cut-off while SOR stays low. Then try 5, 5 and 5, 0: SOR passes its cut-off while FS stays far below. Now the same scores for the real calls, at a permissive quality cut-off of 20 so that some false calls come through.
    """)


@app.cell
def _(
    START,
    call_variants,
    cand_obs,
    np,
    pd,
    ref_code,
    strand_scores,
    truth_n,
):
    _g, _alt, _q = call_variants(cand_obs, min_qual=20); _pos = np.flatnonzero(_g > 0); _rows = []
    for _p in _pos:
        _o = cand_obs["pos"] == _p; _b, _r = cand_obs["base"][_o], cand_obs["rev"][_o]; _t = [[int(((_b == x) & ~_r).sum()), int(((_b == x) & _r).sum())] for x in (ref_code[_p], _alt[_p])]; _rows.append((_p + START + 1, "true" if truth_n[_p] else "false", _q[_p], *_t[0], *_t[1], sum(_t[1]) / max(sum(_t[0]) + sum(_t[1]), 1), *strand_scores(_t)))
    strand_calls = pd.DataFrame(_rows, columns=["position", "call is", "QUAL", "ref fwd", "ref rev", "alt fwd", "alt rev", "alt fraction", "FS", "SOR"])
    return (strand_calls,)


@app.cell(hide_code=True)
def _(C, mo, plt, strand_calls):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for _k, _c, _m in (("true", C["blue"], "o"), ("false", C["orange"], "X")): _d = strand_calls[strand_calls["call is"] == _k]; _ax[0].scatter(_d["alt fwd"], _d["alt rev"], s=26, color=_c, marker=_m, label=f"{_k.title()} call ({len(_d)})"); _ax[1].scatter(_d["alt fraction"], _d.SOR, s=26, color=_c, marker=_m)
    _l = strand_calls["alt fwd"].max(); _ax[0].plot([0, _l], [0, _l], "k", lw=0.8); _ax[0].set(xlabel="Alternative reads, forward", ylabel="Alternative reads, reverse"); _ax[0].legend(); _ax[1].axhline(3, color="k", ls="--", lw=1); _ax[1].set(xlabel="Alternative allele fraction", ylabel="SOR", ylim=(0, 3.4), title="Dashed: usual cut-off"); mo.vstack([_fig, mo.ui.table(strand_calls.sort_values("call is").round(2), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **An honest result: strand bias catches none of the false calls here.** Some of them do show the alternative allele on one strand only. But with three to five such reads, that happens by luck, so neither score crosses its cut-off. What gives most of them away is an allele fraction far from ½ or 1. Each filter catches one kind of error. Strand bias matters most in amplicon panels, in FFPE samples and for low-fraction somatic calls.

    ## 4. Batch effects

    Samples processed on another day, by another person or with another kit differ for reasons unrelated to biology. If batches are **balanced** across conditions, a term in the model removes them. If batch and condition overlap, the price is measured by the **variance inflation factor**.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("What confounding costs", [
        (r"y=\beta_0+\beta_1\,\text{cond}+\beta_2\,\text{batch}+\varepsilon", "Two explanations compete for the same differences."),
        (r"\operatorname{Var}(\hat\beta_1)=\frac{\sigma^2}{\sum_j(x_j-\hat x_j)^2}", "Only the part of condition that batch cannot predict carries information."),
        (r"\sum_j(x_j-\hat x_j)^2=(1-r^2)\sum_j(x_j-\bar x)^2", "r is the correlation between condition and batch."),
        (r"\text{VIF}=\frac{1}{1-r^2}", "So the variance grows by this factor compared with a balanced design."),
        (r"r\to1\ \Rightarrow\ \text{VIF}\to\infty", "Fully confounded: no information is left, whatever the software reports."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Twelve samples, six per condition, two batches, 2,000 genes of which 10% truly change. Move samples between batches and compare four ways to analyse the data.
    """)


@app.cell
def _(mo):
    batch_ui = mo.ui.dictionary({"k": mo.ui.slider(0, 3, value=2, label="Imbalance: control samples in batch 1 = 3 +", show_value=True), "size": mo.ui.slider(0, 2, step=0.1, value=0.8, label="Batch effect (sd, log2)", show_value=True), "eff": mo.ui.slider(0.2, 2, step=0.1, value=0.8, label="True effect (log2)", show_value=True)})
    mo.hstack([batch_ui["k"], batch_ui["size"], batch_ui["eff"]], justify="start", gap=2)
    return (batch_ui,)


@app.cell
def _(batch_ui, np, pd, stats, ui):
    def ols_p(Y, X):
        """p-value of the last column of X for every gene (rows of Y)."""
        if np.linalg.matrix_rank(X) < X.shape[1]: return None
        inv = np.linalg.inv(X.T @ X); B = Y @ X @ inv; df = X.shape[0] - X.shape[1]; s2 = ((Y - B @ X.T) ** 2).sum(1) / df; return 2 * stats.t.sf(np.abs(B[:, -1]) / np.sqrt(s2 * inv[-1, -1]), df)

    def batch_experiment(k, size, eff, genes=2000, seed=0):
        rng = np.random.default_rng(seed); cond = np.repeat([0.0, 1.0], 6); batch = np.r_[np.arange(6) >= 3 + k, np.arange(6) >= 3 - k].astype(float); changed = rng.random(genes) < 0.1
        Y = rng.normal(0, 0.4, (genes, 12)) + np.outer(rng.normal(0, size, genes), batch) + np.outer(changed * rng.choice([-eff, eff], genes), cond); one = np.ones(12); out = {"Ignore batch": ols_p(Y, np.c_[one, cond]), "Batch in the model": ols_p(Y, np.c_[one, batch, cond])}
        if np.linalg.matrix_rank(np.c_[one, batch, cond]) == 3:
            X = np.c_[one, cond, batch]; B = Y @ X @ np.linalg.inv(X.T @ X); out["'Clean' the data, then test"] = ols_p(Y - np.outer(B[:, 2], batch), np.c_[one, cond])
        else: out["'Clean' the data, then test"] = None
        X = np.c_[one, cond]; R = Y - Y @ X @ np.linalg.inv(X.T @ X) @ X.T; sv = np.linalg.svd(R, full_matrices=False)[2][0]; out["Batch unknown: estimate it"] = ols_p(Y, np.c_[one, sv, cond]); return changed, batch, cond, out

    b_changed, b_batch, b_cond, b_out = batch_experiment(**batch_ui.value)
    _rows = []
    for _k, _p in b_out.items():
        if _p is None: _rows.append((_k, "cannot be estimated", "", "")); continue
        _h = ui.bh(_p) < 0.05; _rows.append((_k, f"{_h.sum():,}", f"{(_h & ~b_changed).sum() / max(_h.sum(), 1):.0%}", f"{(_h & b_changed).sum() / b_changed.sum():.0%}"))
    batch_tab = pd.DataFrame(_rows, columns=["analysis", "called at FDR 5%", "false among them", "true changes found"]); _r = np.corrcoef(b_batch, b_cond)[0, 1]; b_vif = np.inf if abs(_r) > 0.999 else 1 / (1 - _r**2)
    return b_batch, b_cond, b_vif, batch_tab, ols_p


@app.cell(hide_code=True)
def _(C, b_batch, b_cond, b_vif, batch_tab, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(6.5, 1.5)); _n = [0, 0]
    for _i in range(12): _ax.scatter(_i + (0.7 if _i > 5 else 0), 0, s=330, marker="s", color=C["orange"] if b_cond[_i] else C["blue"]); _ax.text(_i + (0.7 if _i > 5 else 0), 0, f"B{int(b_batch[_i]) + 1}", ha="center", va="center", color="white", fontweight="bold")
    _ax.axis("off"); _ax.set_title(f"Blue: control, orange: treated. VIF = {b_vif:.2f}" if np.isfinite(b_vif) else "Blue: control, orange: treated. VIF = infinite: batch IS condition"); mo.vstack([_fig, mo.ui.table(batch_tab, selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What to notice:

    - **Imbalance 0.** Ignoring the batch is not dangerous but wasteful: it adds noise and hides true changes.
    - **Imbalance 2.** Ignoring it now creates many false discoveries, because batch differences leak into the comparison. The honest model finds almost nothing: that is the variance inflation at work.
    - **"Clean, then test"** looks tidy but is overconfident. The test no longer knows that a degree of freedom was spent, nor how much guessing went into the correction. Put batch in the model. Keep corrected values for plots only.
    - **Unknown batch.** The strongest pattern left after removing condition stands in for the batch (the idea behind SVA). It matches the known batch in a balanced design. At imbalance 1 it already lets many false calls through, since the overlap has been credited to condition. Real SVA is more careful, but shares the weakness.
    - **Imbalance 3.** Nothing works. Two rows refuse, and the other two print confident nonsense. **Only a new experiment helps.**

    ### In real data

    For the airway cells, *donor* is the batch. Subtract each donor's mean and the samples line up by treatment.
    """)


@app.cell(hide_code=True)
def _(C, DONORS, airway, airway_meta, log_norm, mo, np, ols_p, plt, ui):
    _X = airway.to_numpy(); _Y = log_norm(_X[(_X >= 10).sum(1) >= 4]); _d = airway_meta.celltype.to_numpy(); _tr = (airway_meta.dex == "treated").to_numpy(); _top = np.argsort(-_Y.var(1))[:1000]; _A = _Y[_top] - _Y[_top].mean(1, keepdims=True); _Z = _A.copy()
    for _q in DONORS: _Z[:, _d == _q] -= _Z[:, _d == _q].mean(1, keepdims=True)
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for _a, _M, _t in ((_ax[0], _A, "As measured"), (_ax[1], _Z, "Donor means removed (for the plot only)")):
        _u, _s, _v = np.linalg.svd(_M, full_matrices=False)
        for _i in range(8): _a.scatter(_v[0, _i] * _s[0], _v[1, _i] * _s[1], s=70, marker="os^D"[DONORS.index(_d[_i])], color=C["orange"] if _tr[_i] else C["blue"])
        _a.set(xlabel=f"PC1 ({_s[0]**2 / (_s**2).sum():.0%})", ylabel=f"PC2 ({_s[1]**2 / (_s**2).sum():.0%})", title=_t)
    _one = np.ones(8); _D = np.column_stack([_d == q for q in DONORS[1:]]).astype(float); _n1, _n2 = [(ui.bh(ols_p(_Y, X)) < 0.05).sum() for X in (np.c_[_one, _tr], np.c_[_one, _D, _tr])]
    mo.vstack([_fig, mo.md(f"Ordinary regression finds **{_n1:,}** genes without donor in the model and **{_n2:,}** with it. (Shapes: donors. Orange: dexamethasone.)")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Is this the right sample?

    Swaps and mix-ups happen in every large study. RNA carries its own identity card, so checking is cheap.

    ### Check 1: sex

    *XIST* is expressed from the inactive X, so normally in cells with two X chromosomes. Genes on Y need a Y. First 445 cell lines with recorded sex. Then our airway donors, all four described as **male** in the publication (Himes et al. 2014).
    """)


@app.cell
def _(airway, airway_meta, data, pd):
    _a = pd.read_csv(data.fetch("gene_annotation")).drop_duplicates("symbol").set_index("symbol").ensgene
    geu_sam = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t"); PEOPLE = geu_sam["#IID"].tolist(); geu_all = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); geu_all.index = geu_all.gene_id.str.split(".").str[0]
    geu_sex = geu_sam.SEX.to_numpy(); geu_xist, geu_kdm5c = [geu_all.loc[_a[g], PEOPLE].to_numpy(float) for g in ("XIST", "KDM5C")]
    _cpm = airway / airway.sum() * 1e6; air_sex = pd.DataFrame({"donor": airway_meta.celltype, "treatment": airway_meta.dex, "XIST": _cpm.loc[_a["XIST"]], "Y genes": _cpm.loc[[_a[g] for g in ("RPS4Y1", "DDX3Y", "UTY", "KDM5D")]].sum()})
    return PEOPLE, air_sex, geu_all, geu_kdm5c, geu_sex, geu_xist


@app.cell(hide_code=True)
def _(C, DONORS, air_sex, geu_kdm5c, geu_sex, geu_xist, mo, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for _s, _c, _l, _m in ((1, C["blue"], "Recorded male", "o"), (2, C["orange"], "Recorded female", "^")): _k = geu_sex == _s; _ax[0].scatter(geu_xist[_k], geu_kdm5c[_k], s=12, color=_c, marker=_m, label=_l)
    _ax[0].set(xlabel="XIST expression (normalised rank)", ylabel="KDM5C expression", title="445 cell lines: XIST separates them completely"); _ax[0].legend(fontsize=8)
    for _i, _q in enumerate(DONORS): _k = air_sex.donor == _q; _ax[1].scatter(air_sex.XIST[_k] + 0.05, air_sex["Y genes"][_k] + 0.05, s=70, marker="os^D"[_i], color=C["orange"] if air_sex.XIST[_k].mean() > 10 else C["blue"], label=_q)
    _ax[1].set(xscale="log", yscale="log", xlabel="XIST (CPM + 0.05)", ylabel="Four Y genes (CPM + 0.05)", title="Airway donors"); _ax[1].legend(fontsize=8, title="Donor"); mo.vstack([_fig, mo.ui.table(air_sex.round(2), selection=None, page_size=8, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(air_sex, mo):
    _odd = air_sex[air_sex.XIST > 10].donor.unique(); mo.callout(mo.md(f"""**One donor does not fit its description.** Both samples of **{", ".join(_odd)}** express XIST strongly and no Y genes, the pattern of female cells. This data set has been used in tutorials for a decade.

    Expression cannot tell us *why*. The donor may have been recorded wrongly, or cells may have been mixed up before the experiment. Both samples of the donor agree with each other, so the paired dexamethasone comparison still holds. But any analysis of sex, or of X and Y genes, would be wrong. Ask the authors before concluding anything more."""), kind="warn")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check 2: do the DNA and the RNA come from the same person?

    Notebook 41 found variants that predict expression. Turn that around. For each strong eQTL, a person's genotype makes some expression values likelier than others. Sum the evidence over many genes:

    $$S(i,j)=\sum_g\log\frac{P(\text{expression}_{gj}\mid\text{genotype}_{gi})}{P(\text{expression}_{gj})}$$

    $S(i,j)$ should be highest when RNA sample $j$ and DNA sample $i$ belong together. Here we **swap the labels of some RNA samples on purpose**, find the eQTLs in the corrupted data, as you would have to, and look for the misfits.
    """)


@app.cell
def _(mo):
    n_swap = mo.ui.slider(0, 40, step=2, value=10, label="RNA samples with shuffled labels", show_value=True); n_eqtl = mo.ui.slider(10, 150, step=10, value=100, label="eQTL genes used", show_value=True)
    mo.hstack([n_swap, n_eqtl], justify="start", gap=2)
    return n_eqtl, n_swap


@app.cell
def _(PEOPLE, data, geu_all, io, np, pd):
    _pg = io.Pgen(data.fetch("geuvadis_pgen")); _pv = pd.read_csv(data.fetch("geuvadis_pvar"), sep="\t", comment="#", header=None, usecols=[1])[1].to_numpy(); _ix = np.arange(0, _pg.n_variants, 3)
    _G = _pg.read(_ix).astype(np.float32); _af = _G.mean(1) / 2; _k = (_af > 0.05) & (_af < 0.95); swap_geno, swap_pos = _G[_k], _pv[_ix][_k]
    _c = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[PEOPLE]; cov_dna = _c[_c.index.str.startswith("PC")].to_numpy(float).T; cov_rna = _c[_c.index.str.startswith("Inferred")].to_numpy(float).T
    _e = geu_all[geu_all["#chr"] == "chr18"]; swap_tss, swap_expr = _e.end.to_numpy(), _e[PEOPLE].to_numpy(float)
    return cov_dna, cov_rna, swap_expr, swap_geno, swap_pos, swap_tss


@app.cell
def _(
    PEOPLE,
    cov_dna,
    cov_rna,
    n_eqtl,
    n_swap,
    np,
    swap_expr,
    swap_geno,
    swap_pos,
    swap_tss,
):
    def match_scores(expr, rna_cov, n_genes):
        """Find the strongest cis-eQTLs, then score every DNA sample (row) against every RNA sample (column)."""
        n = expr.shape[1]; Q, _ = np.linalg.qr(np.c_[np.ones(n), rna_cov]); Y = expr - (expr @ Q) @ Q.T                       # confounders travel with the RNA
        Qg, _ = np.linalg.qr(np.c_[np.ones(n), cov_dna]); Yr = Y - (Y @ Qg) @ Qg.T; best = []
        for i, t in enumerate(swap_tss):
            a, b = np.searchsorted(swap_pos, [t - 300_000, t + 300_000])
            if b - a > 10: G = swap_geno[a:b]; G = G - (G @ Qg) @ Qg.T; r = (G @ Yr[i]) / np.sqrt((G**2).sum(1) * (Yr[i] @ Yr[i])); j = np.abs(r).argmax(); best.append((abs(r[j]), i, a + j))
        S = np.zeros((n, n))
        for _, i, v in sorted(best, reverse=True)[:n_genes]:
            y, g = Y[i], swap_geno[v].astype(int); f = np.bincount(g, minlength=3) / n; m = np.array([y[g == c].mean() if (g == c).sum() > 3 else y.mean() for c in range(3)]); s = (y - m[g]).std()
            d = np.exp(-0.5 * ((y[None] - m[:, None]) / s) ** 2) + 1e-6; S += np.log(d[g] / (f @ d))
        return S

    _rng = np.random.default_rng(1); true_owner = np.arange(len(PEOPLE)); _sw = _rng.choice(len(PEOPLE), n_swap.value, replace=False); true_owner[_sw] = np.roll(_sw, 1)
    swap_S = match_scores(swap_expr[:, true_owner], cov_rna[true_owner], n_eqtl.value)
    own_score = swap_S.diagonal(); best_dna = swap_S.argmax(0); margin = swap_S.max(0) - own_score; is_swapped = true_owner != np.arange(len(PEOPLE))
    return best_dna, is_swapped, margin, own_score, swap_S, true_owner


@app.cell
def _(mo):
    swap_cut = mo.ui.slider(0, 40, step=1, value=8, label="Flag if another person fits better by at least", show_value=True)
    swap_cut
    return (swap_cut,)


@app.cell(hide_code=True)
def _(
    C,
    best_dna,
    is_swapped,
    margin,
    mo,
    np,
    own_score,
    plt,
    swap_S,
    swap_cut,
    true_owner,
):
    _f = margin >= swap_cut.value; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _ax[0].scatter(own_score[~is_swapped], margin[~is_swapped], s=9, color=C["light"], label="Correct label"); _ax[0].scatter(own_score[is_swapped], margin[is_swapped], s=28, color=C["orange"], marker="X", label="Swapped"); _ax[0].axhline(swap_cut.value, color="k", ls="--", lw=1); _ax[0].set(xlabel="Match with the labelled person", ylabel="How much better the best match is"); _ax[0].legend(fontsize=8)
    _s = np.sort(np.r_[_sh := np.flatnonzero(is_swapped)[:8], np.flatnonzero(~is_swapped)[:12]]); _im = _ax[1].imshow(swap_S[np.ix_(_s, _s)], cmap="RdBu_r", vmin=-40, vmax=40); _ax[1].set(xlabel="RNA sample", ylabel="DNA sample", title="Up to 20 samples: a gap on the diagonal is a swap", xticks=[], yticks=[]); _fig.colorbar(_im, ax=_ax[1], label="Match score S")
    mo.vstack([_fig, mo.hstack([mo.stat(f"{(_f & is_swapped).sum()} of {is_swapped.sum()}", label="Swaps flagged"), mo.stat(int((_f & ~is_swapped).sum()), label="Correct samples flagged"), mo.stat(f"{(is_swapped & (best_dna == true_owner)).sum()} of {is_swapped.sum()}", label="True owner ranked first")], justify="start", gap=2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One chromosome is enough to catch most swaps. A real study would use the whole genome, or better, compare SNVs called directly in the RNA reads, which is close to certain. After a swap is found, look for its partner: swaps usually come in pairs, or as a whole shifted plate column.

    ### Check 3: contamination

    If a fraction $\alpha$ of reads comes from another person, then at sites where our sample is homozygous for the alternative allele, some reads show the reference. With $q$ the reference allele frequency in the population and $e$ the error rate:

    $$P(\text{reference read}\mid\text{hom alt})\approx\alpha\,q+(1-\alpha)\,e$$

    One site says little. Hundreds of sites together pin $\alpha$ down by maximum likelihood. This is the core of VerifyBamID.
    """)


@app.cell
def _(mo):
    con = mo.ui.dictionary({"alpha": mo.ui.slider(0, 20, step=0.5, value=3, label="True contamination (%)", show_value=True), "sites": mo.ui.slider(20, 3000, step=20, value=500, label="Homozygous sites used", show_value=True), "depth": mo.ui.slider(5, 100, step=5, value=30, label="Depth", show_value=True)})
    mo.hstack([con["alpha"], con["sites"], con["depth"]], justify="start", gap=2)
    return (con,)


@app.cell
def _(con, depth_wgs, np, obs, ref_code, stats, truth_n):
    def contamination_fit(ref_reads, depth, q, err=0.002):
        """Log-likelihood over a grid of alpha. The contaminant has 0, 1 or 2 reference alleles (Hardy-Weinberg)."""
        grid = np.linspace(0, 0.5, 501)[:, None]; L = 0
        for copies, w in ((0, (1 - q) ** 2), (1, 2 * q * (1 - q)), (2, q**2)):
            p = grid * copies / 2 + (1 - grid) * err; p = np.clip(p, err, 1 - err); L = L + w * np.exp(stats.binom.logpmf(ref_reads, depth, p))
        ll = np.log(L + 1e-300).sum(1); return grid[:, 0], ll - ll.max()
    _rng = np.random.default_rng(2); _v = con.value; _q = _rng.uniform(0.05, 0.95, _v["sites"]); _cp = _rng.binomial(2, _q); _n = np.maximum(_rng.poisson(_v["depth"], _v["sites"]), 1); _al = _v["alpha"] / 100; con_grid, con_ll = contamination_fit(_rng.binomial(_n, np.clip(_al * _cp / 2 + (1 - _al) * 0.002, 0, 1)), _n, _q)
    _hom = np.flatnonzero(truth_n == 2); _o = np.isin(obs["pos"], _hom); real_ref = np.bincount(obs["pos"][_o & (obs["base"] == ref_code[obs["pos"]])], minlength=100_000)[_hom]; real_depth = depth_wgs[_hom]
    real_grid, real_ll = contamination_fit(real_ref, real_depth, np.full(len(_hom), 0.5))
    return con_grid, con_ll, real_depth, real_grid, real_ll, real_ref


@app.cell(hide_code=True)
def _(
    C,
    con,
    con_grid,
    con_ll,
    mo,
    np,
    plt,
    real_depth,
    real_grid,
    real_ll,
    real_ref,
):
    _fig, _ax = plt.subplots(figsize=(7, 3.2)); _ax.plot(con_grid * 100, np.exp(con_ll), color=C["blue"], label=f"Simulated: estimate {con_grid[con_ll.argmax()]:.1%}"); _ax.axvline(con["alpha"].value, color=C["blue"], ls=":", label="Truth (simulated)"); _ax.plot(real_grid * 100, np.exp(real_ll), color=C["green"], ls="--", label=f"Real NA12878: estimate {real_grid[real_ll.argmax()]:.1%}"); _ax.set(xlabel="Contamination α (%)", ylabel="Relative likelihood", xlim=(0, max(5, con["alpha"].value * 2))); _ax.legend(fontsize=8); _hi = real_grid[real_ll > -1.92].max(); mo.vstack([_fig, mo.md(f"In the real NA12878 reads, **{real_ref.sum()} of {real_depth.sum():,}** bases at {len(real_ref)} homozygous sites show the reference allele. Contamination above about **{_hi:.1%}** is unlikely, assuming a population frequency of ½ at each site because we did not look the frequencies up.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Contamination of 2-3% hardly affects germline calls, but it is a disaster for somatic calling: every foreign variant looks like a low-fraction mutation.

    ## 6. A checklist before you believe a result

    | Question | Quick test | Where |
    |---|---|---|
    | Enough reads? | Downsample to 50%. Do the conclusions hold? | Section 1 |
    | Even coverage? | GC curve, breadth, 5'-3' ratio, compared across samples | Section 2 |
    | Right strand setting? | Fraction assigned under all three | Section 3 |
    | Batch and condition separate? | Cross-tabulate them. Any empty cell? | Section 4 |
    | Right samples? | Sex genes, DNA-RNA match, contamination | Section 5 |
    | Stable to choices? | Change one threshold at a time and keep a record | Every notebook |
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("At half depth you find 95% of the same genes, and at a quarter 80%. What does this suggest?", ["Sequence much deeper", "You are near saturation: more replicates would help more than more reads", "The data are unusable", "The threshold is wrong"], 1, "Halving the reads barely matters, so doubling them will not either."),
        ui.quiz("All controls were sequenced in March and all treated samples in June. A colleague suggests ComBat. Your answer:", ["Good idea", "Only with the condition as a covariate", "It cannot work: month and treatment are the same variable", "Use SVA instead"], 2, "No method can split one difference into two causes. Any correction removes the biology or keeps the artefact."),
        ui.quiz("A count table has 41% of pairs assigned with one strand setting and 96% with the other. You should", ["Use the first, it is more conservative", "Use the second, it matches the library", "Average them", "Count as unstranded to be safe"], 1, "The library was made one way. Counting as unstranded loses reads wherever genes overlap."),
        mo.md("## Limits"), ui.limitations("14"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Raise `min_qual` in `call_variants` to 100. How does the downsampling curve change? Which error did you trade for which?
    2. In `count_genes`, count a pair for a gene only if it lies completely inside it. Which genes change most?
    3. In `batch_experiment`, use three batches instead of two. Is the design easier or harder to rescue?
    4. Swap only two RNA samples and use 30 genes. How often do you find both?
    5. **Real tools:** Picard, samtools `depth`, mosdepth, preseq; RSeQC, Qualimap; limma `removeBatchEffect` (for plots), ComBat-seq, sva, RUVSeq; Somalier, NGSCheckMate, VerifyBamID2, MBV in QTLtools.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form14, view14 = panel.editor("P14")
    view14
    return (form14,)


@app.cell(hide_code=True)
def _(form14, panel):
    panel.result("P14", form14)


if __name__ == "__main__":
    app.run()
