import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="23 ATAC-seq, footprints, nucleosomes",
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
    return C, data, io, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("23 · ATAC-seq: open chromatin, nucleosomes and footprints", 70, [
        "read nucleosomes out of a fragment-length histogram",
        "compute TSS enrichment, the main quality score",
        "draw a V-plot and find positioned nucleosomes",
        "correct a footprint for Tn5 sequence bias, and see why that matters",
        "find promoters that open under stress, from raw reads to volcano plot",
    ], ["yeast_atac", "yeast_genome", "yeast_gtf"] + [f"atac_{t}_r{r}" for t in ("t0_a", "t0_b", "t15_a", "t15_b") for r in (1, 2)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Cut sites, not coverage

    Tn5 transposase cuts open DNA and inserts adapters. Each fragment has **two** cut sites, and between them lies whatever was there: naked DNA, a transcription factor, or one or more nucleosomes.
    Tn5 binds as a dimer and duplicates 9 bp, so cut positions are shifted by +4 (left end) and -5 (right end) to mark the centre of the event.
    The data: about 470,000 aligned read pairs from yeast.
    """)


@app.cell
def _(data, io, pd):
    files = data.fetch_many("yeast_atac", "yeast_genome", "yeast_gtf")
    frags = pd.read_csv(files["yeast_atac"], sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
    frags["chrom"] = frags.chrom.str.replace("chr", "", regex=False).replace({"M": "Mito"})
    genome = {k: v.upper() for k, v in io.read_fasta(files["yeast_genome"]).items()}
    _n = len(frags); frac_xii = ((frags.chrom == "XII") & frags.start.between(451_000, 469_000)).mean(); frac_mito = (frags.chrom == "Mito").mean()
    frags = frags.drop_duplicates()
    frags = frags[(frags.chrom != "Mito") & ~((frags.chrom == "XII") & frags.start.between(450_000, 491_000))]
    frags["len"] = frags.end - frags.start
    f"{_n:,} fragments; {frac_mito:.0%} mitochondrial, {frac_xii:.0%} from the rDNA repeat; {len(frags):,} usable after removing those and duplicates"
    return files, frags, genome


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notice how much is lost. In yeast the ribosomal DNA (about 150 copies) soaks up reads; in human cells it is usually mitochondrial DNA, which has no nucleosomes.

    ## 2. Fragment lengths

    Tn5 cuts between nucleosomes, so fragments that wrap one nucleosome are about 150-200 bp, two nucleosomes about 330, and so on. We can treat the histogram as a **mixture**: an exponential for nucleosome-free DNA plus one bump per nucleosome count.
    """)


@app.cell
def _(mo):
    nfr_max = mo.ui.slider(60, 150, value=100, label="Nucleosome-free: up to (bp)", show_value=True)
    mono = mo.ui.range_slider(120, 320, value=[150, 250], label="Mono-nucleosome range (bp)", show_value=True)
    logy = mo.ui.switch(label="Log scale")
    mo.hstack([nfr_max, mono, logy], justify="start", gap=2)
    return logy, mono, nfr_max


@app.cell(hide_code=True)
def _(C, frags, logy, mono, nfr_max, np, plt):
    _h = np.bincount(frags.len.clip(0, 800), minlength=801)[:800]; _fig, _ax = plt.subplots(figsize=(8, 3.4)); _ax.plot(_h, color=C["black"], lw=1); _ax.axvspan(0, nfr_max.value, color=C["green"], alpha=0.15, label=f"Nucleosome-free: {(frags.len <= nfr_max.value).mean():.0%}"); _ax.axvspan(*mono.value, color=C["purple"], alpha=0.15, label=f"Mono-nucleosome: {frags.len.between(*mono.value).mean():.0%}"); _ax.set(xlabel="Fragment length (bp)", ylabel="Fragments", yscale="log" if logy.value else "linear", xlim=(0, 800)); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The fine ripple with a period of about 10 bp is the DNA helix: Tn5 reaches the outward-facing side of the DNA on a nucleosome more easily, once per turn.

    ## 3. TSS enrichment

    Active promoters are open. Stack the cut sites around all gene starts and divide by the signal far away. A clear peak means a good library. A flat line means mostly background. (ENCODE judges human libraries on this score. Yeast genes are so close together that values are not comparable.)
    """)


@app.cell
def _(files, frags, genome, io, mono, nfr_max, np):
    gtf = io.read_gtf(files["yeast_gtf"], ("exon",))
    _tx = gtf.groupby("gene_id").agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"), strand=("strand", "first"))
    _tx = _tx[(_tx.end - _tx.start > 500) & _tx.chrom.isin(genome) & (_tx.chrom != "Mito")]
    starts = _tx.assign(pos=np.where(_tx.strand == "+", _tx.start, _tx.end - 1))[["chrom", "pos", "strand"]]

    def stack(sites, points, w, weights=None):
        """Sum of points at each offset from the sites, flipped for minus-strand sites."""
        out = np.zeros(2 * w + 1)
        for c, s in sites.groupby("chrom"):
            x = points.get(c)
            if x is None: continue
            track = np.bincount(x[(x >= 0) & (x < len(genome[c]))], minlength=len(genome[c])).astype(float)
            for p, st in zip(s.pos, s.strand):
                if w <= p < len(track) - w:
                    v = track[p - w:p + w + 1]; out += v if st == "+" else v[::-1]
        return out

    def cut_sites(d): return {c: np.concatenate([g.start.to_numpy() + 4, g.end.to_numpy() - 5]) for c, g in d.groupby("chrom")}
    def centres(d): return {c: ((g.start + g.end) // 2).to_numpy() for c, g in d.groupby("chrom")}
    cuts = cut_sites(frags)
    tss_profile = stack(starts, cuts, 1000)
    tss_nfr, tss_mono = stack(starts, centres(frags[frags.len <= nfr_max.value]), 1000), stack(starts, centres(frags[frags.len.between(*mono.value)]), 1000)
    tss_bg = np.r_[tss_profile[:100], tss_profile[-100:]].mean(); tss_score = np.convolve(tss_profile / tss_bg, np.ones(11) / 11, "same").max()
    return (
        cut_sites,
        cuts,
        starts,
        tss_bg,
        tss_mono,
        tss_nfr,
        tss_profile,
        tss_score,
    )


@app.cell(hide_code=True)
def _(C, np, plt, tss_bg, tss_mono, tss_nfr, tss_profile, tss_score):
    _x = np.arange(-1000, 1001); _sm = lambda v: np.convolve(v / v.mean(), np.ones(21) / 21, "same"); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _ax[0].plot(_x, _sm(tss_profile) * tss_profile.mean() / tss_bg, color=C["blue"]); _ax[0].axhline(1, color=C["grey"], ls="--"); _ax[0].set(xlabel="Distance from gene start (bp)", ylabel="Cuts, relative to flanks", title=f"TSS enrichment {tss_score:.1f}", xlim=(-980, 980)); _ax[1].plot(_x, _sm(tss_nfr), color=C["green"], label="Short fragments (free DNA)"); _ax[1].plot(_x, _sm(tss_mono), color=C["purple"], label="Mono-nucleosome centres"); _ax[1].set(xlabel="Distance from gene start (bp)", ylabel="Relative density", title="Nucleosomes line up downstream", xlim=(-980, 980)); _ax[1].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This annotation starts genes at the start codon, so the open promoter appears 100-300 bp *upstream* of zero. Mono-nucleosome centres (purple) form a regular array into the gene: the +1 nucleosome near zero, then +2 and +3 at steps of roughly 165 bp.

    ## 4. The V-plot

    Plot each fragment as a dot: centre position against length. A protein of width $w$ on the site blocks cuts, so few fragments *end* there. Fragments either **span** the site or lie beside it. A fragment of length $\ell$ centred at distance $d$ spans the site when

    $$\ell/2\ \ge\ |d|+w/2$$

    That condition draws a V. Bound factors fill the V with short fragments, and flanking nucleosomes appear as blobs near 180 bp on either side.
    Choose a site type.
    """)


@app.cell
def _(mo):
    from wigglystuff import ChartPuck

    MOTIFS = {"Reb1 (TTACCCG)": "TTACCCG", "Abf1 (CGTNNNNNACGA)": "CGT.....ACGA", "Cbf1 (CACGTGA)": "CACGTGA", "Control (TTAGCCG)": "TTAGCCG"}
    motif_pick = mo.ui.dropdown(list(MOTIFS), value="Reb1 (TTACCCG)", label="Sites")
    motif_pick
    return ChartPuck, MOTIFS, motif_pick


@app.cell
def _(MOTIFS, genome, io, motif_pick, np, pd, starts):
    import re

    def find_sites(pattern):
        """Matches on both strands, in promoters only (400 bp upstream of a gene start)."""
        prom = {c: np.zeros(len(genome[c]), bool) for c in genome}
        for r in starts.itertuples():
            a, b = (r.pos - 400, r.pos + 50) if r.strand == "+" else (r.pos - 50, r.pos + 400); prom[r.chrom][max(a, 0):b] = True
        rows = []
        for c, s in genome.items():
            for strand, seq in (("+", s), ("-", io.revcomp(s))):
                for m in re.finditer(f"(?=({pattern}))", seq):
                    mid = m.start() + len(m.group(1)) // 2; p = mid if strand == "+" else len(s) - 1 - mid
                    if prom[c][p]: rows.append((c, p, strand))
        return pd.DataFrame(rows, columns=["chrom", "pos", "strand"])
    sites = find_sites(MOTIFS[motif_pick.value])
    return (sites,)


@app.cell(hide_code=True)
def _(C, ChartPuck, frags, mo, np, plt, sites):
    _W = 300; _H = np.zeros((60, 121))
    for _c, _s in sites.groupby("chrom"):
        _f = frags[frags.chrom == _c].sort_values("start"); _mid = ((_f.start + _f.end) // 2).to_numpy(); _o = np.argsort(_mid); _mid, _l = _mid[_o], _f.len.to_numpy()[_o]
        for _p in _s.pos: _i, _j = np.searchsorted(_mid, [_p - _W, _p + _W]); np.add.at(_H, (np.clip(_l[_i:_j] // 7, 0, 59), (_mid[_i:_j] - _p + _W) // 5), 1)
    _fig, _ax = plt.subplots(figsize=(7.5, 4)); from scipy.ndimage import gaussian_filter
    _im = _ax.imshow(gaussian_filter(_H, 1), origin="lower", aspect="auto", extent=[-_W, _W, 0, 420], cmap="magma"); _fig.colorbar(_im, ax=_ax, label="Fragments"); _t = np.array([-200, 0, 200]); _ax.plot(_t, 2 * np.abs(_t) + 20, color="white", ls="--", lw=1); _ax.set(xlabel="Fragment centre, distance from motif (bp)", ylabel="Fragment length (bp)", xlim=(-_W, _W), ylim=(0, 420), title=f"V-plot over {len(sites)} promoter sites; inside the dashed V, fragments span the site")
    v_puck = mo.ui.anywidget(ChartPuck(_fig, x=60, y=250, puck_color=C["sky"], puck_radius=9, throttle=60)); plt.close(_fig)
    mo.vstack([mo.md("**Drag the blue puck:** it is one fragment."), v_puck])
    return (v_puck,)


@app.cell(hide_code=True)
def _(C, np, plt, v_puck):
    _d, _l = float(np.ravel(v_puck.value["x"])[0]), float(np.ravel(v_puck.value["y"])[0]); _a, _b = _d - _l / 2, _d + _l / 2; _sp = _a <= -10 and _b >= 10; _cutin = (-10 < _a < 10) or (-10 < _b < 10)
    _fig, _ax = plt.subplots(figsize=(7.5, 1.7)); _ax.plot([-300, 300], [0, 0], color=C["grey"], lw=1); _ax.axvspan(-10, 10, color=C["orange"], alpha=0.35); _ax.plot([_a, _b], [0.5, 0.5], color=C["blue"], lw=7, solid_capstyle="butt"); _ax.plot([_a, _b], [0.5, 0.5], "|", color=C["black"], ms=20, mew=2)
    _ax.set(xlim=(-300, 300), ylim=(-0.4, 1.2), yticks=[], xlabel="Distance from motif (bp)", title=f"Centre {_d:+.0f}, length {_l:.0f}: " + ("spans the site, so it lies inside the V" if _sp else "one end is cut inside the site: rare if a protein sits there" if _cutin else "lies beside the site, outside the V")); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Footprints, and the sequence-bias trap

    A bound factor blocks Tn5, so cuts dip over the motif. But Tn5 also has its own sequence taste, and a motif is a fixed sequence, so **every** motif shows some pattern, bound or not. We estimate the bias from the genome: for each 6-mer $w$ around a cut,

    $$b(w)=\frac{\text{cuts at }w\,/\,\text{all cuts}}{\text{occurrences of }w\,/\,\text{all positions}}$$

    then predict the expected cuts at every position by spreading the local total according to $b$, and compare observed with expected.
    """)


@app.cell
def _(cuts, genome, np):
    K6 = 6
    def kmer_ids(c):
        x = np.full(256, 0); x[[65, 67, 71, 84]] = range(4); v = x[np.frombuffer(genome[c].encode(), np.uint8)]
        ids = np.zeros(len(v), int)
        for i in range(K6): ids += np.roll(v, K6 // 2 - i) * 4 ** (K6 - 1 - i)      # 6-mer centred on the cut
        return ids

    _chroms = [c for c in genome if c in cuts and c not in ("Mito", "XII")]
    kid = {c: kmer_ids(c) for c in genome if c != "Mito"}
    _occ = sum(np.bincount(kid[c], minlength=4**K6) for c in _chroms)
    _cut = sum(np.bincount(kid[c][cuts[c][(cuts[c] >= 0) & (cuts[c] < len(kid[c]))]], minlength=4**K6) for c in _chroms)
    tn5_bias = (_cut + 1) / (_cut.sum() + 4**K6) / ((_occ + 1) / (_occ.sum() + 4**K6))
    f"Tn5 prefers its favourite 6-mers {np.quantile(tn5_bias, 0.99) / np.quantile(tn5_bias, 0.01):.0f}x over its least liked (99th vs 1st percentile)"
    return kid, tn5_bias


@app.cell
def _(cuts, kid, np, sites, tn5_bias):
    def footprint(sites, w=100):
        obs, ex = np.zeros(2 * w + 1), np.zeros(2 * w + 1)
        for c, s in sites.groupby("chrom"):
            if c not in kid or c not in cuts: continue
            x = cuts[c]; tr = np.bincount(x[(x >= 0) & (x < len(kid[c]))], minlength=len(kid[c])).astype(float); b = tn5_bias[kid[c]]
            for p, st in zip(s.pos, s.strand):
                if w <= p < len(tr) - w:
                    o, e = tr[p - w:p + w + 1], b[p - w:p + w + 1]; e = e / e.sum() * o.sum()
                    obs += o if st == "+" else o[::-1]; ex += e if st == "+" else e[::-1]
        return obs, ex
    fp_obs, fp_exp = footprint(sites)
    return fp_exp, fp_obs


@app.cell(hide_code=True)
def _(C, fp_exp, fp_obs, motif_pick, np, plt):
    _x = np.arange(-100, 101); _s = lambda v: np.convolve(v, np.ones(3) / 3, "same"); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); _ax[0].plot(_x, _s(fp_obs), color=C["blue"], label="Observed cuts"); _ax[0].plot(_x, _s(fp_exp), color=C["orange"], ls="--", label="Expected from Tn5 bias"); _ax[0].set(xlabel="Distance from motif centre (bp)", ylabel="Cuts, all sites", title=motif_pick.value, xlim=(-98, 98)); _ax[0].legend(fontsize=8); _r = np.log2((_s(fp_obs) + 1) / (_s(fp_exp) + 1)); _ax[1].plot(_x, _r, color=C["green"]); _ax[1].axhline(0, color="k", lw=0.8); _core = np.abs(_x) <= 5; _fl = (np.abs(_x) >= 12) & (np.abs(_x) <= 40); _ax[1].set(xlabel="Distance from motif centre (bp)", ylabel="log2 observed / expected", title=f"Footprint depth {_r[_fl].mean() - _r[_core].mean():+.2f}", xlim=(-98, 98)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare Reb1 with the control, a scrambled sequence that no abundant factor is known to prefer. Check how much of the raw dip is already present in the orange bias curve. Factors that stay only seconds on DNA (such as many nuclear receptors) leave no footprint at all, so absence of a footprint is not absence of binding.

    ## 6. Differential accessibility: a real experiment, from raw reads

    Yeast cells were hit with salt (**osmotic stress**) and sampled before and after 15 minutes, two replicates each (Schep et al. 2015, 100,000 read pairs per sample). Which promoters open or close? We go all the way from FASTQ to result.

    **Mapping.** `seqlab.align` writes each 24-base word of the genome as a number, sorts them, and finds reads by binary search. That is enough for a small genome and exact matches.
    """)


@app.cell
def _(data, genome, np, pd):
    from seqlab import align

    STRESS = {"0 min, A": "t0_a", "0 min, B": "t0_b", "15 min, A": "t15_a", "15 min, B": "t15_b"}
    _index = align.GenomeIndex(genome)
    stress_frags = {}
    for _name, _k in STRESS.items():
        _p = align.map_pairs(_index, data.fetch(f"atac_{_k}_r1"), data.fetch(f"atac_{_k}_r2"))
        _d = pd.DataFrame({"chrom": np.array(_index.names)[_p["chrom"]], "start": _p["start"], "end": _p["end"]}); stress_frags[_name] = _d[_d.chrom != "MT"].drop_duplicates(); print(f"{_name}: {len(_d):,} of {_p['total']:,} pairs map uniquely, {len(stress_frags[_name]):,} after removing duplicates and mitochondria")
    return STRESS, stress_frags


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Counting.** Cut sites in the 400 bp upstream of every gene, then median-of-ratios size factors as in notebook 16.
    """)


@app.cell
def _(STRESS, cut_sites, files, genome, io, np, stats, stress_frags, ui):
    _g = io.read_gtf(files["yeast_gtf"], ("exon",)); _t = _g.groupby("gene_id").agg(name=("gene_name", "first"), chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"), strand=("strand", "first")); _t = _t[_t.chrom.isin(set(genome) - {"MT"})]
    _t["name"] = _t.name.fillna(_t.index.to_series()); _p0 = np.where(_t.strand == "+", _t.start - 400, _t.end); promoters = _t.assign(lo=np.maximum(_p0, 0), hi=_p0 + 400)
    _cts = np.zeros((len(promoters), 4), int)
    for _j, _d in enumerate(stress_frags.values()):
        for _c, _x in cut_sites(_d).items():
            _x = np.sort(_x); _m = (promoters.chrom == _c).to_numpy(); _cts[_m, _j] = np.searchsorted(_x, promoters.hi.to_numpy()[_m]) - np.searchsorted(_x, promoters.lo.to_numpy()[_m])
    _keep = _cts.sum(1) >= 40; acc = promoters[_keep][["name", "chrom", "lo", "hi", "strand"]].copy(); acc_counts = _cts[_keep]
    _lg = np.log(acc_counts + 0.5); _sf = np.exp(np.median(_lg - _lg.mean(1, keepdims=True), axis=0)); acc_log = np.log2(acc_counts / _sf + 0.5)
    _v = (acc_log[:, :2].var(1, ddof=1) + acc_log[:, 2:].var(1, ddof=1)) / 2; _vm = (4 * np.median(_v) + 2 * _v) / 6                                # share variance across promoters
    acc["log2 change"] = acc_log[:, 2:].mean(1) - acc_log[:, :2].mean(1); acc["p"] = 2 * stats.t.sf(np.abs(acc["log2 change"]) / np.sqrt(_vm), 6); acc["FDR"] = ui.bh(acc.p)
    for _j, _n in enumerate(STRESS): acc[_n] = acc_counts[:, _j]
    return acc, acc_log, promoters


@app.cell
def _(mo):
    acc_fdr = mo.ui.slider(0.01, 0.3, step=0.01, value=0.1, label="FDR", show_value=True)
    acc_fdr
    return (acc_fdr,)


@app.cell(hide_code=True)
def _(C, STRESS, acc, acc_fdr, acc_log, mo, np, plt):
    _s = (acc.FDR < acc_fdr.value).to_numpy(); _y = -np.log10(acc.p); _fig, _ax = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.6, 1]); _ax[0].scatter(acc["log2 change"][~_s], _y[~_s], s=6, color=C["light"]); _ax[0].scatter(acc["log2 change"][_s], _y[_s], s=16, color=C["orange"]); _lab = acc[acc.name.isin(["HSP12", "TPS2", "PGM2", "GLC3", "PIG2"])].sort_values("p", ascending=False)
    _yt = -np.inf
    for _x, _yy, _n in zip(_lab["log2 change"], -np.log10(_lab.p), _lab.name): _yt = max(_yy, _yt + 0.3); _ax[0].annotate(_n, (_x, _yy), xytext=(4.7, _yt), fontsize=8, style="italic", va="center", arrowprops=dict(arrowstyle="-", color=C["grey"], lw=0.6))
    _ax[0].axvline(0, color="k", lw=0.8); _ax[0].set(xlabel="log2 change in promoter accessibility, 15 min / 0 min", ylabel="-log10 p", title=f"{_s.sum()} of {len(acc):,} promoters at FDR {acc_fdr.value:.0%}"); _c = np.corrcoef(acc_log.T); _im = _ax[1].imshow(_c, cmap="Blues", vmin=0.2, vmax=1); _ax[1].set_xticks(range(4), list(STRESS), rotation=40, ha="right"); _ax[1].set_yticks(range(4), list(STRESS)); _ax[1].set_title("Correlation between samples")
    for (_i, _j), _q in np.ndenumerate(_c): _ax[1].text(_j, _i, f"{_q:.2f}", ha="center", va="center", color="white" if _q > 0.65 else "black")
    mo.vstack([_fig, mo.ui.table(acc.sort_values("p").drop(columns=["lo", "hi"]).round(4), selection=None, page_size=6, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Look at the names near the top: *TPS2* makes trehalose, *PGM2*, *PIG2* and *GLC3* belong to sugar and glycogen metabolism. *HSP12*, a classic stress gene, opens strongly too but misses the cut-off here. Cells under osmotic stress build up protective sugars, so the biology makes sense, from only 100,000 read pairs per sample.

    But count honestly. With **two replicates** and shallow depth only a handful of promoters pass, and the replicate correlations are modest. Many real changes are surely missed. Look at one promoter in all four samples:
    """)


@app.cell
def _(acc, mo):
    acc_gene = mo.ui.dropdown(acc.sort_values("p").name.drop_duplicates().tolist()[:60], value="HSP12" if "HSP12" in set(acc.sort_values("p").name[:60]) else None, label="Gene", searchable=True)
    acc_gene
    return (acc_gene,)


@app.cell(hide_code=True)
def _(C, acc_gene, cut_sites, mo, np, plt, promoters, stress_frags):
    mo.stop(acc_gene.value is None, mo.md("Choose a gene.")); _r = promoters[promoters.name == acc_gene.value].iloc[0]; _fig, _ax = plt.subplots(4, 1, figsize=(9.5, 4.2), sharex=True, sharey=True); _b = np.arange(_r.lo - 600, _r.hi + 1001, 25)
    for _a, (_n, _d) in zip(_ax, stress_frags.items()): _x = cut_sites(_d[(_d.chrom == _r.chrom) & (_d.end > _b[0]) & (_d.start < _b[-1])]).get(_r.chrom, np.array([])); _scale = len(_d) / np.mean([len(q) for q in stress_frags.values()]); _h, _ = np.histogram(_x, _b); _a.bar(_b[:-1] + 12, _h / _scale, width=25, color=C["blue"] if _n.startswith("0") else C["orange"]); _a.set_ylabel(_n, rotation=0, ha="right", va="center"); _a.axvspan(_r.lo, _r.hi, color=C["grey"], alpha=0.12)
    _ax[0].set_title(f"{acc_gene.value}: cuts per 25 bp, scaled to equal depth. Shaded: promoter window. Gene on the {_r.strand} strand"); _ax[-1].set_xlabel(f"Chromosome {_r.chrom} position (bp)"); _ax[-1].ticklabel_format(style="plain", useOffset=False, axis="x"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. MNase-seq: occupancy depends on digestion

    MNase chews DNA between nucleosomes. Fragile nucleosomes are lost if you digest too long, and linkers survive if you digest too little. The model: linker DNA survives as $e^{-r t}$, and nucleosomal DNA as $e^{-r t/f}$, where $f$ is how strongly the nucleosome protects it.
    """)


@app.cell
def _(mo):
    dig = mo.ui.slider(0, 5, step=0.1, value=1, label="Digestion (enzyme × time)", show_value=True)
    dig
    return (dig,)


@app.cell(hide_code=True)
def _(C, dig, np, plt):
    _x = np.arange(0, 1200); _cen = [150, 320, 490, 660, 830, 1000]; _pr = [15, 2.5, 15, 15, 4, 15]; _y = np.exp(-3 * dig.value) * np.ones(1200)
    for _c, _f in zip(_cen, _pr): _m = np.abs(_x - _c) < 73; _y[_m] = np.exp(-3 * dig.value / _f)
    _fig, _ax = plt.subplots(figsize=(9, 2.6)); _ax.fill_between(_x, _y, color=C["purple"], alpha=0.6, lw=0); _ax.set(xlabel="Position (bp)", ylabel="DNA surviving", ylim=(0, 1.15), title="Nucleosomes 2 and 5 are fragile")
    for _i, _c in enumerate(_cen): _ax.text(_c, 1.04, str(_i + 1), ha="center")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At low digestion everything survives and you see no nucleosomes. At high digestion the fragile ones look "nucleosome-free". Compare only libraries digested to the same extent, or titrate.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("An ATAC library has 60% fragments under 100 bp, no 200 bp bump, and a TSS enrichment near 1. Most likely", ["An excellent library", "Naked DNA: chromatin was lost, for example in dead cells", "Too many nucleosomes", "The sample is yeast"], 1, "Without nucleosomes there is no ladder, and cuts are spread evenly over the genome."),
        ui.quiz("A motif shows a dip in cuts, and naked DNA shows the same dip. You conclude", ["The factor is bound", "The dip is Tn5 sequence bias", "The factor is an activator", "More depth is needed"], 1, "Naked DNA has no proteins, so the pattern comes from the enzyme."),
        mo.md("## Limits"), ui.limitations("23"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Split genes into thirds by promoter accessibility. Which third has the best phased nucleosome array?
    2. Estimate nucleosome spacing from the mono-nucleosome profile with an autocorrelation.
    3. Leave out the +4/-5 shift. How does the footprint change?
    4. **Real tools:** MACS3 `hmmratac`, TOBIAS, HINT-ATAC, chromVAR, ArchR and SnapATAC2 for single cells, NucleoATAC, DANPOS.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form23, view23 = panel.editor("P23")
    view23
    return (form23,)


@app.cell(hide_code=True)
def _(form23, panel):
    panel.result("P23", form23)


if __name__ == "__main__":
    app.run()
