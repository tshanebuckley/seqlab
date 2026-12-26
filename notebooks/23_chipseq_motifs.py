import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="22 ChIP-seq, peak calling and motifs",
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
    ui.header("23 · ChIP-seq: from reads to peaks to motifs", 80, [
        "estimate fragment length from the two strands",
        "derive a peak caller with a local Poisson background (the MACS idea)",
        "discover the CTCF motif from peak sequences with EM, and read a sequence logo",
        "measure agreement between replicates (IDR)",
        "compare binding between conditions, and know when a spike-in is needed",
    ], ["ctcf_chip", "ctcf_input", "hg19_chr20_21"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The experiment

    Chromatin immunoprecipitation pulls down DNA bound by a protein, here **CTCF** in the lymphoblastoid line GM12878. The **input** control is chromatin that skipped the antibody step. It captures bias from open chromatin, GC content and copy number.
    We use chromosomes 20 and 21 of a 5-million-read subset.
    """)


@app.cell
def _(data, io, np, pd):
    files = data.fetch_many("ctcf_chip", "ctcf_input", "hg19_chr20_21")

    def load_tags(path):
        """5' ends of reads, split by chromosome and strand. Duplicates (same 5' end and strand) are removed."""
        b = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["chrom", "start", "end", "strand"], dtype={"chrom": "category", "strand": "category"})
        n = len(b); b = b[b.chrom.isin(["chr20", "chr21"])]
        five = np.where(b.strand == "+", b.start, b.end - 1)
        return n, {(c, s): np.unique(five[(b.chrom == c) & (b.strand == s)]) for c in ["chr20", "chr21"] for s in "+-"}

    n_chip, chip = load_tags(files["ctcf_chip"]); n_input, inp = load_tags(files["ctcf_input"])
    genome = {f"chr{k}": v.upper() for k, v in io.read_fasta(files["hg19_chr20_21"]).items()}
    size = {c: len(s) for c, s in genome.items()}
    f"ChIP {n_chip:,} reads, input {n_input:,}; on chr20-21 after deduplication: {sum(map(len, chip.values())):,} and {sum(map(len, inp.values())):,}"
    return chip, genome, inp, size


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How long are the fragments?

    Single-end reads show only one end of each fragment. Reads on the + strand pile up to the left of the binding site, reads on the - strand to the right. Slide one strand against the other. The shift that matches best is the fragment length:

    $$CC(d)=\operatorname{corr}\left(n^+(x),\ n^-(x+d)\right)$$
    """)


@app.cell
def _(mo):
    shift = mo.ui.slider(0, 400, step=5, value=0, label="Shift d (bp)", show_value=True)
    shift
    return (shift,)


@app.cell
def _(chip, np, size):
    _occ = {s: np.zeros(size["chr20"] // 5 + 200, np.float32) for s in "+-"}      # 5 bp bins, chr20
    for _s in "+-": np.add.at(_occ[_s], chip[("chr20", _s)] // 5, 1)
    _p, _m = _occ["+"] - _occ["+"].mean(), _occ["-"] - _occ["-"].mean()
    cc_x = np.arange(0, 405, 5)
    cc_y = np.array([(_p[:len(_p) - d // 5] * _m[d // 5:]).sum() for d in cc_x]) / np.sqrt((_p**2).sum() * (_m**2).sum())
    frag = int(cc_x[10:][cc_y[10:].argmax()])                                       # skip d < 50: a false peak can sit at the read length (36 bp here)
    return cc_x, cc_y, frag


@app.cell(hide_code=True)
def _(C, cc_x, cc_y, chip, frag, np, plt, shift):
    _t = chip[("chr20", "+")]; _best = None
    _bins = np.bincount(_t // 200); _c = int(_bins.argsort()[::-1][5]) * 200 + 100; _w = 400; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.4)); _e = np.arange(-_w, _w + 1, 20)
    _ax[0].hist(chip[("chr20", "+")] - _c, bins=_e, color=C["blue"], alpha=0.6, label="+ strand"); _ax[0].hist(chip[("chr20", "-")] - _c - shift.value, bins=_e, color=C["orange"], alpha=0.6, label="- strand, shifted left by d"); _ax[0].set(xlabel=f"Distance from chr20:{_c:,} (bp)", ylabel="Read ends", title="One strong site"); _ax[0].legend(fontsize=8)
    _ax[1].plot(cc_x, cc_y, color=C["black"]); _ax[1].axvline(frag, color=C["green"], ls="--", label=f"Best shift: {frag} bp"); _ax[1].plot(shift.value, np.interp(shift.value, cc_x, cc_y), "o", color=C["orange"]); _ax[1].set(xlabel="Shift d (bp)", ylabel="Strand cross-correlation", title="All of chr20"); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Calling peaks

    Extend every read to the fragment length and count the overlap $k$ at each position. How surprising is $k$? If the background is Poisson with rate $\lambda$, then $p=P(X\ge k\mid\lambda)$.

    One genome-wide $\lambda$ is naive, because background is lumpy. MACS takes the most conservative of several estimates from the control:

    $$\lambda_{\text{local}}=\max(\lambda_{\text{genome}},\ \lambda_{1\text{kb}},\ \lambda_{10\text{kb}})$$
    """)


@app.cell
def _(mo):
    use_local = mo.ui.switch(value=True, label="Use the local background from input")
    q_cut = mo.ui.slider(1, 20, value=2, label="-log10 q cut-off", show_value=True)
    mo.hstack([use_local, q_cut], justify="start", gap=2)
    return q_cut, use_local


@app.cell
def _(chip, frag, genome, inp, np, size):
    BIN = 20
    def pileup(tags, chrom, ext):
        """Fragment coverage in 20 bp bins."""
        n = size[chrom] // BIN + 2; d = np.zeros(n + 1)
        np.add.at(d, np.clip(tags[(chrom, "+")] // BIN, 0, n), 1); np.add.at(d, np.clip((tags[(chrom, "+")] + ext) // BIN, 0, n), -1)
        np.add.at(d, np.clip((tags[(chrom, "-")] - ext) // BIN, 0, n), 1); np.add.at(d, np.clip(tags[(chrom, "-")] // BIN, 0, n), -1)
        return np.cumsum(d)[:n]

    def window_mean(x, width):
        w = width // BIN; c = np.cumsum(np.r_[np.zeros(w // 2 + 1), x, np.zeros(w - w // 2)]); return (c[w:] - c[:-w])[:len(x)] / w

    mappable = {c: np.frombuffer(genome[c].encode(), np.uint8) != ord("N") for c in genome}
    _scale = sum(map(len, chip.values())) / sum(map(len, inp.values()))              # equalise sequencing depth
    track, lam_local, lam_genome = {}, {}, {}
    for _c in ["chr20", "chr21"]:
        track[_c] = pileup(chip, _c, frag); _i = pileup(inp, _c, frag) * _scale
        lam_genome[_c] = track[_c].sum() * BIN / mappable[_c].sum()
        lam_local[_c] = np.maximum.reduce([np.full(len(_i), lam_genome[_c]), window_mean(_i, 1000), window_mean(_i, 10000)])
    return BIN, lam_genome, lam_local, pileup, track


@app.cell
def _(
    BIN,
    chip,
    frag,
    inp,
    lam_genome,
    lam_local,
    np,
    pd,
    q_cut,
    stats,
    track,
    ui,
    use_local,
):
    peaks = []; pval_track = {}
    for _c in track:
        _lam = lam_local[_c] if use_local.value else np.full(len(track[_c]), lam_genome[_c])
        pval_track[_c] = stats.poisson.sf(track[_c] - 1, _lam)
    _all = np.concatenate([pval_track[c] for c in track]); _q = ui.bh(_all); _off = 0
    for _c in track:
        _n = len(track[_c]); _sig = _q[_off:_off + _n] < 10.0 ** -q_cut.value
        _e = np.flatnonzero(np.diff(np.r_[0, _sig.astype(int), 0])); _st, _en = _e[::2], _e[1::2]
        for _a, _b in zip(_st, _en):
            if (_b - _a) * BIN >= frag:                                              # shorter than one fragment: noise
                _h = track[_c][_a:_b]; _s = _a + int(np.flatnonzero(_h == _h.max()).mean()); peaks.append((_c, _a * BIN, _b * BIN, _s * BIN + BIN // 2, track[_c][_s], -np.log10(max(_q[_off + _s], 1e-300)), track[_c][_s] / (lam_local[_c][_s] + 0)))
        _off += _n
    peaks = pd.DataFrame(peaks, columns=["chrom", "start", "end", "summit", "height", "neglog10q", "fold"]).sort_values("neglog10q", ascending=False).reset_index(drop=True)
    def _in_peaks(tags): return sum(((np.searchsorted(p.end.to_numpy(), tags[(c, s)] + (frag // 2 if s == "+" else -frag // 2), "right") < len(p)) & (p.start.to_numpy()[np.minimum(np.searchsorted(p.end.to_numpy(), tags[(c, s)] + (frag // 2 if s == "+" else -frag // 2), "right"), len(p) - 1)] <= tags[(c, s)] + (frag // 2 if s == "+" else -frag // 2))).sum() for c in track for s in "+-" for p in [peaks[peaks.chrom == c].sort_values("start")] if len(p))
    frip = _in_peaks(chip) / sum(map(len, chip.values())); frip_input = _in_peaks(inp) / sum(map(len, inp.values()))
    return frip, frip_input, peaks, pval_track


@app.cell(hide_code=True)
def _(frip, frip_input, mo, peaks):
    mo.vstack([mo.hstack([mo.stat(f"{len(peaks):,}", label="Peaks on chr20-21"), mo.stat(f"{frip:.1%}", label="FRiP", caption=f"reads in peaks; input {frip_input:.1%}"), mo.stat(f"{(peaks.end - peaks.start).median():.0f} bp" if len(peaks) else "-", label="Median width")], justify="start", gap=1),
        mo.ui.table(peaks.round(1), selection=None, page_size=5, show_column_summaries=False)])


@app.cell
def _(mo, peaks):
    peak_no = mo.ui.slider(0, min(499, len(peaks) - 1), value=20, label="Peak rank", show_value=True, full_width=True)
    flank = mo.ui.slider(1000, 50000, step=1000, value=5000, label="Window (bp each side)", show_value=True)
    mo.vstack([peak_no, flank])
    return flank, peak_no


@app.cell(hide_code=True)
def _(BIN, C, flank, lam_local, np, peak_no, peaks, plt, pval_track, track):
    _p = peaks.iloc[peak_no.value]; _a, _b = max(0, (_p.summit - flank.value) // BIN), (_p.summit + flank.value) // BIN; _x = np.arange(_a, _b) * BIN / 1e6; _fig, _ax = plt.subplots(2, 1, figsize=(10, 3.8), sharex=True); _ax[0].fill_between(_x, track[_p.chrom][_a:_b], color=C["blue"], lw=0, label="ChIP coverage"); _ax[0].plot(_x, lam_local[_p.chrom][_a:_b], color=C["orange"], label="Local background λ"); _ax[0].set(ylabel="Fragments", title=f"{_p.chrom}:{_p.start:,}-{_p.end:,}"); _ax[0].legend()
    _ax[1].plot(_x, -np.log10(np.maximum(pval_track[_p.chrom][_a:_b], 1e-300)), color=C["purple"]); _ax[1].set(ylabel="-log10 p", xlabel=f"{_p.chrom} position (Mb)"); _q = peaks[(peaks.chrom == _p.chrom) & (peaks.end > _a * BIN) & (peaks.start < _b * BIN)]
    for _r in _q.itertuples(): _ax[0].axvspan(_r.start / 1e6, _r.end / 1e6, color=C["green"], alpha=0.15)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What do the peaks share? A heatmap

    Rows are peaks sorted by strength, columns are distance from the summit. A good transcription factor ChIP gives a sharp central stripe that input lacks.
    """)


@app.cell(hide_code=True)
def _(BIN, C, chip, frag, inp, np, peaks, pileup, plt, track):
    _n = min(1000, len(peaks)); _w = 100; _in = {c: pileup(inp, c, frag) * sum(map(len, chip.values())) / sum(map(len, inp.values())) for c in track}
    def _mat(tr): return np.array([tr[r.chrom][r.summit // BIN - _w:r.summit // BIN + _w + 1] for r in peaks.head(_n).itertuples() if _w < r.summit // BIN < len(tr[r.chrom]) - _w - 1])
    _M, _I = _mat(track), _mat(_in); _fig, _ax = plt.subplots(2, 2, figsize=(7, 5.6), sharex=True, height_ratios=[1, 2.4]); _ex = [-_w * BIN / 1e3, _w * BIN / 1e3, len(_M), 0]
    for _k, (_X, _t) in enumerate([(_M, "CTCF ChIP"), (_I, "Input")]): _ax[0, _k].plot(np.linspace(_ex[0], _ex[1], 2 * _w + 1), _X.mean(0), color=C["blue"]); _ax[0, _k].set(title=_t, ylim=(0, _M.mean(0).max() * 1.1)); _im = _ax[1, _k].imshow(_X, aspect="auto", cmap="Blues", vmax=np.quantile(_M, 0.99), extent=_ex, interpolation="nearest"); _ax[1, _k].set_xlabel("Distance from summit (kb)")
    _ax[0, 0].set_ylabel("Mean coverage"); _ax[1, 0].set_ylabel("Peaks, strongest first"); _fig.colorbar(_im, ax=_ax[1, :], label="Coverage"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Motif discovery with EM

    What sequence sits under the peaks? We know neither the motif nor its position in each peak. With both unknown, EM (the algorithm in MEME) alternates:

    - **E step:** given a motif model, compute the probability of each position $j$ in peak $i$: $\ z_{ij}\propto\prod_{w}\dfrac{P_w(s_{i,j+w})}{b(s_{i,j+w})}$
    - **M step:** given positions, rebuild the motif by averaging the aligned sequences weighted by $z_{ij}$.

    $P_w$ is a **position weight matrix**: one base distribution per position. Letter heights in the logo show **information content**, $\ IC_w=2+\sum_bP_w(b)\log_2P_w(b)\ $ bits.
    """)


@app.cell
def _(mo):
    em_motif = mo.ui.dictionary({"width": mo.ui.slider(6, 24, value=19, label="Motif width", show_value=True), "npk": mo.ui.slider(50, 800, step=50, value=400, label="Top peaks used", show_value=True)})
    mo.hstack([em_motif["width"], em_motif["npk"]], justify="start", gap=2)
    return (em_motif,)


@app.cell
def _(em_motif, genome, np, peaks):
    CODE = np.full(256, 4); CODE[[65, 67, 71, 84]] = range(4)
    def encode(s): return CODE[np.frombuffer(s.encode(), np.uint8)]
    peak_seqs = np.array([encode(genome[r.chrom][r.summit - 60:r.summit + 60]) for r in peaks.head(800).itertuples()])
    peak_seqs = peak_seqs[(peak_seqs < 4).all(1)]

    def windows(X, W):
        """All windows of width W on both strands: (sequences, 2 × positions, W)."""
        f = np.lib.stride_tricks.sliding_window_view(X, W, axis=1); return np.concatenate([f, 3 - f[:, :, ::-1]], axis=1)

    def motif_em(X, W, iters):
        Y = windows(X, W); bg = np.bincount(X.ravel(), minlength=4) / X.size
        # start from the most over-represented 8-mer
        k = 8; Yk = windows(X, k); ids = (Yk * 4 ** np.arange(k)[::-1]).sum(2)
        seen = np.bincount(np.concatenate([np.unique(r) for r in ids]), minlength=4**k)
        expected = X.shape[0] * 2 * (X.shape[1] - k + 1) * np.prod(bg[(np.arange(4**k)[:, None] // 4 ** np.arange(k)[::-1]) % 4], axis=1)
        seed = ((seen - expected) / np.sqrt(expected + 1)).argmax(); kmer = (seed // 4 ** np.arange(k)[::-1]) % 4
        P = np.tile(bg, (W, 1)); o = max(0, (W - k) // 2)
        for i in range(min(k, W)): P[o + i] = 0.1; P[o + i, kmer[i]] = 0.7
        path = [P]
        for _ in range(iters):
            s = np.log(P / bg)[np.arange(W), Y].sum(2)                         # log odds of every window
            z = np.exp(s - s.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)   # E step
            P = np.array([[(z * (Y[:, :, w] == b)).sum() for b in range(4)] for w in range(W)]) + 0.5 * bg   # M step
            P /= P.sum(1, keepdims=True); path.append(P)
        return path, bg, "".join("ACGT"[i] for i in kmer)

    pwm_path, bg_freq, seed_kmer = motif_em(peak_seqs[:em_motif["npk"].value], em_motif["width"].value, 25)
    pwm = pwm_path[-1]                                                         # the converged motif, used below
    return bg_freq, encode, pwm, pwm_path, seed_kmer, windows


@app.cell
def _(C, np):
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    def draw_logo(ax, P):
        fp = FontProperties(family="DejaVu Sans", weight="bold"); col = dict(A=C["green"], C=C["blue"], G=C["gold"], T=C["orange"])
        ic = 2 + (P * np.log2(P + 1e-12)).sum(1)
        for w in range(len(P)):
            y = 0
            for b in np.argsort(P[w]):
                h = P[w, b] * ic[w]
                if h > 0.01:
                    t = TextPath((0, 0), "ACGT"[b], size=1, prop=fp); e = t.get_extents()
                    ax.add_patch(PathPatch(t, lw=0, fc=col["ACGT"[b]], transform=Affine2D().translate(-e.x0, -e.y0).scale(0.92 / e.width, h / e.height).translate(w - 0.46, y) + ax.transData))
                y += h
        ax.set(xlim=(-0.6, len(P) - 0.4), ylim=(0, 2), ylabel="Bits", xticks=range(0, len(P), 2), xticklabels=range(1, len(P) + 1, 2))

    return (draw_logo,)


@app.cell
def _(ui):
    motif_it, _view = ui.play("EM iteration", 25, value=25, ms=500)
    _view
    return (motif_it,)


@app.cell(hide_code=True)
def _(draw_logo, em_motif, motif_it, plt, pwm_path, seed_kmer):
    _k = int(motif_it.value["value"]); _pw = pwm_path[_k]
    _fig, _ax = plt.subplots(2, 1, figsize=(9, 4.2)); draw_logo(_ax[0], _pw); draw_logo(_ax[1], _pw[::-1, ::-1]); _ax[0].set_title(f"Learned from {em_motif['npk'].value} peaks after {_k} iterations. Seed 8-mer: {seed_kmer}"); _ax[1].set(title="Same motif, reverse complement", xlabel="Position"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The published CTCF core is close to `CCACNAGGTGGCAG` (or its reverse complement). We found it from the data alone. Drag back to 0 and press play to watch it form.

    ### Does the motif sit at the summit?
    """)


@app.cell
def _(mo):
    motif_offset = mo.ui.slider(0, 25, value=12, label="Minimum log2-odds score", show_value=True)
    motif_offset
    return (motif_offset,)


@app.cell(hide_code=True)
def _(C, bg_freq, encode, genome, motif_offset, np, peaks, plt, pwm, windows):
    _W = len(pwm); _lo = np.log2(pwm / bg_freq)
    def _scan(X): return _lo[np.arange(_W), windows(X, _W)].sum(2)
    _pk = peaks.head(3000); _X = np.array([encode(genome[r.chrom][r.summit - 250:r.summit + 250]) for r in _pk.itertuples()]); _keep = (_X < 4).all(1); _s = _scan(_X[_keep]); _np = _s.shape[1] // 2; _bp = _s.argmax(1) % _np + _W / 2 - 250; _bs = _s.max(1); _rng = np.random.default_rng(0)
    _Rn = np.array([encode(genome["chr20"][p:p + 500]) for p in _rng.integers(1_000_000, 60_000_000, 3000)]); _rs = _scan(_Rn[(_Rn < 4).all(1)]).max(1); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4)); _hit = _bs >= motif_offset.value; _ax[0].hist(_bp[_hit], bins=50, range=(-250, 250), color=C["green"]); _ax[0].set(xlabel="Best motif, distance from summit (bp)", ylabel="Peaks", title=f"{_hit.mean():.0%} of peaks have a motif, {(_rs >= motif_offset.value).mean():.0%} of random regions")
    _g = np.array_split(np.arange(len(_hit)), 10); _ax[1].plot(range(1, 11), [_hit[i].mean() * 100 for i in _g], "o-", color=C["blue"]); _ax[1].axhline((_rs >= motif_offset.value).mean() * 100, color=C["grey"], ls="--", label="Random regions"); _ax[1].set(xlabel="Peak strength decile (1 = strongest)", ylabel="Peaks with motif (%)", ylim=(0, 105), title="Weak peaks have fewer motifs", xticks=range(1, 11)); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is strong independent evidence that the antibody worked. The motif was not used to call peaks, yet it lands within tens of bases of the summits. Weak peaks without a motif may be indirect binding or noise.

    ### Score a sequence yourself

    Edit the matrix: a probability per base and position. The score of a sequence is the sum of $\log_2(P_w(b)/0.25)$.
    """)


@app.cell
def _(mo):
    my_pwm = mo.ui.matrix([[0.05, 0.05, 0.85, 0.05], [0.7, 0.1, 0.1, 0.1], [0.05, 0.05, 0.05, 0.85], [0.7, 0.1, 0.1, 0.1]], min_value=0.01, max_value=1, step=0.05, precision=2, row_labels=["1", "2", "3", "4"], column_labels=list("ACGT"), label="Probabilities (rescaled so rows sum to 1)")
    my_seq = mo.ui.text("CCAGATAAGCTTATCGG", label="Sequence")
    mo.hstack([my_pwm, my_seq], justify="start", gap=3)
    return my_pwm, my_seq


@app.cell(hide_code=True)
def _(C, draw_logo, encode, mo, my_pwm, my_seq, np, plt):
    _P = np.array(my_pwm.value, float); _P /= _P.sum(1, keepdims=True); _q = "".join(b for b in my_seq.value.upper() if b in "ACGT"); mo.stop(len(_q) < 4, mo.callout("Enter at least four bases (A, C, G, T).", kind="warn"))
    _x = encode(_q); _f = [np.log2(_P[range(4), _x[i:i + 4]] / 0.25).sum() for i in range(len(_x) - 3)]; _r = [np.log2(_P[range(4), 3 - _x[i:i + 4][::-1]] / 0.25).sum() for i in range(len(_x) - 3)]; _fig, _ax = plt.subplots(1, 2, figsize=(10, 2.6), width_ratios=[1, 2.6]); draw_logo(_ax[0], _P); _ax[0].set(xticks=range(4), xticklabels=range(1, 5)); _ax[1].bar(np.arange(len(_f)) - 0.2, _f, 0.38, color=C["blue"], label="+ strand"); _ax[1].bar(np.arange(len(_r)) + 0.2, _r, 0.38, color=C["orange"], label="- strand"); _ax[1].axhline(0, color="k", lw=0.8); _ax[1].set_xticks(range(len(_q)), list(_q)); _ax[1].set(ylabel="log2 odds"); _ax[1].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Do replicates agree? The idea of IDR

    One peak list depends on an arbitrary cut-off. A second replicate offers a better question: *which peaks does the other replicate confirm?* Split the real CTCF reads into two halves (**pseudo-replicates**), rank all candidate sites in each, and compare. True sites rank high in both. Noise ranks high in one by accident.

    The **irreproducible discovery rate** turns ranks into normal scores and fits a mixture of two bivariate normals: *noise* with no correlation, and *signal* shifted up with correlation $\rho$. For each peak it returns the probability of belonging to the noise. The transformation from ranks to scores is refined in every round, together with the mixture.
    """)


@app.cell
def _(BIN, chip, frag, np, pd, stats, track):
    _rng = np.random.default_rng(0); _half = {h: {} for h in (0, 1)}
    for _k, _v in chip.items(): _u = _rng.random(len(_v)) < 0.5; _half[0][_k], _half[1][_k] = _v[_u], _v[~_u]
    def count_at(tags, sites, w=100):
        """Reads whose fragment centre lies within w of each site."""
        out = np.zeros(len(sites), int)
        for c in track:
            x = np.sort(np.r_[tags[(c, "+")] + frag // 2, tags[(c, "-")] - frag // 2]); m = (sites.chrom == c).to_numpy(); s = sites.summit.to_numpy()[m]; out[m] = np.searchsorted(x, s + w) - np.searchsorted(x, s - w)
        return out
    _cand = []                                                     # a relaxed list: strong peaks and plenty of noise
    for _c in track:
        _t = track[_c]; _h = np.flatnonzero((_t >= 4) & (_t == np.maximum.reduce([np.roll(_t, k) for k in range(-10, 11)]))); _h = _h[np.r_[True, np.diff(_h) > 10]]; _cand.append(pd.DataFrame({"chrom": _c, "summit": _h * BIN + BIN // 2}))
    idr_sites = pd.concat(_cand, ignore_index=True); idr_sites["rep1"], idr_sites["rep2"] = count_at(_half[0], idr_sites), count_at(_half[1], idr_sites)

    def fit_idr(a, b, iters=300):
        """Copula mixture (Li et al. 2011). Only ranks are used, so the scale of the scores does not matter."""
        rng = np.random.default_rng(0); u = [(stats.rankdata(x + rng.random(len(x)) * 1e-3) - 0.5) / len(x) for x in (a, b)]
        pi, mu, sd, rho = 0.5, 2.0, 1.0, 0.8; grid = np.linspace(-8, 20, 4000)
        for _ in range(iters):
            cdf = pi * stats.norm.cdf(grid, mu, sd) + (1 - pi) * stats.norm.cdf(grid)                                          # current shape of the scores ...
            z = np.stack([np.interp(x, cdf, grid) for x in u], 1)                                                          # ... turns ranks into pseudo-values
            s = pi * stats.multivariate_normal([mu, mu], sd**2 * np.array([[1, rho], [rho, 1]])).pdf(z); n = (1 - pi) * stats.multivariate_normal([0, 0], np.eye(2)).pdf(z); r = s / (s + n + 1e-300)
            pi = np.clip(r.mean(), 0.01, 0.99); mu = max((r @ z.mean(1)) / r.sum(), 0.1); d = z - mu; sd = np.clip(np.sqrt((r @ (d**2).mean(1)) / r.sum()), 0.2, 5); rho = np.clip((r @ (d[:, 0] * d[:, 1])) / r.sum() / sd**2, 0, 0.99)
        return 1 - r, rho, pi

    idr_sites["local idr"], idr_rho, idr_pi = fit_idr(idr_sites.rep1.to_numpy(), idr_sites.rep2.to_numpy())
    _o = idr_sites["local idr"].sort_values(); idr_sites.loc[_o.index, "IDR"] = np.cumsum(_o) / np.arange(1, len(_o) + 1)      # average noise probability among all better peaks
    return count_at, idr_sites


@app.cell
def _(mo):
    idr_cut = mo.ui.slider(0.01, 0.5, step=0.01, value=0.05, label="IDR cut-off", show_value=True)
    idr_cut
    return (idr_cut,)


@app.cell(hide_code=True)
def _(C, idr_cut, idr_sites, np, plt):
    _k = (idr_sites.IDR <= idr_cut.value).to_numpy(); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _j = np.random.default_rng(0).uniform(-0.3, 0.3, (2, len(idr_sites))); _ax[0].scatter(idr_sites.rep1 + 1 + _j[0], idr_sites.rep2 + 1 + _j[1], s=5, c=np.where(_k, C["blue"], C["light"]), rasterized=True); _ax[0].set(xscale="log", yscale="log", xlabel="Reads in half 1 (+1)", ylabel="Reads in half 2 (+1)", title=f"{_k.sum():,} of {len(_k):,} candidates pass (blue)")
    _r1, _r2 = [np.argsort(-idr_sites[c].to_numpy(), kind="stable") for c in ("rep1", "rep2")]; _t = np.unique(np.linspace(50, len(_r1), 60).astype(int)); _ax[1].plot(_t, [len(np.intersect1d(_r1[:n], _r2[:n])) / n * 100 for n in _t], color=C["purple"], label="Observed"); _ax[1].plot(_t, _t / len(_r1) * 100, "k--", lw=0.8, label="If the ranks were random"); _ax[1].axvline(_k.sum(), color=C["blue"], ls=":", label="Passing IDR"); _ax[1].set(xlabel="Top n peaks of each half", ylabel="Shared (%)", ylim=(0, 103), title="Agreement at the top"); _ax[1].legend(fontsize=8, loc="lower right"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pseudo-replicates come from one library, so they share its flaws and agree too well. They test depth, not biology. The real test needs independent experiments.

    ## 7. Differential binding, and the global-loss trap

    Count reads per peak in every sample and test each peak, as for genes in notebook 17. (Real tools fit a negative binomial. Here a quick moderated t-test on log counts is enough.) The hard part is the **normalisation**. We take the strongest real CTCF peaks (up to 1,000) as the starting point and *simulate* three control and three treated samples. The treatment removes a chosen share of binding everywhere, and on top of that 10% of the peaks gain or lose four-fold.
    """)


@app.cell
def _(mo):
    dbu = mo.ui.dictionary({"loss": mo.ui.slider(0, 90, step=5, value=60, label="Global loss of binding (%)", show_value=True), "norm": mo.ui.radio(["Reads in peaks", "Background bins", "Spike-in"], value="Reads in peaks", label="Normalise by", inline=True)})
    mo.hstack([dbu["loss"], dbu["norm"]], justify="start", gap=3)
    return (dbu,)


@app.cell
def _(chip, count_at, dbu, np, peaks, stats, ui):
    _rng = np.random.default_rng(3); _m = min(1000, len(peaks)); _base = np.maximum(count_at(chip, peaks.head(_m)), 5).astype(float); db_truth = np.where(_rng.random(_m) < 0.1, _rng.choice([-2.0, 2.0], _m), 0.0)
    _shift = np.log2(1 - dbu["loss"].value / 100); _bg = 3 * _base.sum()                          # background reads: most of a ChIP library
    _cols = []; _spike = []; _bgc = []
    for _s in range(6):
        _t = _s >= 3; _mu = _base * 2.0 ** ((db_truth + _shift) * _t); _sp = 0.05 * (_base.sum() + _bg); _dep = _rng.uniform(0.8, 1.25) * (_base.sum() + _bg) / (_mu.sum() + _bg + _sp)      # every library is sequenced to about the same total
        _cols.append(_rng.negative_binomial(20, 20 / (20 + _mu * _dep))); _bgc.append(_rng.poisson(_bg * _dep)); _spike.append(_rng.poisson(_sp * _dep))
    _K = np.array(_cols).T; _sf = {"Reads in peaks": _K.sum(0), "Background bins": np.array(_bgc), "Spike-in": np.array(_spike)}[dbu["norm"].value].astype(float); _sf /= np.exp(np.log(_sf).mean()); _L = np.log2(_K / _sf + 0.5)
    db_lfc = _L[:, 3:].mean(1) - _L[:, :3].mean(1); _v = (_L[:, :3].var(1, ddof=1) + _L[:, 3:].var(1, ddof=1)) / 2; _vm = (4 * np.median(_v) + 4 * _v) / 8; db_q = ui.bh(2 * stats.t.sf(np.abs(db_lfc) / np.sqrt(_vm * 2 / 3), 8)); db_mean = _L.mean(1)
    return db_lfc, db_mean, db_q


@app.cell(hide_code=True)
def _(C, db_lfc, db_mean, db_q, dbu, np, plt):
    _s = db_q < 0.05; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6), width_ratios=[1.5, 1]); _ax[0].scatter(db_mean[~_s], db_lfc[~_s], s=7, color=C["light"], label="Not significant"); _ax[0].scatter(db_mean[_s], db_lfc[_s], s=8, color=C["orange"], label=f"Significant ({_s.sum()})"); _ax[0].axhline(0, color="k", lw=0.8); _t = np.log2(1 - dbu["loss"].value / 100); _ax[0].axhline(_t, color=C["blue"], ls="--", label="True global change"); _ax[0].set(xlabel="Mean log2 count", ylabel="log2 treated / control", title=dbu["norm"].value); _ax[0].legend(fontsize=8); _ax[1].bar(["Truth", "Estimated"], [_t, np.median(db_lfc)], color=[C["blue"], C["orange"]]); _ax[1].axhline(0, color="k", lw=0.8); _ax[1].set(ylabel="Median log2 change", ylim=(min(-0.5, _t - 0.4), 0.7)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Reads in peaks** assumes that total binding is constant. The loss vanishes, and peaks that barely changed in truth look like strong gains.
    - **Background bins** (large windows outside peaks) work if the background really is unchanged, which is usual for a transcription factor.
    - **Spike-in** chromatin works even when that is in doubt, but adds noise and depends on careful pipetting.

    A **real** comparison between two conditions follows in notebook 24, with ATAC-seq.

    ## 8. Related assays and designs

    - **Broad marks** (H3K27me3, H3K9me3) spread over many kb with low enrichment. Use broad peak calling or domain callers. FRiP and cross-correlation expectations for sharp factors do not apply.
    - **CUT&RUN and CUT&Tag** cut or tag DNA at the antibody instead of shearing everything. Background is so sparse that the Poisson $\lambda$ estimated from it is close to zero, and nearly any pile-up passes. SEACR ranks whole signal blocks instead.
    - **Chromatin states** (ChromHMM) apply the hidden Markov model from notebook 07 to several marks at once.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Peaks appear in both ChIP and input at the same places. These are probably", ["Strong binding sites", "Artefacts such as open chromatin, repeats or copy number gains", "Broad domains", "Sequencing errors"], 1, "Input had no antibody, so a peak there cannot be due to the protein."),
        ui.quiz("You treat cells with an EZH2 inhibitor and H3K27me3 drops 80% everywhere. Without a spike-in, depth-normalised tracks will show", ["An 80% drop", "Little change, or even gains", "No reads", "Wider peaks"], 1, "Both libraries get the same number of reads, so a uniform loss is scaled away."),
        mo.md("## Limits"), ui.limitations("23"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Turn off the local background. How many extra peaks appear, and do they contain the motif?
    2. Call peaks on *input* against ChIP (swap them). Peaks found this way estimate your false discovery rate.
    3. Subsample the ChIP to 50% and 20%. Does the number of peaks saturate?
    4. **Real tools:** MACS3, SEACR, deepTools, MEME-ChIP, HOMER, DiffBind, ChromHMM. `pixi run -e cli chipseq` runs bowtie2 and MACS3 on yeast data.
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
