import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="15 Transcription, translation, turnover",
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
    ui.header("15 · RNA dynamics: transcription, decay and translation", 60, [
        "read polymerase pausing and speed out of PRO-seq profiles",
        "estimate new-RNA fractions with a binomial mixture and turn them into half-lives",
        "map ribosome footprints yourself and see the three-nucleotide rhythm",
        "compute translation efficiency and know what it does not mean",
    ], ["slamseq", "riboseq_reads", "riboseq_rna", "chr20_hg38", "chr20_gtf"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. PRO-seq: where is polymerase, right now?

    PRO-seq lets engaged polymerases add one biotinylated nucleotide, which marks their exact position. Think of traffic: at steady state the same number of polymerases passes every point per minute, so **density = flow / speed**. Polymerase piles up where it is slow or stopped.

    With initiation rate $k_i$, pause release rate $k_r$ and elongation speed $v$: gene body density $=k_i/v$, and the paused site holds $k_i/k_r$ polymerases (on average, while the site is far from full). The **pausing index** is their ratio. It cannot tell more initiation from slower release by itself.
    """)


@app.cell
def _(mo):
    pol = mo.ui.dictionary({"ki": mo.ui.slider(0.1, 2, step=0.1, value=0.5, label="Initiation (per min)", show_value=True), "kr": mo.ui.slider(0.1, 5, step=0.1, value=0.5, label="Pause release (per min)", show_value=True), "v": mo.ui.slider(0.5, 5, step=0.25, value=2, label="Elongation (kb/min)", show_value=True), "depth": mo.ui.slider(10, 500, step=10, value=150, label="Depth (cells sampled)", show_value=True)})
    mo.hstack([mo.vstack([pol["ki"], pol["kr"]]), mo.vstack([pol["v"], pol["depth"]])], justify="start", gap=3)
    return (pol,)


@app.cell(hide_code=True)
def _(C, np, plt, pol):
    _rng = np.random.default_rng(0); _L = 5000; _v = pol.value; _occ = _v["ki"] / (_v["ki"] + _v["kr"]); _flow = _occ * _v["kr"]; _den = np.full(_L, _flow / (_v["v"] * 1000)); _p = np.exp(-0.5 * ((np.arange(_L) - 45) / 8) ** 2); _den += _occ * _p / _p.sum(); _y = _rng.poisson(_den * _v["depth"]); _bn = _y.reshape(-1, 25).sum(1)
    _pi = (_y[:100].sum() / 100) / max(_y[500:].mean(), 1e-9); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.3), width_ratios=[2, 1]); _ax[0].bar(np.arange(len(_bn)) * 25 / 1000, _bn, width=0.025, color=C["blue"]); _ax[0].set(xlabel="Distance from start site (kb)", ylabel="Polymerases per 25 bp", title=f"Pausing index {_pi:.0f}; productive flow {_flow:.2f} per min"); _k = np.linspace(0.05, 5, 100); _ax[1].plot(_k, _v["ki"] * _k / (_v["ki"] + _k), color=C["green"]); _ax[1].plot(_v["kr"], _flow, "o", color=C["orange"]); _ax[1].set(xlabel="Pause release rate (per min)", ylabel="RNA output (per min)", title="Release limits output, then saturates"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **CAGE** marks the other end of the story: capped 5' ends. Promoters come in two shapes, sharp (TATA) and broad (CpG island). A simple summary is the width that holds 80% of the tags.

    ## 2. SLAM-seq: which RNA is new?

    Cells receive 4sU for time $t$. New RNA contains 4sU at some uridines, and chemistry makes those read as C. A read with $n$ uridines shows $k$ T>C changes. It is either old (changes are errors, rate $p_0\approx0.1\%$) or new (rate $p_1\approx2-10\%$):

    $$P(k\mid n)=(1-\pi)\,\text{Binom}(k;n,p_0)+\pi\,\text{Binom}(k;n,p_1)$$

    $\pi$ is the **new-to-total ratio** (NTR). Counting reads with at least one conversion underestimates it badly, because many new reads show none.
    """)


@app.cell
def _(mo):
    slam = mo.ui.dictionary({"pi": mo.ui.slider(0.02, 0.98, step=0.02, value=0.4, label="True new fraction π", show_value=True), "p1": mo.ui.slider(0.01, 0.15, step=0.005, value=0.05, label="Conversion rate in new RNA p₁", show_value=True), "n": mo.ui.slider(5, 60, value=20, label="Uridines per read", show_value=True), "reads": mo.ui.slider(20, 3000, step=20, value=300, label="Reads", show_value=True)})
    mo.hstack([mo.vstack([slam["pi"], slam["p1"]]), mo.vstack([slam["n"], slam["reads"]])], justify="start", gap=3)
    return (slam,)


@app.cell
def _(np, slam, stats):
    _rng = np.random.default_rng(2); _v = slam.value; _new = _rng.random(_v["reads"]) < _v["pi"]; _nT = np.maximum(_rng.poisson(_v["n"], _v["reads"]), 1)
    slam_k = _rng.binomial(_nT, np.where(_new, _v["p1"], 0.001))
    _grid = np.linspace(0, 1, 401)
    _a, _b = stats.binom.pmf(slam_k, _nT, 0.001), stats.binom.pmf(slam_k, _nT, _v["p1"])
    _ll = np.log((1 - _grid[:, None]) * _a + _grid[:, None] * _b + 1e-300).sum(1)
    slam_post = np.exp(_ll - _ll.max()); slam_post /= slam_post.sum(); slam_grid = _grid
    ntr_hat = float((_grid * slam_post).sum()); naive_ntr = float((slam_k > 0).mean())
    return naive_ntr, ntr_hat, slam_grid, slam_k, slam_post


@app.cell(hide_code=True)
def _(C, naive_ntr, np, ntr_hat, plt, slam, slam_grid, slam_k, slam_post):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.3)); _h = np.bincount(slam_k, minlength=7)[:7]; _ax[0].bar(range(7), _h, color=C["light"]); _ax[0].set(xlabel="T>C conversions in a read", ylabel="Reads", title=f"{(slam_k == 0).mean():.0%} of reads show no conversion"); _ax[1].plot(slam_grid, slam_post / slam_post.max(), color=C["blue"], label=f"Mixture model: {ntr_hat:.2f}"); _ax[1].axvline(naive_ntr, color=C["orange"], ls="--", label=f"Reads with any T>C: {naive_ntr:.2f}"); _ax[1].axvline(slam["pi"].value, color=C["black"], ls=":", label="Truth"); _ax[1].set(xlabel="New fraction π", ylabel="Posterior (scaled)"); _ax[1].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From new fraction to half-life, with real data

    If synthesis is constant and decay first order, old RNA decays as $e^{-\lambda t}$, so

    $$\pi(t)=1-e^{-\lambda t}\quad\Rightarrow\quad\lambda=\frac{-\ln(1-\pi)}{t},\qquad t_{1/2}=\frac{\ln 2}{\lambda}$$

    The data: about 1,000 genes in mock and SARS-CoV-2 infected human cells labelled for 1 to 4 hours (example data of the grandR package; the new fractions were estimated by GRAND-SLAM). We fit $\lambda$ by least squares over the time course.
    """)


@app.cell
def _(data, mo, np, pd):
    slam_tab = pd.read_csv(data.fetch("slamseq"), sep="\t")
    _times = np.array([1, 2, 2, 3, 4.0]); _lib = ["1h.A", "2h.A", "2h.B", "3h.A", "4h.A"]
    from scipy.optimize import minimize_scalar
    def fit_decay(ntr): return minimize_scalar(lambda l: ((ntr - (1 - np.exp(-np.exp(l) * _times))) ** 2).sum(), bounds=(-6, 3), method="bounded").x
    for _c in ("Mock", "SARS"):
        _m = slam_tab[[f"{_c}.{l} MAP" for l in _lib]].to_numpy(float); slam_tab[f"rate_{_c}"] = [np.exp(fit_decay(r)) for r in _m]; slam_tab[f"half_{_c}"] = np.log(2) / slam_tab[f"rate_{_c}"]
    slam_genes = mo.ui.dropdown(sorted(slam_tab.Symbol.dropna().unique()), value="UHMK1", label="Gene", searchable=True)
    slam_genes
    return slam_genes, slam_tab


@app.cell(hide_code=True)
def _(C, np, plt, slam_genes, slam_tab):
    _r = slam_tab[slam_tab.Symbol == slam_genes.value].iloc[0]; _tt = np.array([1, 2, 2, 3, 4.0]); _ls = ["1h.A", "2h.A", "2h.B", "3h.A", "4h.A"]; _x = np.linspace(0, 4.5, 100); _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for _c, _col, _mk in (("Mock", C["blue"], "o"), ("SARS", C["orange"], "s")): _y = np.array([_r[f"{_c}.{l} MAP"] for l in _ls], float); _e = np.array([[_r[f"{_c}.{l} MAP"] - _r[f"{_c}.{l} 0.05 quantile"], _r[f"{_c}.{l} 0.95 quantile"] - _r[f"{_c}.{l} MAP"]] for l in _ls], float).T; _ax[0].errorbar(_tt, _y, yerr=np.maximum(_e, 0), fmt=_mk, color=_col, capsize=3, label=f"{_c}: half-life {_r[f'half_{_c}']:.1f} h"); _ax[0].plot(_x, 1 - np.exp(-_r[f"rate_{_c}"] * _x), color=_col)
    _ax[0].set(xlabel="Labelling time (h)", ylabel="New fraction (90% interval)", ylim=(0, 1.05), title=_r.Symbol); _ax[0].legend(fontsize=8, loc="lower right"); _b = np.logspace(-1, 1.7, 45)
    for _c, _col, _ls2 in (("Mock", C["blue"], "-"), ("SARS", C["orange"], "--")): _ax[1].hist(slam_tab[f"half_{_c}"], bins=_b, histtype="step", lw=2, color=_col, ls=_ls2, label=f"{_c}: median {slam_tab[f'half_{_c}'].median():.1f} h")
    _ax[1].set(xscale="log", xlabel="Half-life (h)", ylabel="Genes"); _ax[1].legend(fontsize=8, loc="upper left"); _ax[2].loglog(slam_tab.half_Mock, slam_tab.half_SARS, ".", ms=4, color=C["purple"]); _ax[2].plot([0.1, 50], [0.1, 50], "k", lw=0.8); _ax[2].set(xlabel="Half-life in mock (h)", ylabel="Half-life in infected (h)", xlim=(0.1, 50), ylim=(0.1, 50)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Most genes fall below the diagonal: in infected cells their RNA turns over faster. SARS-CoV-2 is known to speed up host mRNA decay through its NSP1 protein. But the simple formula assumes **steady state**, which an acute infection breaks, so read these as apparent rates.
    Half-lives far longer than the labelling time are also poorly determined: when $\pi$ is small, small errors in $\pi$ become large errors in $t_{1/2}$.

    ## 3. Ribo-seq: mapping footprints yourself

    A ribosome protects about 30 nucleotides from nuclease. We map real footprints (human, chromosome 20 subset) to coding sequences with a simple exact-match index: one 20-mer per read must match, then the whole read may have at most two mismatches.
    """)


@app.cell
def _(data, io, np):
    files = data.fetch_many("riboseq_reads", "riboseq_rna", "chr20_hg38", "chr20_gtf")
    _chr = next(iter(io.read_fasta(files["chr20_hg38"]).values())).upper(); _gtf = io.read_gtf(files["chr20_gtf"])
    tx = {}                                                                 # gene -> (spliced sequence, CDS start, CDS end)
    _ex, _cd = _gtf[_gtf.feature == "exon"], _gtf[_gtf.feature == "CDS"]; _cl = (_cd.end - _cd.start).groupby(_cd.transcript_id).sum()
    _tg = _cd.drop_duplicates("transcript_id").set_index("transcript_id").gene_name; _best = _cl.groupby(_tg.reindex(_cl.index)).idxmax()
    _eg = {k: v for k, v in _ex[_ex.transcript_id.isin(set(_best))].groupby("transcript_id")}; _cg = {k: v for k, v in _cd[_cd.transcript_id.isin(set(_best))].groupby("transcript_id")}
    for _gene, _t in _best.items():
        _e = _eg[_t].drop_duplicates("start").sort_values("start"); _c = _cg[_t]; _p = np.concatenate([np.arange(a, b) for a, b in zip(_e.start, _e.end)]); _s = "".join(_chr[a:b] for a, b in zip(_e.start, _e.end)); _i = np.searchsorted(_p, [_c.start.min(), _c.end.max() - 1])
        if _e.strand.iloc[0] == "-": _s = io.revcomp(_s); _i = (len(_p) - 1 - _i)[::-1]
        if _s[_i[0]:_i[0] + 3] == "ATG" and len(_s) == len(_p): tx[_gene] = (_s, int(_i[0]), int(_i[1]) + 1)
    _seen = {}
    for _g, (_s, _a, _b) in tx.items():
        for _j in range(len(_s) - 19):
            _k = _s[_j:_j + 20]; _seen[_k] = None if _k in _seen else (_g, _j)       # drop 20-mers that are not unique
    f"{len(tx)} coding genes indexed, {len(_seen):,} distinct 20-mers"
    seed_index = _seen
    return files, seed_index, tx


@app.cell
def _(files, io, pd, seed_index, tx):
    def map_reads(path, limit, trim=None, try_reverse=False):
        hits = []; n = 0
        for _, s, _ in io.read_fastq(path, limit):
            n += 1; s = s[:trim] if trim else s
            for q in ((s, io.revcomp(s)) if try_reverse else (s,)):
                for off in (3, max(0, len(q) - 23)):
                    h = seed_index.get(q[off:off + 20])
                    if h:
                        g, p = h[0], h[1] - off; ref = tx[g][0]
                        if p >= 0 and p + len(q) <= len(ref) and sum(a != b for a, b in zip(q, ref[p:p + len(q)])) <= 2: hits.append((g, p, len(q)))
                        break
                else: continue
                break
        return n, pd.DataFrame(hits, columns=["gene", "pos", "len"])

    n_ribo, ribo = map_reads(files["riboseq_reads"], 400_000)
    n_rna, rnaq = map_reads(files["riboseq_rna"], 200_000, trim=50, try_reverse=True)
    for _d in (ribo, rnaq): _d["cds0"] = _d.gene.map(lambda g: tx[g][1]); _d["cds1"] = _d.gene.map(lambda g: tx[g][2]); _d["rel"] = _d.pos - _d.cds0
    f"{len(ribo):,} of {n_ribo:,} footprints and {len(rnaq):,} of {n_rna:,} RNA reads mapped to unique positions"
    return ribo, rnaq


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The three-nucleotide rhythm

    Ribosomes step one codon at a time, so footprint starts prefer one of three frames. RNA-seq reads do not. Choose the footprint length. The **offset** from the read's 5' end to the ribosome's P site is found from the pile-up at start codons.
    """)


@app.cell
def _(mo, ribo):
    flen = mo.ui.slider(24, 36, value=int(ribo.len.mode()[0]) if len(ribo) else 29, label="Footprint length (nt)", show_value=True)
    flen
    return (flen,)


@app.cell(hide_code=True)
def _(C, flen, np, plt, ribo, rnaq):
    _r = ribo[ribo.len == flen.value]; _fig, _ax = plt.subplots(2, 2, figsize=(10.5, 6)); _h = ribo.len.value_counts().sort_index(); _ax[0, 0].bar(_h.index, _h.values, color=[C["orange"] if i == flen.value else C["light"] for i in _h.index]); _ax[0, 0].set(xlabel="Footprint length (nt)", ylabel="Mapped reads", title="Protected fragments have a narrow size range", xlim=(15, 45))
    _x = np.arange(-30, 61); _c = np.array([(_r.rel == i).sum() for i in _x]); _ax[0, 1].bar(_x, _c, color=[[C["blue"], C["orange"], C["green"]][i % 3] for i in _x]); _pk = _x[_c[:31].argmax()]; _ax[0, 1].set(xlabel="Read start relative to the start codon (nt)", ylabel="Reads", title=f"Start-codon pile-up at {_pk}: P-site offset {-_pk} nt")
    _in = lambda d: d[(d.rel > 15) & (d.pos < d.cds1 - 45)]; _f1 = np.bincount(_in(_r).rel % 3, minlength=3); _f2 = np.bincount(_in(rnaq).rel % 3, minlength=3); _f1, _f2 = _f1 / max(_f1.sum(), 1), _f2 / max(_f2.sum(), 1); _ax[1, 0].bar(np.arange(3) - 0.2, _f1, 0.38, color=C["purple"], label="Ribo-seq"); _ax[1, 0].bar(np.arange(3) + 0.2, _f2, 0.38, color=C["grey"], label="RNA-seq"); _ax[1, 0].axhline(1 / 3, color="k", lw=0.8, ls="--"); _ax[1, 0].set(xticks=[0, 1, 2], xlabel="Reading frame of the read start", ylabel="Fraction in coding regions", title="Frame preference", ylim=(0, 0.85)); _ax[1, 0].legend()
    _sig = np.bincount(_in(_r).rel[_in(_r).rel < 600], minlength=600)[15:].astype(float); _pw = np.abs(np.fft.rfft(_sig - _sig.mean())) ** 2; _fr = np.fft.rfftfreq(len(_sig)); _ok = _fr > 0.1; _ax[1, 1].plot(1 / _fr[_ok], _pw[_ok] / _pw[_ok].max(), color=C["purple"]); _ax[1, 1].set(xlabel="Period (nt)", ylabel="Power (scaled)", title="Fourier spectrum: a spike at 3", xlim=(2, 8)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The spike at exactly 3 nt is the best evidence that these are translating ribosomes and not leftover RNA fragments. Tools such as RibORF and RiboCode use this rhythm to find new open reading frames.

    ### Translation efficiency

    $$TE_g=\frac{\text{footprints in the coding region}_g/\text{all footprints}}{\text{RNA-seq reads in the coding region}_g/\text{all RNA reads}}$$

    Gene length cancels, because both libraries cover the same region. We draw a 95% interval from counting noise alone: $\operatorname{SE}(\ln TE)\approx\sqrt{1/n_{ribo}+1/n_{rna}}$.
    """)


@app.cell
def _(np, pd, ribo, rnaq):
    _cr = ribo[(ribo.rel >= -12) & (ribo.pos < ribo.cds1)].gene.value_counts(); _cn = rnaq[(rnaq.rel >= 0) & (rnaq.pos < rnaq.cds1)].gene.value_counts()
    te = pd.DataFrame({"ribo": _cr, "rna": _cn}).dropna(); te = te[(te.ribo >= 10) & (te.rna >= 10)]
    te["log2TE"] = np.log2((te.ribo / te.ribo.sum()) / (te.rna / te.rna.sum())); te["se"] = np.sqrt(1 / te.ribo + 1 / te.rna) / np.log(2); te = te.sort_values("log2TE")
    return (te,)


@app.cell(hide_code=True)
def _(C, np, plt, te):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _ax[0].loglog(te.rna, te.ribo, ".", color=C["blue"]); _z = np.array([te.rna.min(), te.rna.max()]); _ax[0].plot(_z, _z * te.ribo.sum() / te.rna.sum(), "k--", lw=1, label="Average TE")
    for _g in list(te.index[:1]) + list(te.index[-2:]): _ax[0].annotate(_g, (te.rna[_g], te.ribo[_g]), fontsize=8, style="italic", xytext=(4, 2), textcoords="offset points")
    _ax[0].set(xlabel="RNA-seq reads in coding region", ylabel="Footprints", title=f"{len(te)} genes"); _ax[0].legend(); _ax[1].errorbar(np.arange(len(te)), te.log2TE, yerr=1.96 * te.se, fmt=".", color=C["purple"], ecolor=C["light"], ms=4); _ax[1].axhline(0, color="k", lw=0.8); _ax[1].set(xlabel="Genes, sorted", ylabel="log2 translation efficiency (95% interval)"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What TE is not.** It is ribosome *occupancy* per mRNA. Twice the initiation doubles TE and doubles protein output. But ribosomes that move at half the speed **also** double TE, with no extra protein. It is the same density = flow / speed argument as in section 1.
    Each point here is one library per assay, so differences between conditions would need replicates and an interaction model (as for m6A in notebook 14).
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("After a drug, PRO-seq gene-body signal falls but the promoter peak grows. The most likely step affected is", ["Initiation", "Pause release", "Termination", "Splicing"], 1, "Polymerase still arrives but does not leave the pause site. CDK9 inhibitors do this."),
        ui.quiz("NTR is 0.5 after 2 h of labelling at steady state. What is the half-life?", ["1 h", "2 h", "4 h", "It cannot be determined"], 1, "Half of the RNA has been replaced in 2 h."),
        ui.quiz("In a time course, RNA level rises 2-fold but the decay rate is unchanged. The synthesis rate must have", ["Stayed constant", "Risen, eventually 2-fold", "Fallen", "Risen 4-fold"], 1, "At steady state the level is synthesis / decay."),
        mo.md("## Limits"), ui.limitations("15"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For `slam_tab`, compute the synthesis rate as level × decay rate, using read counts normalised by gene length. Which changes more on infection?
    2. Shift each footprint by its P-site offset and count codons. Which codons have the highest occupancy relative to RNA?
    3. Look for footprints upstream of the start codon in `ribo[ribo.rel < -40]`. Which genes might have upstream ORFs?
    4. **Real tools:** proseq2.0, dREG; GRAND-SLAM with grandR, SLAMDUNK, bakR; riboWaltz, RiboCode, ribotricer; CAGEr.
    """)})])


if __name__ == "__main__":
    app.run()
