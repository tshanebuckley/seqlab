import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="02 Reads, alignment and UMIs")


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
    ui.header("02 · From raw reads to alignments", 60, [
        "read a FASTQ file and turn quality characters into error probabilities",
        "trim adapters and low-quality ends",
        "fill in a Smith-Waterman table and explain how fast aligners avoid it",
        "estimate library complexity from duplicates, and collapse UMIs",
    ], ["yeast_rnaseq_r1", "yeast_rnaseq_r2", "yeast_transcripts", "umi_bam"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What a read looks like

    A FASTQ record has four lines: a name, the bases, a `+`, and one quality character per base. The character encodes a
    **Phred score** $Q$ through its ASCII code, $Q=\text{code}-33$, and the score encodes the chance that the base is wrong:

    $$Q=-10\log_{10}P(\text{error})\quad\Longleftrightarrow\quad P(\text{error})=10^{-Q/10}$$

    So Q20 is 1 error in 100, Q30 is 1 in 1,000.
    """)


@app.cell
def _(data, io):
    files = data.fetch_many("yeast_rnaseq_r1", "yeast_rnaseq_r2", "yeast_transcripts", "umi_bam")
    reads = list(io.read_fastq(files["yeast_rnaseq_r1"]))
    reads2 = list(io.read_fastq(files["yeast_rnaseq_r2"]))
    len(reads), reads[0]
    return files, reads, reads2


@app.cell
def _(mo):
    pick = mo.ui.slider(0, 199, value=3, label="Read number", show_value=True)
    qchar = mo.ui.text("I", max_length=1, label="Decode a quality character")
    mo.hstack([pick, qchar], justify="start", gap=2)
    return pick, qchar


@app.cell(hide_code=True)
def _(C, mo, np, pick, plt, qchar, reads):
    _name, _s, _q = reads[pick.value]
    _Q = np.frombuffer(_q.encode(), np.uint8).astype(float) - 33
    _P = 10 ** (-_Q / 10)
    _fig, _ax = plt.subplots(figsize=(10, 2.8))
    _cols = dict(A=C["green"], C=C["blue"], G=C["gold"], T=C["orange"], N=C["grey"])
    _ax.bar(range(len(_s)), _Q, color=[_cols[b] for b in _s], width=0.9)
    for _b, _c in _cols.items():
        _ax.bar(0, 0, color=_c, label=_b)
    _ax.set(xlabel="Position in read", ylabel="Phred quality Q", ylim=(0, 48), title=f"Expected errors in this read: ΣP = {_P.sum():.2f}")
    _ax.legend(ncols=5, loc="upper center")
    _v = ord(qchar.value) - 33 if qchar.value else 0
    mo.vstack([_fig, mo.md(f"`{qchar.value}` has ASCII code {_v + 33}, so $Q={_v}$ and $P(\\text{{error}})={10 ** (-_v / 10):.2g}$")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Quality control across all reads

    These panels are what FastQC draws. The fourth is worth a pause: this is RNA-seq, and priming with random hexamers
    leaves a base-composition wobble in the first ~12 bases. It is a prep signature, not a sequencing failure.
    """)


@app.cell
def _(np, reads):
    L = max(len(s) for _, s, _ in reads)
    Q = np.full((len(reads), L), np.nan)
    B = np.full((len(reads), L), ord("N"), np.uint8)
    for i, (_, s, q) in enumerate(reads):
        Q[i, :len(q)] = np.frombuffer(q.encode(), np.uint8) - 33.0
        B[i, :len(s)] = np.frombuffer(s.encode(), np.uint8)
    gc = np.isin(B, [ord("G"), ord("C")]).sum(1) / np.array([len(s) for _, s, _ in reads])
    return B, L, Q, gc


@app.cell(hide_code=True)
def _(B, C, L, Q, gc, np, plt, stats):
    _fig, _ax = plt.subplots(2, 2, figsize=(10, 6.2))
    _x = np.arange(1, L + 1)
    _lo, _med, _hi = np.nanpercentile(Q, [10, 50, 90], axis=0)
    _ax[0, 0].fill_between(_x, _lo, _hi, color=C["sky"], alpha=0.4, label="10th to 90th percentile")
    _ax[0, 0].plot(_x, _med, color=C["blue"], label="Median")
    _ax[0, 0].axhline(20, color=C["orange"], ls="--", lw=1, label="Q20")
    _ax[0, 0].set(xlabel="Position", ylabel="Phred Q", title="Quality along the read", ylim=(0, 48)); _ax[0, 0].legend(ncols=3, fontsize=8)
    _ax[0, 1].hist(np.nanmean(Q, 1), bins=40, color=C["blue"]); _ax[0, 1].set(xlabel="Mean Q of a read", ylabel="Reads", title="Quality per read")
    _ax[1, 0].hist(gc, bins=np.linspace(0, 1, 51), color=C["light"], density=True, label="Observed")
    _g = np.linspace(0, 1, 200)
    _ax[1, 0].plot(_g, stats.norm.pdf(_g, gc.mean(), gc.std()), color=C["orange"], label="Normal curve")
    _ax[1, 0].set(xlabel="GC fraction of a read", ylabel="Density", title=f"Mean GC {gc.mean():.0%}. Extra peaks suggest contamination"); _ax[1, 0].legend()
    for _b, _c, _ls in zip("ACGT", [C["green"], C["blue"], C["gold"], C["orange"]], ["-", "--", "-.", ":"]):
        _ax[1, 1].plot(_x, (B == ord(_b)).mean(0), color=_c, ls=_ls, label=_b)
    _ax[1, 1].axvspan(1, 12, color=C["grey"], alpha=0.15)
    _ax[1, 1].set(xlabel="Position", ylabel="Fraction of reads", ylim=(0, 0.6), title="Base composition (shaded: random-primer bias)"); _ax[1, 1].legend(ncols=4)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Put the steps in order

    Drag these RNA-seq steps into a sensible order.
    """)


@app.cell
def _(mo):
    from wigglystuff import SortableList

    RIGHT_ORDER = ["Check raw read quality", "Trim adapters and bad ends", "Align or map to transcripts", "Count reads per gene", "Normalise for depth", "Test for differences"]
    steps_order = mo.ui.anywidget(SortableList(value=[RIGHT_ORDER[i] for i in (3, 0, 5, 2, 4, 1)]))
    steps_order
    return RIGHT_ORDER, steps_order


@app.cell(hide_code=True)
def _(RIGHT_ORDER, mo, steps_order):
    _v = steps_order.value["value"]; _good = sum(a == b for a, b in zip(_v, RIGHT_ORDER))
    mo.callout("All six in order. Notebook 16 picks up at normalisation." if _good == 6 else f"{_good} of 6 are in the right place.", kind="success" if _good == 6 else "neutral")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Trimming

    **Quality trimming** (the BWA rule): walk in from the 3' end and sum $(\text{threshold}-Q_i)$. Cut where this running sum
    peaks. It rises over bad bases and falls over good ones, so one good base inside a bad tail does not stop it.

    **Adapter trimming:** if a fragment is shorter than the read, the sequencer reads into the adapter. Look for the adapter,
    allowing a partial match at the end of the read.
    """)


@app.cell
def _(np):
    def quality_cut(q, threshold):
        """Index at which to cut the 3' end (BWA algorithm)."""
        running = np.cumsum((threshold - q)[::-1])
        best = int(np.argmax(running))
        return len(q) - best - 1 if running[best] > 0 else len(q)

    def adapter_cut(seq, adapter, min_overlap=3, max_error=0.1):
        """First position where the adapter matches, allowing a partial match at the end."""
        for i in range(len(seq) - min_overlap + 1):
            n = min(len(adapter), len(seq) - i)
            if sum(a != b for a, b in zip(seq[i:i + n], adapter)) <= max_error * n:
                return i
        return len(seq)

    return adapter_cut, quality_cut


@app.cell
def _(mo):
    insert_len = mo.ui.slider(20, 80, value=45, label="Fragment length", show_value=True)
    q_drop = mo.ui.slider(0.0, 0.8, step=0.05, value=0.4, label="Quality loss per base", show_value=True)
    thr = mo.ui.slider(2, 35, value=20, label="Quality threshold", show_value=True)
    mo.hstack([insert_len, q_drop, thr], justify="start", gap=2)
    return insert_len, q_drop, thr


@app.cell(hide_code=True)
def _(C, adapter_cut, insert_len, np, plt, q_drop, quality_cut, thr):
    _rng = np.random.default_rng(4)
    _ad = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA"
    _seq = "".join(_rng.choice(list("ACGT"), insert_len.value)) + _ad + "ACGTACGTACGTACGTACGTACGTACGTACGTAC"
    _seq = _seq[:75]
    _q = np.clip(38 - q_drop.value * np.arange(75) + _rng.normal(0, 3, 75), 2, 40).round()
    _ac, _qc = adapter_cut(_seq, _ad), quality_cut(_q, thr.value)
    _run = np.cumsum((thr.value - _q)[::-1])[::-1]
    _fig, (_a1, _a2) = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True)
    _a1.bar(range(75), _q, color=[C["purple"] if insert_len.value <= i < insert_len.value + len(_ad) else C["sky"] for i in range(75)])
    _a1.axhline(thr.value, color=C["grey"], ls="--", lw=1)
    _a1.set(ylabel="Phred Q", title="Purple bases are adapter")
    _a2.plot(range(75), _run, color=C["blue"]); _a2.axhline(0, color=C["grey"], lw=1)
    _a2.set(xlabel="Position", ylabel="Running sum\nfrom the 3' end")
    for _a in (_a1, _a2):
        _a.axvline(_qc - 0.5, color=C["orange"], lw=2, label=f"Quality cut at {_qc}")
        _a.axvline(_ac - 0.5, color=C["green"], lw=2, ls="--", label=f"Adapter cut at {_ac}")
    _a2.legend(loc="lower right")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Alignment: the Smith-Waterman table

    Local alignment asks which stretch of the read best matches which stretch of the reference. Each cell $H_{ij}$ holds the best
    score of any alignment ending at read base $i$ and reference base $j$:

    $$H_{ij}=\max\begin{cases}0 & \text{start fresh}\\ H_{i-1,j-1}+s(a_i,b_j) & \text{match or mismatch}\\ H_{i-1,j}+g & \text{gap in reference}\\ H_{i,j-1}+g & \text{gap in read}\end{cases}$$

    Every cell depends only on three neighbours, so the table fills in one pass. The answer is the path back from the highest
    cell. Edit the sequences and penalties, then press play to watch it fill.
    """)


@app.cell
def _(mo, ui):
    sw = mo.ui.dictionary({
        "read": mo.ui.text("GATTACA", label="Read", max_length=16), "ref": mo.ui.text("CGATTTACAGG", label="Reference", max_length=24),
        "match": mo.ui.slider(1, 5, value=2, label="Match", show_value=True), "mismatch": mo.ui.slider(-5, 0, value=-1, label="Mismatch", show_value=True),
        "gap": mo.ui.slider(-6, -1, value=-2, label="Gap", show_value=True)})
    fill, _fill_view = ui.play("Table filled (%)", 100, value=100, step=4, ms=180)
    mo.vstack([mo.hstack([sw["read"], sw["ref"]], justify="start"), mo.hstack([sw["match"], sw["mismatch"], sw["gap"]], justify="start", gap=2), _fill_view])
    return fill, sw


@app.cell
def _(np):
    def smith_waterman(a, b, match=2, mismatch=-1, gap=-2):
        H = np.zeros((len(a) + 1, len(b) + 1), int)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                diag = H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
                H[i, j] = max(0, diag, H[i - 1, j] + gap, H[i, j - 1] + gap)
        # trace back from the best cell until the score reaches zero
        i, j = np.unravel_index(H.argmax(), H.shape)
        path, top, mid, bot = [(i, j)], "", "", ""
        while i > 0 and j > 0 and H[i, j] > 0:
            s = match if a[i - 1] == b[j - 1] else mismatch
            if H[i, j] == H[i - 1, j - 1] + s:
                i, j = i - 1, j - 1
                top, mid, bot = a[i] + top, ("|" if a[i] == b[j] else ".") + mid, b[j] + bot
            elif H[i, j] == H[i - 1, j] + gap:
                i -= 1
                top, mid, bot = a[i] + top, " " + mid, "-" + bot
            else:
                j -= 1
                top, mid, bot = "-" + top, " " + mid, b[j] + bot
            path.append((i, j))
        return H, path, f"read  {top}\n      {mid}\nref   {bot}"

    return (smith_waterman,)


@app.cell(hide_code=True)
def _(C, fill, mo, np, plt, smith_waterman, sw):
    _a, _b = sw["read"].value.upper(), sw["ref"].value.upper()
    mo.stop(not _a or not _b, mo.callout("Type a read and a reference.", kind="warn"))
    _H, _path, _txt = smith_waterman(_a, _b, sw["match"].value, sw["mismatch"].value, sw["gap"].value)
    _pct = fill.value["value"]; _n = int(_pct / 100 * len(_a) * len(_b))
    _fig, _ax = plt.subplots(figsize=(min(10, 1.5 + 0.5 * len(_b)), 1.2 + 0.42 * len(_a)))
    _show = _H.astype(float)
    for _i in range(1, len(_a) + 1):
        for _j in range(1, len(_b) + 1):
            if (_i - 1) * len(_b) + _j > _n: _show[_i, _j] = np.nan
    _ax.imshow(_show, cmap="Blues", vmin=0, vmax=max(1, _H.max() * 1.6), aspect="auto")
    for (_i, _j), _v in np.ndenumerate(_show):
        if np.isfinite(_v): _ax.text(_j, _i, int(_v), ha="center", va="center", fontsize=9)
    if _pct == 100:
        _p = np.array(_path); _ax.plot(_p[:, 1], _p[:, 0], "-", color=C["orange"], lw=9, alpha=0.35)
    _ax.set_xticks(range(len(_b) + 1), ["-"] + list(_b)); _ax.set_yticks(range(len(_a) + 1), ["-"] + list(_a))
    _ax.xaxis.tick_top(); _ax.tick_params(length=0)
    for _s in _ax.spines.values(): _s.set_visible(False)
    mo.hstack([_fig, mo.md(f"**Score {_H.max()}**\n```\n{_txt}\n```")], justify="start", gap=2, align="center") if _pct == 100 else _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why nobody runs this on a whole genome

    The table has (read length) × (genome length) cells. For 100 bases against 3 billion that is $3\times10^{11}$ cells *per read*.
    Real aligners use **seed and extend**: look up short exact matches in an index (a hash table, or the FM-index in BWA and Bowtie2),
    then run dynamic programming only near the seeds.

    How long must a seed be? A random $k$-mer occurs by chance about $G/4^k$ times in a genome of size $G$.
    """)


@app.cell
def _(mo):
    k_seed = mo.ui.slider(8, 31, value=15, label="Seed length k", show_value=True)
    error = mo.ui.slider(0.0, 0.15, step=0.005, value=0.01, label="Sequencing error rate", show_value=True)
    mo.hstack([k_seed, error], justify="start", gap=2)
    return error, k_seed


@app.cell(hide_code=True)
def _(C, error, k_seed, np, plt):
    _k = np.arange(8, 32)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for _g, _n, _c, _ls in [(1.2e7, "Yeast", C["green"], "--"), (3.1e9, "Human", C["blue"], "-")]:
        _a1.semilogy(_k, 2 * _g / 4.0**_k, color=_c, ls=_ls, label=_n)
    _a1.axhline(1, color=C["grey"], lw=1); _a1.axvline(k_seed.value, color=C["orange"], ls=":")
    _a1.set(xlabel="Seed length k", ylabel="Chance hits per seed (both strands)", title="Long seeds are specific"); _a1.legend()
    _a2.plot(_k, (1 - error.value) ** _k, color=C["purple"]); _a2.axvline(k_seed.value, color=C["orange"], ls=":")
    _a2.set(xlabel="Seed length k", ylabel="P(seed has no error)", ylim=(0, 1.02), title=f"Short seeds survive errors: {(1 - error.value) ** k_seed.value:.0%} at k = {k_seed.value}")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Align real reads with a k-mer index

    This is the idea behind kallisto and Salmon: skip the base-level alignment, and just ask which transcripts share a read's $k$-mers.
    We index the chromosome I transcripts of yeast, then map both mates of every pair. Transcripts compatible with *all* informative
    $k$-mers form the read's **equivalence class**.
    """)


@app.cell
def _(files, io, reads, reads2):
    K = 25
    transcripts = io.read_fasta(files["yeast_transcripts"])
    index = {}
    for _t, _s in transcripts.items():
        for _i in range(len(_s) - K + 1):
            index.setdefault(_s[_i:_i + K], set()).add(_t)

    def compatible(seq, step=5):
        """Intersect the transcript sets of the read's k-mers; also try the reverse strand."""
        best = (0, None, "+")
        for strand, s in (("+", seq), ("-", io.revcomp(seq))):
            hits = [index[s[i:i + K]] for i in range(0, len(s) - K + 1, step) if s[i:i + K] in index]
            if len(hits) > best[0]:
                best = (len(hits), frozenset(set.intersection(*hits)), strand)
        return best

    classes, strands = {}, {"+": 0, "-": 0}
    for (_, _s1, _), (_, _s2, _) in zip(reads, reads2):
        _n1, _t1, _st1 = compatible(_s1)
        _n2, _t2, _st2 = compatible(_s2)
        _t = _t1 & _t2 if _t1 and _t2 else (_t1 or _t2)
        if _t:
            classes[_t] = classes.get(_t, 0) + 1
            if _n1: strands[_st1] += 1
    mapped = sum(classes.values())
    return classes, index, mapped, strands


@app.cell(hide_code=True)
def _(classes, index, mapped, mo, pd, reads, strands):
    _uniq = pd.Series({next(iter(t)): n for t, n in classes.items() if len(t) == 1}).sort_values(ascending=False)
    mo.vstack([
        mo.hstack([mo.stat(f"{len(index):,}", label="k-mers indexed"),
                   mo.stat(f"{mapped / len(reads):.1%}", label="Pairs mapped", caption="to chr I transcripts only"),
                   mo.stat(f"{sum(n for t, n in classes.items() if len(t) > 1) / mapped:.1%}", label="Ambiguous pairs", caption="shared by several transcripts"),
                   mo.stat(f"{strands['-'] / sum(strands.values()):.0%}", label="Read 1 antisense", caption="near 100% = dUTP stranded prep")], justify="start", gap=1),
        mo.ui.table(_uniq.head(200).rename_axis("transcript").reset_index(name="unique pairs"), selection=None, page_size=6)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The antisense percentage tells you the **library type**. In a dUTP (reverse-stranded) library read 1 is the reverse complement of
    the RNA, so nearly all read 1s map antisense. Unstranded libraries give about 50%. Notebook 15 shows what happens if you tell the counting tool the wrong one.

    ## 6. Duplicates and library complexity

    PCR copies molecules. If the library holds $C$ distinct molecules and you sequence $N$ reads, each molecule is missed with
    probability $e^{-N/C}$, so the number of distinct molecules you see is

    $$U=C\left(1-e^{-N/C}\right)$$

    Measure $N$ and $U$, solve for $C$, and you can predict what more sequencing would bring. This is what Picard's EstimateLibraryComplexity does.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("How many distinct molecules will you see?", [
        (r"P(\text{one read misses molecule }m)=1-\frac1C", "Each read picks one of C molecules at random."),
        (r"P(\text{all }N\text{ reads miss }m)=\left(1-\frac1C\right)^N", "The reads are independent."),
        (r"\left(1-\frac1C\right)^N\approx e^{-N/C}", "Valid for a large library."),
        (r"U=C\left(1-e^{-N/C}\right)", "Add up over all C molecules: expected number seen at least once."),
        (r"N\ll C\Rightarrow U\approx N,\qquad N\gg C\Rightarrow U\to C", "Early on every read is new. Later you only see copies."),
    ])


@app.cell
def _(mo):
    n_seq = mo.ui.slider(1, 100, value=30, label="Reads sequenced (M)", show_value=True)
    dup = mo.ui.slider(0.02, 0.9, step=0.02, value=0.3, label="Duplicate fraction seen", show_value=True)
    mo.hstack([n_seq, dup], justify="start", gap=2)
    return dup, n_seq


@app.cell
def _(dup, n_seq, np):
    from scipy.optimize import brentq

    _N, _U = n_seq.value, n_seq.value * (1 - dup.value)
    C_hat = brentq(lambda c: c * (1 - np.exp(-_N / c)) - _U, _U, 1e6)   # solve U = C(1 - e^{-N/C})
    return (C_hat,)


@app.cell(hide_code=True)
def _(C, C_hat, dup, n_seq, np, plt):
    _x = np.linspace(0, 200, 300)
    _fig, _ax = plt.subplots()
    _ax.plot(_x, C_hat * (1 - np.exp(-_x / C_hat)), color=C["blue"], label="Distinct molecules")
    _ax.plot(_x, _x, "--", color=C["grey"], lw=1, label="No duplicates")
    _ax.axhline(C_hat, color=C["green"], ls=":", label=f"Library size C = {C_hat:.0f} M")
    _ax.plot(n_seq.value, n_seq.value * (1 - dup.value), "o", color=C["orange"], ms=9, label="You are here")
    _two = C_hat * (1 - np.exp(-2 * n_seq.value / C_hat))
    _ax.set(xlabel="Reads sequenced (millions)", ylabel="Distinct molecules (millions)", ylim=(0, min(200, C_hat * 1.3)),
            title=f"Doubling the reads gives {_two / (n_seq.value * (1 - dup.value)) - 1:+.0%} distinct molecules")
    _ax.legend(loc="lower right"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. UMIs: telling copies from coincidences

    In RNA-seq, two reads can share a position because the gene is highly expressed, not because of PCR. **Unique molecular
    identifiers** (random tags added before PCR) settle it: same position *and* same UMI means a copy.

    But UMIs contain sequencing errors, which would look like extra molecules. The *directional* method of UMI-tools links UMI $a$ to $b$ if
    they differ by one base and $n_a\ge 2n_b-1$: a rare UMI next to an abundant one is probably an error. Below, real chr19 reads
    with 5-base UMIs.
    """)


@app.cell
def _(files, io):
    from collections import Counter, defaultdict

    groups = defaultdict(Counter)            # (strand, 5' end) -> UMI counts
    for _r in io.read_bam(files["umi_bam"]):
        _pos = _r.end if _r.is_reverse else _r.pos
        groups[(_r.is_reverse, _pos)][_r.name.rsplit("_", 1)[1]] += 1

    def directional(counts):
        """Return clusters of UMIs; each cluster is one original molecule."""
        umis = [u for u, _ in counts.most_common()]
        seen, clusters = set(), []
        for u in umis:
            if u in seen: continue
            cluster, stack = [], [u]
            seen.add(u)
            while stack:
                a = stack.pop(); cluster.append(a)
                for b in umis:
                    if b not in seen and sum(x != y for x, y in zip(a, b)) == 1 and counts[a] >= 2 * counts[b] - 1:
                        seen.add(b); stack.append(b)
            clusters.append(cluster)
        return clusters

    n_reads = sum(sum(c.values()) for c in groups.values())
    n_pos = len(groups)
    n_umi = sum(len(c) for c in groups.values())
    n_dir = sum(len(directional(c)) for c in groups.values())
    return directional, groups, n_dir, n_pos, n_reads, n_umi


@app.cell
def _(groups, mo):
    _busy = sorted(groups, key=lambda g: -sum(groups[g].values()))[:12]
    locus = mo.ui.dropdown({f"chr19:{p:,} ({'-' if rev else '+'}), {sum(groups[(rev, p)].values())} reads": (rev, p) for rev, p in _busy},
                           label="Position", value=f"chr19:{_busy[0][1]:,} ({'-' if _busy[0][0] else '+'}), {sum(groups[_busy[0]].values())} reads")
    locus
    return (locus,)


@app.cell(hide_code=True)
def _(C, directional, groups, locus, n_dir, n_pos, n_reads, n_umi, plt):
    _c = groups[locus.value]; _cl = directional(_c)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1.6, 1])
    _x = 0; _pal = [C["blue"], C["orange"]]
    for _i, _g in enumerate(_cl[:40]):
        _g = sorted(_g, key=lambda u: -_c[u])
        _a1.bar(range(_x, _x + len(_g)), [_c[u] for u in _g], color=_pal[_i % 2]); _x += len(_g)
    _a1.set(xlabel="UMIs, grouped by inferred molecule (alternating colours)", ylabel="Reads", yscale="log", title=f"{len(_c)} UMIs collapse to {len(_cl)} molecules")
    _a1.set_xticks([])
    _a2.barh(["Reads", "Distinct UMIs", "Directional", "Position only"][::-1], [n_reads, n_umi, n_dir, n_pos][::-1], color=[C["grey"], C["green"], C["sky"], C["light"]])
    for _i, _v in enumerate([n_pos, n_dir, n_umi, n_reads]): _a2.text(_v, _i, f" {_v:,}", va="center", fontsize=9)
    _a2.set(xlabel="Count, whole file", title="How many molecules?", xlim=(0, n_reads * 1.25), xticks=[0, 20_000, 40_000, 60_000])
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Removing duplicates by position alone would throw away real molecules at busy positions. With only $4^5=1024$ possible 5-base UMIs, busy positions can also
    run out of distinct tags: $n$ molecules occupy about $1024\,(1-e^{-n/1024})$ of them. That is the same formula as in section 6.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Your standard (no UMI) RNA-seq library reports 60% duplicates. What should you do first?",
                ["Remove all duplicates before counting", "Resequence deeper", "Check whether they pile up in a few highly expressed genes", "Discard the sample"], 2,
                "High expression gives natural duplicates, so removing them would flatten the very genes you measured best. Duplicates in low-expression genes point to low input or too much PCR."),
        ui.quiz("A read maps equally well to two gene copies. Its MAPQ will be", ["Near 0", "Near 30", "Near 60", "Equal to its Phred score"], 0,
                "MAPQ is -10·log10 P(position is wrong). With two equal options P is at least 0.5, so MAPQ is 3 or less."),
        mo.md("## Limits of these methods"), ui.limitations("02"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Make the Smith-Waterman gap penalty very small. Why does the alignment fill with gaps? How would an *affine* penalty (open + extend) change this?
    2. Change `K` to 15 and then 31 in section 5. How do the mapped and ambiguous fractions move? Explain both with the seed plots.
    3. **Real tools:** `fastp`, `bwa-mem2`, `bowtie2`, `STAR`, `salmon`, `umi_tools`. See `pipelines/` for runnable examples.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form02, view02 = panel.editor("P02")
    view02
    return (form02,)


@app.cell(hide_code=True)
def _(form02, panel):
    panel.result("P02", form02)


if __name__ == "__main__":
    app.run()
