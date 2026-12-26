import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="06 Germline and somatic variants")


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
    ui.header("06 · Calling germline and somatic variants", 60, [
        "build a pileup from a BAM file",
        "derive the Bayesian genotype caller and run it on a real human genome region",
        "score calls against a truth set with precision and recall",
        "work out the depth needed to see a subclonal tumour mutation",
    ], ["na12878_bam", "na12878_ref", "na12878_truth", "na12878_bed"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Data: a well-known genome

    NA12878 is one of the most studied human genomes. The Genome in a Bottle consortium provides trusted variant calls for it, so we can check our work.
    We use 100 kb of chromosome 20 at about 50x coverage.
    """)


@app.cell
def _(data, io, np, pd):
    files = data.fetch_many("na12878_bam", "na12878_ref", "na12878_truth", "na12878_bed")
    START, END = 10_000_000, 10_100_000
    ref = io.read_fasta(files["na12878_ref"])["chr20"][START:END].upper()
    bam = [r for r in io.read_bam(files["na12878_bam"]) if not (r.is_unmapped or r.is_secondary)]
    truth = io.read_vcf(files["na12878_truth"])
    bed = pd.read_csv(files["na12878_bed"], sep="\t", header=None, usecols=[0, 1, 2])
    confident = np.zeros(END - START, bool)
    for _, _s, _e in bed.itertuples(index=False):
        confident[max(0, _s - START):max(0, _e - START)] = True
    f"{len(bam):,} reads, {confident.mean():.0%} of the region is high confidence, {len(truth)} truth variants"
    return END, START, bam, confident, ref, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The pileup

    Turn the reads sideways: for each reference position, collect the bases that cover it. We keep their qualities, because a Q10 base
    deserves less trust than a Q40 base. Reads flagged as duplicates or with low mapping quality are skipped.
    """)


@app.cell
def _(mo):
    min_mapq = mo.ui.slider(0, 60, value=20, label="Minimum mapping quality", show_value=True)
    min_baseq = mo.ui.slider(0, 35, value=13, label="Minimum base quality", show_value=True)
    mo.hstack([min_mapq, min_baseq], justify="start", gap=2)
    return min_baseq, min_mapq


@app.cell
def _(END, START, bam, min_baseq, min_mapq, np):
    BASE = np.full(256, -1); BASE[[65, 67, 71, 84]] = range(4)     # A C G T -> 0..3
    _N = END - START
    depth = np.zeros((_N, 4), int)
    loglik = np.zeros((_N, 4, 2))      # per position and base: sum of log P under "came from this base" and "is an error"
    loglik_het = np.zeros((_N, 4, 4))  # sum of log(½ p1 + ½ p2) for each pair of alleles

    for _r in bam:
        if _r.mapq < min_mapq.value or _r.is_duplicate:
            continue
        _b = BASE[np.frombuffer(_r.seq.encode(), np.uint8)]
        for _rs, _qs, _n in _r.blocks():
            _pos = np.arange(_rs, _rs + _n) - START
            _q = _r.qual[_qs:_qs + _n].astype(float); _bb = _b[_qs:_qs + _n]
            _ok = (_pos >= 0) & (_pos < _N) & (_bb >= 0) & (_q >= min_baseq.value)
            _pos, _bb, _e = _pos[_ok], _bb[_ok], 10 ** (-np.minimum(_q[_ok], 40) / 10)
            np.add.at(depth, (_pos, _bb), 1)
            _p = np.repeat((_e / 3)[:, None], 4, 1); _p[np.arange(len(_bb)), _bb] = 1 - _e    # P(read base | true allele)
            for _a1 in range(4):
                for _a2 in range(_a1, 4):
                    np.add.at(loglik_het[:, _a1, _a2], _pos, np.log(0.5 * _p[:, _a1] + 0.5 * _p[:, _a2]))
    total = depth.sum(1)
    f"Mean usable depth {total.mean():.1f}x"
    return BASE, depth, loglik_het, total


@app.cell(hide_code=True)
def _(mo):
    view = mo.ui.slider(0, 99_000, step=500, value=10_000, label="Window start (offset in region)", show_value=True, full_width=True)
    view
    return (view,)


@app.cell(hide_code=True)
def _(BASE, C, START, depth, np, plt, ref, total, truth, view):
    _s = slice(view.value, view.value + 1000)
    _ri = BASE[np.frombuffer(ref.encode(), np.uint8)]
    _alt = total - depth[np.arange(len(ref)), np.maximum(_ri, 0)]
    _fig, _ax = plt.subplots(figsize=(10, 3))
    _x = np.arange(START + view.value, START + view.value + 1000)
    _ax.fill_between(_x, total[_s], color=C["light"], step="mid", label="Depth")
    _ax.bar(_x, _alt[_s], width=3, color=C["orange"], label="Non-reference bases")
    _t = truth[(truth.pos >= _x[0]) & (truth.pos <= _x[-1])]
    _ax.plot(_t.pos, np.full(len(_t), -4), "^", color=C["blue"], ms=7, label="Truth variant", clip_on=False)
    _ax.set(xlabel="chr20 position (hg19)", ylabel="Reads"); _ax.ticklabel_format(style="plain", useOffset=False, axis="x")
    _ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The genotype model

    At one site a person has two alleles $a_1,a_2$. A read comes from either chromosome with probability ½ and is misread with probability
    $e_i=10^{-Q_i/10}$. For independent reads $D=\{b_i\}$:

    $$P(D\mid a_1a_2)=\prod_i\left[\tfrac12P(b_i\mid a_1)+\tfrac12P(b_i\mid a_2)\right],\qquad P(b\mid a)=\begin{cases}1-e&b=a\\e/3&b\ne a\end{cases}$$

    Most sites match the reference, so the prior matters. With heterozygosity $\theta\approx10^{-3}$: $P(\text{het})=\theta$, $P(\text{hom alt})=\theta/2$, and the rest is reference. Bayes' rule gives

    $$P(G\mid D)=\frac{P(D\mid G)P(G)}{\sum_{G'}P(D\mid G')P(G')},\qquad QUAL=-10\log_{10}P(\text{hom ref}\mid D)$$

    Try it at a single site.
    """)


@app.cell
def _(mo):
    site = mo.ui.dictionary({
        "n": mo.ui.slider(1, 60, value=8, label="Depth", show_value=True), "k": mo.ui.slider(0, 60, value=1, label="Alt reads", show_value=True),
        "q": mo.ui.slider(5, 40, value=20, label="Base quality", show_value=True), "theta": mo.ui.slider(-6, -1, step=0.5, value=-3, label="log10 θ (prior)", show_value=True)})
    mo.hstack([mo.vstack([site["n"], site["k"]]), mo.vstack([site["q"], site["theta"]])], justify="start", gap=3)
    return (site,)


@app.cell(hide_code=True)
def _(C, np, plt, site):
    _v = site.value; _n = _v["n"]; _k = min(_v["k"], _n); _e = 10 ** (-_v["q"] / 10); _th = 10.0 ** _v["theta"]
    _L = np.array([(_n - _k) * np.log(1 - _e) + _k * np.log(_e / 3), _n * np.log(0.5 * (1 - _e) + 0.5 * _e / 3), _k * np.log(1 - _e) + (_n - _k) * np.log(_e / 3)])
    _prior = np.array([1 - 1.5 * _th, _th, _th / 2]); _post = _L + np.log(_prior); _post = np.exp(_post - _post.max()); _post /= _post.sum()
    _lik = np.exp(_L - _L.max())
    _fig, _ax = plt.subplots(figsize=(7, 3)); _x = np.arange(3)
    _ax.bar(_x - 0.2, _lik / _lik.sum(), 0.38, color=C["sky"], label="Likelihood only (scaled)"); _ax.bar(_x + 0.2, _post, 0.38, color=C["orange"], label="Posterior, with prior")
    _ax.set_xticks(_x, ["Hom ref", "Het", "Hom alt"]); _ax.set(ylabel="Probability", ylim=(0, 1.25), title=f"{_k} of {_n} reads support the variant. QUAL = {-10 * np.log10(max(_post[0], 1e-99)):.0f}")
    _ax.legend(ncols=2, loc="upper center"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.callout(mo.md("Set depth to 6 and alt reads to 0. A true heterozygote still produces this with probability $(1/2)^6 = 1.6\\%$. That is why low-coverage genomes miss heterozygotes."), kind="info")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Call the whole region and compare with the truth
    """)


@app.cell
def _(BASE, START, confident, depth, loglik_het, np, ref, total, truth):
    theta = 1e-3
    ref_i = BASE[np.frombuffer(ref.encode(), np.uint8)]
    _alts = depth.copy(); _alts[np.arange(len(ref)), np.maximum(ref_i, 0)] = -1
    alt_i = _alts.argmax(1)                                   # best non-reference base
    _lo, _hi = np.minimum(ref_i, alt_i), np.maximum(ref_i, alt_i)
    _r = np.arange(len(ref))
    logpost = np.stack([loglik_het[_r, ref_i, ref_i] + np.log(1 - 1.5 * theta),
                        loglik_het[_r, _lo, _hi] + np.log(theta),
                        loglik_het[_r, alt_i, alt_i] + np.log(theta / 2)], 1)
    _norm = np.logaddexp.reduce(logpost, axis=1)
    qual = -10 / np.log(10) * (logpost[:, 0] - _norm)
    genotype = logpost.argmax(1)
    usable = (ref_i >= 0) & confident & (total >= 4)
    snv_truth = truth[(truth.ref.str.len() == 1) & (truth.alt.str.len() == 1)]
    is_true = np.zeros(len(ref), bool)
    _p = snv_truth.pos.to_numpy() - START; _p = _p[(_p >= 0) & (_p < len(ref))]; is_true[_p] = True
    is_true &= confident
    return alt_i, genotype, is_true, qual, usable


@app.cell
def _(mo):
    min_qual = mo.ui.slider(0, 300, step=5, value=20, label="QUAL cut-off", show_value=True)
    min_qual
    return (min_qual,)


@app.cell(hide_code=True)
def _(
    C,
    alt_i,
    depth,
    genotype,
    is_true,
    min_qual,
    mo,
    np,
    plt,
    qual,
    ref,
    total,
    usable,
):
    _call = usable & (genotype > 0) & (qual >= min_qual.value)
    _tp, _fp, _fn = (_call & is_true).sum(), (_call & ~is_true).sum(), (~_call & is_true).sum()
    _cut = np.concatenate([np.arange(0, 100, 5), np.arange(100, 1500, 50)])
    _rec, _pre = [], []
    for _c in _cut:
        _x = usable & (genotype > 0) & (qual >= _c); _rec.append((_x & is_true).sum() / is_true.sum()); _pre.append((_x & is_true).sum() / max(1, _x.sum()))
    _vaf = depth[np.arange(len(ref)), alt_i] / np.maximum(total, 1)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    _a1.plot(_rec, _pre, "-", color=C["blue"]); _a1.plot(_tp / (_tp + _fn), _tp / max(1, _tp + _fp), "o", ms=9, color=C["orange"], label="Current cut-off")
    _a1.set(xlabel="Recall (truth found)", ylabel="Precision (calls that are true)", title="SNVs against Genome in a Bottle", xlim=(0, 1.03), ylim=(min(0.8, min(_pre)) - 0.02, 1.01)); _a1.legend(loc="lower left")
    _a2.scatter(total[_call & is_true], _vaf[_call & is_true], s=16, color=C["blue"], label="True")
    _a2.scatter(total[_call & ~is_true], _vaf[_call & ~is_true], s=30, marker="x", color=C["orange"], label="False")
    _a2.set(xlabel="Depth", ylabel="Alt allele fraction", ylim=(0, 1.08), title="Real variants sit near 0.5 and 1.0"); _a2.legend(loc="lower right")
    mo.vstack([mo.hstack([mo.stat(int(_tp), label="True positives"), mo.stat(int(_fp), label="False positives"), mo.stat(int(_fn), label="Missed"),
                          mo.stat(f"{2 * _tp / (2 * _tp + _fp + _fn):.3f}", label="F1 score")], justify="start", gap=1), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A few lines of Bayes get SNVs mostly right in easy regions. The remaining errors come from what our model ignores: indels that misalign
    nearby bases, errors that are not independent, and mismapped reads. GATK HaplotypeCaller re-assembles the reads locally, and DeepVariant learns the error patterns from images of the pileup.

    Look at the calls yourself. Sort by `qual` or filter to the false ones.
    """)


@app.cell(hide_code=True)
def _(
    START,
    alt_i,
    depth,
    genotype,
    is_true,
    min_qual,
    mo,
    np,
    pd,
    qual,
    ref,
    total,
    usable,
):
    _call = usable & (genotype > 0) & (qual >= min_qual.value)
    _i = np.flatnonzero(_call | is_true)
    mo.ui.table(pd.DataFrame({"position": _i + START + 1, "ref": [ref[j] for j in _i], "alt": np.array(list("ACGT"))[alt_i[_i]], "genotype": np.array(["0/0", "0/1", "1/1"])[genotype[_i]],
        "depth": total[_i], "alt_reads": depth[_i, alt_i[_i]], "qual": qual[_i].round(1),
        "status": np.where(_call[_i] & is_true[_i], "true positive", np.where(_call[_i], "false positive", "missed"))}), selection=None, page_size=8)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. How much depth do you need?

    A variant caller usually needs a minimum number of supporting reads, say $m=3$. With depth $n$ and allele fraction $f$ the count is binomial:

    $$P(\text{detect})=1-\sum_{k=0}^{m-1}\binom nk f^k(1-f)^{n-k}$$

    For a germline heterozygote $f=0.5$. In a tumour, $f$ shrinks. With purity $\rho$, cancer cell fraction $\text{CCF}$, $m_c$ mutated copies, and tumour copy number $C_T$:

    $$f=\frac{\rho\cdot \text{CCF}\cdot m_c}{\rho\,C_T+2(1-\rho)}$$
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    vaf_map, _view = ui.formula_map({
        "mut": dict(tex=r"A_{mut}=\tangle{rho}\cdot\tangle{ccf}\cdot\tangle{m}", fn=lambda rho, ccf, m: rho * ccf * m, label="mutated copies per cell"),
        "tot": dict(tex=r"A_{all}=\tangle{rho}\,\tangle{ct}+2(1-\tangle{rho})", fn=lambda rho, ct: rho * ct + 2 * (1 - rho), label="all copies per cell"),
        "f": dict(tex=r"f=\frac{\use{mut}}{\use{tot}}", fn=lambda mut, tot: mut / tot, label="expected allele fraction"),
    }, dict(rho=ui.num(0.6, 0.1, 1, 0.05, r"\rho", "purity", 2), ccf=ui.num(1, 0.05, 1, 0.05, r"\text{CCF}", "cancer cell fraction", 2), m=ui.num(1, 1, 5, 1, "m_c", "mutated copies"), ct=ui.num(2, 1, 6, 1, "C_T", "tumour copy number")))
    mo.vstack([mo.md("**Drag the numbers.** Can you find two different tumours with the same allele fraction? That is why a VAF alone does not give the cancer cell fraction."), _view])


@app.cell
def _(mo):
    tum = mo.ui.dictionary({"purity": mo.ui.slider(0.1, 1, step=0.05, value=0.6, label="Purity ρ", show_value=True), "ccf": mo.ui.slider(0.05, 1, step=0.05, value=0.4, label="Cancer cell fraction", show_value=True),
        "cn": mo.ui.slider(1, 6, value=2, label="Tumour copy number", show_value=True), "minr": mo.ui.slider(2, 8, value=4, label="Reads required", show_value=True)})
    mo.hstack([mo.vstack([tum["purity"], tum["ccf"]]), mo.vstack([tum["cn"], tum["minr"]])], justify="start", gap=3)
    return (tum,)


@app.cell(hide_code=True)
def _(C, np, plt, stats, tum):
    _v = tum.value; _f = _v["purity"] * _v["ccf"] / (_v["purity"] * _v["cn"] + 2 * (1 - _v["purity"]))
    _n = np.arange(5, 1001)
    _fig, _ax = plt.subplots()
    for _x, _l, _c, _ls in [(0.5, "Germline het, f = 0.50", C["grey"], "--"), (_f, f"Your mutation, f = {_f:.3f}", C["orange"], "-")]:
        _ax.semilogx(_n, stats.binom.sf(_v["minr"] - 1, _n, _x), color=_c, ls=_ls, label=_l)
    _ax.semilogx(_n, stats.binom.sf(_v["minr"] - 1, _n, 0.001), color=C["blue"], ls=":", label="Sequencing error, f = 0.001 (false calls)")
    _pw = stats.binom.sf(_v["minr"] - 1, _n, _f); _ok = np.flatnonzero(_pw >= 0.95)
    _ax.set(xlabel="Depth", ylabel="P(at least the required reads)", title=f"95% power needs {_n[_ok[0]]}x" if len(_ok) else "95% power needs more than 1,000x")
    _ax.set_xticks([5, 10, 30, 100, 300, 1000], ["5", "23", "30", "100", "300", "1000"]); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At high depth the blue line rises: errors alone reach the threshold. More depth cannot fix that. **UMI consensus** can, because an error must then
    appear in most copies of one molecule. That lowers the error rate from about $10^{-3}$ to $10^{-5}$ or better.

    ## 6. Clonality: EM on a mixture of binomials

    A tumour is a mixture of clones, and each clone's mutations share one allele fraction. We do not know which mutation belongs to which clone.
    **Expectation-maximisation** alternates between two easy steps:

    - **E step:** given clone fractions $f_c$ and sizes $\pi_c$, compute each mutation's responsibilities $r_{ic}\propto\pi_c\,\text{Binom}(k_i\mid n_i,f_c)$.
    - **M step:** given responsibilities, update $f_c=\sum_i r_{ic}k_i/\sum_i r_{ic}n_i$ and $\pi_c=\frac1N\sum_i r_{ic}$.

    Each round can only increase the likelihood. Press play (simulated tumour, true fractions 0.45, 0.22 and 0.08).
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why the M step is just a weighted average", [
        (r"Q(f_c)=\sum_i r_{ic}\left[k_i\log f_c+(n_i-k_i)\log(1-f_c)\right]+\text{const}", "Expected log-likelihood of clone c. Mutation i counts with weight r."),
        (r"\frac{\partial Q}{\partial f_c}=\frac{\sum_i r_{ic}k_i}{f_c}-\frac{\sum_i r_{ic}(n_i-k_i)}{1-f_c}=0", "Differentiate and set to zero."),
        (r"(1-f_c)\sum_i r_{ic}k_i=f_c\sum_i r_{ic}(n_i-k_i)", "Multiply out the fractions."),
        (r"f_c=\frac{\sum_i r_{ic}k_i}{\sum_i r_{ic}n_i}", "Alternative reads over all reads, each mutation weighted by how much it belongs to the clone."),
    ])


@app.cell
def _(mo, ui):
    em_iter, _em_view = ui.play("EM iteration", 40)
    em_k = mo.ui.slider(1, 6, value=3, label="Number of clones assumed", show_value=True)
    em_depth = mo.ui.slider(20, 500, step=20, value=120, label="Depth", show_value=True)
    mo.vstack([_em_view, mo.hstack([em_k, em_depth], justify="start", gap=2)])
    return em_depth, em_iter, em_k


@app.cell
def _(em_depth, em_k, np, stats):
    def simulate_tumour(depth, seed=2):
        rng = np.random.default_rng(seed)
        f = np.repeat([0.45, 0.22, 0.08], [150, 100, 120])
        n = rng.poisson(depth, len(f)) + 1
        k = rng.binomial(n, f)
        keep = k >= 3                       # callers never report mutations below their threshold
        return n[keep], k[keep]

    def em_binomial(n, k, K, iters):
        f, pi = np.linspace(0.05, 0.6, K) if K > 1 else np.array([0.3]), np.full(K, 1 / K)
        history = []
        for _ in range(iters + 1):
            logp = np.log(pi) + stats.binom.logpmf(k[:, None], n[:, None], f)
            ll = np.logaddexp.reduce(logp, axis=1)
            r = np.exp(logp - ll[:, None])                         # E step
            history.append((f.copy(), pi.copy(), r, ll.sum()))
            f = np.clip((r * k[:, None]).sum(0) / np.maximum((r * n[:, None]).sum(0), 1e-9), 1e-4, 1 - 1e-4)  # M step
            pi = np.maximum(r.mean(0), 1e-9); pi /= pi.sum()
        return history

    mut_n, mut_k = simulate_tumour(em_depth.value)
    em_hist = em_binomial(mut_n, mut_k, em_k.value, 40)
    bic = {K: -2 * em_binomial(mut_n, mut_k, K, 100)[-1][3] + (2 * K - 1) * np.log(len(mut_n)) for K in range(1, 7)}
    return bic, em_hist, mut_k, mut_n


@app.cell(hide_code=True)
def _(C, bic, em_hist, em_iter, mut_k, mut_n, np, plt, ui):
    _f, _pi, _r, _ = em_hist[_it := int(em_iter.value["value"])]; _v = mut_k / mut_n
    _fig, _ax = plt.subplots(1, 3, figsize=(11, 3.3), width_ratios=[1.6, 1, 1]); _bins = np.linspace(0, 0.8, 41); _pal = ui.CYCLE
    _ax[0].hist([_v] * len(_f), bins=_bins, weights=[_r[:, c] for c in range(len(_f))], stacked=True, color=_pal[:len(_f)])
    for _c, _x in enumerate(_f): _ax[0].axvline(_x, color=_pal[_c], lw=2, ls="--")
    _ax[0].set(xlabel="Variant allele fraction", ylabel="Mutations", title="Fractions: " + ", ".join(f"{x:.2f}" for x in _f))
    _ax[1].plot([h[3] for h in em_hist], color=C["blue"]); _ax[1].plot(_it, em_hist[_it][3], "o", color=C["orange"]); _ax[1].set(xlabel="Iteration", title="Log-likelihood climbs")
    _ax[2].plot(list(bic), list(bic.values()), "o-", color=C["green"]); _ax[2].set(xlabel="Clones assumed", title=f"BIC is lowest at {min(bic, key=bic.get)}")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **BIC** $=-2\ell+p\log N$ charges a price for each extra parameter, so it stops you from adding clones forever. Lower the depth to 20 and watch the clones blur together.
    Notice also the bias in the smallest clone: mutations with fewer than 3 reads were never called, so its fraction is overestimated.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A somatic mutation has VAF 0.25 in a diploid region of a tumour with 50% purity. What is its cancer cell fraction?",
                ["25%", "50%", "100%", "It cannot exceed 25%"], 2, "f = ρ·CCF/2 = 0.25·CCF, so CCF = 1. The mutation is clonal, even though the VAF looks low."),
        ui.quiz("You raise the QUAL cut-off. What happens?", ["Precision and recall both rise", "Precision tends to rise and recall falls", "Recall rises", "Nothing, QUAL is only a label"], 1,
                "A stricter cut-off removes doubtful calls, both false and true."),
        mo.md("## Limits"), ui.limitations("06"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Set the minimum mapping quality to 0 and compare the false positives.
    2. Down-sample: keep only every fifth read (`bam[::5]`) and recompute recall. Which genotype class suffers most?
    3. **Real tools:** GATK HaplotypeCaller, DeepVariant, bcftools (germline); Mutect2, Strelka2 (somatic); PyClone-VI (clonality). `pixi run -e cli variants` runs bcftools on this same region (45 of 45 SNVs and 4 of 4 indels found, no false positives).
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form06, view06 = panel.editor("P06")
    view06
    return (form06,)


@app.cell(hide_code=True)
def _(form06, panel):
    panel.result("P06", form06)


if __name__ == "__main__":
    app.run()
