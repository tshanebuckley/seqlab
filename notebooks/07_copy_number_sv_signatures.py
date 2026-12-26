import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="07 Copy number, structural variants, signatures",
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
    return C, data, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("07 · Copy number, structural variants and mutational signatures", 60, [
        "convert read depth to copy number and see why purity makes it ambiguous",
        "segment a real tumour exome with a hidden Markov model",
        "recognise structural variants from how read pairs map",
        "extract mutational signatures with non-negative matrix factorisation",
    ], ["cnv_exome", "sbs_catalog", "sbs_truth"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. From depth to copy number

    More copies give more reads. Compare tumour depth with a normal reference, bin by bin, on a log scale:

    $$\log_2 R=\log_2\frac{\text{tumour depth}}{\text{normal depth}}=\log_2\frac{\rho\,C+2(1-\rho)}{\rho\,\Psi+2(1-\rho)}$$

    $C$ is the tumour copy number in this bin, $\rho$ the purity, $\Psi$ the average tumour ploidy. In a pure diploid tumour one lost copy gives
    $\log_2(1/2)=-1$ and one gained copy gives $\log_2(3/2)=+0.58$. Normal cells pull everything toward zero.
    """)


@app.cell
def _(mo):
    purity = mo.ui.slider(0.1, 1.0, step=0.05, value=0.6, label="Purity ρ", show_value=True)
    ploidy = mo.ui.slider(1.5, 4.5, step=0.1, value=2.0, label="Tumour ploidy Ψ", show_value=True)
    mo.hstack([purity, ploidy], justify="start", gap=2)
    return ploidy, purity


@app.cell
def _(np):
    def expected_log2(copies, rho, psi):
        return np.log2((rho * copies + 2 * (1 - rho)) / (rho * psi + 2 * (1 - rho)) + 1e-9)

    return (expected_log2,)


@app.cell(hide_code=True)
def _(C, expected_log2, np, ploidy, plt, purity):
    _c = np.arange(0, 7)
    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _ax.plot(_c, np.maximum(expected_log2(_c, 1, 2), -4), "o--", color=C["grey"], label="Pure, diploid")
    _ax.plot(_c, np.maximum(expected_log2(_c, purity.value, ploidy.value), -4), "o-", color=C["orange"], label="Your tumour")
    _ax.axhline(0, color=C["black"], lw=0.8); _ax.set(xlabel="True copies in the tumour cells", ylabel="Expected log2 ratio", title="Purity squeezes the levels, ploidy shifts them"); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.callout(mo.md("Purity 1.0 with ploidy 4 puts 2 copies at log2 = -1 and 4 copies at 0. That is exactly where a diploid tumour puts 1 and 2 copies. Depth alone cannot tell them apart. Tools add the **B-allele fraction** at heterozygous SNPs, which is 1/2 for 2 copies but 0 or 1 when only one copy remains."), kind="info")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A real tumour exome

    Each point is one bin from CNVkit, already corrected for GC content and capture efficiency.
    """)


@app.cell
def _(data, np, pd):
    cnr = pd.read_csv(data.fetch("cnv_exome"), sep="\t")
    cnr = cnr[cnr.chromosome.isin([f"chr{i}" for i in range(1, 23)]) & (cnr.log2 > -5) & (cnr.weight > 0.2)].copy()
    cnr["order"] = cnr.chromosome.str[3:].astype(int)
    cnr = cnr.sort_values(["order", "start"]).reset_index(drop=True)
    noise = cnr.groupby("chromosome").log2.apply(lambda x: np.median(np.abs(np.diff(x)))).median() / 0.6745 / np.sqrt(2)
    f"{len(cnr):,} bins, noise per bin sd = {noise:.2f}"
    return cnr, noise


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Segmentation with a hidden Markov model

    Single bins are too noisy to call. But copy number changes rarely along a chromosome, so neighbours share information. An HMM writes that down:

    - **Hidden states** $s_t$: loss, neutral, gain, each with a mean log2 ratio.
    - **Emission**: $x_t\mid s_t\sim\mathcal N(\mu_{s_t},\sigma^2)$.
    - **Transition**: stay with probability $1-\tau$, switch with probability $\tau$.

    The **Viterbi algorithm** finds the best state path in one pass by dynamic programming, the same trick as Smith-Waterman:

    $$V_t(s)=\log\mathcal N(x_t\mid\mu_s,\sigma^2)+\max_{s'}\left[V_{t-1}(s')+\log P(s'\to s)\right]$$
    """)


@app.cell
def _(mo):
    hmm = mo.ui.dictionary({"tau": mo.ui.slider(-40, -0.5, step=0.5, value=-10, label="log10 switching probability τ", show_value=True),
        "loss": mo.ui.slider(-1.0, -0.1, step=0.05, value=-0.35, label="Loss mean", show_value=True), "gain": mo.ui.slider(0.1, 1.0, step=0.05, value=0.35, label="Gain mean", show_value=True)})
    mo.hstack([hmm["tau"], hmm["loss"], hmm["gain"]], justify="start", gap=2)
    return (hmm,)


@app.cell
def _(cnr, hmm, noise, np, stats):
    def viterbi(x, means, sd, tau):
        K = len(means)
        logA = np.full((K, K), np.log(tau / (K - 1))); np.fill_diagonal(logA, np.log1p(-tau))
        # Student-t emission (4 df): forgiving of single outlier bins
        emit = stats.t.logpdf((x[:, None] - means) / sd, 4)
        V, back = emit[0] - np.log(K), np.zeros((len(x), K), int)
        for t in range(1, len(x)):
            step = V[:, None] + logA                 # from s' (row) to s (column)
            back[t] = step.argmax(0)
            V = step.max(0) + emit[t]
        path = np.zeros(len(x), int); path[-1] = V.argmax()
        for t in range(len(x) - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    means = np.array([hmm["loss"].value, 0.0, hmm["gain"].value])
    cn_state = np.concatenate([viterbi(g.log2.to_numpy(), means, noise, 10.0 ** hmm["tau"].value) for _, g in cnr.groupby("order", sort=True)])
    return (cn_state,)


@app.cell(hide_code=True)
def _(C, cn_state, cnr, np, plt):
    _fig, _ax = plt.subplots(figsize=(11, 3.6)); _x = np.arange(len(cnr)); _cols = np.array([C["blue"], C["light"], C["orange"]])
    _ax.scatter(_x, cnr.log2.clip(-2.4, 2.4), s=1.5, c=_cols[cn_state], rasterized=True)
    _key = cnr.order.to_numpy() * 10 + cn_state; _b = np.flatnonzero(np.diff(_key)) + 1; _e = np.r_[_b, len(cnr)]; _st = np.r_[0, _b]
    for _i, _j in zip(_st, _e): _ax.plot([_i, _j], [cnr.log2[_i:_j].median()] * 2, color=C["black"], lw=1.8)
    _ends = cnr.groupby("order").size().cumsum().to_numpy()
    for _v in _ends[:-1]: _ax.axvline(_v, color=C["grey"], lw=0.5)
    _mid = np.r_[0, _ends[:-1]] / 2 + _ends / 2; _lab = [str(i) if i < 13 or i % 2 == 0 else "" for i in range(1, 23)]
    _ax.set_xticks(_mid, _lab); _ax.tick_params(axis="x", length=0); _ax.axhline(0, color=C["black"], lw=0.5)
    for _c, _l in zip(_cols, ["Loss", "Neutral", "Gain"]): _ax.scatter([], [], color=_c, label=_l)
    _ax.legend(ncols=3, loc="upper right"); _ax.set(xlabel="Chromosome", ylabel="log2 ratio", ylim=(-2.5, 2.9), title=f"{len(_st)} segments; {np.mean(cn_state == 0):.0%} of bins lost, {np.mean(cn_state == 2):.0%} gained"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move $\tau$. With a high switching probability the path chases noise and breaks into hundreds of segments. With a tiny one, short real events vanish.
    Every segmentation method has this dial. In circular binary segmentation (CBS, used by CNVkit and DNAcopy) it is the significance threshold for splitting a segment.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which purity and ploidy? A landscape of answers

    Turn the formula around. For any guess of purity and ploidy, each segment's log2 ratio implies a copy number,

    $$C=\frac{2^{\log_2R}\left(\rho\Psi+2(1-\rho)\right)-2(1-\rho)}{\rho}$$

    and real copy numbers are whole. So we score each guess by how far the segments fall from integers, weighted by length. **Click anywhere on the map** (dark = good fit). There are four separate dark wells, near ploidy 2, 3, 4 and 5, and their best fits tie. Adding one copy everywhere and adjusting the purity predicts exactly the same ratios, so depth alone cannot choose. The marker starts on one of them for no deeper reason.
    """)


@app.cell
def _(cn_state, cnr, mo, np):
    from wigglystuff import HeatmapSelect

    _key = cnr.order.to_numpy() * 10 + cn_state; _cut = np.r_[0, np.flatnonzero(np.diff(_key)) + 1, len(cnr)]
    seg_mid = np.array([cnr.log2[a:b].median() for a, b in zip(_cut, _cut[1:])]); seg_len = np.diff(_cut)
    RHO, PSI = np.linspace(0.15, 1.0, 86), np.linspace(1.5, 5.0, 141)

    def implied_copies(log2r, rho, psi):
        return (2.0**log2r * (rho * psi + 2 * (1 - rho)) - 2 * (1 - rho)) / rho

    _c = implied_copies(seg_mid, RHO[:, None, None], PSI[None, :, None])
    misfit = np.sqrt((np.where(_c < -0.2, 0.5, np.abs(_c - np.maximum(np.rint(_c), 0))) ** 2 * seg_len).sum(2) / seg_len.sum())
    _w = HeatmapSelect(misfit, x_range=(PSI[0], PSI[-1]), y_range=(RHO[0], RHO[-1]), x_label="ploidy Ψ", y_label="purity ρ", cmap="viridis", cell_width=4, cell_height=4)
    _w.pinned_cell = [int(v) for v in np.unravel_index(misfit.argmin(), misfit.shape)]
    fit_map = mo.ui.anywidget(_w)
    fit_map
    return PSI, RHO, fit_map, implied_copies, misfit, seg_len, seg_mid


@app.cell(hide_code=True)
def _(
    C,
    PSI,
    RHO,
    fit_map,
    implied_copies,
    misfit,
    mo,
    np,
    plt,
    seg_len,
    seg_mid,
):
    _pin = fit_map.value["pinned_cell"]; mo.stop(not _pin, mo.md("Click a cell of the map."))
    _rho, _psi = RHO[_pin[0]], PSI[_pin[1]]; _c = implied_copies(seg_mid, _rho, _psi); _fig, _ax = plt.subplots(figsize=(9, 3)); _e = np.r_[0, np.cumsum(seg_len)]
    for _i, _v in enumerate(_c): _ax.plot([_e[_i], _e[_i + 1]], [_v, _v], color=C["blue"] if abs(_v - round(_v)) < 0.15 else C["orange"], lw=5, solid_capstyle="butt")
    for _k in range(0, 8): _ax.axhline(_k, color=C["light"], lw=0.8, zorder=0)
    _ax.plot([], [], color=C["blue"], lw=5, label="Close to a whole number"); _ax.plot([], [], color=C["orange"], lw=5, label="Not"); _ax.set(xlabel="Genome position (bin)", ylabel="Implied copies", ylim=(-0.5, max(3.5, _c.max() + 0.7)), title=f"Purity {_rho:.2f}, ploidy {_psi:.2f}: misfit {misfit[_pin[0], _pin[1]]:.3f} (best anywhere: {misfit.min():.3f})"); _ax.legend(ncols=2, fontsize=8, loc="upper right"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Structural variants: read pairs that disagree with the reference

    Fragments have a known length distribution and orientation. Pairs that break the pattern reveal rearrangements:

    | Event | Mapped distance | Orientation | Depth |
    |---|---|---|---|
    | Deletion | too long, by the deleted length | normal → ← | drops |
    | Insertion | too short | normal → ← | unchanged |
    | Tandem duplication | any | outward ← → | rises |
    | Inversion | any | same way → → | unchanged |
    | Translocation | other chromosome | any | unchanged |

    **Split reads** cross the breakpoint itself and give its position to the base. Below, simulated pairs around a heterozygous deletion. The evidence at each point is a
    log-likelihood ratio: does a mix of normal and shifted fragments explain the pairs better than normal fragments alone?

    $$\Lambda=\sum_i\log\frac{\tfrac12\mathcal N(d_i;\mu,\sigma)+\tfrac12\mathcal N(d_i;\mu+\ell,\sigma)}{\mathcal N(d_i;\mu,\sigma)}$$
    """)


@app.cell
def _(mo):
    sv = mo.ui.dictionary({"size": mo.ui.slider(0, 2000, step=50, value=600, label="Deletion size (bp)", show_value=True), "cov": mo.ui.slider(4, 60, step=2, value=30, label="Depth", show_value=True),
        "sd": mo.ui.slider(10, 150, step=10, value=60, label="Fragment length sd", show_value=True)})
    mo.hstack([sv["size"], sv["cov"], sv["sd"]], justify="start", gap=2)
    return (sv,)


@app.cell
def _(np, pd, stats, sv):
    def simulate_deletion(size, cov, sd, mu=400, read=100, span=6000, seed=0):
        rng = np.random.default_rng(seed); bp = span // 2; out = []
        for allele in (0, 1):                                   # 0 = intact, 1 = carries the deletion
            length = span - size * allele
            n = rng.poisson(cov / 2 * length / (2 * read))
            d = np.maximum(rng.normal(mu, sd, n), 2 * read); s = rng.uniform(0, length - d)
            for a, b in zip(s, s + d):
                crosses = lambda u: bool(allele) and u < bp < u + read
                split = crosses(a) or crosses(b - read)
                m = lambda u: u + size if allele and u >= bp else u
                out.append((m(a), m(b), split))
        return pd.DataFrame(out, columns=["start", "end", "split"]).assign(dist=lambda t: t.end - t.start)

    pairs = simulate_deletion(**sv.value)
    _sd, _mu, _l = sv["sd"].value, 400, max(sv["size"].value, 1)
    _span = pairs[(pairs.start < 3000) & (pairs.end > 3000 + sv["size"].value)]
    _n0, _n1 = stats.norm.pdf(_span.dist, _mu, _sd) + 1e-12, stats.norm.pdf(_span.dist, _mu + _l, _sd) + 1e-12
    sv_llr = np.log((_n0 + _n1) / 2 / _n0).sum()
    return pairs, sv_llr


@app.cell(hide_code=True)
def _(C, np, pairs, plt, sv, sv_llr):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1.7, 1]); _p = pairs.sort_values("start").reset_index(drop=True)
    _odd = np.abs(_p.dist - 400) > 3.5 * sv["sd"].value
    for _i, _r in _p.iterrows(): _ax[0].plot([_r.start, _r.end], [_i % 60] * 2, color=C["orange"] if _odd[_i] else C["light"], lw=1.6 if _odd[_i] else 1)
    _s = _p[_p.split]; _ax[0].plot(np.full(len(_s), 3000), _s.index % 60, "k|", ms=5)
    _ax[0].axvspan(3000, 3000 + sv["size"].value, color=C["blue"], alpha=0.12); _ax[0].set(xlabel="Reference position", yticks=[], title=f"{_odd.sum()} long pairs (orange), {len(_s)} split reads (ticks)")
    _ax[1].hist(_p.dist, bins=50, color=C["grey"]); _ax[1].axvline(400 + 3.5 * sv["sd"].value, color=C["orange"], ls="--"); _ax[1].set(xlabel="Mapped fragment length", ylabel="Pairs", title=f"Log-likelihood ratio {sv_llr:,.0f}")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Set the deletion to 100 bp: it hides inside the fragment-length spread, and only split reads give it away. Now lower the depth to 4x.

    ## 5. Mutational signatures

    Each mutational process leaves a characteristic mix of 96 mutation types (6 substitutions × 4 bases before × 4 after). A tumour's catalogue is the sum of its processes:

    $$\underbrace{V}_{96\times n}\approx\underbrace{W}_{96\times k\ \text{signatures}}\ \underbrace{H}_{k\times n\ \text{exposures}},\qquad W,H\ge0$$

    Counts are Poisson, so we minimise the Kullback-Leibler divergence. Lee and Seung's updates multiply by ratios that equal 1 at the optimum, and never turn negative:

    $$H\leftarrow H\odot\frac{W^\top(V\oslash WH)}{W^\top\mathbf 1},\qquad W\leftarrow W\odot\frac{(V\oslash WH)H^\top}{\mathbf 1H^\top}$$
    """)


@app.cell
def _(data, np, pd):
    sbs = pd.read_csv(data.fetch("sbs_catalog"), sep="\t", index_col=0)
    sbs_true = pd.read_csv(data.fetch("sbs_truth"))
    sbs_true.index = [f"{t[0]}[{m}]{t[2]}" for m, t in zip(sbs_true["Mutation type"], sbs_true["Trinucleotide"])]
    sbs_true = sbs_true.iloc[:, 2:]
    sbs = sbs.loc[sbs_true.index]
    V = sbs.to_numpy(float)

    def nmf_kl(V, k, iters=400, seed=0):
        rng = np.random.default_rng(seed)
        W, H = rng.random((V.shape[0], k)) + 0.1, rng.random((k, V.shape[1])) + 0.1
        H *= V.sum() / (W @ H).sum()
        loss = []
        for _ in range(iters):
            H *= W.T @ (V / (W @ H + 1e-12)) / W.sum(0)[:, None]
            W *= (V / (W @ H + 1e-12)) @ H.T / H.sum(1)
            WH = W @ H + 1e-12
            loss.append((np.where(V > 0, V * np.log(np.maximum(V, 1e-12) / WH), 0) - V + WH).sum())
        s = W.sum(0)
        return W / s, H * s[:, None], loss

    return V, nmf_kl, sbs_true


@app.cell
def _(mo, sbs_true):
    rank = mo.ui.slider(1, 6, value=3, label="Number of signatures k", show_value=True)
    nmf_iter = mo.ui.slider(5, 400, step=5, value=300, label="Iterations", show_value=True)
    truth_sig = mo.ui.dropdown(list(sbs_true.columns), value="SBS3", label="Compare with true signature")
    mo.hstack([rank, nmf_iter, truth_sig], justify="start", gap=2)
    return nmf_iter, rank, truth_sig


@app.cell
def _(V, nmf_iter, nmf_kl, np, rank, sbs_true):
    W_hat, H_hat, nmf_loss = nmf_kl(V, rank.value, nmf_iter.value)
    _t = sbs_true.to_numpy()
    cosine = (W_hat.T @ _t) / np.linalg.norm(W_hat, axis=0)[:, None] / np.linalg.norm(_t, axis=0)
    return H_hat, W_hat, cosine


@app.cell(hide_code=True)
def _(C, W_hat, cosine, plt, sbs_true, truth_sig):
    _j = sbs_true.columns.get_loc(truth_sig.value); _b = cosine[:, _j].argmax()
    _pal = dict(zip(["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"], [C["blue"], C["black"], C["orange"], C["grey"], C["green"], C["purple"]]))
    _types = [i[2:5] for i in sbs_true.index]; _cl = [_pal[t] for t in _types]
    _fig, _ax = plt.subplots(2, 1, figsize=(11, 4.4), sharex=True, sharey=True)
    _ax[0].bar(range(96), sbs_true.iloc[:, _j], color=_cl); _ax[0].set(title=f"True {truth_sig.value}", ylabel="Probability")
    _ax[1].bar(range(96), W_hat[:, _b], color=_cl); _ax[1].set(title=f"Closest extracted signature, cosine similarity {cosine[_b, _j]:.3f}", ylabel="Probability", xlim=(-1, 96))
    _ax[1].set_xticks([_types.index(t) + _types.count(t) / 2 for t in _pal], list(_pal)); _ax[1].tick_params(axis="x", length=0); _fig


@app.cell(hide_code=True)
def _(H_hat, cosine, np, plt, rank, sbs_true, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1, 1.3])
    _ax[0].imshow(cosine, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for (_i, _j), _v in np.ndenumerate(cosine): _ax[0].text(_j, _i, f"{_v:.2f}", ha="center", va="center", color="white" if _v > 0.6 else "black")
    _ax[0].set_xticks(range(3), sbs_true.columns); _ax[0].set_yticks(range(rank.value), [f"Extracted {i + 1}" for i in range(rank.value)]); _ax[0].set_title("Cosine similarity to the truth")
    _o = np.argsort(-H_hat.sum(0))[:60]; _bot = np.zeros(len(_o))
    for _i in range(rank.value): _ax[1].bar(range(len(_o)), H_hat[_i, _o], bottom=_bot, color=ui.CYCLE[_i], label=f"Extracted {_i + 1}", width=1); _bot += H_hat[_i, _o]
    _ax[1].set(xlabel="Tumours, sorted by mutation burden (top 60)", ylabel="Mutations", title="Exposures"); _ax[1].legend(ncols=2, fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These synthetic tumours mix SBS3, SBS5 and SBS40, three **flat** signatures that look alike. The truth is known here, and extraction still struggles to separate them.
    On real tumours this is a leading cause of unstable assignments. With one tumour or a small panel, do not extract signatures at all: **refit** known ones with
    non-negative least squares ($\min_{h\ge0}\lVert v-Wh\rVert^2$), and check stability by resampling the mutations.
    """)


@app.cell
def _(mo):
    burden = mo.ui.slider(1.5, 4.5, step=0.25, value=2.5, label="log10 mutations in the tumour", show_value=True)
    true_sbs3 = mo.ui.slider(0, 1, step=0.05, value=0.3, label="True SBS3 fraction", show_value=True)
    mo.hstack([burden, true_sbs3], justify="start", gap=2)
    return burden, true_sbs3


@app.cell
def _(burden, np, pd, sbs_true, true_sbs3):
    from scipy.optimize import nnls

    _rng = np.random.default_rng(3)
    _W = sbs_true.to_numpy(); _W = _W / _W.sum(0)
    refit_truth = np.array([(1 - true_sbs3.value) / 2, (1 - true_sbs3.value) / 2, true_sbs3.value])
    n_mut = int(10**burden.value)
    _boot = np.array([nnls(_W, _rng.multinomial(n_mut, _W @ refit_truth) / n_mut)[0] for _ in range(500)])
    refit = pd.DataFrame(_boot / _boot.sum(1, keepdims=True), columns=sbs_true.columns)
    return n_mut, refit, refit_truth


@app.cell(hide_code=True)
def _(n_mut, plt, refit, refit_truth, ui):
    _fig, _ax = plt.subplots(figsize=(7, 3)); _parts = _ax.violinplot([refit[c] for c in refit], showmedians=True)
    for _p, _c in zip(_parts["bodies"], ui.CYCLE): _p.set_facecolor(_c)
    _ax.plot([1, 2, 3], refit_truth, "k_", ms=28, mew=2, label="Truth"); _ax.set_xticks([1, 2, 3], refit.columns); _ax.set(ylabel="Estimated fraction", ylim=(-0.02, 1.02), title=f"Refitting {n_mut:,} mutations, 500 simulated tumours"); _ax.legend(loc="upper right"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Two related scores

    - **Tumour mutational burden** = somatic coding mutations / megabases covered. With $m$ mutations on a panel of size $S$ Mb, the Poisson standard error is $\sqrt m/S$. Ten mutations on a 1 Mb panel means 10 ± 3.2 per Mb, so a cut-off of 10 is a coin flip.
    - **Microsatellite instability** compares repeat-length distributions between tumour and normal at many microsatellites and reports the unstable fraction.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A 50% pure, otherwise diploid tumour loses one copy of a region. What log2 ratio do you expect?", ["-1.00", "-0.42", "-0.25", "-0.58"], 1,
                "(0.5·1 + 1) / 2 = 0.75 and log2(0.75) = -0.42."),
        ui.quiz("Read pairs point outward (← →) and depth is raised between them. What is the event?", ["Deletion", "Inversion", "Tandem duplication", "Balanced translocation"], 2, "Pairs spanning the junction between the two copies map facing outward."),
        mo.md("## Limits"), ui.limitations("07"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Replace the Student-t emission with `stats.norm.logpdf`. What do single outlier bins do to the segments?
    2. Implement one CBS step: for one chromosome find the split $i$ that maximises $|\bar x_{1:i}-\bar x_{i+1:n}|/\left(\sigma\sqrt{1/i+1/(n-i)}\right)$, and test it by permutation.
    3. Run NMF from five seeds. Are the signatures the same each time?
    4. **Real tools:** CNVkit, GATK gCNV, ASCAT, FACETS; Manta, DELLY, Sniffles2; SigProfiler, MutationalPatterns.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form07, view07 = panel.editor("P07")
    view07
    return (form07,)


@app.cell(hide_code=True)
def _(form07, panel):
    panel.result("P07", form07)


if __name__ == "__main__":
    app.run()
