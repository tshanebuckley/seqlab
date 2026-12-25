import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="05 Populations, assembly, metagenomics",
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
    ui.header("05 · Population genetics, GWAS, assembly and metagenomics", 60, [
        "test Hardy-Weinberg equilibrium and measure linkage disequilibrium in real genotypes",
        "derive PCA and see ancestry structure appear",
        "run a GWAS, watch structure create false hits, and fix it",
        "build a de Bruijn graph, and understand compositional microbiome data",
    ], ["geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Real genotypes

    Chromosome 18 of 445 people from the 1000 Genomes / GEUVADIS project. A genotype is the number of alternative alleles: 0, 1 or 2.
    We thin to every tenth variant to keep things fast.
    """)


@app.cell
def _(data, io, np, pd):
    files = data.fetch_many("geuvadis_pgen", "geuvadis_psam", "geuvadis_pvar")
    people = pd.read_csv(files["geuvadis_psam"], sep="\t")["#IID"].to_numpy()
    pvar = pd.read_csv(files["geuvadis_pvar"], sep="\t", comment="#", header=None, usecols=[1, 2, 3, 4], names=["pos", "id", "ref", "alt"])
    _pgen = io.Pgen(files["geuvadis_pgen"])
    _idx = np.arange(0, _pgen.n_variants, 10)
    geno = _pgen.read(_idx).astype(float); geno[geno < 0] = np.nan
    variants = pvar.iloc[_idx].reset_index(drop=True)

    def group_of(s):   # population is encoded in the 1000 Genomes sample ID ranges
        if s.startswith("HG"): return "British or Finnish (HG)"
        n = int(s[2:])
        return "Utah, N. European (NA06-NA12)" if n < 13000 else "Yoruba, Nigeria (NA18-NA19)" if n < 20000 else "Tuscan, Italy (NA20)"
    pop = np.array([group_of(s) for s in people])
    f"{geno.shape[0]:,} variants × {geno.shape[1]} people", pd.Series(pop).value_counts().to_dict()
    return geno, people, pop, variants


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Hardy-Weinberg equilibrium

    With random mating and allele frequency $p$, genotypes occur in proportions $p^2,\ 2pq,\ q^2$. The test compares observed with expected counts:

    $$\chi^2=\sum_g\frac{(O_g-E_g)^2}{E_g}\ \sim\ \chi^2_1$$

    Strong departures usually mean a genotyping error, or that you have **mixed two populations** (the Wahlund effect: too few heterozygotes).
    Compare the pooled sample with a single population.
    """)


@app.cell
def _(mo, pop):
    hwe_group = mo.ui.dropdown(["Everyone pooled"] + sorted(set(pop)), value="Everyone pooled", label="People")
    hwe_group
    return (hwe_group,)


@app.cell(hide_code=True)
def _(C, geno, hwe_group, np, plt, pop, stats):
    _g = geno if hwe_group.value == "Everyone pooled" else geno[:, pop == hwe_group.value]
    _n = np.isfinite(_g).sum(1); _p = np.nansum(_g, 1) / (2 * _n); _het = (_g == 1).sum(1) / _n
    _o = np.stack([(_g == k).sum(1) for k in range(3)]); _e = np.stack([(1 - _p) ** 2, 2 * _p * (1 - _p), _p**2]) * _n
    _ok = (_p > 0.05) & (_p < 0.95); _chi = ((_o - _e) ** 2 / np.maximum(_e, 1e-9)).sum(0); _pv = stats.chi2.sf(_chi, 1)
    _fig, _ax = plt.subplots(figsize=(6.6, 4)); _x = np.linspace(0, 1, 100)
    _ax.hexbin(_p, _het, gridsize=70, cmap="Blues", bins="log", mincnt=1); _ax.plot(_x, 2 * _x * (1 - _x), color=C["orange"], lw=2, label="Expected 2pq")
    _ax.set(xlabel="Alternative allele frequency", ylabel="Observed heterozygosity", title=f"{(_pv[_ok] < 0.001).mean():.1%} of common variants fail at p < 0.001 (0.1% expected)"); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. PCA: finding the main axes of variation

    Standardise each variant to $x_{ij}=(g_{ij}-2p_i)/\sqrt{2p_iq_i}$. PCA looks for the direction $u$ (one weight per person) along which people differ most:

    $$\max_{\lVert u\rVert=1}\ u^\top\underbrace{\left(\tfrac1M X^\top X\right)}_{\text{relatedness matrix }K}u\ \Rightarrow\ Ku=\lambda u$$

    So principal components are eigenvectors of the person-by-person similarity matrix. **Power iteration** finds the top one: multiply a random vector by $K$ again and again. Each step
    stretches the component along the largest eigenvector most, so it wins. Press play to see order emerge from noise.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Why principal components are eigenvectors", [
        (r"\max_u\ u^\top Ku\quad\text{subject to}\quad u^\top u=1", "Find the unit direction with the most variance."),
        (r"\mathcal L=u^\top Ku-\lambda\,(u^\top u-1)", "Add the constraint with a Lagrange multiplier λ."),
        (r"\frac{\partial\mathcal L}{\partial u}=2Ku-2\lambda u=0", "Set the gradient to zero."),
        (r"Ku=\lambda u", "So u must be an eigenvector of K."),
        (r"u^\top Ku=\lambda\,u^\top u=\lambda", "The variance along u is its eigenvalue: take the largest one first."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Try PCA on your own points.** Paint with the brush; the two round arrows reset and undo. The arrows are the eigenvectors, scaled by $\sqrt\lambda$. What does a single far-away point do? What happens with two separate blobs, or a ring?
    """)


@app.cell
def _(mo, np):
    from wigglystuff import ScatterWidget

    _rng = np.random.default_rng(1); _a = _rng.normal(0, 1, (60, 2)) @ np.array([[70, 40], [0, 18]]) + [300, 180]
    own_points = mo.ui.anywidget(ScatterWidget([{"x": float(x), "y": float(y), "label": "a", "color": "#1f77b4"} for x, y in _a], width=560, height=340, n_classes=2))
    own_points
    return (own_points,)


@app.cell(hide_code=True)
def _(C, mo, np, own_points, plt):
    _d = own_points.value["data"]; mo.stop(len(_d) < 3, mo.callout("Draw at least three points.", kind="neutral"))
    _P = np.array([[p["x"], p["y"]] for p in _d], float); _m = _P.mean(0); _w, _v = np.linalg.eigh(np.cov(_P.T)); _fig, _ax = plt.subplots(figsize=(6, 3.6)); _ax.scatter(*_P.T, s=12, color=C["light"])
    for _i, _c in ((1, C["orange"]), (0, C["blue"])): _v[:, _i] *= np.sign(_v[np.abs(_v[:, _i]).argmax(), _i]); _q = _v[:, _i] * np.sqrt(max(_w[_i], 0)) * 2; _ax.annotate("", _m + _q, _m, arrowprops=dict(arrowstyle="->", color=_c, lw=3)); _ax.plot([], [], color=_c, lw=3, label=f"PC{2 - _i}: {_w[_i] / max(_w.sum(), 1e-9):.0%} of variance")
    _ax.set_aspect("equal", adjustable="datalim"); _ax.set(xlabel="x", ylabel="y"); _ax.legend(loc="upper left", bbox_to_anchor=(1, 1)); _fig


@app.cell
def _(geno, np):
    _p = np.nanmean(geno, 1) / 2
    _common = (_p > 0.05) & (_p < 0.95)
    X = (geno[_common] - 2 * _p[_common, None]) / np.sqrt(2 * _p * (1 - _p))[_common, None]
    X = np.nan_to_num(X)
    kinship = X.T @ X / len(X)
    eigval, eigvec = np.linalg.eigh(kinship); eigval, eigvec = eigval[::-1], eigvec[:, ::-1]
    return X, eigval, eigvec, kinship


@app.cell
def _(ui):
    power_it, _view = ui.play("Power iterations", 15, ms=600)
    _view
    return (power_it,)


@app.cell(hide_code=True)
def _(C, eigval, eigvec, kinship, np, people, plt, pop, power_it):
    _u = np.random.default_rng(0).normal(size=len(people))
    _it = int(power_it.value["value"])
    for _ in range(_it): _u = kinship @ _u; _u /= np.linalg.norm(_u)
    _u = _u / np.linalg.norm(_u); _groups = sorted(set(pop)); _mk = dict(zip(_groups, "osD^")); _col = dict(zip(_groups, [C["blue"], C["sky"], C["green"], C["orange"]]))
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for _g in _groups:
        _m = pop == _g; _ax[0].scatter(np.flatnonzero(_m), _u[_m], s=12, color=_col[_g], marker=_mk[_g])
        _ax[1].scatter(eigvec[_m, 0], eigvec[_m, 1], s=16, color=_col[_g], marker=_mk[_g], label=_g)
    _ax[0].set(xlabel="Person", ylabel="Weight", title=f"After {_it} iterations: |correlation with PC1| = {abs(_u @ eigvec[:, 0]):.2f}")
    _ax[1].set(xlabel=f"PC1 ({eigval[0] / eigval.sum():.1%} of variance)", ylabel=f"PC2 ({eigval[1] / eigval.sum():.1%})", title="Principal components"); _ax[1].legend(fontsize=8, loc="best"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    PC1 separates West African from European samples. These are only a few sampled groups from one chromosome: PCs describe this sample, they are not a natural classification of people.

    ## 4. Linkage disequilibrium

    Nearby variants are inherited together. The squared correlation $r^2$ between two variants measures how well one predicts the other. This makes GWAS possible with a subset of variants, and it is also why the top hit is often not the cause.
    """)


@app.cell
def _(geno, mo):
    ld_start = mo.ui.slider(0, geno.shape[0] - 400, step=100, value=12000, label="First variant", show_value=True, full_width=True)
    ld_start
    return (ld_start,)


@app.cell(hide_code=True)
def _(C, geno, ld_start, np, plt, pop, variants):
    _eur = pop != "Yoruba, Nigeria (NA18-NA19)"; _w = geno[ld_start.value:ld_start.value + 400]; _v = variants.pos[ld_start.value:ld_start.value + 400].to_numpy()
    def _r2(g):
        f = np.nanmean(g, 1) / 2; k = (f > 0.05) & (f < 0.95); return np.nan_to_num(np.corrcoef(np.nan_to_num(g[k], nan=1.0))) ** 2, _v[k]
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4))
    _m, _ps = _r2(_w[:, _eur]); _im = _ax[0].imshow(_m, cmap="Blues", vmin=0, vmax=1); _fig.colorbar(_im, ax=_ax[0], label="r²"); _ax[0].set(title=f"European samples, chr18:{_v[0] / 1e6:.2f}-{_v[-1] / 1e6:.2f} Mb", xlabel="Common variant", ylabel="Common variant")
    for _k, _l, _c in [(_eur, "European samples", C["blue"]), (~_eur, "Yoruba samples", C["orange"])]:
        _m, _ps = _r2(_w[:, _k]); _i, _j = np.triu_indices(len(_m), 1); _d = np.abs(_ps[_i] - _ps[_j]) / 1e3; _b = np.array([0, 2, 5, 10, 20, 40, 80, 160]); _y = [_m[_i, _j][(_d >= a) & (_d < b)].mean() if ((_d >= a) & (_d < b)).any() else np.nan for a, b in zip(_b[:-1], _b[1:])]
        _ax[1].plot(np.sqrt(np.maximum(_b[:-1], 1) * _b[1:]), _y, "o-", color=_c, label=_l)
    _ax[1].set(xscale="log", xlabel="Distance (kb)", ylabel="Mean r²", title="LD decays with distance", xticks=[1, 10, 100]); _ax[1].set_xticklabels(["1", "22", "100"]); _ax[1].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. GWAS, and how structure fools it

    For each variant fit $y=\beta_0+\beta g+\varepsilon$ and test $\beta=0$. We simulate a trait on these real genotypes, with one causal variant **and** an environmental
    difference between groups that has nothing to do with genetics. Any variant whose frequency differs between groups then looks associated.

    The **QQ plot** compares observed with expected p-values. The **genomic inflation factor** $\lambda_{GC}=\text{median}(\chi^2)/0.455$ should be close to 1.
    """)


@app.cell
def _(mo):
    gw = mo.ui.dictionary({"beta": mo.ui.slider(0, 1.5, step=0.1, value=0.7, label="Causal effect (sd per allele)", show_value=True), "env": mo.ui.slider(0, 2, step=0.1, value=1.0, label="Environmental group difference", show_value=True),
        "pcs": mo.ui.slider(0, 10, value=0, label="PCs used as covariates", show_value=True)})
    mo.hstack([gw["beta"], gw["env"], gw["pcs"]], justify="start", gap=2)
    return (gw,)


@app.cell
def _(X, eigvec, geno, gw, np, people, pop, stats, variants):
    gwas_pos = variants.pos[_common_mask := (np.nanmean(geno, 1) / 2 > 0.05) & (np.nanmean(geno, 1) / 2 < 0.95)].to_numpy()
    causal = 6000                                    # index of the variant that truly affects the trait
    _rng = np.random.default_rng(5)
    trait = gw["beta"].value * X[causal] * 0.6 + gw["env"].value * (pop == "Yoruba, Nigeria (NA18-NA19)") + _rng.normal(size=len(people))

    # Regress covariates out of trait and genotypes, then test every variant at once
    _Z = np.column_stack([np.ones(len(people)), eigvec[:, :gw["pcs"].value]])
    _Qz, _ = np.linalg.qr(_Z)
    _y = trait - _Qz @ (_Qz.T @ trait)
    _G = X - (X @ _Qz) @ _Qz.T
    _rr = (_G @ _y) / np.sqrt((_G**2).sum(1) * (_y @ _y) + 1e-12)
    _df = len(people) - _Z.shape[1] - 1
    gwas_chi2 = _df * _rr**2 / (1 - _rr**2)
    gwas_p = stats.f.sf(gwas_chi2, 1, _df)
    lambda_gc = np.median(gwas_chi2) / stats.chi2.ppf(0.5, 1)
    return causal, gwas_p, gwas_pos, lambda_gc


@app.cell(hide_code=True)
def _(C, causal, gwas_p, gwas_pos, lambda_gc, np, plt):
    _bon = 0.05 / len(gwas_p); _l = -np.log10(gwas_p); _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[2.4, 1])
    _ax[0].scatter(gwas_pos / 1e6, _l, s=3, color=C["grey"], rasterized=True); _hit = gwas_p < _bon; _ax[0].scatter(gwas_pos[_hit] / 1e6, _l[_hit], s=8, color=C["orange"], label="Passes Bonferroni")
    _ax[0].axhline(-np.log10(_bon), color=C["black"], lw=1, ls="--"); _ax[0].plot(gwas_pos[causal] / 1e6, _l[causal], "*", ms=14, color=C["blue"], label="Causal variant")
    _ax[0].set(xlabel="chr18 position (Mb)", ylabel="-log10 p", title=f"{_hit.sum():,} significant variants"); _ax[0].legend(loc="upper right"); _ax[0].margins(y=0.15)
    _e = -np.log10((np.arange(1, len(_l) + 1) - 0.5) / len(_l)); _ax[1].plot(_e, np.sort(_l)[::-1], ".", ms=3, color=C["blue"]); _ax[1].plot([0, _e.max()], [0, _e.max()], color=C["orange"]); _ax[1].set(xlabel="Expected -log10 p", ylabel="Observed", title=f"λGC = {lambda_gc:.2f}"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With 0 PCs, variants all along the chromosome are "significant" and $\lambda_{GC}$ is far above 1. Add one or two PCs: the false hits collapse and the real peak stays. Mixed models (BOLT-LMM, REGENIE, SAIGE) do the same with the
    whole kinship matrix. The peak is wide because of LD, and the causal variant need not be at its top.

    ## 6. Phasing and repeats: what read length buys

    Two heterozygous sites can be phased directly only if one read (or pair) covers both. If sites occur at rate $h$ per base, gaps between them are exponential, and a fragment of length $L$ bridges a gap with probability $1-e^{-hL}$.
    For a repeat of length $R$, only reads that span it plus an anchor $a$ on each side can measure it: depth of useful reads is $c\,(L-R-2a)/L$.
    """)


@app.cell
def _(mo):
    rl = mo.ui.dictionary({"het": mo.ui.slider(0.2, 2, step=0.1, value=0.8, label="Het sites per kb", show_value=True), "repeat": mo.ui.slider(30, 3000, step=30, value=300, label="Repeat length (bp)", show_value=True)})
    mo.hstack([rl["het"], rl["repeat"]], justify="start", gap=2)
    return (rl,)


@app.cell(hide_code=True)
def _(C, np, plt, rl):
    _L = np.logspace(2, 5, 200); _h = rl["het"].value / 1000; _R = rl["repeat"].value; _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4))
    _ax[0].semilogx(_L, 1 - np.exp(-_h * _L), color=C["blue"]); _ax[0].set(xlabel="Read or fragment length (bp)", ylabel="P(next het site is linked)", title="Phasing")
    _ax[1].semilogx(_L, 30 * np.maximum(0, _L - _R - 100) / _L, color=C["green"]); _ax[1].set(xlabel="Read length (bp)", ylabel="Spanning reads at 30x", title=f"Measuring a {_R} bp repeat")
    for _a in _ax:
        for _x, _t in [(150, "Illumina"), (15000, "HiFi")]: _a.axvline(_x, color=C["grey"], ls=":"); _a.text(_x, _a.get_ylim()[1], f" {_t}", va="top", fontsize=9)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Assembly with a de Bruijn graph

    Cut every read into $k$-mers. Make each $(k-1)$-mer a node and each $k$-mer an edge. The genome is then a path that uses every edge (an **Eulerian** path), which is easy to find, unlike the overlap problem.
    Repeats of length $k-1$ or more merge into one node, and the path becomes ambiguous. Type a sequence with a repeat, then change $k$.
    """)


@app.cell
def _(mo):
    dbg_seq = mo.ui.text("ATGGCGTGCAATGGCTT", label="Genome", max_length=40, full_width=True)
    dbg_k = mo.ui.slider(3, 9, value=4, label="k", show_value=True)
    dbg_err = mo.ui.checkbox(label="Add one read with a sequencing error")
    mo.hstack([dbg_seq, dbg_k, dbg_err], justify="start", gap=2, widths=[2, 1, 1])
    return dbg_err, dbg_k, dbg_seq


@app.cell
def _(dbg_err, dbg_k, dbg_seq, mo):
    from collections import Counter

    def de_bruijn(sequences, k):
        return Counter((s[i:i + k - 1], s[i + 1:i + k]) for s in sequences for i in range(len(s) - k + 1))

    def unitigs(edges):
        """Merge unbranched paths."""
        out, indeg = {}, Counter()
        for a, b in edges: out.setdefault(a, []).append(b); indeg[b] += 1
        simple = lambda n: indeg[n] == 1 and len(out.get(n, [])) == 1
        contigs = []
        for n in list(out):
            if not simple(n):
                for m in out[n]:
                    s = n + m[-1]
                    while simple(m): m = out[m][0]; s += m[-1]
                    contigs.append(s)
        return sorted(contigs, key=len, reverse=True)

    _g = "".join(b for b in dbg_seq.value.upper() if b in "ACGT")
    mo.stop(len(_g) <= dbg_k.value, mo.callout("Type a sequence longer than k, using A, C, G and T.", kind="warn"))
    _seqs = [_g] * 5
    if dbg_err.value:
        _m = len(_g) // 2; _seqs.append(_g[:_m] + ("A" if _g[_m] != "A" else "C") + _g[_m + 1:])
    dbg_edges = de_bruijn(_seqs, dbg_k.value)
    dbg_contigs = unitigs(dbg_edges)
    return dbg_contigs, dbg_edges


@app.cell(hide_code=True)
def _(dbg_contigs, dbg_edges, mo):
    _ids = {}
    for _a, _b in dbg_edges: _ids.setdefault(_a, f"n{len(_ids)}"); _ids.setdefault(_b, f"n{len(_ids)}")
    mo.vstack([mo.mermaid("graph LR\n" + "\n".join(f"  {_ids[a]}[{a}] -->|{n}| {_ids[b]}[{b}]" for (a, b), n in dbg_edges.items())),
               mo.md(f"**{len(dbg_contigs)} contig(s):** " + (", ".join(f"`{c}`" for c in dbg_contigs) or "none: the graph is a closed loop") + "\n\nNumbers on arrows are coverage. An error makes a side branch with coverage 1, which assemblers prune.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Contiguity is summarised by **N50**: the length such that contigs at least this long hold half of the assembly. How it grows with depth follows Lander and Waterman: with coverage $c$ you expect $Ne^{-c}$ gaps, but repeats cap the result no matter how deep you go.

    ## 8. Metagenomics: everything is relative

    A sequencer returns proportions, not amounts. If one species blooms, the *fraction* of all others falls even when nothing happened to them. The **centred log-ratio** removes this shared shift:
    $\operatorname{clr}(x)_i=\log x_i-\frac1D\sum_j\log x_j$. Diversity within a sample is often the Shannon index $H=-\sum p_i\log p_i$.
    """)


@app.cell
def _(mo):
    bloom = mo.ui.slider(1, 50, value=10, label="Species A grows by a factor of", show_value=True)
    mdepth = mo.ui.slider(2, 6, step=0.25, value=4, label="log10 reads per sample", show_value=True)
    mo.hstack([bloom, mdepth], justify="start", gap=2)
    return bloom, mdepth


@app.cell(hide_code=True)
def _(C, bloom, mdepth, mo, np, plt):
    _rng = np.random.default_rng(1); _abs = np.array([30, 25, 20, 12, 8, 5.0]); _new = _abs.copy(); _new[0] *= bloom.value; _s = list("ABCDEF")
    _n = int(10**mdepth.value); _k0, _k1 = _rng.multinomial(_n, _abs / _abs.sum()) + 0.5, _rng.multinomial(_n, _new / _new.sum()) + 0.5
    _clr = lambda v: np.log2(v) - np.log2(v).mean(); _rel = np.log2((_k1 / _k1.sum()) / (_k0 / _k0.sum())); _H = lambda v: -(v / v.sum() * np.log(v / v.sum())).sum()
    _fig, _ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for _a, _y, _t in zip(_ax, [np.log2(_new / _abs), _rel, _clr(_k1) - _clr(_k0)], ["Truth (absolute)", "Relative abundance", "Centred log-ratio"]): _a.bar(_s, _y, color=[C["orange"]] + [C["blue"]] * 5); _a.axhline(0, color="k", lw=0.8); _a.set(title=_t)
    _ax[0].set_ylabel("log2 fold change")
    mo.vstack([_fig, mo.md(f"Shannon diversity falls from {_H(_k0):.2f} to {_H(_k1):.2f}. CLR shrinks the false changes but does not remove them. Only an absolute measure (spike-in, qPCR, cell counts) can.")])


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A GWAS has λGC = 1.6 with one PC. What should you suspect first?", ["The trait has many causal variants, so all is well", "Remaining population structure or relatedness", "Too few variants", "Too strict a threshold"], 1,
                "Strong polygenicity can also raise λ in very large samples, and LD score regression separates the two. In a small study, structure is the first suspect."),
        ui.quiz("Your assembly breaks at every 5 kb transposon. What helps most?", ["Doubling Illumina depth", "A smaller k", "Reads longer than 5 kb", "Removing duplicates"], 2, "Only reads that span the repeat can show which flanks belong together."),
        mo.md("## Limits"), ui.limitations("10"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In section 5, move `causal` to a variant with a large frequency difference between groups. Do the PCs remove a real signal?
    2. Compute $F_{ST}=(H_T-H_S)/H_T$ per variant between Yoruba and European samples, and plot it along the chromosome.
    3. **Real tools:** PLINK2, REGENIE, SHAPEIT5, Beagle; hifiasm, Flye, SPAdes; Kraken2, MetaPhlAn, QIIME 2.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form10, view10 = panel.editor("P10")
    view10
    return (form10,)


@app.cell(hide_code=True)
def _(form10, panel):
    panel.result("P10", form10)


if __name__ == "__main__":
    app.run()
