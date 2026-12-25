import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="14 APEX-seq, CLIP, RNA structure")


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
    ui.header("14 · Where RNA is, what binds it, how it folds", 70, [
        "explain what APEX-seq labels, using a reaction-diffusion model",
        "analyse an APEX-seq experiment: labelled against control, then across compartments",
        "find the binding motif of an RNA-binding protein from real eCLIP crosslinks",
        "fold an RNA with a partition function and add SHAPE data",
    ], ["pcbp1_crosslinks", "chr21_regions", "chr21_hg38"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. APEX-seq: a one-minute snapshot of a neighbourhood

    The peroxidase **APEX2** is fused to a protein that sits in one place. Cells receive biotin-phenol, then H₂O₂ for about a minute. APEX2 turns biotin-phenol into short-lived radicals that attach biotin to nearby RNA and protein. Streptavidin pulls out the biotinylated RNA, which is sequenced.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    graph LR
      A[APEX2 fused to a<br>localised protein] --> B[Biotin-phenol<br>+ 1 min H2O2]
      B --> C[Radicals label<br>nearby RNA]
      C --> D[Quench, extract RNA]
      D --> E[Streptavidin<br>enrichment]
      E --> F[Library prep<br>poly-A or rRNA depletion]
      F --> G[Sequence]
      X[Control: no H2O2 or no APEX2] --> E
      D --> Y[Input RNA] --> F
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How near is "nearby"? Radicals diffuse with coefficient $D$ and die with lifetime $\tau$. At steady state, around a point source:

    $$D\nabla^2c=\frac c\tau\quad\Rightarrow\quad c(r)=\frac{A}{r}\,e^{-r/\lambda},\qquad\lambda=\sqrt{D\tau}$$

    RNA at distance $r$ is labelled at a rate proportional to $c(r)$, so after time $t$ the labelled fraction is $1-e^{-k\,c(r)\,t}$. Two lessons follow. The label falls off smoothly, with **no sharp edge**. And long labelling saturates near the enzyme while distant RNA keeps gaining, so *longer labelling reduces contrast*. Intact membranes block the radicals, which is why enclosed spaces such as the mitochondrial matrix give the cleanest data.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("How far does a radical get?", [
        (r"D\nabla^2c=\frac c\tau", "Steady state: what diffuses in balances what decays."),
        (r"\frac{D}{r}\frac{d^2(rc)}{dr^2}=\frac c\tau", "The Laplacian for a cloud that depends only on the distance r."),
        (r"u=rc\ \Rightarrow\ \frac{d^2u}{dr^2}=\frac{u}{D\tau}", "Substitute u = rc. The equation becomes one-dimensional."),
        (r"u=A\,e^{-r/\lambda},\qquad\lambda=\sqrt{D\tau}", "Keep the solution that vanishes far away."),
        (r"c(r)=\frac Ar\,e^{-r/\lambda}", "Divide by r. A longer lifetime or faster diffusion widens the cloud, but only as a square root."),
    ])


@app.cell
def _(mo):
    rad = mo.ui.dictionary({"lam": mo.ui.slider(5, 100, step=5, value=20, label="Labelling radius λ (nm)", show_value=True), "t": mo.ui.slider(-1.5, 2, step=0.1, value=1, label="log10 labelling time (min)", show_value=True), "mem": mo.ui.switch(value=False, label="Membrane at 60 nm")})
    mo.hstack([rad["lam"], rad["t"], rad["mem"]], justify="start", gap=2)
    return (rad,)


@app.cell(hide_code=True)
def _(C, np, plt, rad):
    _r = np.linspace(2, 200, 400); _f = lambda t: 1 - np.exp(-6 / _r * np.exp(-_r / rad["lam"].value) * (np.where(_r > 60, 0.01, 1) if rad["mem"].value else 1) * t)
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4)); _ax[0].plot(_r, _f(1.0), color=C["grey"], ls="--", label="1 min"); _ax[0].plot(_r, _f(10 ** rad["t"].value), color=C["orange"], label=f"{10 ** rad['t'].value:.2g} min"); _ax[0].set(xlabel="Distance from APEX2 (nm)", ylabel="Fraction of RNA labelled", ylim=(0, 1.02)); _ax[0].legend()
    if rad["mem"].value: _ax[0].axvline(60, color=C["black"], lw=2)
    _t = np.logspace(-1.5, 2, 60); _c = [(1 - np.exp(-6 / 10 * np.exp(-10 / rad["lam"].value) * t)) / (1 - np.exp(-6 / 100 * np.exp(-100 / rad["lam"].value) * (0.01 if rad["mem"].value else 1) * t)) for t in _t]; _ax[1].loglog(_t, _c, color=C["blue"]); _ax[1].axvline(10 ** rad["t"].value, color=C["orange"], ls=":"); _ax[1].set(xlabel="Labelling time (min)", ylabel="Contrast: label at 10 nm / 100 nm", title="Short labelling keeps contrast high"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rate constant and time scale are illustrative, not measured values.

    ## 2. An APEX-seq analysis

    By default this section uses a **simulated** experiment, because then we know which RNAs truly live where. Four constructs (mitochondrial matrix, ER membrane, nucleus, cytosol), each with two labelled and two control libraries.

    You can switch to the published counts of Fazal et al. 2019 (GSE116008). That file comes directly from NCBI GEO. *I could not reach GEO when building this notebook, so that path is untested. You choose the labelled and control columns yourself, because I could not check their names.*
    """)


@app.cell
def _(mo):
    apex_src = mo.ui.radio(["Simulated (known truth)", "Download GSE116008 from GEO"], value="Simulated (known truth)", label="Data")
    apex_src
    return (apex_src,)


@app.cell
def _(apex_src, data, mo, np, pd):
    CONSTRUCTS = ["Mito matrix", "ER membrane", "Nucleus", "Cytosol"]
    def simulate_apex(seed=0, n=4000):
        rng = np.random.default_rng(seed)
        kind = rng.choice(["Cytosolic mRNA", "Secreted / membrane mRNA", "Nuclear RNA", "Mitochondrial RNA"], n, p=[0.68, 0.22, 0.09, 0.01])
        where = {"Cytosolic mRNA": [0, .1, .15, .75], "Secreted / membrane mRNA": [0, .6, .15, .25], "Nuclear RNA": [0, 0, .9, .1], "Mitochondrial RNA": [1, 0, 0, 0]}
        loc = np.array([rng.dirichlet(np.array(where[k]) * 25 + 0.05) for k in kind])         # fraction of each RNA in each place
        abundance = np.exp(rng.normal(3, 1.6, n)); abundance[kind == "Mitochondrial RNA"] *= 30
        leak = np.array([[1, 0, 0, .01], [0, 1, .03, .25], [0, .03, 1, .05], [0, .3, .05, 1]])      # neighbours get some label
        length = np.exp(rng.normal(7.5, 0.6, n)) ; cols = {}
        for i, c in enumerate(CONSTRUCTS):
            label = 0.25 * (loc @ leak[i]) * (length / np.median(length)) ** 0.4                       # longer RNAs have more sites to label
            for lab, frac in (("labelled", label + 0.01), ("control", np.full(n, 0.01))):                  # 1% sticks to the beads regardless
                for r in (1, 2):
                    mu = abundance * frac * np.exp(rng.normal(0, 0.12, n)); cols[f"{c}|{lab}|{r}"] = rng.poisson(mu / mu.sum() * 2e6)
        return pd.DataFrame(cols, index=[f"gene{i}" for i in range(n)]), pd.Series(kind, index=[f"gene{i}" for i in range(n)], name="class")

    apex_sim, apex_class = simulate_apex()
    if apex_src.value.startswith("Simulated"):
        apex_counts = apex_sim
    else:
        try:
            _path = data.download(data.GEO_APEX, data.DATA_DIR / data.GEO_APEX.split("/")[-1], timeout=30)
            _t = pd.read_csv(_path, sep=None, engine="python"); _id = [c for c in _t if _t[c].dtype == object]
            _t.index = _t[_id[0]].astype(str) if _id else _t.index.astype(str); apex_counts = _t.select_dtypes("number"); apex_counts = apex_counts[~apex_counts.index.duplicated()]
        except Exception as _err:
            mo.stop(True, mo.callout(mo.md(f"Could not load the GEO file (`{type(_err).__name__}: {str(_err)[:200]}`). Switch back to the simulated data, or put the file in `data/` by hand."), kind="danger"))
    mo.ui.table(apex_counts.head(100).reset_index(), selection=None, page_size=4, show_column_summaries=False)
    return CONSTRUCTS, apex_class, apex_counts, apex_sim


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 1: labelled against control

    Some RNA always sticks to the beads. So the first question is whether an RNA is enriched over the **no-label control of the same construct**. We use log counts per million and a moderated t-statistic, which steadies the variance estimate by borrowing from all genes (the limma idea): $\tilde s_g^2=\dfrac{d_0s_0^2+d\,s_g^2}{d_0+d}$.
    """)


@app.cell
def _(apex_counts, apex_src, mo):
    _c = list(apex_counts.columns)
    if apex_src.value.startswith("Simulated"):
        _la = [x for x in _c if x.startswith("ER membrane|lab")]; _co = [x for x in _c if x.startswith("ER membrane|con")]
    else: _la, _co = [], []
    lab_cols = mo.ui.multiselect(_c, value=_la, label="Labelled samples"); ctl_cols = mo.ui.multiselect(_c, value=_co, label="Control samples")
    mo.vstack([lab_cols, ctl_cols])
    return ctl_cols, lab_cols


@app.cell
def _(apex_counts, ctl_cols, lab_cols, mo, np, pd, stats, ui):
    def enrichment(counts, lab, ctl, d0=4, min_count=10):
        """log2 fold enrichment with a moderated t-test."""
        x = counts[lab + ctl]; x = x[(x >= min_count).sum(axis=1) >= min(len(lab), len(ctl))]
        # Median-of-ratios would assume most genes are unchanged, which is false here, so we scale by library size only
        y = np.log2(x / x.sum() * 1e6 + 0.5); a, b = y[lab], y[ctl]; d = len(lab) + len(ctl) - 2
        s2 = (((a.sub(a.mean(axis=1), axis=0)) ** 2).sum(axis=1) + ((b.sub(b.mean(axis=1), axis=0)) ** 2).sum(axis=1)) / d
        s2m = (d0 * s2.median() + d * s2) / (d0 + d); lfc = a.mean(axis=1) - b.mean(axis=1); t = lfc / np.sqrt(s2m * (1 / len(lab) + 1 / len(ctl)))
        p = 2 * stats.t.sf(np.abs(t), d + d0); return pd.DataFrame({"mean": y.mean(axis=1), "log2FE": lfc, "p": p, "FDR": ui.bh(p)})

    mo.stop(len(lab_cols.value) < 2 or len(ctl_cols.value) < 2, mo.callout("Choose at least two labelled and two control columns.", kind="warn"))
    apex_res = enrichment(apex_counts, list(lab_cols.value), list(ctl_cols.value))
    apex_cut = mo.ui.slider(0, 4, step=0.1, value=0.7, label="Minimum log2 enrichment", show_value=True)
    apex_cut
    return apex_cut, apex_res, enrichment


@app.cell(hide_code=True)
def _(C, apex_class, apex_cut, apex_res, apex_src, np, plt):
    _known = apex_src.value.startswith("Simulated"); _hit = (apex_res.FDR < 0.05) & (apex_res.log2FE > apex_cut.value); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); _pal = {"Cytosolic mRNA": C["light"], "Secreted / membrane mRNA": C["orange"], "Nuclear RNA": C["blue"], "Mitochondrial RNA": C["green"]}; _mk = dict(zip(_pal, "osD^"))
    if _known:
        _cl = apex_class[apex_res.index]
        for _k, _v in _pal.items(): _m = _cl == _k; _ax[0].scatter(apex_res["mean"][_m], apex_res.log2FE[_m], s=6, color=_v, marker=_mk[_k], label=_k)
        _ax[0].legend(fontsize=7, markerscale=2); _th = np.linspace(-3, 6, 80); _pos = _cl == "Secreted / membrane mRNA"; _neg = _cl == "Cytosolic mRNA"; _ax[1].plot([(apex_res.log2FE[_neg] > t).mean() for t in _th], [(apex_res.log2FE[_pos] > t).mean() for t in _th], color=C["purple"]); _ax[1].plot((apex_res.log2FE[_neg] > apex_cut.value).mean(), (apex_res.log2FE[_pos] > apex_cut.value).mean(), "o", ms=9, color=C["orange"], label="Your cut-off"); _ax[1].plot([0, 1], [0, 1], color=C["grey"], lw=0.8); _ax[1].set(xlabel="Cytosolic mRNAs called (false)", ylabel="Secretory mRNAs called (true)", title="Choosing the cut-off with known genes"); _ax[1].legend()
    else: _ax[0].scatter(apex_res["mean"], apex_res.log2FE, s=4, color=C["light"]); _ax[0].scatter(apex_res["mean"][_hit], apex_res.log2FE[_hit], s=5, color=C["orange"]); _ax[1].hist(apex_res.log2FE, bins=80, color=C["blue"]); _ax[1].set(xlabel="log2 enrichment", ylabel="Genes")
    _ax[0].axhline(apex_cut.value, color="k", ls="--", lw=1); _ax[0].set(xlabel="Mean log2 CPM", ylabel="log2 labelled / control", title=f"{_hit.sum():,} enriched RNAs"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Real studies choose the cut-off the same way: take RNAs known to be in the compartment (such as mRNAs of secreted proteins at the ER) and RNAs known to be absent, and pick the threshold that separates them best.

    Two traps are visible. The ER construct also labels some cytosolic RNA, since its enzyme faces the cytosol. And enrichment in counts per million is **relative**: controls contain little RNA, so if the labelled library is dominated by one RNA class, others look depleted.

    ### Step 2: compare compartments

    Nearby compartments share label. A **ratiometric** comparison, ER against cytosol, cancels labelling that both receive, along with length and sequence effects. Pick the two axes.
    """)


@app.cell
def _(CONSTRUCTS, mo):
    rx = mo.ui.dropdown(CONSTRUCTS, value="Cytosol", label="x: construct"); ry = mo.ui.dropdown(CONSTRUCTS, value="ER membrane", label="y: construct")
    mo.hstack([rx, ry], justify="start", gap=2)
    return rx, ry


@app.cell
def _(CONSTRUCTS, apex_sim, enrichment, pd):
    fold = pd.DataFrame({c: enrichment(apex_sim, [f"{c}|labelled|1", f"{c}|labelled|2"], [f"{c}|control|1", f"{c}|control|2"], min_count=5).log2FE for c in CONSTRUCTS}).dropna()
    return (fold,)


@app.cell(hide_code=True)
def _(C, CONSTRUCTS, apex_class, fold, plt, rx, ry):
    _cl = apex_class[fold.index]; _pal = {"Cytosolic mRNA": C["light"], "Secreted / membrane mRNA": C["orange"], "Nuclear RNA": C["blue"], "Mitochondrial RNA": C["green"]}; _mk = dict(zip(_pal, "osD^")); _fig, _ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for _k, _v in _pal.items(): _m = _cl == _k; _ax[0].scatter(fold[rx.value][_m], fold[ry.value][_m], s=6, color=_v, marker=_mk[_k], label=_k)
    _ax[0].set(xlabel=f"log2 enrichment, {rx.value}", ylabel=f"log2 enrichment, {ry.value}", title="Classes separate in two dimensions (simulated)"); _ax[0].legend(fontsize=7, markerscale=2)
    _o = _cl.sort_values(kind="stable").groupby(_cl).head(150).index; _im = _ax[1].imshow(fold.loc[_o].clip(-3, 3), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest"); _ax[1].set_xticks(range(4), CONSTRUCTS, fontsize=8); _p = 0; _tk = []
    for _k in _cl[_o].unique(): _n = (_cl[_o] == _k).sum(); _tk.append((_p + _n / 2, _k)); _p += _n; _ax[1].axhline(_p - 0.5, color="k", lw=0.8)
    _ax[1].set_yticks([t for t, _ in _tk], [k.replace(" / ", "/\n") for _, k in _tk], fontsize=8); _fig.colorbar(_im, ax=_ax[1], label="log2 enrichment"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Library prep still matters after the pull-down.** Poly(A) selection removes non-polyadenylated RNA, so the nucleolus or nascent transcripts would look empty. rRNA depletion keeps them, at the cost of depth.

    **Proximity is not binding.** An RNA next to APEX2 may simply pass by. Contact needs crosslinking, which is what CLIP provides.

    Related: **fractionation RNA-seq** measures $\log_2(\text{nuclear}/\text{cytoplasmic})$, but fractions contain different *amounts* of RNA. If 20% of RNA is nuclear, a ratio of 1 in TPM means only 20% of that transcript is nuclear: fraction $=\dfrac{0.2R}{0.2R+0.8}$ for a TPM ratio $R$.
    **RIP-seq** pulls down a protein with its RNA without crosslinking to a base, so it gives transcript lists but no binding sites.

    ## 3. CLIP: contact at single-base resolution

    UV light fuses protein to RNA at zero distance. After digestion a stub of protein remains, and reverse transcriptase stops there, so the read start marks the crosslinked base. Real data: PCBP1 eCLIP in HepG2 cells, chromosome 21.
    """)


@app.cell
def _(data, io, pd):
    files = data.fetch_many("pcbp1_crosslinks", "chr21_regions", "chr21_hg38")
    xl = pd.read_csv(files["pcbp1_crosslinks"], sep="\t", header=None, names=["chrom", "start", "end", "name", "score", "strand"])
    regions = pd.read_csv(files["chr21_regions"], sep="\t", header=None, usecols=[2, 3, 4, 6], names=["type", "start", "end", "strand"])
    chr21 = next(iter(io.read_fasta(files["chr21_hg38"]).values())).upper()
    xl_rrna = xl.start.between(8_100_000, 9_100_000)
    f"{len(xl):,} crosslink positions, {int(xl.score.sum()):,} events, of which {xl.score[xl_rrna].sum() / xl.score.sum():.0%} lie in the rRNA repeats at 8.1-9.1 Mb"
    return chr21, regions, xl, xl_rrna


@app.cell
def _(np, pd, regions, xl, xl_rrna):
    def region_of(pos, strand):
        out = np.full(len(pos), "none", dtype=object)
        for s in "+-":
            r = regions[regions.strand == s].sort_values("start"); i = np.searchsorted(r.start.to_numpy() - 1, pos[strand == s], "right") - 1
            ok = (i >= 0) & (pos[strand == s] < r.end.to_numpy()[i]); lab = np.where(ok, r.type.to_numpy()[i], "none"); out[strand == s] = lab
        return out
    xl["region"] = region_of(xl.start.to_numpy(), xl.strand.to_numpy())
    _len = regions.assign(w=regions.end - regions.start).groupby("type").w.sum()
    region_tab = pd.DataFrame({"events": xl[~xl_rrna].groupby("region").score.sum(), "kb": _len / 1e3}).dropna()
    region_tab["per kb"] = region_tab.events / region_tab.kb; region_tab["enrichment"] = region_tab["per kb"] / (region_tab.events.sum() / region_tab.kb.sum())
    return (region_tab,)


@app.cell(hide_code=True)
def _(C, plt, region_tab):
    _t = region_tab.sort_values("enrichment"); _fig, _ax = plt.subplots(1, 2, figsize=(10, 3)); _ax[0].barh(_t.index, _t.events, color=C["blue"]); _ax[0].set(xlabel="Crosslink events", title="Raw counts favour big regions"); _ax[1].barh(_t.index, _t.enrichment, color=C["orange"]); _ax[1].axvline(1, color="k", lw=0.8); _ax[1].set(xlabel="Density relative to all of chr21", title="Corrected for region length"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These panels leave out the rRNA repeats. The annotation covers only some transcripts, so "intergenic" here also contains unannotated genes. The density correction handles length but not *expression*: more abundant RNA gives more crosslinks. A size-matched input library is the proper control.

    ### Which sequence does PCBP1 prefer? The background decides

    Count every $k$-mer near the crosslinks and divide by a background. This looks harmless, but the answer depends heavily on two choices. Try all combinations:

    1. **Ribosomal RNA.** Chromosome 21's short arm carries rRNA gene copies near 8.2-9.0 Mb. rRNA is so abundant that it contaminates every CLIP library. Almost a third of all events here fall in that one spot.
    2. **The background.** Random positions in the transcripts differ from binding sites in GC content and exon content. The **flanks of the same sites** (60-150 nt away) share both, so what remains is specific to the contact point.

    For each $k$-mer the score is $z=\dfrac{n_{near}-E}{\sqrt{E+1}}$, where $E$ is the count expected from the background frequency.
    """)


@app.cell
def _(mo):
    clip = mo.ui.dictionary({"rrna": mo.ui.switch(value=True, label="Remove the rRNA region"), "bg": mo.ui.radio(["Flanks of the same sites", "Uniform base frequencies"], value="Flanks of the same sites", label="Background"), "k": mo.ui.slider(3, 6, value=4, label="k", show_value=True)})
    mo.hstack([clip["rrna"], clip["bg"], clip["k"]], justify="start", gap=3)
    return (clip,)


@app.cell
def _(chr21, clip, np, pd, xl):
    _enc = np.full(256, 4); _enc[[65, 67, 71, 84]] = range(4); _codes = _enc[np.frombuffer(chr21.encode(), np.uint8)]
    HALF = 150
    def site_matrix(d):
        """Sequence around each crosslink, read 5' to 3' on the RNA strand (A, C, G, U = 0..3)."""
        p, s = d.start.to_numpy(), d.strand.to_numpy(); m = _codes[p[:, None] + np.arange(-HALF, HALF + 1)]; r = _codes[p[:, None] + np.arange(HALF, -HALF - 1, -1)]
        m[s == "-"] = np.where(r[s == "-"] < 4, 3 - r[s == "-"], 4); return m[(m < 4).all(1)]

    _use = xl[(xl.start > 1e6) & (~xl.start.between(8_100_000, 9_100_000) | (not clip["rrna"].value))]
    if not clip["rrna"].value: _use = _use.loc[_use.index.repeat(_use.score.clip(upper=50))]       # count events, so the abundant repeats show their weight
    clip_sites = site_matrix(_use); _k = clip["k"].value
    _ids = sum(clip_sites[:, i:clip_sites.shape[1] - _k + 1 + i] * 4 ** (_k - 1 - i) for i in range(_k)); _off = np.arange(_ids.shape[1]) - HALF
    _near = np.bincount(_ids[:, np.abs(_off) <= 20].ravel(), minlength=4**_k); _far = np.bincount(_ids[:, np.abs(_off) >= 60].ravel(), minlength=4**_k)
    _exp = _far / _far.sum() * _near.sum() if clip["bg"].value.startswith("Flanks") else np.full(4**_k, _near.sum() / 4**_k)
    kmer_enr = pd.DataFrame({"kmer": ["".join("ACGU"[(i // 4**j) % 4] for j in range(_k - 1, -1, -1)) for i in range(4**_k)], "observed": _near, "expected": _exp.round(1), "log2 ratio": np.log2((_near + 3) / (_exp + 3)), "z": (_near - _exp) / np.sqrt(_exp + 1)}).sort_values("z", ascending=False)
    return HALF, clip_sites, kmer_enr


@app.cell(hide_code=True)
def _(C, HALF, clip_sites, kmer_enr, np, plt):
    _top = kmer_enr.head(12)[::-1]; _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); _ax[0].barh(_top.kmer, _top.z, color=[C["blue"] if s.count("C") >= len(s) / 2 else C["light"] for s in _top.kmer]); _ax[0].set(xlabel="z-score near the crosslink", title=f"{len(clip_sites):,} sites (blue: at least half C)"); _x = np.arange(-HALF, HALF + 1); _sm = lambda v: np.convolve(v, np.ones(5) / 5, "same")
    for _b, _c, _ls, _l in [(0, C["green"], ":", "A"), (1, C["blue"], "-", "C"), (2, C["gold"], "-.", "G"), (3, C["orange"], "--", "U")]: _ax[1].plot(_x, _sm((clip_sites == _b).mean(0)), color=_c, ls=_ls, label=_l)
    _ax[1].axvline(0, color="k", lw=0.8); _ax[1].set(xlabel="Distance from crosslink (nt)", ylabel="Base frequency", xlim=(-140, 140)); _ax[1].legend(ncols=4, fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With rRNA removed and the flank background, C-rich $k$-mers such as `UCCC`, `CCCU` and `CCCC` lead. PCBP stands for *poly(C)-binding protein*, so the data recover the name. Now try the uniform background: `UUUU` appears near the top, because introns are U-rich. Keep the rRNA and `GGGG` or purine-rich $k$-mers climb instead. Note that these misleading scores are *higher* (z above 100, against about 20). A big z-score only says that the background was wrong for some reason.
    Look at the crosslink itself too: U is enriched exactly at position 0. That is UV chemistry, not binding preference. The effect is moderate: U makes up about 39% of the bases at position 0 against 25% on average, a 1.6-fold rise, which is normal for one chromosome of unfiltered sites.

    ## 4. RNA structure: from sequence to pairing probabilities

    An RNA can fold in many ways. Each structure $S$ has a free energy $E(S)$ and occurs with Boltzmann probability $e^{-E/RT}/Z$. The **partition function** $Z=\sum_Se^{-E(S)/RT}$ covers exponentially many structures, yet dynamic programming computes it in $O(N^3)$ time.
    Let $Z_{ij}$ be the sum over structures of the segment $i\dots j$. Base $j$ is either unpaired or pairs with some $k$:

    $$Z_{ij}=Z_{i,j-1}+\sum_{k=i}^{j-4}Z_{i,k-1}\,e^{-\epsilon_{kj}/RT}\,Z_{k+1,j-1}$$

    **SHAPE** reagents react with flexible (mostly unpaired) nucleotides. Reactivity $r_i$ becomes a pseudo-energy $\Delta G_i=m\ln(r_i+1)+b$, added to every pair that uses nucleotide $i$. High reactivity makes pairing expensive.
    """)


@app.cell
def _(mo):
    fold_ui = mo.ui.dictionary({"seq": mo.ui.text("GGGAAACGCUUCGGCGAAACCCAAUGGCUACGAAAGUAGCCA", label="RNA (up to 70 nt)", max_length=70, full_width=True), "temp": mo.ui.slider(10, 90, value=37, label="Temperature (°C)", show_value=True), "shape": mo.ui.switch(value=False, label="Add simulated SHAPE data"), "m": mo.ui.slider(0, 4, step=0.2, value=2, label="SHAPE slope m (kcal/mol)", show_value=True)})
    mo.vstack([fold_ui["seq"], mo.hstack([fold_ui["temp"], fold_ui["shape"], fold_ui["m"]], justify="start", gap=2)])
    return (fold_ui,)


@app.cell
def _(fold_ui, mo, np):
    PAIR_E = {"GC": -3.0, "CG": -3.0, "AU": -2.0, "UA": -2.0, "GU": -1.0, "UG": -1.0}

    def pair_probabilities(seq, temp=37.0, react=None, m=2.0, b=-0.6, init=1.8):
        """Pairing probabilities from a simplified energy model: a stacking bonus and a cost to open each helix."""
        n = len(seq); beta = 1 / (0.0019872 * (temp + 273.15)); pen = np.zeros(n) if react is None else m * np.log(react + 1) + b
        scale = 1 - (temp - 37) / 45                                         # crude: pairs weaken with heat and vanish near 82 °C
        ok = lambda i, j: seq[i] + seq[j] in PAIR_E and j - i > 3
        bz = lambda e: np.exp(-e * beta)
        Q = np.ones((n + 2, n + 2)); B = np.zeros((n + 2, n + 2))             # Q: any structure on i..j; B: i pairs with j
        q = lambda i, j: Q[i, j] if j >= i else 1.0
        stack = lambda i, j: bz(PAIR_E[seq[i] + seq[j]] * scale + pen[i] + pen[j])
        for d in range(4, n):
            for i in range(n - d):
                j = i + d
                if ok(i, j):
                    inner = q(i + 1, j - 1); s = B[i + 1, j - 1]
                    B[i, j] = stack(i, j) * (s + (inner - s) * bz(init))      # continue a helix, or start one at a cost
                Q[i, j] = q(i, j - 1) + sum(q(i, k - 1) * B[k, j] for k in range(i, j - 3) if B[k, j])
        # Probabilities by stochastic sampling of structures: easy to read, and it shows the ensemble
        rng = np.random.default_rng(0); P = np.zeros((n, n)); samples = 400
        for _ in range(samples):
            todo = [(0, n - 1, False)]
            while todo:
                i, j, paired = todo.pop()
                if paired:                                                     # i-j is a pair: look inside
                    P[i, j] += 1; s = B[i + 1, j - 1]; o = (q(i + 1, j - 1) - s) * bz(init)
                    if rng.random() * (s + o) < s: todo.append((i + 1, j - 1, True)); continue
                    a, c, closed = i + 1, j - 1, True                          # not stacked: exclude the pair (i+1, j-1)
                else: a, c, closed = i, j, False
                while c - a >= 4:
                    w = [q(a, c - 1)] + [0.0 if (closed and k == a and c == j - 1) else q(a, k - 1) * B[k, c] for k in range(a, c - 3)]
                    r = rng.random() * sum(w); x = int(np.searchsorted(np.cumsum(w), r))
                    if x == 0: c -= 1; closed = False if c != j - 1 else closed; continue
                    k = a + x - 1; todo.append((k, c, True)); c = k - 1; closed = False
        return P / samples, -np.log(Q[0, n - 1]) / beta

    _seq = "".join(b for b in fold_ui["seq"].value.upper().replace("T", "U") if b in "ACGU")
    mo.stop(len(_seq) < 10, mo.callout("Enter at least 10 bases.", kind="warn"))
    _P0, _ = pair_probabilities(_seq, 37)                                      # the "true" fold used to simulate reactivity
    _rng = np.random.default_rng(1); _paired = (_P0 + _P0.T).sum(1)
    rna_seq = _seq; shape_react = np.where(_rng.random(len(_seq)) < _paired, _rng.exponential(0.12, len(_seq)), _rng.exponential(0.9, len(_seq)) + 0.2)
    bpp, ensemble_g = pair_probabilities(_seq, fold_ui["temp"].value, shape_react if fold_ui["shape"].value else None, fold_ui["m"].value)
    return bpp, ensemble_g, rna_seq, shape_react


@app.cell(hide_code=True)
def _(C, bpp, ensemble_g, mo, np, plt, rna_seq, shape_react):
    from matplotlib.patches import Arc
    _n = len(rna_seq); _fig, _ax = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, height_ratios=[2.4, 1])
    for _i in range(_n):
        for _j in range(_i + 1, _n):
            if bpp[_i, _j] > 0.03: _ax[0].add_patch(Arc(((_i + _j) / 2, 0), _j - _i, _j - _i, theta1=0, theta2=180, color=C["blue"], lw=0.5 + 2.5 * bpp[_i, _j], alpha=max(0.15, bpp[_i, _j])))
    _db = ["."] * _n
    for _i, _j in zip(*np.where(bpp > 0.5)): _db[_i], _db[_j] = "(", ")"
    _ax[0].set(xlim=(-1, _n), ylim=(0, _n / 2), yticks=[], title=f"Pairs with probability above 3%. Ensemble free energy {ensemble_g:.1f} kcal/mol"); _ax[0].spines["left"].set_visible(False)
    _ax[1].bar(range(_n), shape_react, color=[C["orange"] if r > 0.7 else C["gold"] if r > 0.35 else C["grey"] for r in shape_react]); _ax[1].set_xticks(range(_n), list(rna_seq), fontsize=8); _ax[1].set(ylabel="Simulated SHAPE\nreactivity")
    mo.vstack([_fig, mo.md(f"```\n{rna_seq}\n{''.join(_db)}\n```")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This energy model is deliberately simple (pair strengths plus a helix-opening cost). ViennaRNA and RNAstructure use hundreds of measured parameters. In the mutational profiling version (SHAPE-MaP) reactivity comes from mutation rates: $r_i\propto\text{mut}_{\text{treated}}-\text{mut}_{\text{untreated}}$. With depth $n$, its error is about $\sqrt{p/n}$, so a 1% background rate needs thousands of reads per base.

    ## 5. m6A: enrichment must be compared with input

    MeRIP-seq pulls down fragments that contain m6A with an antibody. IP reads scale with expression × methylation, so changes must be judged after dividing by input. In a GLM this is the **interaction** term: $\log\mu=\beta_0+\beta_{IP}+\beta_{cond}+\beta_{IP:cond}$.
    """)


@app.cell
def _(mo):
    m6 = mo.ui.dictionary({"expr": mo.ui.slider(-3, 3, step=0.25, value=1.5, label="log2 change in expression", show_value=True), "meth": mo.ui.slider(-3, 3, step=0.25, value=0, label="log2 change in methylation", show_value=True)})
    mo.hstack([m6["expr"], m6["meth"]], justify="start", gap=2)
    return (m6,)


@app.cell(hide_code=True)
def _(C, m6, np, plt):
    _x = np.arange(400); _pk = np.exp(-0.5 * ((_x - 200) / 40) ** 2); _e = 2.0 ** m6["expr"].value; _m = 2.0 ** m6["meth"].value; _fig, _ax = plt.subplots(1, 3, figsize=(11, 2.8), width_ratios=[1, 1, 0.8])
    for _a, _ex, _me, _t in [(_ax[0], 1, 1, "Control"), (_ax[1], _e, _m, "Treated")]: _a.fill_between(_x, 10 * _ex * (0.3 + 4 * _me * _pk), color=C["purple"], alpha=0.6, lw=0, label="IP"); _a.fill_between(_x, 10 * _ex * np.ones(400), color=C["grey"], alpha=0.7, lw=0, label="Input"); _a.set(title=_t, xlabel="Position (nt)", ylim=(0, 48 * max(1, _e * _m, _e)))
    _ax[0].set_ylabel("Coverage"); _ax[0].legend(fontsize=8); _r = [np.log2(_e * (0.3 + 4 * _m) / 4.3), np.log2((0.3 + 4 * _m) / 4.3)]; _ax[2].bar(["IP only\n(wrong)", "IP / input\n(right)"], _r, color=[C["orange"], C["green"]]); _ax[2].axhline(0, color="k", lw=0.8); _ax[2].set(ylabel="Apparent log2 change", ylim=(min(-1, *_r) - 0.3, max(1, *_r) + 0.3)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Direct RNA sequencing** reads m6A and other marks from the electrical signal, on single molecules, and gives the *fraction* modified. It needs a model trained for each modification and, ideally, an unmodified control.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("An RNA is enriched by APEX2 at the ER membrane and equally by APEX2 in the cytosol. What is the best conclusion?", ["It is an ER RNA", "It is mainly cytosolic, near enough to the ER surface to be labelled", "It binds APEX2", "The labelling failed"], 1, "The ER enzyme faces the cytosol. Only the ratio between the two constructs tells ER-bound from cytosolic RNA."),
        ui.quiz("Which control removes RNA that sticks to streptavidin beads on its own?", ["Input RNA", "A second compartment", "The no-H2O2 (unlabelled) control", "Spike-ins"], 2, "It goes through the same pull-down without any biotinylation."),
        ui.quiz("A crosslink peak lies in a very highly expressed mRNA. What do you need before calling it a strong binding site?", ["More PCR", "Size-matched input", "Longer reads", "A different antibody"], 1, "Input shows how many reads that position gives without specific enrichment."),
        mo.md("## Limits"), ui.limitations("19"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In `simulate_apex`, raise the bead background from 1% to 10%. Which RNA class becomes hardest to call?
    2. In `enrichment`, normalise by the median ratio instead of library size. What goes wrong for the mitochondrial matrix?
    3. Repeat the CLIP analysis for introns only, then for 3' UTRs only. Is the motif the same?
    4. **Real tools:** DESeq2 with a labelled-by-compartment design; CLIPper, Skipper, PureCLIP, PEKA; ViennaRNA, RNAstructure, ShapeMapper2, DREEM; exomePeak2, m6Anet, modkit.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form19, view19 = panel.editor("P19")
    view19
    return (form19,)


@app.cell(hide_code=True)
def _(form19, panel):
    panel.result("P19", form19)


if __name__ == "__main__":
    app.run()
