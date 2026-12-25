import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="06 How RNA library prep shapes your data",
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
    return C, data, io, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("06 · How RNA library prep shapes your data", 50, [
        "predict which RNAs and which parts of a transcript each prep will show",
        "choose between CPM, RPKM and TPM, and know when length correction is wrong",
        "see how a wrong strand setting destroys counts",
        "recognise when normalisation hides a global change, and what spike-ins fix",
    ], ["smallrna_reads", "mirna_mature"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One gene, five preps

    Below is one gene with two introns. The sliders set how intact the RNA is and how much unspliced pre-mRNA is present. The model behind each track:

    - **Poly(A):** a fragment is captured only if it is still attached to the tail. With breaks at rate $\lambda$ per kb, a base at distance $d$ from the 3' end survives with probability $e^{-\lambda d}$. This is where 3' bias comes from.
    - **rRNA depletion:** fragments are kept wherever they are, so degradation does not tilt coverage. Pre-mRNA adds intronic signal.
    - **3' tag:** one short fragment next to the tail, whatever the transcript length.
    - **Full-length cDNA:** needs an unbroken molecule and reverse transcriptase that reaches the 5' end, so both effects multiply.
    - **Exome capture:** probes pull down fragments from targeted exons, even from broken RNA.
    """)


@app.cell
def _(mo):
    prep = mo.ui.dictionary({"breaks": mo.ui.slider(0, 3, step=0.1, value=0.3, label="RNA breaks per kb (0 = intact, 2+ = FFPE-like)", show_value=True),
        "pre": mo.ui.slider(0, 0.6, step=0.05, value=0.2, label="Pre-mRNA fraction of molecules", show_value=True)})
    mo.hstack([prep["breaks"], prep["pre"]], justify="start", gap=2)
    return (prep,)


@app.cell
def _(np):
    exons = [(0, 600), (1800, 2300), (3600, 6000)]              # genomic coordinates of the toy gene
    is_exon = np.zeros(6000, bool)
    for _a, _b in exons: is_exon[_a:_b] = True
    mrna_pos = np.cumsum(is_exon) - 1
    mrna_len = is_exon.sum()
    d_mrna = (mrna_len - mrna_pos) / 1000                       # kb from the 3' end along the mRNA
    d_pre = (6000 - np.arange(6000)) / 1000                     # and along the pre-mRNA

    def tracks(breaks, pre):
        attached_m, attached_p = np.exp(-breaks * d_mrna) * is_exon, np.exp(-breaks * d_pre)
        rt = np.exp(-0.15 * d_mrna)                             # chance that reverse transcriptase gets this far
        return {
            "Poly(A) selection": (1 - pre) * attached_m,        # most pre-mRNA has no tail yet
            "rRNA depletion": (1 - pre) * is_exon + pre,
            "3' tag": (1 - pre) * np.where(is_exon & (d_mrna < 0.35), np.exp(-breaks * 0.2), 0),
            "Full-length cDNA": (1 - pre) * attached_m * rt,
            "Exome capture": ((1 - pre) + pre) * is_exon * 0.9,
        }

    return exons, is_exon, tracks


@app.cell(hide_code=True)
def _(C, exons, plt, prep, tracks, ui):
    _t = tracks(**prep.value); _fig, _ax = plt.subplots(len(_t) + 1, 1, figsize=(10, 6), sharex=True, height_ratios=[0.5] + [1] * len(_t))
    _ax[0].plot([0, 6000], [0, 0], color=C["black"], lw=1)
    for _a, _b in exons: _ax[0].fill_between([_a, _b], -0.5, 0.5, color=C["black"])
    _ax[0].axis("off"); _ax[0].set_title("Gene model, 5' to 3'")
    for _i, (_k, _v) in enumerate(_t.items()):
        _ax[_i + 1].fill_between(range(6000), _v, color=ui.CYCLE[_i], lw=0); _ax[_i + 1].set(ylim=(0, 1.1), yticks=[0, 1]); _ax[_i + 1].set_ylabel(_k, rotation=0, ha="right", va="center")
    _ax[-1].set_xlabel("Genomic position (bp)"); _fig


@app.cell(hide_code=True)
def _(is_exon, mo, pd, prep, tracks):
    _t = tracks(**prep.value)
    _rows = [{"prep": k, "3' / 5' coverage ratio": round(v[5900] / max(v[100], 1e-3), 1), "intronic share of reads": f"{v[~is_exon].sum() / max(v.sum(), 1e-9):.0%}", "signal kept vs intact RNA": f"{v.sum() / tracks(0, prep['pre'].value)[k].sum():.0%}"} for k, v in _t.items()]
    mo.ui.table(pd.DataFrame(_rows), selection=None, show_column_summaries=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Raise the breaks to 2 per kb. Poly(A) coverage collapses toward the 3' end, while rRNA depletion and exome capture barely change shape. That is why degraded or FFPE samples use the latter two.
    Mixing intact and degraded samples in one poly(A) experiment makes long genes look "down" in the degraded ones.

    *This is a teaching model. It ignores GC bias, fragment size and mappability, and scales every prep to the same yield.*

    ## 2. CPM, RPKM, TPM

    A gene with count $X_g$ and length $\ell_g$ (kb) in a library of $N$ reads:

    $$\text{CPM}_g=\frac{X_g}{N}10^6,\qquad \text{RPKM}_g=\frac{X_g}{\ell_g N}10^6,\qquad \text{TPM}_g=\frac{X_g/\ell_g}{\sum_j X_j/\ell_j}10^6$$

    With full-length coverage a transcript twice as long gives twice the reads, so *comparing genes within a sample* needs length correction. TPM always sums to one million. RPKM sums to something different in every sample.
    Edit any number in the table.
    """)


@app.cell
def _(mo, pd):
    expr_table = mo.ui.data_editor(pd.DataFrame({"gene": ["Short", "Medium", "Long"], "length_kb": [1.0, 2.0, 10.0], "molecules_A": [100, 100, 100], "molecules_B": [100, 100, 400]}), label="True molecules per cell in samples A and B")
    prep_kind = mo.ui.radio(["Full-length prep", "3' tag prep"], value="Full-length prep", label="Library", inline=True)
    mo.vstack([expr_table, prep_kind])
    return expr_table, prep_kind


@app.cell
def _(expr_table, pd, prep_kind):
    _t = pd.DataFrame(expr_table.value)
    _len = _t.length_kb.astype(float).clip(lower=0.05)
    _rows = {"gene": _t.gene}
    for _s in "AB":
        _mol = _t[f"molecules_{_s}"].astype(float)
        _reads = _mol * (_len if prep_kind.value == "Full-length prep" else 1)     # one tag per molecule in a 3' prep
        _reads = _reads / _reads.sum() * 1e6
        _rows[f"true share {_s}"] = _mol / _mol.sum() * 1e6
        _rows[f"CPM {_s}"] = _reads
        _rows[f"TPM {_s}"] = _reads / _len / (_reads / _len).sum() * 1e6
    units = pd.DataFrame(_rows)
    return (units,)


@app.cell(hide_code=True)
def _(C, mo, np, plt, prep_kind, units):
    _fig, _ax = plt.subplots(figsize=(8, 3.2)); _x = np.arange(len(units))
    for _i, (_c, _col) in enumerate([("true share A", C["grey"]), ("CPM A", C["blue"]), ("TPM A", C["orange"])]): _ax.bar(_x + 0.27 * (_i - 1), units[_c], 0.25, color=_col, label=_c)
    _ax.set_xticks(_x, units.gene); _ax.set(ylabel="Per million", title=f"Sample A, {prep_kind.value.lower()}: which unit matches the truth?"); _ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    mo.vstack([_fig, mo.ui.table(units.round(0), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The same thing as a chain of formulas.** Two genes. Drag a count or a length and follow the effect. Raise the count of gene 2 only: the TPM of gene 1 falls, although nothing about gene 1 changed.
    """)


@app.cell(hide_code=True)
def _(ui):
    tpm_map, _view = ui.formula_map({
        "r1": dict(tex=r"r_1=\frac{\tangle{x1}}{\tangle{l1}}", fn=lambda x1, l1: x1 / l1, label="reads per kb, gene 1"),
        "r2": dict(tex=r"r_2=\frac{\tangle{x2}}{\tangle{l2}}", fn=lambda x2, l2: x2 / l2, label="reads per kb, gene 2"),
        "s": dict(tex=r"S=\use{r1}+\use{r2}", fn=lambda r1, r2: r1 + r2, label="sum over all genes"),
        "t1": dict(tex=r"\text{TPM}_1=10^6\,\frac{\use{r1}}{\use{s}}", fn=lambda r1, s: 1e6 * r1 / s, label="TPM, gene 1"),
        "t2": dict(tex=r"\text{TPM}_2=10^6\,\frac{\use{r2}}{\use{s}}", fn=lambda r2, s: 1e6 * r2 / s, label="TPM, gene 2"),
    }, dict(x1=ui.num(500, 10, 5000, 10, "X_1", "reads, gene 1"), l1=ui.num(1, 0.5, 10, 0.5, r"\ell_1", "kb, gene 1"), x2=ui.num(2000, 10, 5000, 10, "X_2", "reads, gene 2"), l2=ui.num(4, 0.5, 10, 0.5, r"\ell_2", "kb, gene 2")))
    _view


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Switch to the 3' tag prep. Each molecule now gives one tag whatever its length, so CPM is right and TPM penalises long genes for nothing.

    Compare samples A and B too. Only *Long* went up, yet the CPM and TPM of the other genes went *down*. That is **composition bias**. It is why differential expression tools use raw counts with robust size factors (notebook 16), not TPM.

    ## 3. Strandedness

    About a fifth or more of human genes overlap another gene on the opposite strand. A stranded library records which strand each read came from. Three settings exist, and choosing wrong is a classic, silent disaster.
    """)


@app.cell
def _(mo):
    strand = mo.ui.dictionary({"library": mo.ui.dropdown(["Reverse stranded (dUTP)", "Forward stranded", "Unstranded"], value="Reverse stranded (dUTP)", label="How the library was made"),
        "setting": mo.ui.dropdown(["reverse", "forward", "unstranded"], value="reverse", label="What you told the counting tool")})
    mo.hstack([strand["library"], strand["setting"]], justify="start", gap=2)
    return (strand,)


@app.cell
def _(pd, strand):
    _true = {"GENE1 (+)": 1000, "ANTISENSE1 (-)": 60}                 # two overlapping genes: read pairs from each
    _p_sense = {"Reverse stranded (dUTP)": 0.02, "Forward stranded": 0.98, "Unstranded": 0.5}[strand["library"].value]
    _out = {}
    for _g, _n in _true.items():                                      # every fragment overlaps both genes
        _other = [k for k in _true if k != _g][0]
        if strand["setting"].value == "unstranded":
            _out[_g] = 0                                              # overlapping features: ambiguous, not counted
        else:
            _f = _p_sense if strand["setting"].value == "forward" else 1 - _p_sense
            _out[_g] = round(_n * _f + _true[_other] * (1 - _f))
    strand_counts = pd.DataFrame({"true": _true, "counted": _out})
    return (strand_counts,)


@app.cell(hide_code=True)
def _(C, np, plt, strand_counts):
    _fig, _ax = plt.subplots(figsize=(6.5, 2.8)); _x = np.arange(2); _ax.bar(_x - 0.2, strand_counts["true"], 0.38, color=C["light"], label="True fragments"); _ax.bar(_x + 0.2, strand_counts["counted"], 0.38, color=C["orange"], label="Counted")
    for _i, _v in enumerate(strand_counts["counted"]): _ax.text(_i + 0.2, _v, f"{_v:,}", ha="center", va="bottom")
    _ax.set_xticks(_x, strand_counts.index); _ax.set(ylabel="Fragments", ylim=(0, 1250)); _ax.legend(loc="upper right"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the opposite setting the two genes swap identities, and a gene without an antisense partner would keep only about 2% of its reads. Always infer strandedness from the data: map a sample of reads and count the fraction of read 1 on the
    sense strand, as you did in notebook 02. (RSeQC `infer_experiment.py`, or Salmon with `-l A`, does it for you.)

    ## 4. When everything changes: spike-ins

    Suppose a treatment doubles the RNA of *every* gene (as amplified MYC can do). You still sequence the same number of reads. Relative measures say nothing happened. If you add the same amount of foreign RNA per cell, its share falls, and that reveals the change:

    $$s_j=\frac{\text{spike-in reads in sample }j}{\text{mean spike-in reads}},\qquad \text{corrected count}=X_{gj}/s_j$$
    """)


@app.cell
def _(mo):
    glob_fc = mo.ui.slider(-2, 2, step=0.25, value=1, label="Global log2 change", show_value=True)
    glob_fc
    return (glob_fc,)


@app.cell
def _(glob_fc, np, pd):
    _rng = np.random.default_rng(0)
    _base = np.exp(_rng.normal(3, 1.6, 2000)); _extra = np.zeros(2000); _extra[:150] = _rng.normal(2, 0.4, 150)
    _spike = np.exp(_rng.normal(3, 1.2, 90))
    _cA = np.r_[_base, _spike]; _cB = np.r_[_base * 2.0 ** (glob_fc.value + _extra), _spike]
    _a, _b = [_rng.poisson(c / c.sum() * 3e6) for c in (_cA, _cB)]
    _ok = (_a > 20) & (_b > 20); _lfc = np.log2(_b / np.maximum(_a, 1))
    _isp = np.arange(len(_a)) >= 2000
    spike_demo = pd.DataFrame({"mean": np.sqrt(_a * _b.astype(float)), "lfc_median": _lfc - np.median(_lfc[_ok & ~_isp]), "lfc_spike": _lfc - np.median(_lfc[_ok & _isp]), "spike": _isp})[_ok]
    return (spike_demo,)


@app.cell(hide_code=True)
def _(C, plt, spike_demo):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for _a, _c, _t in zip(_ax, ["lfc_median", "lfc_spike"], ["Usual normalisation (median of genes)", "Spike-in normalisation"]):
        _g = spike_demo[~spike_demo.spike]; _s = spike_demo[spike_demo.spike]; _a.semilogx(_g["mean"], _g[_c], ".", ms=3, color=C["grey"], label="Genes"); _a.semilogx(_s["mean"], _s[_c], "^", ms=5, color=C["orange"], label="Spike-ins"); _a.axhline(0, color="k", lw=0.8); _a.set(xlabel="Mean count", title=_t)
    _ax[0].set_ylabel("log2 fold change"); _ax[0].legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same problem appears in ChIP-seq (loss of a histone mark everywhere), PRO-seq, and dual host-virus RNA-seq, where viral RNA can take over most of the library.

    ## 5. Small RNA libraries, with real reads

    Small RNA preps ligate adapters to both ends. Ligase prefers some sequences, so the same number of molecules gives very different read counts. This kit (NEXTflex) adds **four random bases** at each end to even that out. You must remove them, or nothing matches a known miRNA.
    """)


@app.cell
def _(data, io):
    from collections import Counter
    from itertools import islice

    _files = data.fetch_many("smallrna_reads", "mirna_mature")
    small_reads = [s for _, s, _ in islice(io.read_fastq(_files["smallrna_reads"]), 60_000)]
    mirnas = {s.replace("U", "T"): n for n, s in io.read_fasta(_files["mirna_mature"]).items()}
    return Counter, mirnas, small_reads


@app.cell
def _(mo):
    trim4n = mo.ui.switch(label="Remove 4 random bases from each end", value=False)
    trim4n
    return (trim4n,)


@app.cell
def _(Counter, mirnas, pd, small_reads, trim4n):
    ADAPTER = "TGGAATTCTCGG"
    _ins = [s[:i] for s in small_reads if (i := s.find(ADAPTER)) >= 0]
    inserts = [s[4:-4] for s in _ins if len(s) > 8] if trim4n.value else _ins
    insert_counts = Counter(inserts)
    mir_counts = pd.Series({mirnas[s]: n for s, n in insert_counts.items() if s in mirnas}, dtype=float).sort_values(ascending=False)
    return inserts, mir_counts


@app.cell(hide_code=True)
def _(C, inserts, mir_counts, np, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.4)); _l = np.bincount([len(s) for s in inserts], minlength=51)[:51]
    _ax[0].bar(range(51), _l, color=C["blue"]); _ax[0].axvspan(20.5, 23.5, color=C["orange"], alpha=0.2); _ax[0].set(xlabel="Insert length (nt)", ylabel="Reads", title=f"Peak at {_l.argmax()} nt (miRNAs are 21-23, shaded)")
    if len(mir_counts): _ax[1].semilogy(np.arange(1, len(mir_counts) + 1), mir_counts, color=C["green"])
    _ax[1].set(xlabel="miRNA rank", ylabel="Reads", title=f"{int(mir_counts.sum()):,} reads match {len(mir_counts)} human miRNAs exactly"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Flip the switch: the peak moves from 30 to 22 nt and matches appear.

    Look at the rank curve too. In tissue a handful of miRNAs usually take most of the reads, but here hundreds are similarly abundant, which is what a synthetic reference pool looks like. (I inferred this from the shape; the source file does not document it.)
    If the input really is equimolar, the remaining spread between miRNAs *is* the ligation and PCR bias. That is the reason to compare one miRNA across samples and never two miRNAs within a sample.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("You receive 3' tag (QuantSeq) counts. Which values should you use to rank genes within one sample?", ["TPM", "RPKM", "CPM", "Raw counts divided by exon number"], 2, "Each molecule gives about one tag, so there is no length effect to correct."),
        ui.quiz("Controls were made with poly(A) selection and treated samples with rRNA depletion. How do you fix the analysis?", ["Convert to TPM", "Add 'prep' to the model", "Use stronger filtering", "You cannot: prep and treatment are fully confounded"], 3, "No statistical method can separate two factors that always change together. The experiment has to be repeated."),
        ui.quiz("Your poly(A) libraries show no histone H2A or H4 reads. Why?", ["Histones are not expressed", "Replication-dependent histone mRNAs lack a poly(A) tail", "They are on the antisense strand", "The GTF is wrong"], 1, "They end in a stem-loop. Use rRNA depletion to see them."),
        mo.md("## Limits"), ui.limitations("15"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In `tracks`, add a *random-primed, RNase R treated* prep for circRNA: linear RNA is digested. Which exons remain?
    2. In section 4, set the global change to 0. Do the two normalisations agree? Which one is noisier, and why?
    3. For exome capture, give each exon a random capture efficiency between 0.3 and 1. What happens to splicing estimates?
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form15, view15 = panel.editor("P15")
    view15
    return (form15,)


@app.cell(hide_code=True)
def _(form15, panel):
    panel.result("P15", form15)


if __name__ == "__main__":
    app.run()
