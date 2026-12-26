import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="21 Long-read isoforms")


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
    return C, mo, np, pd, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("21 · Isoforms from long reads", 60, [
        "say what a long read shows that short reads cannot, and what it costs",
        "summarise read lengths with the N50",
        "turn alignments into intron chains and compare them with an annotation",
        "tell known isoforms, fragments and candidates for new isoforms apart, and distrust the last group",
        "quantify isoforms when a read fits several",
    ], ["lr_k562_drna", "lr_mcf7_drna", "lr_k562_cdna", "lr_mcf7_cdna", "chr22_gtf"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 17 had to **infer** isoforms from short reads: each read touches one or two exons, and the EM algorithm shares it out among the transcripts it fits. A nanopore or PacBio read can span a whole RNA molecule, so the isoform can be **read off**: the list of introns of a read, its *intron chain*, names the isoform.

    The price: fewer reads, more errors per base, and RNA molecules that are often incomplete. This notebook uses four small real nanopore libraries (the test data of the nf-core nanoseq pipeline): direct RNA and direct cDNA from two human cell lines, K562 and MCF7, aligned to the first 17.5 Mb of chromosome 22.

    | | Short reads | Nanopore direct RNA | Nanopore or PacBio cDNA |
    |---|---|---|---|
    | What is sequenced | fragments of cDNA | the RNA molecule itself, from its 3′ end | full-length cDNA copies |
    | Read length | 50-150 | up to the transcript, often shorter | up to the transcript |
    | Reads per run | very many | few | many |
    | Strand | from the library type | always the RNA's own | must be worked out from primers |
    | Extra | | base modifications, poly(A) tail length | |
    """)


@app.cell
def _(mo, np, pd):
    from seqlab.projects import p21, p17
    import collections

    transcripts = p21.load_transcripts()
    tx_chains = p21.chains(transcripts)
    libs = {label: p21.load_reads(name) for label, name in p21.LIBRARIES.items()}
    known_starts = np.array(sorted({a for c in tx_chains.values() for a, _ in c})); known_ends = np.array(sorted({b for c in tx_chains.values() for _, b in c}))
    lib_table = pd.DataFrame([{"library": k, "reads": len(v), "median length": int(np.median([len(r.seq) for r in v])), "N50": p21.n50([len(r.seq) for r in v]), "longest": max(len(r.seq) for r in v),
                               "reads with introns": f"{np.mean([bool(r.junctions()) for r in v]):.0%}"} for k, v in libs.items()])
    mo.vstack([mo.md(f"The annotation of this region has {len(transcripts)} transcripts of {len({v['gene'] for v in transcripts.values()})} genes; {len(tx_chains)} transcripts have at least one intron."),
               mo.ui.table(lib_table, selection=None, show_column_summaries=False)])
    return (
        collections,
        known_ends,
        known_starts,
        libs,
        p17,
        p21,
        transcripts,
        tx_chains,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Read lengths and the N55

    Read lengths are very skewed, so the mean says little. The **N50** is the length L such that reads of at least L hold half of all sequenced bases: a median weighted by length.
    """)


@app.cell(hide_code=True)
def _(np, p21, ui):
    toy_lengths = [8, 5, 3, 2, 2]; assert p21.n50(toy_lengths) == 5 and np.median(toy_lengths) == 3
    ui.derivation("The N50 by hand, for five reads of 8, 5, 3, 2 and 2 kb", [
        (r"\ell_{(1)}\ge\ell_{(2)}\ge\dots:\quad 8,\ 5,\ 3,\ 2,\ 2", "Sort the reads, longest first."),
        (r"\text{total}=20,\qquad \text{half}=10", "Add up all bases and take half."),
        (r"\text{running sum}:\quad 8,\ 13,\ 16,\ 18,\ 20", "Add the lengths one read at a time."),
        (r"\text{N50}=\ell_{(k)},\quad k=\min\Big\{j:\ \sum_{i\le j}\ell_{(i)}\ \ge\ \tfrac12\sum_i \ell_i\Big\}", "Stop at the first read where the running sum reaches half."),
        (r"8<10\le 13\quad\Rightarrow\quad \text{N50}=5", "That is the second read. A random base lies in a read of at least 5 kb with probability one half."),
        (r"\text{median}=3", "The plain median asks about a random read, not a random base. Short reads are many but hold few bases, so the N50 is the larger number."),
    ])


@app.cell
def _(libs, mo):
    lib_pick = mo.ui.dropdown(list(libs), value="K562 direct cDNA", label="Library")
    lib_pick
    return (lib_pick,)


@app.cell(hide_code=True)
def _(C, lib_pick, libs, np, p21, plt):
    _L = np.sort([len(r.seq) for r in libs[lib_pick.value]])[::-1]; _n50 = p21.n50(_L); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
    _ax[0].hist(_L, bins=np.logspace(2, 4.1, 40), color=C["sky"]); _ax[0].axvline(np.median(_L), color=C["blue"], label=f"Median {int(np.median(_L)):,}"); _ax[0].axvline(_n50, color=C["orange"], label=f"N50 {_n50:,}"); _ax[0].set(xscale="log", xlabel="Read length", ylabel="Reads", title=lib_pick.value); _ax[0].legend(fontsize=8)
    _ax[1].plot(np.arange(1, len(_L) + 1) / len(_L) * 100, np.cumsum(_L) / _L.sum() * 100, color=C["blue"]); _ax[1].axhline(50, color="k", ls="--", lw=0.8); _k = np.searchsorted(np.cumsum(_L), _L.sum() / 2); _ax[1].plot((_k + 1) / len(_L) * 100, 50, "o", color=C["orange"])
    _ax[1].set(xlabel="Reads, longest first (%)", ylabel="Bases (%)", title=f"The longest {(_k + 1) / len(_L):.0%} of reads hold half of the bases"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. From an alignment to an intron chain

    An aligner records an intron as an `N` operation in the CIGAR string. Reading off all the N operations of a read gives its intron chain. One read with its introns, and the annotated transcripts at the same place:
    """)


@app.cell
def _(mo):
    read_pick = mo.ui.slider(0, 30, value=0, label="Read (the 31 with the most introns in this library)", show_value=True)
    read_pick
    return (read_pick,)


@app.cell(hide_code=True)
def _(C, lib_pick, libs, mo, np, p21, plt, read_pick, transcripts, tx_chains):
    _reads = sorted(libs[lib_pick.value], key=lambda r: -len(r.junctions()))[:31]; _r = _reads[min(read_pick.value, len(_reads) - 1)]; _hit = [(t, v) for t, v in transcripts.items() if _r.pos < v["end"] and _r.end > v["start"]][:8]
    _chain = tuple(_r.junctions()); _fig, _ax = plt.subplots(figsize=(11, 0.6 + 0.42 * (len(_hit) + 1)))
    def _draw(ax, y, start, end, introns, color):
        ax.plot([start, end], [y, y], color=color, lw=1); _edges = [start] + [p for i in introns for p in i] + [end]
        for _a, _b in zip(_edges[::2], _edges[1::2]): ax.add_patch(plt.Rectangle((_a, y - 0.3), _b - _a, 0.6, color=color))
    _draw(_ax, 0, _r.pos, _r.end, _chain, C["orange"]); _labels = ["this read"]
    for _i, (_t, _v) in enumerate(_hit): _draw(_ax, -_i - 1, _v["start"], _v["end"], _v["introns"], C["blue"] if _chain and p21.is_subchain(_chain, _v["introns"]) else C["light"]); _labels.append(f"{_v['name']} {_t[-5:]}")
    _ax.set_yticks(-np.arange(len(_labels)), _labels, fontsize=8); _ax.set(xlabel="Position on chromosome 22", ylim=(-len(_labels) + 0.4, 0.6)); _ax.spines[["left"]].set_visible(False)
    _class = p21.classify_chain(_chain, tx_chains)
    mo.vstack([_fig, mo.md(f"The read is {len(_r.seq):,} bases long with **{len(_chain)} introns**: **{_class}**. Blue transcripts contain its chain; grey ones overlap but do not. " + (f"It is compatible with {len(p21.compatible_transcripts(_chain, tx_chains))} annotated transcript(s)." if _chain else ""))])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Known, fragment, or new?

    Compare each read's chain with the annotation (the classes are those of the SQANTI tool):

    | Class | Meaning | Usual reading |
    |---|---|---|
    | Full match | chain equals a transcript's whole chain | that isoform |
    | Fragment | consecutive introns of a transcript, not all | a truncated molecule or read; often fits several isoforms |
    | Novel combination | every splice site is annotated, the chain is not | a candidate new isoform from known parts |
    | Novel site | at least one splice site is not annotated | a new exon or site, **or an alignment error** |
    | Unspliced | no intron | a single-exon gene, a fragment within one exon, or unprocessed RNA |

    Errors in the read shift splice sites by a few bases in the alignment. Snapping each site to an annotated one nearby repairs those, at the risk of hiding real alternative sites a few bases apart.
    """)


@app.cell
def _(mo):
    tol = mo.ui.slider(0, 30, value=0, label="Snap splice sites to an annotated site within … bases", show_value=True)
    tol
    return (tol,)


@app.cell
def _(
    collections,
    known_ends,
    known_starts,
    libs,
    np,
    p21,
    pd,
    tol,
    tx_chains,
):
    ORDER = ["full match", "fragment", "novel combination", "novel site", "unspliced"]
    classes = pd.DataFrame({label: collections.Counter(p21.classify_chain(p21.snap_chain(tuple(r.junctions()), known_starts, known_ends, tol.value), tx_chains) for r in reads) for label, reads in libs.items()}).reindex(ORDER).fillna(0).astype(int)
    novel = collections.Counter(i for reads in libs.values() for r in reads for i in p21.snap_chain(tuple(r.junctions()), known_starts, known_ends, tol.value) if not (i[0] in set(known_starts.tolist()) and i[1] in set(known_ends.tolist())))
    novel_len = np.array([b - a for (a, b), n in novel.items()]); novel_support = np.array(list(novel.values()))
    return ORDER, classes, novel, novel_len, novel_support


@app.cell(hide_code=True)
def _(C, ORDER, classes, mo, novel, novel_len, novel_support, np, plt):
    _fig, _ax = plt.subplots(1, 3, figsize=(13.5, 3.6)); _share = classes / classes.sum(); _bottom = np.zeros(classes.shape[1]); _cols = [C["blue"], C["sky"], C["gold"], C["orange"], C["light"]]
    for _k, _c in zip(ORDER, _cols): _ax[0].bar(range(classes.shape[1]), _share.loc[_k] * 100, bottom=_bottom, color=_c, label=_k); _bottom += _share.loc[_k].to_numpy() * 100
    _ax[0].set_xticks(range(classes.shape[1]), [c.replace(" direct ", "\n") for c in classes.columns], fontsize=8); _ax[0].set(ylabel="Reads (%)", title="Classes"); _ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    _ax[1].hist(novel_len, bins=np.logspace(0.5, 5.5, 40), color=C["orange"]); _ax[1].axvline(70, color="k", ls="--", lw=0.8); _ax[1].set(xscale="log", xlabel="Length of introns with an unannotated site", ylabel="Distinct introns", title=f"{(novel_len < 70).mean():.0%} are shorter than 70 bases")
    _ax[2].bar(["1 read", "2", "3 to 9", "10 or more"], [(novel_support == 1).sum(), (novel_support == 2).sum(), ((novel_support >= 3) & (novel_support < 10)).sum(), (novel_support >= 10).sum()], color=C["orange"]); _ax[2].set(ylabel="Distinct introns", title="How many reads support each one")
    mo.vstack([_fig, mo.ui.table(classes.rename_axis("class").reset_index(), selection=None, show_column_summaries=False),
               mo.md(f"**{len(novel):,}** distinct introns have a splice site that is not annotated. **{(novel_support == 1).mean():.0%}** of them are seen in a single read, and {(novel_support >= 3).sum()} in three or more.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the middle and right panels before believing the orange bars. Two kinds of evidence are there. Length: human introns shorter than about 70 bases are very rare, so those are mostly deletions in a noisy read that the aligner wrote as a splice; here they are a small minority, and most unannotated introns have plausible lengths. Support: the great majority are seen in one read only, which is weak evidence for anything. The few that are seen in three or more reads are the real candidates. This region helps them: the start of chromosome 22 is full of pseudogenes and non-coding RNAs whose annotation is incomplete. So the honest summary is neither "hundreds of new isoforms" nor "all artefacts", but a short list worth checking.

    Rules that real pipelines apply before calling an isoform new: support from several reads, canonical splice motifs (GT…AG) in the genome, agreement with short reads from the same sample, and no evidence of template switching by the reverse transcriptase or of priming inside the transcript (a run of A in the genome next to the 3′ end).

    ## 4. Complete molecules are the exception

    Direct RNA reads start at the poly(A) tail and run towards the 5′ end until the molecule or the read ends. Where reads start and stop, measured on the annotated transcript they fit best:
    """)


@app.cell
def _(libs, np, p21, transcripts, tx_chains):
    def span(reads):
        """For reads with a full or fragment match to exactly one transcript: how far each read end lies from the transcript's 5' and 3' end."""
        rows = []
        for r in reads:
            fit = p21.compatible_transcripts(tuple(r.junctions()), tx_chains)
            if len(fit) == 1:
                t = transcripts[fit[0]]; left, right = r.pos - t["start"], t["end"] - r.end
                rows.append((right, left) if t["strand"] == "-" else (left, right))
        return np.array(rows).reshape(-1, 2)

    spans = {k: span(v) for k, v in libs.items()}
    return (spans,)


@app.cell(hide_code=True)
def _(np, plt, spans, ui):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.3)); _b = np.linspace(-500, 3000, 36)
    for _k, _c in zip(spans, ui.CYCLE):
        if len(spans[_k]): _ax[0].hist(np.clip(spans[_k][:, 0], -500, 3000), bins=_b, histtype="step", color=_c, lw=1.5, label=f"{_k} ({len(spans[_k])})"); _ax[1].hist(np.clip(spans[_k][:, 1], -500, 3000), bins=_b, histtype="step", color=_c, lw=1.5)
    _all = np.vstack([s for s in spans.values() if len(s)]); _ax[0].set(xlabel="Bases missing at the 5′ end of the transcript (3,000 = that or more)", ylabel="Reads", title=f"5′ end: {(_all[:, 0] > 100).mean():.0%} of reads fall short by more than 100 bases"); _ax[0].legend(fontsize=7); _ax[1].set(xlabel="Bases missing at the 3′ end", title=f"3′ end: {(_all[:, 1] > 100).mean():.0%} fall short by more than 100"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The 3′ end is reached more often than the 5′ end, and the reads that miss the 5′ end often miss it by thousands of bases. (Negative values are reads that extend beyond the annotated end.) So a read that lacks the first exons of a transcript is not evidence for a shorter isoform with a new start: it may be a broken molecule. That is why "fragment" is a class of its own, and why claims of new transcription start sites need a method that captures the 5′ cap.

    **Strand.** A direct RNA read is the RNA, so its strand is the gene's. A cDNA read may come from either strand of the copy:
    """)


@app.cell
def _(libs, mo, np, pd, transcripts):
    def strand_agreement(reads):
        ok = []
        for r in reads:
            s = {v["strand"] for v in transcripts.values() if r.pos < v["end"] and r.end > v["start"]}
            if len(s) == 1: ok.append((s.pop() == "-") == r.is_reverse)
        return np.mean(ok), len(ok)

    mo.ui.table(pd.DataFrame([{"library": k, "reads on the gene's strand": f"{strand_agreement(v)[0]:.0%}", "reads over genes of one strand": strand_agreement(v)[1]} for k, v in libs.items()]), selection=None, show_column_summaries=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Direct RNA agrees with the annotation almost always. The cDNA libraries do not: their reads are copies whose orientation depends on which strand entered the pore, and it differs between the two libraries. Before cDNA reads can say anything about strand, they must be oriented by finding the primer sequences at their ends (the job of tools such as pychopper).

    ## 5. Quantification: fragments still need the EM

    Full matches can be counted directly. A fragment often fits several isoforms of its gene, exactly the problem of notebook 17. The same EM solves it, on a compatibility matrix built from intron chains instead of exon overlaps:
    """)


@app.cell
def _(collections, libs, mo, p21, transcripts, tx_chains):
    gene_reads = collections.defaultdict(list)
    for _r in libs["K562 direct RNA"] + libs["K562 direct cDNA"]:
        _fit = p21.compatible_transcripts(tuple(_r.junctions()), tx_chains)
        if _fit: gene_reads[transcripts[_fit[0]]["name"]].append(_fit)
    ambiguous = {g: sum(len(f) > 1 for f in fits) for g, fits in gene_reads.items()}
    gene_pick = mo.ui.dropdown(sorted(gene_reads, key=lambda g: (-ambiguous[g], -len(gene_reads[g])))[:8], value=max(gene_reads, key=lambda g: (ambiguous[g], len(gene_reads[g]))), label="Gene (K562, both libraries; most ambiguous reads first)")
    gene_pick
    return gene_pick, gene_reads


@app.cell(hide_code=True)
def _(C, gene_pick, gene_reads, np, p17, plt, transcripts):
    _fits = gene_reads[gene_pick.value]; _ids = sorted({t for f in _fits for t in f}); _Cm = np.array([[t in f for t in _ids] for f in _fits], int); _theta = p17.em_abundances(_Cm, 300)
    _unique = np.array([(_Cm[:, j] == 1)[_Cm.sum(1) == 1].sum() for j in range(len(_ids))]); _fig, _ax = plt.subplots(figsize=(8.5, 0.8 + 0.42 * len(_ids))); _y = np.arange(len(_ids))
    _ax.barh(_y - 0.2, _unique, 0.4, color=C["blue"], label="Reads that fit only this isoform"); _ax.barh(_y + 0.2, _theta * len(_fits), 0.4, color=C["orange"], label="EM estimate (all reads)"); _ax.set_yticks(_y, [t[-6:] + f" ({len(transcripts[t]['introns'])} introns)" for t in _ids], fontsize=8); _ax.set(xlabel="Reads", title=f"{gene_pick.value}: {len(_fits)} reads, {(_Cm.sum(1) > 1).mean():.0%} fit more than one isoform"); _ax.legend(fontsize=8)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Where most reads fit one isoform only, counting and the EM agree. Where they do not, the EM's answer depends on a handful of informative reads, and with this few reads no method can be precise. Long reads make the isoform question easier, not automatic.

    **Sharing reads has a blind spot here.** A truncated read is compatible with an isoform that *contains* its chain. A short isoform that is a sub-chain of a longer one therefore always competes with it, and reads from the long one that broke early are indistinguishable from complete reads of the short one. Tools model the truncation rate explicitly for this reason.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Reads of 10, 8, 6, 4 and 2 kb. What is the N50?", ["6 kb", "8 kb", "10 kb", "4 kb"], 1, "Half of the 30 kb is 15 kb. The longest read gives 10, the next brings the total to 18: N50 is 8 kb."),
        ui.quiz("A read's intron chain is the last four introns of an annotated five-intron transcript. The most likely explanation is", ["A new isoform with a new start site", "A molecule or read that did not reach the 5′ end", "A sequencing error", "A different gene"], 1, "5′ truncation is common, so a fragment is not evidence of a new start."),
        ui.quiz("An 'intron' of 31 bases with unannotated ends appears in one nanopore read. Most likely it is", ["A micro-exon", "A deletion in the read that the aligner wrote as a splice", "A new isoform", "A polymorphism"], 1, "Real introns are rarely that short, and one read is weak support."),
        ui.quiz("In a direct cDNA library, 80% of reads lie on the strand opposite to their gene. This means", ["The genes are annotated on the wrong strand", "Antisense transcription dominates", "The reads are cDNA copies that have not been oriented; strand cannot be read off without the primers", "The aligner failed"], 2, "Orient cDNA reads first. Only direct RNA carries the strand by itself."),
        mo.md("## Limits"), ui.limitations("21"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Raise the snapping tolerance step by step. Which class gains, and from which? At what tolerance would you start to worry about merging real alternative sites?
    2. Keep only unannotated introns longer than 70 bases with at least 3 reads. How many remain, and in which genes?
    3. Compare the class shares of direct RNA and direct cDNA from K562. Which protocol gives more full matches here, and can four small files settle it?
    4. In section 5, remove all reads that fit exactly one isoform. What does the EM return, and why?
    5. Count reads per gene in K562 and MCF7 (direct RNA). Which genes differ, and how many reads does that claim rest on?
    6. **Real tools:** minimap2 (`-ax splice`), pychopper; SQANTI3, TALON, FLAIR, bambu, IsoQuant, StringTie2 (`-L`), Oarfish; nf-core `nanoseq`; `nanopolish` and `m6anet` for modifications.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form21, view21 = panel.editor("P21")
    view21
    return (form21,)


@app.cell(hide_code=True)
def _(form21, panel):
    panel.result("P21", form21)


if __name__ == "__main__":
    app.run()
