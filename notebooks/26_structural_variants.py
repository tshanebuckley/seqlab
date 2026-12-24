import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="26 Structural variants")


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
    ui.header("26 · Structural variants: reading what they do", 60, [
        "recognise deletions, duplications, inversions and translocations from the way reads map",
        "compare structural variant calls, which rarely agree to the base",
        "list what a variant removes or duplicates, including what lies outside genes",
        "apply the reading-frame rule to exon deletions and gene fusions",
        "weigh the evidence the way clinical guidelines do",
    ], ["chr22_gtf"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 04 detected copy-number changes and notebook 19 interpreted single-base variants. Structural variants (SVs) are everything larger than about 50 bases: deletions, duplications, insertions, inversions and translocations. Each person carries thousands, they affect more bases than all single-base variants together, and they are both harder to detect and harder to interpret.

    The real data here are the 42 structural variants that ClinVar records at the β-globin gene cluster on chromosome 11 (served by the UCSC Genome Browser), from 75 bases to 18 million, and a real gene model with thirteen coding exons.

    ## 1. What an SV looks like in reads

    Short reads cannot span a large variant, so it is seen indirectly, through read pairs that map in a way the library could not have produced:

    | Signal | Normal | Deletion | Tandem duplication | Inversion | Translocation |
    |---|---|---|---|---|---|
    | Distance between the two reads | one insert | too large | | | other chromosome |
    | Orientation | → ← | → ← | ← → | → → or ← ← | any |
    | Depth (notebook 04) | 1× | lower | higher | same | same |
    | Split reads | none | across the junction | across the junction | at both ends | at the junction |
    """)


@app.cell
def _(mo):
    from seqlab.projects import p26

    pair_ui = mo.ui.dictionary({"distance": mo.ui.slider(50, 3000, step=50, value=350, label="Distance between the reads' positions", show_value=True),
                                "left": mo.ui.dropdown(["+", "-"], value="+", label="Strand of the left read"), "right": mo.ui.dropdown(["+", "-"], value="-", label="Strand of the right read")})
    mo.hstack(list(pair_ui.values()), justify="start", gap=2)
    return p26, pair_ui


@app.cell(hide_code=True)
def _(C, mo, p26, pair_ui, plt):
    _v = pair_ui.value; _sig = p26.pair_signature("1", 1000, _v["left"], "1", 1000 + _v["distance"], _v["right"], 350, 30); _fig, _ax = plt.subplots(figsize=(9, 1.6)); _ax.plot([0, 3200], [0, 0], color=C["light"], lw=6)
    for _x, _s in ((100, _v["left"]), (100 + _v["distance"], _v["right"])): _ax.annotate("", (_x + (100 if _s == "+" else -100), 0.5), (_x, 0.5), arrowprops=dict(arrowstyle="-|>", color=C["blue"], lw=3))
    _ax.plot([100, 100 + _v["distance"]], [0.5, 0.5], ":", color=C["grey"]); _ax.set(xlim=(-150, 3300), ylim=(-0.6, 1.2), yticks=[], xlabel="Reference position"); _ax.spines[["left"]].set_visible(False)
    mo.vstack([_fig, mo.callout(mo.md(f"For a library with inserts of 350 ± 30 bases, this pair suggests: **{_sig}**."), kind="success" if _sig == "normal" else "warn")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One odd pair proves nothing: chimeric molecules, mapping errors in repeats and the tails of the insert-size distribution all produce them. Callers ask for several pairs and split reads that agree on the same breakpoints. Most SV breakpoints lie in repeats, where short reads map worst, which is why short-read callers miss many SVs (insertions above all) and why long reads (notebook 28) find far more.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    sv_map, _view = ui.formula_map({
        "pairs": dict(tex=r"\text{odd pairs}=\tangle{f}\cdot\frac{\tangle{c}\,(\tangle{mu}-2\cdot\tangle{L})}{2\cdot\tangle{L}}", symbol="D", fn=lambda f, c, mu, L: f * c * max(mu - 2 * L, 0) / (2 * L), label="breakpoint in the unread middle"),
        "split": dict(tex=r"\text{split reads}=\tangle{f}\cdot\frac{\tangle{c}\,(\tangle{L}-2\cdot\tangle{m})}{\tangle{L}}", symbol="S", fn=lambda f, c, L, m: f * c * max(L - 2 * m, 0) / L, label="breakpoint inside a read"),
    }, dict(c=ui.num(30, 1, 100, 1, "c", "depth"), mu=ui.num(350, 150, 1000, 10, r"\mu", "insert size"), L=ui.num(150, 50, 250, 10, "L", "read length"), m=ui.num(20, 5, 60, 5, "m", "shortest piece that still maps"), f=ui.num(0.5, 0.05, 1, 0.05, "f", "share of chromosomes with the variant", 2)))
    mo.vstack([mo.md("**How much evidence should one breakpoint leave?** Reads start at a rate of c/L per base and molecules at half that rate, so the counts follow from the lengths. Set the depth to 5: a heterozygous variant is then expected to leave about two split reads and less than one odd pair, so many are missed by chance. Set the insert size to 300 with reads of 150: the two reads meet in the middle and no pair can straddle the breakpoint."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Comparing calls.** Two callers, or a call and a database entry, rarely agree to the base. The usual test is **reciprocal overlap**: the overlap must cover at least half of *both* intervals.

    ## 2. Real variants at one locus
    """)


@app.cell
def _(mo, p26):
    genes, svs = p26.load_cluster()
    gene_list = list(zip(genes.name, genes.start, genes.end)); GLOBINS = ["HBB", "HBD", "HBG1", "HBG2", "HBE1"]
    svs["hit"] = [p26.genes_hit(s, e, gene_list) for s, e in zip(svs.start, svs.end)]

    def content(hit):
        k = [n for n in GLOBINS if n in hit]
        return "no globin gene" if not k else f"HBB only, {'whole gene' if hit['HBB'] == 'whole' else 'part of it'}" if k == ["HBB"] else "all five globin genes" if len(k) == 5 else " + ".join(k)

    svs["content"] = svs.hit.map(content)
    mo.vstack([mo.md(f"**{len(svs)}** ClinVar structural variants overlap this 120 kb window: {', '.join(f'{v} {k.lower()}' for k, v in svs.type.value_counts().items())}. Sizes run from {svs['size'].min():,} bases to {svs['size'].max() / 1e6:.1f} Mb (median {int(svs['size'].median()):,})."),
               mo.ui.table(svs.content.value_counts().rename_axis("globin genes touched").reset_index(name="variants"), selection=None, show_column_summaries=False)])
    return GLOBINS, genes, svs


@app.cell(hide_code=True)
def _(C, GLOBINS, genes, plt, svs):
    _fig, _ax = plt.subplots(figsize=(12, 5.2)); _lo, _hi = 5_200_000, 5_320_000; _col = {"Deletion": C["orange"], "copy number loss": C["orange"], "copy number gain": C["blue"], "Indel": C["gold"]}
    for _i, _r in svs.iterrows():
        _a, _b = max(_r.start, _lo), min(_r.end, _hi); _ax.plot([_a, max(_b, _a + 400)], [_i, _i], color=_col.get(_r.type, C["grey"]), lw=3, solid_capstyle="butt")
        if _r.start < _lo: _ax.text(_lo - 500, _i, "◀", ha="right", va="center", fontsize=6)
        if _r.end > _hi: _ax.text(_hi + 500, _i, "▶", ha="left", va="center", fontsize=6)
    for _, _g in genes.iterrows(): _ax.axvspan(_g.start, _g.end, color=C["green"] if _g["name"] in GLOBINS else C["light"], alpha=0.35); _ax.text((_g.start + _g.end) / 2, len(svs) + 0.6, _g["name"], ha="center", fontsize=7, rotation=45)
    _ax.set(xlim=(_lo - 4000, _hi + 4000), ylim=(-1, len(svs) + 3.5), yticks=[], xlabel="Position on chromosome 11 (hg38). All globin genes read right to left"); _ax.legend(handles=[plt.Line2D([], [], color=C["orange"], lw=3, label="Deletion or loss"), plt.Line2D([], [], color=C["blue"], lw=3, label="Gain"), plt.Line2D([], [], color=C["gold"], lw=3, label="Deletion with insertion")], fontsize=8, loc="lower right")
    _ax.spines[["left"]].set_visible(False); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each bar is one variant, smallest at the bottom; arrows mark variants that run beyond the window. Three things are worth reading off.

    **Gene content explains most of them.** Deletions inside HBB, or of the whole gene, give β-thalassaemia. Larger ones remove HBD and the fetal genes as well, and the condition changes with what is lost: when the adult genes are gone but the fetal genes remain and stay switched on, the disease is milder.

    **Two pathogenic deletions touch no globin gene at all:**
    """)


@app.cell(hide_code=True)
def _(mo, svs):
    _none = svs[svs.content == "no globin gene"][["name", "start", "end", "size", "class", "condition"]].copy(); _none["distance to HBB"] = [f"{max(s - 5_227_071, 0):,} bases upstream" for s in _none.start]
    mo.ui.table(_none, selection=None, show_column_summaries=False, wrapped_columns=["name"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The small one lies directly upstream of HBB's first base: it removes the promoter. The large one lies tens of kilobases away, upstream of HBE1, in the cluster of enhancers known as the locus control region, which all the globin genes need. The genes are intact and silent. **A variant's effect is not the list of genes inside it.** For deletions and inversions the question is also which regulatory elements were removed, or moved away from their genes or next to others (notebook 13: domain boundaries).

    **The largest variants carry hundreds of genes.** A gain of 10 Mb is in this list because it overlaps the cluster, not because of it. For large variants the interpretation rests on the dosage-sensitive genes they contain.

    ## 3. Inside a gene: the reading-frame rule

    A deletion of whole exons joins the exon before to the exon after. If the removed coding bases are a multiple of three, the frame is kept and a shorter protein is made; if not, everything after the junction is misread and a stop codon soon follows. Dystrophin is the classic case: out-of-frame deletions cause severe Duchenne muscular dystrophy, in-frame deletions of the same region usually the milder Becker form.

    A real gene with thirteen coding exons (IL17RA, from the chromosome 22 annotation of notebook 28):
    """)


@app.cell
def _(mo, p26):
    gene_name, exon_len = p26.load_gene()
    del_ui = mo.ui.range_slider(1, len(exon_len), value=(4, 5), label="Coding exons deleted (first to last)", show_value=True)
    del_ui
    return del_ui, exon_len, gene_name


@app.cell(hide_code=True)
def _(C, del_ui, exon_len, gene_name, mo, np, p26, pd, plt):
    _a, _b = del_ui.value; _eff = p26.exon_deletion_effect(exon_len, _a, _b); _fig, _ax = plt.subplots(figsize=(11.5, 1.7)); _x = 0; _phase = 0
    for _i, _l in enumerate(exon_len, 1):
        _w = np.sqrt(_l); _gone = _a <= _i <= _b; _ax.add_patch(plt.Rectangle((_x, 0), _w, 1, facecolor=C["light"] if _gone else C["sky"], edgecolor="k", hatch="//" if _gone else None)); _ax.text(_x + _w / 2, 0.5, str(_i), ha="center", va="center", fontsize=8); _ax.text(_x + _w / 2, -0.35, f"{_l}", ha="center", fontsize=7); _ax.text(_x, 1.15, str(_phase), ha="center", fontsize=7, color=C["purple"]); _phase = (_phase + _l) % 3; _x += _w + 1.5
    _ax.set(xlim=(-2, _x), ylim=(-0.7, 1.6)); _ax.axis("off")
    _all = pd.DataFrame([[p26.exon_deletion_effect(exon_len, i, i) for i in range(1, len(exon_len) + 1)]], columns=range(1, len(exon_len) + 1), index=["deleting this exon alone"])
    mo.vstack([_fig, mo.md(f"**{gene_name}**. Below each exon: its coding length. Above (purple): the position in the codon at which it starts (0, 1 or 2). Deleting exons {_a} to {_b} removes **{sum(exon_len[_a - 1:_b]):,}** coding bases: **{_eff}**."), mo.ui.table(_all.reset_index(), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    An equivalent way to see it: a deletion keeps the frame exactly when the exon after it starts at the same codon position as the first deleted exon did (the purple numbers). About one deletion in three is in frame by chance.

    In frame is not the same as harmless: the missing piece may be the part that matters. And a frameshift early in a gene is not always a null: notebook 19's rule about nonsense-mediated decay applies to the new stop codon.

    **Fusions** follow the same arithmetic. A translocation or deletion that joins the first exons of one gene to the last exons of another makes a fusion protein only if the second gene is entered in its own frame, and only if both genes point the same way. Then the first gene's promoter drives the second gene's functional part, which is how BCR-ABL1 and many other cancer drivers arise. An out-of-frame fusion mostly just inactivates both copies involved.

    ## 4. Weighing a copy-number variant

    Clinical guidelines for copy-number variants (ACMG and ClinGen, 2019) score evidence on a points scale and add it up: 0.99 or more is pathogenic, 0.90 to 0.98 likely pathogenic, and the mirror-image negative values benign. The kinds of evidence, in the order they are asked:

    | Question | Points towards pathogenic | Points towards benign |
    |---|---|---|
    | Does it contain genes or known regulatory elements? | | none: the evaluation can stop |
    | Does it overlap an established dosage-sensitive gene or region? | whole gene lost where one copy is not enough; a duplication of a gene sensitive to three copies | region known to tolerate the change |
    | How many genes? | many | few |
    | Seen before? | in patients with the same condition, arising new in the child | common in the general population (matched by reciprocal overlap) |
    | Inheritance in this family | new in an affected child; tracks with the disease | inherited from an unaffected parent |

    Loss and gain are scored separately, because many genes tolerate three copies and not one. Note what the first row would have done with the enhancer deletion of section 2 if the regulatory element were not yet known: "contains no genes" is only as good as the map of what is functional.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A read pair maps 4,800 bases apart, pointing inwards, in a library with 350-base inserts. It suggests", ["An insertion", "A deletion of about 4.4 kb in the sample between the two reads", "An inversion", "A duplication"], 1, "The sample lacks sequence that the reference has, so the reads map too far apart."),
        ui.quiz("Caller A reports a deletion at 10,000-20,000 and caller B at 12,000-13,000. Is this the same call at 50% reciprocal overlap?", ["Yes: B lies inside A", "No: the overlap is 100% of B but only 10% of A", "Yes: they overlap", "It cannot be computed"], 1, "Both intervals must be at least half covered."),
        ui.quiz("A deletion removes two exons of 120 and 91 coding bases from the middle of a gene. The result is", ["In frame", "A frameshift: 211 is not a multiple of three", "Start lost", "No effect"], 1, "211 = 3 × 70 + 1."),
        ui.quiz("A 5 kb deletion contains no gene, and a patient has a disease of the neighbouring gene. The deletion", ["Is benign because it contains no gene", "May remove an enhancer the gene needs; gene content alone does not settle it", "Is certainly causal", "Cannot be detected"], 1, "The β-globin locus control region is the textbook case."),
        mo.md("## Limits"), ui.limitations("26"),
        mo.accordion({"Exercises": mo.md(r"""
    1. For every pair of ClinVar deletions at the cluster, compute the reciprocal overlap. How many groups of "the same" deletion are there at 50%? At 90%?
    2. Which ClinVar deletions remove HBB and HBD but leave HBG1 and HBG2? Look at their conditions.
    3. For IL17RA, list all deletions of consecutive exons that are in frame. What fraction is it, and why about one third?
    4. Simulate read pairs from a genome with a 2 kb deletion (insert 350 ± 30) and plot the mapped distances. How many pairs span the breakpoint at 30× coverage?
    5. A fusion joins exons 1-13 of one gene to exons 2-11 of another. What else, apart from the frame, must be true for a fusion protein to be made?
    6. **Real tools:** Manta, DELLY, GRIDSS, LUMPY (short reads); Sniffles2, cuteSV, pbsv (long reads); SURVIVOR and Truvari for comparing calls; AnnotSV, ClassifyCNV and the ClinGen dosage map for interpretation; Arriba and STAR-Fusion for fusions from RNA.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form26, view26 = panel.editor("P26")
    view26
    return (form26,)


@app.cell(hide_code=True)
def _(form26, panel):
    panel.result("P26", form26)


if __name__ == "__main__":
    app.run()
