import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="19 Variant interpretation")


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
    return C, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("19 · Variant interpretation: from a changed base to a consequence", 80, [
        "work out what a DNA change does to a transcript and a protein, by hand and in code",
        "name variants the standard way (HGVS) and avoid the numbering traps",
        "see which consequences are damaging in real ClinVar data, and why",
        "use conservation and 3D structure as evidence, and see their limits",
        "combine evidence with Bayes' rule, as clinical guidelines do",
        "decide when a variant is too common to cause a rare disease",
    ], [])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notebook 03 ended with a list of variants. This notebook asks what each one **does**. The example throughout is HBB, the β-globin gene: small (three exons, 147 codons), on the minus strand (so every strand mistake shows), and the best-studied disease gene there is, with more than 1,800 ClinVar records in a window of 3,000 bases (1,837 in December 2026; the number grows).

    All data come from the web services of notebook 18, fetched on first use and then kept in `data/api_cache/`: the gene model and ClinVar rows from the UCSC Genome Browser (which serves NCBI RefSeq and ClinVar), the sequence from NCBI, conservation from UCSC, the structure from the Protein Data Bank.
    """)


@app.cell
def _(mo):
    from seqlab import api
    from seqlab.projects import p18, p19

    gene, clinvar = p19.load_hbb()
    GENOME, OFFSET, EXONS, CDS_START, CDS_END, STRAND = hbb = p19.model(gene)
    cds = p19.coding_sequence(*hbb)
    protein = p19.translate(cds)
    mo.md(f"**{gene['name']}** ({gene['transcript']}), strand `{STRAND}`. Coding sequence: {len(cds)} bases = {len(cds) // 3} codons.\n\n`{cds[:60]}…`\n\n`{protein[:20]}…{protein[-8:]}` (the * is the stop codon)")
    return CDS_END, CDS_START, EXONS, STRAND, api, cds, clinvar, hbb, p18, p19


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. From genome to protein

    A variant is reported on the forward strand of the reference genome. To learn its effect you must (1) find which transcript region it falls in, (2) if it is coding, find its codon, reading in the direction of the gene, (3) translate the old and the new codon.

    For a gene on the minus strand, the transcript reads right to left and every base is complemented. A genomic `T>A` is a transcript `A>T`.

    Choose a position in the coding sequence and a new base:
    """)


@app.cell
def _(cds, mo):
    pick_c = mo.ui.number(1, len(cds), value=20, label="Coding position (c.)")
    pick_alt = mo.ui.dropdown(["A", "C", "G", "T"], value="T", label="New base (transcript strand)")
    mo.hstack([pick_c, pick_alt], justify="start", gap=2)
    return pick_alt, pick_c


@app.cell(hide_code=True)
def _(C, cds, clinvar, mo, p19, pick_alt, pick_c, plt):
    _c = int(pick_c.value); _i = _c - 1; _k = _i - _i % 3; _old = cds[_k:_k + 3]; _new = _old[:_i % 3] + pick_alt.value + _old[_i % 3 + 1:]
    _a, _b = p19.CODONS[_old], p19.CODONS[_new]; _n = _k // 3 + 1
    _kind = "no change" if _old == _new else "synonymous" if _a == _b else "nonsense (new stop)" if _b == "*" else "stop lost" if _a == "*" else "start lost" if _n == 1 else "missense"
    _hg = f"c.{_c}{cds[_i]}>{pick_alt.value}"; _pr = f"p.{p19.THREE[_a]}{_n}{p19.THREE[_b] if _a != _b else '='}"
    _known = clinvar[clinvar.hgvs.str.contains(_hg.replace(">", "&gt;"), regex=False) | clinvar.hgvs.str.contains(_hg + " ", regex=False) | clinvar.hgvs.str.endswith(_hg)]
    _fig, _ax = plt.subplots(figsize=(9, 1.9)); _lo = max(0, _k - 9)
    for _j in range(_lo, min(len(cds), _k + 12)):
        _in = _k <= _j < _k + 3; _ax.text(_j - _lo, 1, cds[_j], ha="center", fontsize=14, family="monospace", color=C["orange"] if _j == _i else "k", weight="bold" if _in else "normal")
        if _j % 3 == 1: _ax.text(_j - _lo, 0.35, p19.THREE[p19.CODONS[cds[_j - 1:_j + 2]]], ha="center", fontsize=10, color=C["blue"] if _in else C["grey"]); _ax.text(_j - _lo, -0.2, str(_j // 3 + 1), ha="center", fontsize=8, color=C["grey"])
        if _j % 3 == 0: _ax.axvline(_j - _lo - 0.5, color=C["light"], lw=0.8)
    _ax.set(xlim=(-1, 21), ylim=(-0.5, 1.6)); _ax.axis("off")
    mo.vstack([_fig, mo.hstack([mo.stat(f"{_old} → {_new}", label="Codon " + str(_n)), mo.stat(f"{p19.THREE[_a]} → {p19.THREE[_b]}", label="Amino acid"), mo.stat(_kind, label="Consequence"), mo.stat(f"{_hg}  {_pr}", label="HGVS")], justify="start", gap=2),
               mo.md(("**ClinVar has it:** " + "; ".join(f"{h} — *{s}* ({p[:70]})" for h, s, p in zip(_known.hgvs, _known.clinSign, _known.phenotypeList))) if len(_known) else "*Not in ClinVar. Absence is not evidence that it is harmless.*")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The default, `c.20A>T`, turns glutamate 7 into valine: haemoglobin S, the cause of sickle cell disease. Try `c.19G>A` (haemoglobin C, the same codon), `c.118C>T` (a stop at codon 40, a common cause of β-thalassaemia) and `c.21G>A` (silent).

    ### Names: HGVS in one table

    | Level | Example | Counted from |
    |---|---|---|
    | Genome `g.` | `NC_000011.10:g.5227002T>A` | base 1 of the chromosome, forward strand |
    | Coding DNA `c.` | `NM_000518.5:c.20A>T` | the A of the start codon, in the direction of the gene |
    | Intron | `c.92+1G>A`, `c.316-2A>G` | the nearest exon base, + after, − before |
    | Untranslated | `c.-78A>G`, `c.*110T>C` | − before the start codon, * after the stop |
    | Protein `p.` | `p.Glu7Val` | the first methionine |

    **Three traps.** (1) A `c.` name means nothing without its transcript and version: a gene with several transcripts gives one variant several names and several consequences. (2) Old globin papers number the mature protein, without the first methionine, so sickle cell is "β6 Glu→Val" there and `p.Glu7Val` in HGVS. (3) An insertion or deletion in a repeat has many equivalent positions. VCF puts it leftmost on the genome; HGVS puts it at the 3′ end of the *transcript*. For a minus-strand gene these happen to agree; for a plus-strand gene they differ.

    ## 2. Every ClinVar single-base change in HBB, classified

    `p19.snv_consequence` is the function you will write in the project. Applied to every single-base record:
    """)


@app.cell
def _(clinvar, hbb, mo, p19, pd):
    snv = clinvar[clinvar.type == "single nucleotide variant"].copy()
    snv["consequence"] = [p19.snv_consequence(int(p), r, a, *hbb).replace("outside", "outside the transcript") for p, r, a in zip(snv.pos, snv.ref, snv.alt)]

    def simple_class(s):
        return "Conflicting" if "onflicting" in s else "Pathogenic" if "athogenic" in s else "Benign" if "enign" in s else "Uncertain" if "ncertain" in s else "Other"

    snv["class"] = snv.clinSign.map(simple_class)
    annotated = snv[snv.molConseq != ""]
    agreement = (annotated.consequence == annotated.molConseq).mean()
    cons_table = pd.crosstab(snv.consequence, snv["class"]).reindex(columns=["Pathogenic", "Conflicting", "Uncertain", "Other", "Benign"], fill_value=0)
    cons_table = cons_table.loc[cons_table.sum(1).sort_values().index]
    mo.md(f"Our consequence agrees with ClinVar's own annotation for **{agreement:.1%}** of the {len(annotated):,} records that carry one. (\"Pathogenic\" here includes likely pathogenic, \"Benign\" likely benign. \"Other\" is mostly haemoglobin variants found by chance and recorded without a disease.)")
    return cons_table, simple_class, snv


@app.cell(hide_code=True)
def _(C, cons_table, np, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 4)); _cols = dict(Pathogenic=C["orange"], Conflicting=C["gold"], Uncertain=C["light"], Other=C["grey"], Benign=C["blue"]); _left = np.zeros(len(cons_table))
    for _k in cons_table.columns:
        _ax[0].barh(cons_table.index, cons_table[_k], left=_left, color=_cols[_k], label=_k); _left += cons_table[_k].to_numpy()
    _ax[0].set(xlabel="ClinVar records", title="What is recorded"); _ax[0].legend(fontsize=8, loc="lower right")
    _share = (cons_table.Pathogenic / cons_table.sum(1)); _ax[1].barh(_share.index, _share * 100, color=C["orange"])
    for _y, (_v, _n) in enumerate(zip(_share, cons_table.sum(1))): _ax[1].text(_v * 100 + 1.5, _y, f"{_v:.0%} of {_n}", va="center", fontsize=8)
    _ax[1].set(xlabel="Classified pathogenic or likely pathogenic (%)", xlim=(0, 118), yticklabels=[], title="How often each kind is damaging"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The order makes biological sense:

    - **Splice donor and acceptor** (the two bases on either side of an intron, almost always `GT…AG`), **start codon** and **nonsense** variants are pathogenic in nearly every record. They remove the protein, whatever the amino acids.
    - **Missense** variants are the hard class: a quarter pathogenic, a third uncertain. The codon table says an amino acid changed; it cannot say whether that matters.
    - **Synonymous** and **intron** variants are mostly benign, but not all. Three "silent" changes are pathogenic, and 14 intron ones beyond the two splice-site bases. They create or destroy splice signals, which a codon table cannot see.
    - **Untranslated regions** hold pathogenic variants too: the promoter and the polyadenylation signal `AATAAA` are classic thalassaemia sites.

    **ClinVar is not a random sample.** People submit what they looked for. Compare it with what is *possible*:
    """)


@app.cell
def _(cds, mo, p19, pd, snv):
    possible = []
    for _i in range(len(cds)):
        for _b in "ACGT":
            if _b != cds[_i]:
                _old = cds[_i - _i % 3:_i - _i % 3 + 3]; _new = _old[:_i % 3] + _b + _old[_i % 3 + 1:]; _x, _y = p19.CODONS[_old], p19.CODONS[_new]
                possible.append((_i + 1, "initiator codon variant" if _i < 3 and _x != _y else "synonymous variant" if _x == _y else "nonsense" if _y == "*" else "stop lost" if _x == "*" else "missense variant"))
    possible = pd.DataFrame(possible, columns=["c", "consequence"])
    _coding = snv[snv.consequence.isin(possible.consequence.unique())]
    compare = pd.DataFrame({"all possible changes": possible.consequence.value_counts(normalize=True), "all ClinVar records": _coding.consequence.value_counts(normalize=True),
                            "ClinVar pathogenic": _coding[_coding["class"] == "Pathogenic"].consequence.value_counts(normalize=True)}).fillna(0).sort_values("all possible changes", ascending=False)
    mo.vstack([mo.md(f"Each of the {len(cds)} coding bases can change in 3 ways: {len(possible):,} possible single-base changes. ClinVar holds {_coding.drop_duplicates(['pos', 'alt']).shape[0]} of them."),
               mo.ui.table((compare * 100).round(1).rename_axis("consequence").reset_index(), selection=None, show_column_summaries=False, label="Share of coding single-base changes (%)")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nonsense changes are 2.6% of what can happen and 17% of what is recorded as pathogenic: an enrichment of about sevenfold. Synonymous changes are a quarter of what can happen and 2% of the pathogenic records. That ratio, observed over possible, is the idea behind every "constraint" score: where far fewer damaging changes are seen in healthy people than chance predicts, the gene does not tolerate them.

    ## 3. Evidence for missense variants: conservation

    If a position has kept the same base in a hundred vertebrate species, changes there were removed by selection for hundreds of millions of years. phyloP scores this per base: positive means slower change than neutral, negative faster.
    """)


@app.cell
def _(CDS_END, CDS_START, EXONS, STRAND, api, np, p19, pd, snv, stats):
    phylop = pd.DataFrame(api.get_json("https://api.genome.ucsc.edu/getData/track", dict(track="phyloP100way", genome="hg38", chrom="chr11", start=5225400, end=5227100))["phyloP100way"]).set_index("start").value
    snv["phylop"] = snv.pos.map(phylop)
    missense = snv[snv.consequence == "missense variant"].copy()
    missense["codon"] = [(p19.coding_position(int(p), EXONS, CDS_START, CDS_END, STRAND) - 1) // 3 + 1 for p in missense.pos]

    def auc(a, b):
        """Probability that a random value of a is larger than a random value of b (ties count half)."""
        a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        return stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)), stats.mannwhitneyu(a, b).pvalue

    auc_cons, p_cons = auc(missense.phylop[missense["class"] == "Pathogenic"], missense.phylop[missense["class"] == "Benign"])
    return auc, auc_cons, missense


@app.cell(hide_code=True)
def _(
    C,
    CDS_END,
    CDS_START,
    EXONS,
    STRAND,
    auc_cons,
    missense,
    np,
    p19,
    plt,
    snv,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.7)); _order = ["Benign", "Uncertain", "Conflicting", "Pathogenic"]; _rng = np.random.default_rng(0)
    for _i, _k in enumerate(_order):
        _v = missense.phylop[missense["class"] == _k].dropna(); _ax[0].scatter(_i + _rng.uniform(-0.18, 0.18, len(_v)), _v, s=10, color=[C["blue"], C["light"], C["gold"], C["orange"]][_i]); _ax[0].plot([_i - 0.28, _i + 0.28], [_v.median()] * 2, color="k", lw=2)
    _ax[0].set_xticks(range(4), [f"{k}\n(n = {(missense['class'] == k).sum()})" for k in _order]); _ax[0].axhline(0, color="k", lw=0.6); _ax[0].set(ylabel="phyloP (100 vertebrates)", title=f"Missense variants. Pathogenic vs benign: AUC {auc_cons:.2f}")
    _third = snv[snv.consequence.isin(["missense variant", "synonymous variant"])].assign(p3=lambda d: [(p19.coding_position(int(p), EXONS, CDS_START, CDS_END, STRAND) - 1) % 3 + 1 for p in d.pos]).drop_duplicates("pos")
    _ax[1].boxplot([_third.phylop[_third.p3 == k].dropna() for k in (1, 2, 3)], tick_labels=["1st", "2nd", "3rd"], patch_artist=True, boxprops=dict(facecolor=C["sky"]), medianprops=dict(color="k")); _ax[1].set(xlabel="Position in the codon", ylabel="phyloP", title="Third positions are free to change"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pathogenic missense variants sit at more conserved bases than benign ones. An AUC of 0.75 means: take one pathogenic and one benign variant at random, and three times in four the pathogenic one has the higher score. That is useful and far from decisive. The right panel shows why conservation works at all: the third base of a codon, which usually does not change the amino acid, is much less conserved than the first two.

    **Two honest warnings.** There are only 20 benign missense variants here, so the AUC is rough. And the comparison is partly circular: conservation-based predictors are one of the criteria by which variants get classified in the first place, so ClinVar labels are not independent of the score being tested. Published benchmarks of predictors suffer from the same problem.

    ## 4. Evidence from structure

    A protein's function lives in three dimensions. Notebook 18 measured which residues of β-globin touch the haem group. Are residues with known pathogenic changes closer to it?
    """)


@app.cell
def _(api, auc, missense, np, p18, pd):
    atoms_b = [a for a in p18.read_atoms(api.get("https://files.rcsb.org/download/4HHB.pdb")) if a["chain"] == "B"]
    iron = next(a["xyz"] for a in atoms_b if a["het"] and a["element"] == "FE")
    to_iron = {}
    for _a in atoms_b:
        if not _a["het"]: to_iron[_a["number"] + 1] = min(to_iron.get(_a["number"] + 1, 99.0), float(np.linalg.norm(_a["xyz"] - iron)))   # + 1: the file numbers the mature chain
    to_iron = pd.Series(to_iron)
    missense["distance"] = missense.codon.map(to_iron)
    auc_dist, p_dist = auc(missense.distance[missense["class"] == "Benign"], missense.distance[missense["class"] == "Pathogenic"])
    by_residue = missense.groupby("codon")["class"].agg(lambda s: "Pathogenic" if (s == "Pathogenic").any() else "Benign" if (s == "Benign").any() else "Uncertain or other")
    return auc_dist, by_residue, to_iron


@app.cell(hide_code=True)
def _(C, auc_dist, by_residue, missense, np, plt, to_iron):
    _fig, _ax = plt.subplots(1, 2, figsize=(11.5, 3.7)); _cc = {"Pathogenic": C["orange"], "Benign": C["blue"], "Uncertain or other": C["light"]}
    _ax[0].plot(to_iron.index, to_iron.values, color=C["grey"], lw=0.8)
    for _k in ("Uncertain or other", "Benign", "Pathogenic"):
        _r = by_residue.index[by_residue == _k]; _ax[0].scatter(_r, to_iron.reindex(_r), s=16, color=_cc[_k], label=f"{_k} ({len(_r)} residues)", zorder=3)
    _ax[0].set(xlabel="Codon", ylabel="Nearest atom to the haem iron (Å)", title="β-globin, structure 4HHB"); _ax[0].legend(fontsize=8)
    _ax[1].hist([missense.distance[missense["class"] == "Pathogenic"].dropna(), missense.distance[missense["class"] == "Benign"].dropna()], bins=np.arange(0, 31, 3), density=True, color=[C["orange"], C["blue"]], label=["Pathogenic", "Benign"])
    _ax[1].set(xlabel="Distance to the haem iron (Å)", ylabel="Density", title=f"Missense variants: AUC {auc_dist:.2f}"); _ax[1].legend(fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pathogenic missense variants are at a median of 11 Å from the iron, benign ones 20 Å (AUC 0.81; the same caution about 20 benign variants applies). Changes in the haem pocket disturb oxygen binding or make the protein unstable. Sickle cell is the instructive exception: glutamate 7 is on the *surface*, far from the haem, at a base of below-average conservation (phyloP 0.6, where the median coding base scores 1.7). The valine does not break the protein. It creates a sticky patch that makes molecules polymerise. No conservation score or pocket distance predicts a gain of a new property.

    ## 5. Stop codons are not all equal: nonsense-mediated decay

    A premature stop codon usually does not produce a short protein. If it lies more than about 50 bases before the last exon-exon junction, the cell recognises the message as faulty and destroys it (nonsense-mediated decay, NMD). A stop in the last exon, or in the last 50 bases of the exon before it, escapes: the short protein is made.
    """)


@app.cell
def _(CDS_END, CDS_START, EXONS, STRAND, mo, p19, snv):
    exon_cds = [min(b, CDS_END) - max(a, CDS_START) for a, b in EXONS[::-1]]                 # coding bases per exon, in reading order
    last_junction = sum(exon_cds[:-1])
    nonsense = snv[snv.consequence == "nonsense"].copy()
    nonsense["c"] = [p19.coding_position(int(p), EXONS, CDS_START, CDS_END, STRAND) for p in nonsense.pos]
    nonsense["escapes NMD"] = nonsense.c > last_junction - 50
    nonsense["dominant in ClinVar"] = nonsense.phenotypeList.str.contains("ominant")
    mo.vstack([mo.md(f"Coding bases per exon: {exon_cds}. The last junction is after c.{last_junction}, so a stop after about c.{last_junction - 50} is predicted to escape."),
               mo.ui.table(nonsense.groupby("escapes NMD").agg(variants=("c", "size"), first=("c", "min"), last=("c", "max"), dominant=("dominant in ClinVar", "sum")).reset_index(), selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This matters clinically. Stops in exons 1 and 2 give no protein: carriers are healthy and only people with two faulty copies are ill (recessive β-thalassaemia). Stops in exon 3 can produce a truncated, unstable β-chain that damages the red cell even in carriers ("dominant β-thalassaemia"), and the only records ClinVar labels dominant here are in the escaping group. The same kind of variant, in the same gene, has a different inheritance depending on where the exon boundary lies. The 50-base rule is a rule of thumb; real transcripts break it.

    Insertions and deletions follow the same logic. A length that is not a multiple of three shifts the reading frame and soon meets a stop; a multiple of three removes or adds whole amino acids:
    """)


@app.cell
def _(clinvar, mo, pd, simple_class):
    indels = clinvar[clinvar.type.isin(["Deletion", "Insertion", "Duplication"])].copy()
    indels["class"] = indels.clinSign.map(simple_class)
    indels["effect"] = indels.molConseq.map(lambda s: "frameshift" if "frameshift" in s else "inframe" if "inframe" in s else "other or not annotated")
    mo.ui.table(pd.crosstab(indels.effect, indels["class"]).reset_index(), selection=None, show_column_summaries=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Combining evidence: Bayes' rule behind the guidelines

    No single line of evidence settles a missense variant. Clinical guidelines (ACMG/AMP, 2015) list criteria of four strengths, and a later analysis (Tavtigian and colleagues, 2018) showed that the combining rules amount to Bayes' rule with fixed odds:

    $$
    \text{posterior odds}=\text{prior odds}\times \prod_i \text{LR}_i ,\qquad \text{LR}:\ \text{supporting } 2.08,\ \text{moderate } 4.33,\ \text{strong } 18.7,\ \text{very strong } 350
    $$

    Each step is the square of the one before ($2.08^2\approx4.33$, $4.33^2\approx18.7$, $18.7^2\approx350$), so that two moderate criteria equal one strong. Evidence for a benign effect divides instead of multiplying. With a prior probability of 0.10, a variant is called *likely pathogenic* from 0.90 (six points, which gives 0.8999 and is counted as reaching it) and *pathogenic* above 0.99 (ten points); *likely benign* below 0.10 and *benign* below 0.001.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From criteria to a probability", [
        (r"O_0=\frac{P_0}{1-P_0}=\frac{0.10}{0.90}=0.111", "Start with prior odds. One variant in ten found in a disease gene of a patient is assumed causal."),
        (r"\text{LR}=\frac{P(\text{evidence}\mid\text{pathogenic})}{P(\text{evidence}\mid\text{benign})}", "Each piece of evidence is worth a likelihood ratio: how much more often it is seen for damaging variants."),
        (r"O=O_0\cdot 350^{\,n_{vs}}\cdot 350^{\,n_s/2}\cdot 350^{\,n_m/4}\cdot 350^{\,n_p/8}\cdot 350^{-n_b/8}\cdots", "Independent evidence multiplies. The strengths are fixed powers of one number."),
        (r"\log_{350} \frac{O}{O_0}= n_{vs}+\tfrac{n_s}{2}+\tfrac{n_m}{4}+\tfrac{n_p}{8}-\tfrac{n_{b,p}}{8}-\tfrac{n_{b,s}}{2}", "On a log scale it is a points system: 8, 4, 2, 1 points for and against."),
        (r"P=\frac{O}{1+O}", "Convert odds back to a probability and compare with the thresholds."),
    ])


@app.cell
def _(mo):
    ev = mo.ui.dictionary({
        "vs": mo.ui.slider(0, 1, value=0, label="Very strong, pathogenic (a null variant where loss of function causes disease)", show_value=True),
        "s": mo.ui.slider(0, 3, value=0, label="Strong (same amino-acid change known; functional assay)", show_value=True),
        "m": mo.ui.slider(0, 4, value=1, label="Moderate (absent from population databases; hot spot)", show_value=True),
        "p": mo.ui.slider(0, 4, value=1, label="Supporting (conserved and predicted damaging; fits the phenotype)", show_value=True),
        "bp": mo.ui.slider(0, 3, value=0, label="Supporting, benign (predicted harmless; silent with no splice effect)", show_value=True),
        "bs": mo.ui.slider(0, 2, value=0, label="Strong, benign (too common; seen in healthy adults)", show_value=True),
        "prior": mo.ui.slider(0.01, 0.5, step=0.01, value=0.10, label="Prior probability", show_value=True),
    })
    mo.vstack(list(ev.values()))
    return (ev,)


@app.cell(hide_code=True)
def _(C, ev, mo, np, plt):
    _v = ev.value; _points = 8 * _v["vs"] + 4 * _v["s"] + 2 * _v["m"] + _v["p"] - _v["bp"] - 4 * _v["bs"]; _odds = _v["prior"] / (1 - _v["prior"]) * 350 ** (_points / 8); _post = _odds / (1 + _odds)
    _label = "Pathogenic" if _post > 0.99 else "Likely pathogenic" if _post >= 0.8995 else "Benign" if _post < 0.001 else "Likely benign" if _post < 0.10 else "Uncertain significance"
    _fig, _ax = plt.subplots(figsize=(9.5, 2.4)); _pts = np.arange(-12, 17); _pp = _v["prior"] / (1 - _v["prior"]) * 350 ** (_pts / 8); _pp = _pp / (1 + _pp)
    _ax.plot(_pts, _pp, "o-", color=C["grey"], ms=3); _ax.plot(_points, _post, "o", color=C["orange"], ms=11)
    for _t, _n in ((0.99, "pathogenic"), (0.90, "likely pathogenic"), (0.10, "likely benign"), (0.001, "benign")): _ax.axhline(_t, color=C["light"], lw=0.8); _ax.text(16.3, _t, _n, fontsize=7, va="center")
    _ax.set_yscale("logit"); _ax.set(xlabel="Points (supporting = 1, moderate = 2, strong = 4, very strong = 8; benign evidence negative)", ylabel="Probability pathogenic", xlim=(-12.5, 21))
    mo.vstack([mo.hstack([mo.stat(str(_points), label="Points"), mo.stat(f"{_post:.3f}", label="Posterior probability"), mo.callout(_label, kind="danger" if "athogenic" in _label else "success" if "enign" in _label else "neutral")], justify="start", gap=2), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the default (one moderate, one supporting) the odds rise ninefold and the posterior is 0.50: **uncertain**. That is where most missense variants stay, and it is an honest result, not a failure. Notice how wide the uncertain band is: from 0.10 to 0.90. Notice also that the prior matters: the 0.10 is a convention for a patient with a fitting disease, and is far too high for a variant found by screening a healthy person.

    The likelihood ratios assume the pieces of evidence are independent. Conservation and a predictor trained on conservation are not, which is why guidelines allow such evidence to be counted once.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    bayes_map, _view = ui.formula_map({
        "o0": dict(tex=r"O_0=\frac{\tangle{pr}}{1-\tangle{pr}}", fn=lambda pr: pr / (1 - pr), label="prior odds"),
        "lr": dict(tex=r"\text{LR}=350^{\,\tangle{pts}/8}", symbol=r"\text{LR}", fn=lambda pts: 350 ** (pts / 8), label="combined likelihood ratio"),
        "o": dict(tex=r"O=\use{o0}\cdot\use{lr}", fn=lambda o0, lr: o0 * lr, label="posterior odds"),
        "p": dict(tex=r"P=\frac{\use{o}}{1+\use{o}}", fn=lambda o: o / (1 + o), label="probability pathogenic"),
    }, dict(pr=ui.num(0.10, 0.01, 0.5, 0.01, "P_0", "prior probability", 2), pts=ui.num(3, -8, 16, 1, "n", "points")))
    mo.vstack([mo.md("**The same calculation as a chain.** Drag the points and the prior. Six points reach 0.90 with a prior of 0.10; how many with a prior of 0.01?"), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Too common to be the cause

    The cheapest and strongest evidence against a rare-disease variant is its frequency in the general population. A variant cannot be more common than the disease it is supposed to cause allows (Whiffin and colleagues, 2017). For a dominant disease:

    $$
    \text{maximum credible allele frequency}=\frac{\text{prevalence}\times\text{largest share of cases due to one variant}}{2\times\text{penetrance}}
    $$

    The 2 is there because each person carries two alleles. For a recessive disease, patients need two alleles, so the frequency enters squared and the bound takes a square root: $\text{share}\times\sqrt{\text{prevalence}/\text{penetrance}}$ in the simplest case of one gene. Then ask whether the count seen in a population database is compatible with that frequency, allowing for sampling: the largest count expected with 95% probability is a Poisson quantile.
    """)


@app.cell
def _(mo):
    af = mo.ui.dictionary({
        "prev": mo.ui.slider(-6, -2, step=0.1, value=-3.3, label="Disease prevalence (log10)", show_value=True),
        "share": mo.ui.slider(0.01, 1, step=0.01, value=0.1, label="Largest share of cases from one variant", show_value=True),
        "pen": mo.ui.slider(0.05, 1, step=0.05, value=0.5, label="Penetrance", show_value=True),
        "mode": mo.ui.dropdown(["dominant", "recessive"], value="dominant", label="Inheritance"),
        "an": mo.ui.slider(4, 6.2, step=0.1, value=5.2, label="Alleles in the database (log10)", show_value=True),
    })
    mo.vstack(list(af.values()))
    return (af,)


@app.cell(hide_code=True)
def _(C, af, mo, np, plt, stats):
    _a = af.value; _prev = 10 ** _a["prev"]; _an = 10 ** _a["an"]
    _max = _prev * _a["share"] / (2 * _a["pen"]) if _a["mode"] == "dominant" else _a["share"] * np.sqrt(_prev / _a["pen"])
    _ac = int(stats.poisson.ppf(0.95, _an * _max)); _fig, _ax = plt.subplots(figsize=(8, 2.8)); _k = np.arange(0, max(_ac * 2, 12))
    _ax.bar(_k, stats.poisson.pmf(_k, _an * _max), color=[C["blue"] if k <= _ac else C["orange"] for k in _k]); _ax.set(xlabel=f"Copies seen among {_an:,.0f} alleles", ylabel="Probability", title="If the variant were at its maximum credible frequency")
    mo.vstack([mo.hstack([mo.stat(f"{_max:.2e}", label="Maximum credible allele frequency"), mo.stat(str(_ac), label="Largest compatible count (95%)"), mo.stat(f"1 in {1 / (2 * _max * (1 - _max)):,.0f}" if _max < 0.5 else "-", label="Carriers at that frequency (2pq)")], justify="start", gap=2), _fig,
               mo.md(f"A variant seen **more than {_ac} times** among {_an:,.0f} alleles is too common to cause this disease under these assumptions (orange).")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Set the inheritance to recessive, prevalence to 1 in 400 (log10 = −2.6), share to 1 and penetrance to 1: the bound becomes 5%. That is roughly the situation of haemoglobin S where malaria is common, and it shows the limits of the filter. A recessive variant can be common, a variant protected by selection (carriers of HbS resist malaria) can be very common, and frequencies differ between populations. A variant that is rare in a database dominated by Europeans may be common where the database has few people. The frequencies themselves come from gnomAD, which this notebook could not query (see notebook 18 for the untested call).
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    af_map, _view = ui.formula_map({
        "af": dict(tex=r"\text{AF}_{max}=\frac{\tangle{prev}\cdot\tangle{share}}{2\cdot\tangle{pen}}", symbol=r"\text{AF}_{max}", fn=lambda prev, share, pen: prev * share / (2 * pen), label="maximum credible allele frequency (dominant)"),
        "lam": dict(tex=r"\lambda=\use{af}\cdot\tangle{an}", fn=lambda af, an: af * an, label="copies expected in the database"),
        "car": dict(tex=r"2pq=2\,\use{af}\,(1-\use{af})", symbol="2pq", fn=lambda af: 2 * af * (1 - af), label="share of people who carry it"),
    }, dict(prev=ui.num(0.0005, 0.0001, 0.01, 0.0001, r"\text{prev}", "prevalence", 4), share=ui.num(0.1, 0.01, 1, 0.01, r"\text{share}", "largest share from one variant", 2), pen=ui.num(0.5, 0.05, 1, 0.05, r"\text{pen}", "penetrance", 2), an=ui.num(150000, 10000, 1500000, 10000, r"\text{AN}", "alleles in the database")))
    mo.vstack([mo.md("**The dominant case as a chain.** Lower the penetrance: the bound loosens, because more carriers stay healthy."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. What a classification is, and is not

    | Claim | What it means | What it does not mean |
    |---|---|---|
    | Pathogenic | This variant can cause this disease, by the stated mechanism | That this person will be ill (penetrance), or how severely |
    | Uncertain significance | The evidence is insufficient either way | "Probably harmful" or "probably fine" |
    | Benign | Not a cause of the disease in question | No effect on anything |
    | Absent from ClinVar | Nobody has submitted it | Harmless |

    Classifications also change: ClinVar's "conflicting" class exists because laboratories disagree, and its stars record how well a classification is supported.
    """)


@app.cell(hide_code=True)
def _(mo, pd, snv, ui):
    mo.vstack([mo.ui.table(pd.crosstab(snv["class"], snv.stars.rename("review stars")).reset_index(), selection=None, show_column_summaries=False, label="HBB single-base records by review status (0 to 4 stars)"),
        ui.quiz("A gene lies on the minus strand. A VCF line reports T>A on the forward strand. In the transcript this is", ["T>A", "A>T", "A>U only in RNA", "Impossible to say"], 1, "Complement both alleles. HbS is genomic T>A and c.20A>T."),
        ui.quiz("A nonsense variant in the last exon of a gene, compared with one in the first exon, is", ["Always milder", "Always more severe", "Likely to escape NMD, so a truncated protein may be made, which can be milder or dominant-negative", "Not a real variant"], 2, "Escaping decay cuts both ways. In HBB the exon 3 stops cause the dominant form."),
        ui.quiz("A missense variant has one moderate and one supporting criterion. With a prior of 0.10 the posterior is 0.50. The right report is", ["Likely pathogenic", "Uncertain significance", "Likely benign", "Pathogenic"], 1, "0.50 lies between 0.10 and 0.90. A coin flip is not a diagnosis."),
        ui.quiz("Conservation separates pathogenic from benign ClinVar missense variants with AUC 0.75. Why is this an optimistic estimate of a predictor's value?", ["AUC is always optimistic", "Conservation was among the evidence used to assign the labels", "ClinVar is too small", "phyloP is wrong for primates"], 1, "The labels are not independent of the score: circularity."),
        mo.md("## Limits"), ui.limitations("19"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Count the possible single-base changes that create a stop codon, per codon of HBB. Which amino acids are one step from a stop?
    2. For every possible missense change, record whether ClinVar has it. Are the unseen ones less conserved?
    3. The three pathogenic synonymous variants: where do they lie relative to the exon ends? What does that suggest?
    4. Recompute section 4 with the distance to the *nearest atom of the other three chains* instead of the iron. Do interface residues carry pathogenic variants?
    5. Change the prior in section 6 to 0.01 (a screened healthy person). How many points are now needed for "likely pathogenic"?
    6. **Real tools:** Ensembl VEP, SnpEff, ANNOVAR, bcftools `csq`; SpliceAI; REVEL, AlphaMissense, CADD; gnomAD constraint (LOEUF); InterVar and the ClinGen specifications of the ACMG/AMP criteria; MANE Select transcripts.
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
