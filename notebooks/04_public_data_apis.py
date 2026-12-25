import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="18 Public data APIs")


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
    ui.header("18 · Public data APIs: from an accession to data", 80, [
        "read any web API as an address, a path and a list of parameters",
        "find the FASTQ files of a study at ENA, and records at NCBI with E-utilities",
        "query the UCSC Genome Browser for tracks, and convert between its coordinates and everyone else's",
        "fetch a protein from UniProt, its expression from GTEx and its structure from the Protein Data Bank",
        "look up proteomics and metabolomics studies in PRIDE and MetaboLights",
        "ask politely: limits, keys, paging, and keeping a record of what you asked",
    ], [])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Every analysis in this course began with a file somebody else deposited. This notebook shows how to ask the archives for such files and records from code. You need no client library: an API call is an ordinary web address.

    **How this notebook runs.** The first time it runs, every answer is fetched from the service itself and saved in `data/api_cache/`. After that the saved copies are used and the services are not asked again, so the notebook then works offline. Nothing is kept in the repository. Turn on the switch below to ask the services again and replace the saved copies. Databases are updated, so counts shown here can differ slightly from one download to the next.
    """)


@app.cell
def _(mo):
    live = mo.ui.switch(value=False, label="Ask the services again (replaces the saved answers)")
    live
    return (live,)


@app.cell
def _(live):
    from seqlab import api
    import json

    def ask(url, params=None, as_json=True):
        """One GET request through the cache. Shows what was asked, so that the address is never hidden."""
        try: text = api.get(url, params, live=live.value)
        except LookupError: raise
        except Exception as problem:                                   # the service is down, blocked or changed: say so and carry on with the saved answer, if there is one
            print(f"The request failed ({type(problem).__name__}: {str(problem)[:120]}). Showing the saved answer for {api.full_url(url, params)[:90]}")
            text = api.get(url, params, live=False)
        return json.loads(text) if as_json else text

    api.full_url("https://www.ebi.ac.uk/ena/portal/api/filereport", dict(accession="PRJNA276699", result="read_run", format="tsv"))
    return api, ask


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The anatomy of a request

    $$
    \underbrace{\texttt{https://www.ebi.ac.uk}}_{\text{host}}\ \underbrace{\texttt{/ena/portal/api/filereport}}_{\text{path: which question}}\ \texttt{?}\ \underbrace{\texttt{accession=PRJNA276699\&result=read\_run\&format=tsv}}_{\text{parameters: the details}}
    $$

    The answer is text: a table (TSV, CSV), JSON (nested dictionaries and lists), XML, or a file format such as FASTA or PDB. Three numbers come back with it and are worth knowing:

    | Status | Meaning | What to do |
    |---|---|---|
    | 200 | Fine | Read the answer |
    | 400, 404 | Your request is wrong, or the record does not exist | Fix the request. Retrying will not help |
    | 429 | Too many requests | Wait, then slow down |
    | 500-504 | The service has a problem | Wait and retry a few times, with growing pauses |

    `seqlab.api.get` is forty lines of standard library. It waits half a second between requests to the same host, names itself in the `User-Agent` header, and saves every answer. Those three habits are most of what "polite" means.

    Build a request yourself:
    """)


@app.cell
def _(mo):
    builder = mo.ui.dictionary({
        "service": mo.ui.dropdown({"ENA: runs of a study": "ena", "NCBI: search a database": "ncbi", "UCSC: rows of a track": "ucsc", "UniProt: one protein": "uniprot", "PDB: one structure": "pdb"}, value="ENA: runs of a study", label="Service"),
        "id": mo.ui.text("PRJNA276699", label="Accession or search term"),
    })
    builder
    return (builder,)


@app.cell(hide_code=True)
def _(api, builder, mo):
    _s, _id = builder.value["service"], builder.value["id"].strip()
    _url = {"ena": api.full_url("https://www.ebi.ac.uk/ena/portal/api/filereport", dict(accession=_id, result="read_run", fields="run_accession,read_count,fastq_ftp", format="tsv")),
            "ncbi": api.full_url("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", dict(db="sra", term=_id, retmax=20, retmode="json")),
            "ucsc": api.full_url("https://api.genome.ucsc.edu/getData/track", dict(genome="hg38", track=_id if _id.isalnum() and not _id.startswith("PRJ") else "ncbiRefSeqSelect", chrom="chr11", start=5225000, end=5228000)),
            "uniprot": f"https://rest.uniprot.org/uniprotkb/{_id if len(_id) in (6, 10) else 'P68871'}.json",
            "pdb": f"https://data.rcsb.org/rest/v1/core/entry/{_id if len(_id) == 4 else '4HHB'}"}[_s]
    mo.md(f"The address to ask (paste it into a browser to see the raw answer):\n\n```text\n{_url}\n```")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. ENA: from a study accession to FASTQ files

    Papers cite a study accession (PRJNA…, PRJEB…, SRP…, or GSE… at GEO). Reads live in three mirrored archives: SRA (USA), ENA (Europe) and DDBJ (Japan). ENA is the easiest to script, because one call lists the runs of a study with direct links to gzipped FASTQ files.

    The study below is the yeast ribosome profiling and RNA-seq experiment behind the files of notebooks 15 and 20.
    """)


@app.cell
def _(ask, mo, pd):
    ENA_FIELDS = "run_accession,sample_title,library_strategy,read_count,base_count,fastq_bytes,fastq_ftp"
    ena_text = ask("https://www.ebi.ac.uk/ena/portal/api/filereport", dict(accession="PRJNA276699", result="read_run", fields=ENA_FIELDS, format="tsv"), as_json=False)
    runs = pd.read_csv(__import__("io").StringIO(ena_text), sep="\t")
    runs["files"] = runs.fastq_ftp.str.count(";") + 1
    runs["GB to download"] = runs.fastq_bytes.astype(str).map(lambda s: sum(int(x) for x in s.split(";") if x) / 1e9).round(2)
    mo.ui.table(runs.drop(columns=["fastq_ftp", "fastq_bytes"]), selection=None, page_size=6, show_column_summaries=False)
    return (runs,)


@app.cell(hide_code=True)
def _(C, plt, runs):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.4)); _c = [C["blue"] if f == 2 else C["orange"] for f in runs.files]
    _ax[0].bar(range(len(runs)), runs.read_count / 1e6, color=_c); _ax[0].set(xlabel="Run", ylabel="Reads (millions)", title=f"{len(runs)} runs, {runs.read_count.sum() / 1e6:.0f} million reads")
    _ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["blue"], label="Paired (two files)"), plt.Rectangle((0, 0), 1, 1, color=C["orange"], label="Single (one file)")], fontsize=8)
    _ax[1].scatter(runs.read_count / 1e6, runs["GB to download"], color=_c, s=22); _ax[1].set(xlabel="Reads (millions)", ylabel="Download size (GB)", title=f"Whole study: {runs['GB to download'].sum():.0f} GB"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Always look at the size before you download.** This small yeast study is tens of gigabytes. The notebooks of this course use the first 200,000 to 400,000 reads of a run, which you can take without downloading the rest:

    ```bash
    curl -s https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR182/003/SRR1822153/SRR1822153_1.fastq.gz | gzip -dc | head -n 800000 | gzip > small_1.fastq.gz
    ```

    Things that go wrong: `fastq_ftp` has no `https://` in front and holds two files joined by a semicolon for paired runs (and sometimes a third file of unpaired reads). `library_strategy` is what the submitter chose, and here it says `OTHER` for ribosome profiling. Metadata are only as good as the person who typed them.

    ## 3. NCBI E-utilities: search, summarise, fetch

    All of NCBI's databases (SRA, GEO, ClinVar, PubMed, nucleotide, protein, gene, …) answer to the same three calls:

    | Call | Does | Returns |
    |---|---|---|
    | `esearch` | search one database with a query | a count and a list of numeric ids |
    | `esummary` | describe those ids | short records |
    | `efetch` | deliver the records themselves | FASTA, GenBank, XML, … |

    Queries use field tags in square brackets, exactly as on the website.
    """)


@app.cell
def _(ask, mo, pd):
    EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    CLINVAR_TERM = 'HBB[gene] AND "pathogenic"[Clinical significance] AND "single nucleotide variant"[Type of variation]'
    found = ask(EUTILS + "esearch.fcgi", dict(db="clinvar", term=CLINVAR_TERM, retmax=20, retmode="json"))["esearchresult"]
    summaries = ask(EUTILS + "esummary.fcgi", dict(db="clinvar", id=",".join(found["idlist"][:8]), retmode="json"))["result"]
    clinvar_first = pd.DataFrame([{"id": u, "variant": summaries[u]["title"], "classification": summaries[u]["germline_classification"]["description"],
                                   "consequence": ", ".join(summaries[u]["molecular_consequence_list"])} for u in summaries["uids"]])
    mo.vstack([mo.md(f"The search found **{found['count']}** records and returned the first {len(found['idlist'])} ids. NCBI rewrote the query as: `{found['querytranslation']}`"),
               mo.ui.table(clinvar_first, selection=None, show_column_summaries=False)])
    return (EUTILS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the rewritten query. The tag `[Clinical significance]` was not recognised and became `[All Fields]`, so "pathogenic" also matches *likely pathogenic*, *conflicting classifications of pathogenicity* and so on, which is why the table is not all "Pathogenic". **A search that runs without an error is not a search that did what you meant.** Check `querytranslation` every time.

    `efetch` delivers sequence. Coordinates here are 1-based and include both ends:
    """)


@app.cell
def _(EUTILS, ask, mo):
    hbb_fasta = ask(EUTILS + "efetch.fcgi", dict(db="nuccore", id="NC_000011.10", seq_start=5225001, seq_stop=5228000, rettype="fasta", retmode="text"), as_json=False)
    hbb_region = "".join(hbb_fasta.split("\n")[1:])
    mo.md(f"`{hbb_fasta.splitlines()[0]}`\n\n{len(hbb_region):,} bases, starting `{hbb_region[:60]}…`")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Rules of the house.** Without a key NCBI allows three requests a second, with a free key ten. Add `api_key=…`, `tool=…` and `email=…` to every call in real work. For more than a few hundred ids, pass `usehistory=y` to `esearch` and hand the returned `WebEnv` and `query_key` to `efetch`, in pages of `retmax`, instead of pasting ids into the address. GEO is reached the same way with `db=gds` (the series accession goes in the term, as `GSE66386[ACCN]`).

    *NCBI asks users of its data to read its [policies and disclaimers](https://www.ncbi.nlm.nih.gov/home/about/policies/).*

    ## 4. UCSC Genome Browser: tracks as tables

    Everything the browser draws is a table you can ask for: genes, variants, conservation, CpG islands, repeats, and thousands more. One call returns the rows of a track in a region.
    """)


@app.cell
def _(ask, mo, pd):
    UCSC = "https://api.genome.ucsc.edu/"
    REGION = dict(genome="hg38", chrom="chr11", start=5225000, end=5228000)
    refseq = ask(UCSC + "getData/track", dict(track="ncbiRefSeqSelect", **REGION))["ncbiRefSeqSelect"][0]
    exon_starts = [int(x) for x in refseq["exonStarts"].strip(",").split(",")]; exon_ends = [int(x) for x in refseq["exonEnds"].strip(",").split(",")]
    clinvar_track = pd.DataFrame(ask(UCSC + "getData/track", dict(track="clinvarMain", **REGION))["clinvarMain"])
    phylop = pd.DataFrame(ask(UCSC + "getData/track", dict(track="phyloP100way", genome="hg38", chrom="chr11", start=5225400, end=5227100))["phyloP100way"])
    chrom_sizes = ask(UCSC + "list/chromosomes", dict(genome="hg38"))["chromosomes"]
    mo.md(f"**{refseq['name2']}** ({refseq['name']}), strand `{refseq['strand']}`, transcript {refseq['txStart']:,}-{refseq['txEnd']:,}, coding {refseq['cdsStart']:,}-{refseq['cdsEnd']:,}, {refseq['exonCount']} exons. "
          f"{len(clinvar_track):,} ClinVar records and {len(phylop):,} conservation values in the window. chr11 is {chrom_sizes['chr11']:,} bases long.")
    return clinvar_track, exon_ends, exon_starts, phylop, refseq


@app.cell(hide_code=True)
def _(C, clinvar_track, exon_ends, exon_starts, np, phylop, plt, refseq):
    _snv = clinvar_track[clinvar_track.type == "single nucleotide variant"].copy(); _snv["path"] = _snv.clinSign.str.contains("athogenic") & ~_snv.clinSign.str.contains("onflicting")
    _fig, _ax = plt.subplots(3, 1, figsize=(11, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[0.7, 1.5, 1.6]))
    _ax[0].plot([refseq["txStart"], refseq["txEnd"]], [0, 0], color="k", lw=1)
    for _a, _b in zip(exon_starts, exon_ends):
        _ax[0].add_patch(plt.Rectangle((_a, -0.18), _b - _a, 0.36, color=C["light"])); _lo, _hi = max(_a, refseq["cdsStart"]), min(_b, refseq["cdsEnd"])
        if _hi > _lo: _ax[0].add_patch(plt.Rectangle((_lo, -0.4), _hi - _lo, 0.8, color=C["blue"]))
    _ax[0].annotate("", (refseq["txStart"] - 40, 0), (refseq["txStart"] + 120, 0), arrowprops=dict(arrowstyle="->")); _ax[0].set(ylim=(-0.6, 0.6), yticks=[], title="HBB reads right to left (minus strand). Thick: coding. Thin: untranslated"); _ax[0].spines[["left"]].set_visible(False)
    _bins = np.arange(5225400, 5227101, 20); _ax[1].hist([_snv.chromStart[~_snv.path], _snv.chromStart[_snv.path]], bins=_bins, stacked=True, color=[C["light"], C["vermillion"] if "vermillion" in C else C["orange"]], label=["Other ClinVar SNVs", "Pathogenic or likely pathogenic"]); _ax[1].set(ylabel="Variants per 20 bp"); _ax[1].legend(fontsize=8, loc="upper center", ncols=2)
    _ax[2].fill_between(phylop.start, phylop.value.rolling(15, center=True, min_periods=1).mean(), color=C["green"], step="mid"); _ax[2].axhline(0, color="k", lw=0.6); _ax[2].set(xlabel="Position on chr11 (hg38, 0-based)", ylabel="phyloP, 100 vertebrates\n(15 bp mean)", xlim=(5225400, 5227100)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three tracks, one picture, and a result: disease-causing variants pile up in the coding exons and at the exon edges, where 100 vertebrate genomes also agree most (high phyloP). Introns are freer. Notebook 08 turns this picture into numbers. *Variant rows come from ClinVar and the gene model from NCBI RefSeq, both served through UCSC.*

    ### Coordinates: the classic off-by-one

    UCSC tables, BED and BAM count from 0 and leave the end out ("0-based, half-open"). VCF, GFF, HGVS, Ensembl, NCBI and the position box of the UCSC website itself count from 1 and include the end. The same three bases:
    """)


@app.cell
def _(mo):
    coord = mo.ui.slider(1, 12, value=4, label="First base of the feature (1-based)", show_value=True)
    coord_len = mo.ui.slider(1, 6, value=3, label="Length", show_value=True)
    mo.hstack([coord, coord_len], justify="start", gap=2)
    return coord, coord_len


@app.cell(hide_code=True)
def _(C, coord, coord_len, mo, plt):
    _s1, _n = coord.value, coord_len.value; _seq = "GATTACAGATTACAGA"; _fig, _ax = plt.subplots(figsize=(10, 2.3))
    for _i, _ch in enumerate(_seq):
        _in = _s1 - 1 <= _i < _s1 - 1 + _n; _ax.add_patch(plt.Rectangle((_i, 0), 1, 1, facecolor=C["orange"] if _in else "white", edgecolor="k")); _ax.text(_i + 0.5, 0.5, _ch, ha="center", va="center", fontsize=13)
        _ax.text(_i + 0.5, 1.25, str(_i + 1), ha="center", fontsize=9, color=C["blue"]); _ax.text(_i, -0.45, str(_i), ha="center", fontsize=9, color=C["green"])
    _ax.text(len(_seq), -0.45, str(len(_seq)), ha="center", fontsize=9, color=C["green"]); _ax.text(-0.6, 1.25, "1-based: numbers name bases", ha="right", fontsize=9, color=C["blue"]); _ax.text(-0.6, -0.45, "0-based: numbers name the gaps", ha="right", fontsize=9, color=C["green"])
    _ax.set(xlim=(-7, len(_seq) + 0.5), ylim=(-0.9, 1.8)); _ax.axis("off")
    mo.vstack([_fig, mo.md(f"| System | Start | End | Length |\n|---|---|---|---|\n| 1-based, closed (VCF, GFF, Ensembl, HGVS) | {_s1} | {_s1 + _n - 1} | end − start + 1 = {_n} |\n| 0-based, half-open (BED, BAM, UCSC tables) | {_s1 - 1} | {_s1 + _n - 1} | end − start = {_n} |\n\nOnly the start changes. Half-open intervals make lengths and neighbours simple: `[a, b)` and `[b, c)` touch without overlapping.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. UniProt: what is known about a protein

    UniProt gathers function, features, variants and cross-references for a protein. One entry as JSON, and a search as a table:
    """)


@app.cell
def _(ask, mo, pd):
    hbb_uniprot = ask("https://rest.uniprot.org/uniprotkb/P68871.json")
    protein_seq = hbb_uniprot["sequence"]["value"]
    features = pd.DataFrame([{"type": f["type"], "start": f["location"]["start"]["value"], "end": f["location"]["end"]["value"], "note": f.get("description", "")} for f in hbb_uniprot["features"]])
    uniprot_search = ask("https://rest.uniprot.org/uniprotkb/search", dict(query="gene_exact:HBB AND organism_id:9606 AND reviewed:true", fields="accession,id,gene_names,length,mass", format="tsv"), as_json=False)
    mo.vstack([mo.md(f"**{hbb_uniprot['uniProtkbId']}**: {hbb_uniprot['proteinDescription']['recommendedName']['fullName']['value']}, {len(protein_seq)} residues, entry version {hbb_uniprot['entryAudit']['entryVersion']} "
                     f"(last annotation update {hbb_uniprot['entryAudit']['lastAnnotationUpdateDate']}). The search returned:\n\n```text\n{uniprot_search}```"),
               mo.ui.table(features.type.value_counts().rename_axis("feature type").reset_index(name="count"), selection=None, page_size=6, show_column_summaries=False)])
    return (features,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `fields=` chooses the columns and `format=` the layout (`tsv`, `json`, `fasta`). Searches return 25 rows unless you set `size=`, and long results come in pages: the address of the next page is in the `Link` header of the answer. Looping until no next page is left is the only safe way to get "all" of anything.

    Note the entry version and date. Records change; an analysis that does not say when it asked cannot be repeated.

    ## 6. GTEx: expression across human tissues

    GTEx measured RNA in about fifty tissues of several hundred donors. Its portal answers questions about one gene at a time. XIST, the gene that silences one X chromosome, should be high in every female-only tissue and low in male-only ones:
    """)


@app.cell
def _(ask, pd):
    gtex = pd.DataFrame(ask("https://gtexportal.org/api/v2/expression/medianGeneExpression", dict(gencodeId="ENSG00000229807.10", datasetId="gtex_v8"))["data"]).sort_values("median")
    return (gtex,)


@app.cell(hide_code=True)
def _(C, gtex, plt):
    _only_f = ["Ovary", "Uterus", "Vagina", "Cervix_Ectocervix", "Cervix_Endocervix", "Fallopian_Tube"]; _only_m = ["Testis", "Prostate"]
    _col = [C["orange"] if t in _only_f else C["blue"] if t in _only_m else C["light"] for t in gtex.tissueSiteDetailId]; _fig, _ax = plt.subplots(figsize=(11, 3.6))
    _ax.bar(range(len(gtex)), gtex["median"], color=_col); _ax.set_xticks(range(len(gtex)), gtex.tissueSiteDetailId.str.replace("_", " ").str.slice(0, 22), rotation=90, fontsize=6); _ax.set(ylabel="Median XIST (TPM)", title="XIST across 54 GTEx tissues")
    _ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["orange"], label="Female donors only"), plt.Rectangle((0, 0), 1, 1, color=C["blue"], label="Male donors only"), plt.Rectangle((0, 0), 1, 1, color=C["light"], label="Both sexes mixed")], fontsize=8); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The median of a mixed tissue sits between the sexes, which is why a median over donors hides structure (notebook 14 used XIST to check sample sex). GTEx wants a **versioned** Ensembl id: `ENSG00000229807.10` works for release 8, `ENSG00000229807` returns an empty list with status 200. An empty answer is not an error message, so test for it.

    ## 7. Protein Data Bank: structures

    The PDB holds experimentally determined structures. The data API describes an entry; the file server delivers coordinates. Haemoglobin, entry 4HHB:
    """)


@app.cell
def _(ask, mo):
    entry = ask("https://data.rcsb.org/rest/v1/core/entry/4HHB")
    beta = ask("https://data.rcsb.org/rest/v1/core/polymer_entity/4HHB/2")
    pdb_text = ask("https://files.rcsb.org/download/4HHB.pdb", as_json=False)
    from seqlab.projects.p04 import read_atoms
    atoms = read_atoms(pdb_text)
    mo.md(f"**{entry['struct']['title'].capitalize()}.** {entry['exptl'][0]['method'].capitalize()}, resolution {entry['rcsb_entry_info']['resolution_combined'][0]} Å, deposited {entry['rcsb_accession_info']['deposit_date'][:10]}. "
          f"{entry['rcsb_entry_info']['polymer_entity_count']} distinct chains. Entity 2 is {beta['rcsb_polymer_entity']['pdbx_description']} (chains {beta['entity_poly']['pdbx_strand_id']}), "
          f"mapped to UniProt {beta['rcsb_polymer_entity_container_identifiers']['uniprot_ids'][0]}. The file has {len(atoms):,} atoms.")
    return (atoms,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A PDB file is fixed-width text: the columns of a line, not the spaces, define the fields. Each `ATOM` line gives an atom's name, residue, chain and position in ångström (1 Å = 0.1 nm; a carbon-carbon bond is about 1.5 Å). From positions alone you can compute what touches what.

    Choose a chain and a distance, and see which amino acids surround the iron atom that carries oxygen:
    """)


@app.cell
def _(mo):
    chain_pick = mo.ui.dropdown(["A", "B", "C", "D"], value="B", label="Chain (A, C: alpha; B, D: beta)")
    cut = mo.ui.slider(2.0, 8.0, step=0.5, value=4.5, label="Distance from the iron (Å)", show_value=True)
    mo.hstack([chain_pick, cut], justify="start", gap=2)
    return chain_pick, cut


@app.cell(hide_code=True)
def _(C, atoms, chain_pick, cut, mo, np, plt):
    _ch = [a for a in atoms if a["chain"] == chain_pick.value]; _fe = next(a["xyz"] for a in _ch if a["het"] and a["element"] == "FE")
    _ca = [a for a in _ch if not a["het"] and a["atom"] == "CA"]; _xyz = np.array([a["xyz"] for a in _ca]); _num = np.array([a["number"] for a in _ca])
    _near = {}
    for _a in _ch:
        if not _a["het"]:
            _d = np.linalg.norm(_a["xyz"] - _fe)
            if _d <= cut.value: _near[(_a["number"], _a["residue"])] = min(_d, _near.get((_a["number"], _a["residue"]), 99))
    _dist = np.linalg.norm(_xyz[:, None] - _xyz[None], axis=2); _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4))
    _im = _ax[0].imshow(_dist, cmap="viridis_r", origin="lower", extent=(_num[0], _num[-1], _num[0], _num[-1])); plt.colorbar(_im, ax=_ax[0], label="Cα-Cα distance (Å)"); _ax[0].set(xlabel="Residue", ylabel="Residue", title=f"Chain {chain_pick.value}: distance map")
    _dfe = np.linalg.norm(_xyz - _fe, axis=1); _ax[1].plot(_num, _dfe, color=C["grey"], lw=1); _hit = np.isin(_num, [k[0] for k in _near]); _ax[1].scatter(_num[_hit], _dfe[_hit], color=C["orange"], zorder=3, label=f"Any atom within {cut.value} Å"); _ax[1].set(xlabel="Residue", ylabel="Cα distance to the iron (Å)", title="Who is near the haem iron?"); _ax[1].legend(fontsize=8)
    mo.vstack([_fig, mo.md("**Within reach:** " + (", ".join(f"{r}{n} ({d:.1f} Å)" for (n, r), d in sorted(_near.items())) or "nothing yet") + ".")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The bands parallel to the diagonal of the map are α-helices (residues *i* and *i* + 4 are close); haemoglobin is almost all helix. At 2.5 Å a single residue holds the iron: the "proximal" histidine (His 87 in alpha, His 92 in beta chains). Widen the distance and the "distal" histidine appears on the other side, where oxygen binds. UniProt marks the same two residues as binding sites, at positions 93 and 64 of the beta chain:
    """)


@app.cell
def _(ask, features, mo):
    binding = features[features.type == "Binding site"]
    afdb = ask("https://alphafold.ebi.ac.uk/api/prediction/P68871")[0]
    mo.vstack([mo.ui.table(binding, selection=None, show_column_summaries=False),
               mo.md(f"**Numbering differs by one.** UniProt counts the first methionine, which the cell removes; the PDB file numbers the mature chain. His 92 in 4HHB is residue 93 at UniProt and codon 93 in the gene, while older haemoglobin papers say β92 (and call sickle cell β6 Glu→Val, HGVS p.Glu7Val). "
                     f"Check which numbering a source uses before joining tables.\n\n**Predicted structures.** The AlphaFold database has a model for nearly every UniProt entry: `{afdb['entryId']}`, mean confidence (pLDDT) {afdb['globalMetricValue']}, "
                     f"{float(afdb['fractionPlddtVeryHigh']):.0%} of residues with very high confidence. A prediction has no ligands, no partners and no alternative states: haemoglobin's change of shape on binding oxygen is not in it.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. PRIDE and MetaboLights: proteomics and metabolomics studies

    Mass-spectrometry data have their own archives, with the same logic as SRA: a study accession (PXD… for proteomics in PRIDE, MTBLS… for metabolomics in MetaboLights), a description, and raw files. Their records come from the archives' own web APIs:
    """)


@app.cell
def _(api, mo, pd):
    pride = api.record("pride_PXD000001"); mtbls = api.record("metabolights_MTBLS79")
    mo.ui.table(pd.DataFrame([
        {"archive": "PRIDE", "accession": pride["accession"], "title": pride["title"], "organism": ", ".join(pride["organisms"]), "instrument": ", ".join(pride["instruments"]), "released": pride["publication_date"]},
        {"archive": "MetaboLights", "accession": mtbls["accession"], "title": mtbls["title"], "organism": "cow and sheep heart", "instrument": mtbls["assays"][0]["platform"], "released": mtbls["release_year"]},
    ]), selection=None, show_column_summaries=False, wrapped_columns=["title"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    MTBLS79 is the study analysed in notebook 38. Both archives have web APIs (`https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD000001` and `https://www.ebi.ac.uk/metabolights/ws/studies/MTBLS79`). Both answered from an ordinary network in December 2026 (`pixi run test-live`).

    **How these calls were tested.** Every service in this notebook, UCSC's `list/chromosomes` call included, answered as expected from an ordinary network in December 2026. `pixi run test-live` repeats that check, and `pixi run test-data` asks each address whether it still answers.

    ## 9. Services to know that could not be tested here

    The network this course was written on blocks the services below, so **the following code has not been run**. The addresses and field names follow each service's documentation as I know it; check them before relying on them. They are here because you will need them.

    ```python
    import requests

    # Ensembl REST: genes, sequences, variant consequences (VEP). 1-based coordinates. At most 15 requests a second.
    r = requests.get("https://rest.ensembl.org/lookup/symbol/homo_sapiens/HBB", params={"expand": 1}, headers={"Content-Type": "application/json"})
    r = requests.get("https://rest.ensembl.org/vep/human/hgvs/NM_000518.5:c.20A>T", headers={"Content-Type": "application/json"})

    # ENCODE: ChIP-seq, ATAC-seq and other functional experiments. Every page of the website is JSON if you ask for it.
    r = requests.get("https://www.encodeproject.org/search/", params={"type": "Experiment", "assay_title": "TF ChIP-seq", "target.label": "CTCF",
                     "biosample_ontology.term_name": "K562", "format": "json", "limit": 5}, headers={"Accept": "application/json"})

    # gnomAD: allele frequencies. GraphQL: one address, and the question travels as text in a POST request.
    query = '{ variant(variantId: "11-5227002-T-A", dataset: gnomad_r4) { variant_id genome { ac an } exome { ac an } } }'
    r = requests.post("https://gnomad.broadinstitute.org/api", json={"query": query})

    # GDC (TCGA and other cancer projects): filters are JSON; open-access files download by id.
    filters = {"op": "and", "content": [{"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-BRCA"]}},
                                        {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}}]}
    r = requests.post("https://api.gdc.cancer.gov/files", json={"filters": filters, "fields": "file_id,file_name,cases.submitter_id", "size": 5})

    # CELLxGENE Census: single-cell data. A Python package rather than a web address (pip install cellxgene-census).
    import cellxgene_census
    with cellxgene_census.open_soma() as census:
        adata = cellxgene_census.get_anndata(census, "Homo sapiens", obs_value_filter="tissue_general == 'blood' and cell_type == 'B cell'", var_value_filter="feature_name in ['MS4A1', 'CD79A']")
    ```

    ## 10. Which service for which question

    | Question | Service | Auth | Tested here |
    |---|---|---|---|
    | Where are the reads of this study? | ENA portal `filereport` | none | yes |
    | Which records match this query (SRA, GEO, ClinVar, PubMed)? | NCBI E-utilities | optional key | yes |
    | What lies in this genomic region? | UCSC `getData/track` | none | yes, once (see below) |
    | What does this variant do? How common is it? | Ensembl VEP; gnomAD | none | no |
    | What is known about this protein? | UniProt | none | yes |
    | Where is this gene expressed? | GTEx | none | yes |
    | What does this protein look like? | RCSB PDB; AlphaFold DB | none | yes |
    | Which experiments measured this factor in this cell type? | ENCODE | none | no |
    | Tumour data | GDC | token for controlled data | no |
    | Proteomics and metabolomics studies | PRIDE; MetaboLights | none | project and study records as JSON |
    | Single-cell atlases | CELLxGENE Census | none | no |

    Human reads and genotypes are often **controlled access** (dbGaP, EGA): the metadata are public, the data need an application. No amount of scripting changes that.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A BED file has the line chr11 5225463 5225726. How long is the feature, and what is its first base in a VCF?", ["263 bases; 5225463", "263 bases; 5225464", "264 bases; 5225464", "264 bases; 5225463"], 1, "Half-open: length is end minus start. The first base, counted from 1, is start + 1."),
        ui.quiz("A request returns status 200 and an empty list. What do you conclude?", ["There are no data for this gene", "The service is down", "Nothing yet: the request may be valid but not what the service expects, such as an unversioned id", "Retry until it works"], 2, "200 only means the request was understood. GTEx returns an empty list for an id without its version."),
        ui.quiz("You need summaries for 40,000 SRA ids. What is the right approach?", ["One request per id, as fast as possible", "Paste all ids into one address", "esearch with usehistory=y, then fetch in pages with a key and a pause", "Scrape the website"], 2, "The history server keeps the id list at NCBI. Pages and pauses keep you within the limits."),
        ui.quiz("A paper from 2019 says a variant is 'of uncertain significance'. Your ClinVar query today says 'likely pathogenic'. Who is right?", ["The paper", "ClinVar, always", "Both, for their date: records change, so note the date and version of every query", "Neither"], 2, "Archives are revised. Save what you were sent, with the date."),
        mo.md("## Limits"), ui.limitations("04"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Turn on the live switch and change the study to `PRJNA229998` (the airway experiment of notebook 16). How many runs, and how many gigabytes?
    2. Change the ClinVar term to `HBB[gene] AND clinsig_pathogenic[Properties]`. Does `querytranslation` now keep your filter? How does the count change?
    3. Ask UCSC for the track `cpgIslandExt` in the same window (live). HBB has no CpG island: what does that suggest about its promoter?
    4. Compute the distance between the two iron atoms of chains A and B in 4HHB.
    5. Ask UniProt for all reviewed human proteins with the keyword `Oxygen transport` as TSV, and follow the `Link` header until it ends.
    6. **Real tools:** `requests` with `requests-cache`; Biopython `Entrez`; `pysradb` and `fastq-dl`; nf-core `fetchngs`; `gget`; UCSC `bigBedToBed` and `bigWigToBedGraph` reading remote files; `biotite` and `gemmi` for structures.
    """)})])


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    form04, view04 = panel.editor("P04")
    view04
    return (form04,)


@app.cell(hide_code=True)
def _(form04, panel):
    panel.result("P04", form04)


if __name__ == "__main__":
    app.run()
