import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="00 Start here")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    from seqlab import data, ui
    return data, mo, ui


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Seqlab: sequencing analysis and the mathematics behind it

    Forty-nine notebooks take you from experimental design and raw reads to finished figures, and on to proteins, metabolites, public databases and reproducible workflows; twelve more take the algorithms apart. Notebooks 01 to 31 each end with a small graded project. Each one follows the same path:

    1. **Download** a small public dataset (or simulate one when knowing the truth teaches more).
    2. **Preprocess** it with short, readable code.
    3. **Take the mathematics apart** with sliders and step-through widgets.
    4. **Analyse** the data and draw the figures you would see in a paper.
    5. **Check the limits**: what the analysis cannot tell you, plus a quiz and exercises.

    The algorithms are written out in the notebooks on purpose. They are for learning. For real projects use the
    established tools that each notebook names.

    **[A00 Algorithms](A00_algorithms.py)** opens the second half: eleven chapters following *Bioinformatics
    Algorithms* by Compeau and Pevzner, with a bench for all 124 problems of its Rosalind track.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How marimo works, in one minute

    A marimo notebook is **reactive**: change a value and every cell that depends on it runs again. Try it.
    """)
    return


@app.cell
def _(mo):
    depth = mo.ui.slider(1, 60, value=30, label="Mean depth (x)", show_value=True)
    genome = mo.ui.dropdown({"SARS-CoV-2 (30 kb)": 3e4, "Yeast (12 Mb)": 1.2e7, "Human (3.1 Gb)": 3.1e9},
                            value="Human (3.1 Gb)", label="Genome")
    read_len = mo.ui.slider(50, 300, step=25, value=150, label="Read length (bp)", show_value=True)
    mo.hstack([genome, depth, read_len], justify="start", gap=2)
    return depth, genome, read_len


@app.cell
def _(depth, genome, mo, read_len):
    import math

    n_reads = depth.value * genome.value / read_len.value          # C = N L / G, solved for N
    missed = math.exp(-depth.value) * genome.value                 # Poisson P(0) times genome size
    mo.hstack([
        mo.stat(f"{n_reads / 1e6:,.2f} M", label="Reads needed", caption="N = C G / L"),
        mo.stat(f"{missed:,.1f} bp", label="Expected bases with zero reads", caption="G · exp(-C), ideal case"),
    ], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two numbers updated because their cell reads the sliders. Useful things to know:

    - Every cell can be edited. Click the code, change it, press **Ctrl/Cmd + Enter**.
    - Cells whose code is hidden have an eye icon at their top right to show it.
    - Names that start with `_` are private to one cell. Other names must be defined in only one cell.
    - Underlined numbers inside formulas can be dragged left and right, or clicked to type a value.
    - Hover over any widget value in code: `depth.value` is ordinary Python.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Suggested route

    Do 01 first: everything later uses it. After that, follow the arrows or jump to what you need.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    graph LR
      N01[01 Probability toolkit] --> N02[02 Reads and alignment]
      N01 --> N03[03 Design and power]
      N02 --> N04[04 Public data APIs]
      N04 --> N05[05 Reproducible workflows]
      N02 --> N06[06 Variants]
      N06 --> N07[07 Copy number, SVs, signatures]
      N04 --> N08[08 Variant interpretation]
      N07 --> N09[09 Structural variants]
      N08 --> N09
      N06 --> N10[10 Populations, assembly]
      N10 --> N11[11 Fine-mapping, colocalisation]
      N11 --> N12[12 Several causal variants, scores, MR]
      N12 --> N13[13 Heritability]
      N10 --> N14[14 Selection and the clock]
      N06 --> N15[15 Can you trust it?]
      N02 --> N16[16 RNA library prep]
      N16 --> N17[17 Differential expression]
      N17 --> N18[18 Isoforms]
      N17 --> N19[19 Single cell, spatial]
      N18 --> N20[20 APEX-seq, CLIP, structure]
      N18 --> N21[21 Transcription to translation]
      N18 --> N22[22 Long-read isoforms]
      N02 --> N23[23 ChIP-seq, motifs]
      N23 --> N24[24 ATAC-seq]
      N23 --> N25[25 Methylation]
      N23 --> N26[26 Hi-C]
      N24 --> N27[27 Linking peaks to genes]
      N23 --> N28[28 Chromatin states]
      N19 --> N29[29 Single-cell clean-up]
      N19 --> N30[30 Pseudotime]
      N29 --> N31[31 CITE-seq, integration]
      N19 --> N32[32 Spatial deconvolution]
      N19 --> N33[33 Immune repertoires]
      N31 --> N34[34 Cell-cell communication]
      N29 --> N35[35 Perturb-seq]
      N17 --> N36[36 Proteomics]
      N36 --> N37[37 Proteomics II]
      N36 --> N38[38 Protein inference]
      N38 --> N39[39 Protein structures]
      N36 --> N40[40 Metabolomics]
      N40 --> N41[41 LC-MS features]
      N19 --> N42[42 The gut microbiome]
      N10 --> N43[43 Screens, eQTL, multi-omics]
      N17 --> N43
      N43 --> N44[44 Multi-omics]
      N44 --> N46[46 Machine learning on omics]
      N46 --> N47[47 Regularised regression]
      N46 --> N48[48 Trees and importance]
      N23 --> N49[49 Sequence models]
      N46 --> N49
      N43 --> N45[45 Co-expression networks]
      N44 --> N50[50 Survival analysis]
      N50 --> N51[51 Diagnostic tests]
      N51 --> N52[52 Trials and subgroups]
      N52 --> N53[53 Causal inference]
      N53 --> N54[54 Meta-analysis]
      N08 --> N55[55 Chemoinformatics]
      N55 --> N56[56 Virtual screening]
      N55 --> N57[57 Dose-response curves]
    """)
    return


@app.cell(hide_code=True)
def _(mo, ui):
    analyses = ui.analyses()
    group = mo.ui.dropdown(["All"] + list(dict.fromkeys(analyses.group)), value="All", label="Group")
    search = mo.ui.text(placeholder="e.g. splicing", label="Search")
    mo.vstack([
        mo.md("""
        ## Every analysis, with its limitations

        *Depth* says how each analysis is taught: on real data, on simulated data, or as a concept without its own worked example.
        """),
        mo.hstack([group, search], justify="start", gap=2),
    ])
    return analyses, group, search


@app.cell(hide_code=True)
def _(analyses, group, mo, search):
    _d = analyses if group.value == "All" else analyses[analyses.group == group.value]
    if search.value:
        _hit = _d.apply(lambda r: search.value.lower() in " ".join(map(str, r)).lower(), axis=1)
        _d = _d[_hit]
    _d = _d[["analysis", "limitations", "best_data", "notes", "notebook", "depth"]]
    mo.ui.table(_d, selection=None, page_size=8, show_column_summaries=False,
                wrapped_columns=["analysis", "best_data", "notes", "limitations", "depth"])
    return


@app.cell(hide_code=True)
def _(data, mo):
    _r = data.registry()
    get_all = mo.ui.run_button(label=f"Download everything now ({_r.mb.sum():.0f} MB)")
    mo.vstack([
        mo.md("""
        ## Data

        Each notebook fetches what it needs on first run and caches it in `data/`. Press the button only if you want
        everything in advance, for example before working offline. Files are pinned to exact versions and checked by checksum.
        """),
        get_all,
        mo.ui.table(data.describe(*_r.index), selection=None, page_size=8, show_column_summaries=False),
    ])
    return (get_all,)


@app.cell(hide_code=True)
def _(data, get_all, mo):
    mo.stop(not get_all.value)
    for _n in mo.status.progress_bar(list(data.registry().index), title="Downloading", remove_on_exit=False):
        data.fetch(_n)
    mo.callout("All datasets are cached.", kind="success")
    return


if __name__ == "__main__":
    app.run()
