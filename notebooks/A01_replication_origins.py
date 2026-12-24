import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A01 Replication origins")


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
    return C, data, io, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A01 · Where does replication begin? Counting words", 55, [
        "find the replication origin of a real genome from its GC skew",
        "count words with mismatches, and know why that is the expensive part",
        "see why the textbook's clean example is not what real genomes look like",
    ], ["hinf_genome", "bfragilis_genome"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The biological question

    A bacterial chromosome is one circle. Replication starts at one place, the **origin**, and two forks travel in
    opposite directions until they meet. To find the origin in a newly sequenced genome you have two sources of
    information: an asymmetry in the bases, and short words that the initiator protein DnaA binds.

    ## 2. The skew

    While a fork travels, one of the two new strands is made continuously (the leading strand) and the other in short
    pieces (lagging). The leading strand sits single-stranded for longer, and single-stranded cytosine deaminates into
    thymine. So the leading strand loses C, and the half of the genome on each side of the origin has a different
    G - C balance.

    Walk along the genome and keep a running total: +1 for G, -1 for C. It falls until the origin and rises after it.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch01 import frequent_words_both_strands, minimum_skew, neighbors, reverse_complement

    genome_pick = mo.ui.dropdown({"Haemophilus influenzae (1.9 Mb)": "hinf_genome", "Bacteroides fragilis (5.2 Mb)": "bfragilis_genome"},
                                 value="Haemophilus influenzae (1.9 Mb)", label="Genome")
    genome_pick
    return (
        frequent_words_both_strands,
        genome_pick,
        neighbors,
        reverse_complement,
    )


@app.cell
def _(data, genome_pick, io, np):
    _seq = io.read_fasta(data.fetch(genome_pick.value))
    genome = max(_seq.values(), key=len).upper()
    _code = np.frombuffer(genome.encode(), np.uint8)
    skew = np.cumsum((_code == 71).astype(int) - (_code == 67))                 # +1 for G, -1 for C
    origin = int(skew.argmin())
    f"{len(genome):,} bp, GC {np.isin(_code, [67, 71]).mean():.1%}. The skew is lowest at {origin:,} and highest at {int(skew.argmax()):,}."
    return genome, origin, skew


@app.cell(hide_code=True)
def _(C, np, origin, plt, skew):
    _fig, _ax = plt.subplots(figsize=(9, 3)); _x = np.arange(0, len(skew), 500); _ax.plot(_x / 1e6, skew[_x], color=C["blue"], lw=1)
    _ax.plot(origin / 1e6, skew[origin], "v", color=C["orange"], ms=9); _ax.annotate("predicted origin", (origin / 1e6, skew[origin]), xytext=(8, 14), textcoords="offset points", color=C["orange"])
    _ax.plot(skew.argmax() / 1e6, skew.max(), "^", color=C["green"], ms=9); _ax.annotate("terminus", (skew.argmax() / 1e6, skew.max()), xytext=(8, -16), textcoords="offset points", color=C["green"])
    _ax.axhline(0, color="k", lw=0.8); _ax.set(xlabel="Position (Mb)", ylabel="Skew: #G − #C so far", title="One line, no model, no training data"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The shape is unmistakable, and it costs one pass over the genome. This is the strongest argument for the method: it
    needs nothing but the sequence.

    ## 3. The expensive part: words with mismatches

    DnaA binds a nine-letter box. Copies of it should cluster near the origin, on either strand, and with a mismatch or
    two. So the textbook asks: which 9-mers, counted with up to `d` mismatches and together with their reverse
    complements, are most frequent in a window around the skew minimum?

    Counting the words of the text is not enough: the best word may not occur at all. The trick is to let each word of
    the text vote for its whole **neighbourhood**.
    """)


@app.cell(hide_code=True)
def _(ui):
    _rows = [{"k": k, "d": d, "words in a neighbourhood": sum(__import__("math").comb(k, i) * 3**i for i in range(d + 1)),
              "votes for a 1 kb window": sum(__import__("math").comb(k, i) * 3**i for i in range(d + 1)) * 2 * 1000} for k in (9, 12) for d in (0, 1, 2, 3)]
    ui.derivation("How big is a neighbourhood?", [
        (r"|N_d(w)|=\sum_{i=0}^{d}\binom{k}{i}3^i", "Choose i positions to change, and one of 3 other letters at each."),
        (r"|N_1(w)|=1+3k", "For k = 9 that is 28 words."),
        (r"|N_2(w)|=1+3k+\tfrac{9k(k-1)}{2}", "For k = 9, 352 words."),
        (r"\text{work}\approx 2L\cdot|N_d(w)|", "Both strands, each position of the window. The window size is what keeps this honest."),
    ])


@app.cell
def _(mo):
    window = mo.ui.slider(200, 3000, step=100, value=1000, label="Window around the skew minimum (± bp)", show_value=True)
    mismatches = mo.ui.slider(0, 2, value=1, label="Mismatches allowed", show_value=True)
    mo.hstack([window, mismatches], justify="start", gap=2)
    return mismatches, window


@app.cell
def _(frequent_words_both_strands, genome, mismatches, mo, origin, window):
    _lo, _hi = max(origin - window.value, 0), min(origin + window.value, len(genome))
    near_origin = frequent_words_both_strands(genome[_lo:_hi], 9, mismatches.value)
    mo.vstack([mo.md(f"**Most frequent 9-mers** in {_hi - _lo:,} bp around the origin, counted with their reverse complements:"),
               mo.md(" ".join(f"`{w}`" for w in near_origin[:12]) + ("" if len(near_origin) <= 12 else f" … and {len(near_origin) - 12} more"))])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. An honest result

    In *Vibrio cholerae*, the textbook's example, this returns `ATGATCAAG` and its reverse complement `CTTGATCAT`,
    repeated within a 500 bp window: the DnaA box, clustered where replication starts. It is a beautiful result.

    The two genomes here do not do that. What comes back is AT-rich and looks like a composition artefact rather than a
    binding site. Let us test that directly: take the DnaA box consensus known from *E. coli*, `TTATCCACA`, allow one mismatch and both
    strands, and ask where in the genome those boxes actually sit.
    """)


@app.cell
def _(genome, neighbors, np, origin, reverse_complement):
    _box = {w for d in (0, 1) for v in neighbors("TTATCCACA", d) for w in (v, reverse_complement(v))}
    _at = np.array([i for i in range(len(genome) - 8) if genome[i:i + 9] in _box])
    box_density, box_edges = np.histogram(_at, bins=np.arange(0, len(genome) + 2000, 2000))
    f"{len(_at)} DnaA-box-like 9-mers in {len(genome) / 1e6:.1f} Mb. The densest 2 kb window is at {int(box_edges[box_density.argmax()]):,}, which is {abs(int(box_edges[box_density.argmax()]) - origin) / 1e3:.0f} kb from the skew minimum."
    return box_density, box_edges


@app.cell(hide_code=True)
def _(C, box_density, box_edges, origin, plt):
    _fig, _ax = plt.subplots(figsize=(9, 2.6)); _ax.bar(box_edges[:-1] / 1e6, box_density, width=0.002, color=C["light"]); _ax.axvline(origin / 1e6, color=C["orange"], lw=1.5, label="Skew minimum")
    _ax.set(xlabel="Position (Mb)", ylabel="Boxes per 2 kb", title="DnaA-like boxes are scattered, not piled up at the origin"); _ax.legend(); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three lessons, and the third is the one that matters:

    - **The skew is robust.** It uses the whole genome, so single positions cannot mislead it. (We have not confirmed the
      predicted origin against an annotation here: that would be the next check.)
    - **Word counting is fragile.** In a 1 kb window, nine copies of a word is a striking signal and three copies is
      noise. Whether a genome gives you the first depends on the organism.
    - **A clean textbook example is not evidence that a method works in general.** *Vibrio cholerae* was chosen because
      it works. Published methods are usually introduced on their best case too.

    What people do instead: look for boxes *and* skew *and* the neighbouring genes (*dnaA* and *dnaN* usually sit at the
    origin), or use databases such as DoriC that collect confirmed origins.
    """)


@app.cell
def _(ui):
    quiz_skew = ui.quiz("A genome's skew falls, rises, falls again and rises, with two clear minima of similar depth. The most likely explanation is",
                        ["Sequencing errors", "Two chromosomes or a large inversion", "The origin is at the start of the file", "The genome is AT-rich"], 1,
                        "A recent inversion flips the skew of the inverted piece. Two replicons each have their own origin and terminus.")
    quiz_skew


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The bench

    Chapter 1 has fourteen problems. BA1A to BA1D are warm-ups. BA1E (clumps), BA1I and BA1J (mismatches) are the ones
    worth your time, and BA1N (the neighbourhood) is what makes them possible.
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick01 = bench.picker(1)
    pick01
    return bench, pick01


@app.cell
def _(bench, pick01):
    form01, view01 = bench.editor(pick01.value)
    view01
    return (form01,)


@app.cell
def _(bench, form01, pick01):
    bench.result(pick01.value, form01)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why does counting a word's neighbourhood beat trying all 4^k words?",
                ["It gives different answers", "4^k is 262,144 for k = 9, while the text has at most L × |N| votes", "It needs less memory", "It works for larger d"], 1,
                "For a 1 kb window the vote approach touches about 56,000 words; the full enumeration would score 262,144 of them against the text."),
        mo.md("## Limits"), ui.limitations("A01"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Plot the skew of both genomes on one axis, scaled to genome length. Do the minima sit at the same relative place?
    2. Compute, for each 2 kb window, the number of 9-mers that occur at least three times with one mismatch. Does that
       measure point at the origin any better than the boxes above?
    3. The skew of a eukaryotic chromosome has no single minimum. Try it on yeast chromosome I (`yeast_genome`) and explain the shape.
    4. **Real tools:** Ori-Finder, DoriC, `skewi` in EMBOSS.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A01

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A01.py` and marked with `pixi run grade A01`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA01, viewA01 = panel.editor("A01")
    viewA01
    return (formA01,)


@app.cell(hide_code=True)
def _(formA01, panel):
    panel.result("A01", formA01)


if __name__ == "__main__":
    app.run()
