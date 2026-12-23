import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A03 Genome assembly")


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
    ui.header("A03 · How do we assemble genomes? Walks in graphs", 60, [
        "turn reads into a de Bruijn graph and read a genome off an Eulerian path",
        "measure how k, coverage and errors change an assembly of real sequence",
        "see exactly which repeats break an assembly, and what read pairs recover",
    ], ["hinf_genome"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Two graphs, one good idea

    A sequencer returns short reads. The reads overlap, and the overlaps say how to put them back together.

    The obvious graph has one **node per read** and an edge wherever two reads overlap (BA3C). Reconstructing the genome
    then means visiting every node once: a Hamiltonian path. Nobody knows a fast way to find one.

    The de Bruijn graph turns this inside out. Cut every read into words of length `k`. Each word becomes an **edge**,
    from its first k-1 letters to its last k-1 letters. Now reconstruction means using every edge once: an Eulerian path.
    That is easy, and Euler solved it in 1736.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch03 import contigs, de_bruijn, eulerian_path, spell_path, unbranched_paths

    toy = mo.ui.text("TAATGCCATGGGATGTT", label="A short genome")
    toy_k = mo.ui.slider(3, 6, value=4, label="k", show_value=True)
    mo.hstack([toy, toy_k], justify="start", gap=2)
    return contigs, de_bruijn, eulerian_path, spell_path, toy, toy_k


@app.cell
def _(de_bruijn, eulerian_path, mo, spell_path, toy, toy_k):
    _k = toy_k.value; _text = toy.value.strip().upper() or "TAATGCCATGGGATGTT"
    _pieces = [_text[i:i + _k] for i in range(len(_text) - _k + 1)]
    toy_graph = de_bruijn(_pieces)
    toy_walk = eulerian_path(toy_graph)
    mo.vstack([mo.md(f"**{len(_pieces)} words of length {_k}** become {sum(map(len, toy_graph.values()))} edges between {len({x for u, vs in toy_graph.items() for x in (u, *vs)})} nodes."),
               mo.md("```\n" + "\n".join(f"{u} -> {','.join(vs)}" for u, vs in sorted(toy_graph.items())) + "\n```"),
               mo.md(f"An Eulerian path visits them as `{' → '.join(toy_walk)}`, which spells **{spell_path(toy_walk)}**"),
               mo.callout("Reconstructed exactly." if spell_path(toy_walk) == _text else f"Different from the original ({_text}), but with the same words. Both are valid answers: the words do not determine the genome.", kind="success" if spell_path(toy_walk) == _text else "warn")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why finding an Eulerian path is easy

    Walk along unused edges until you are stuck. In a graph where every node has as many edges in as out, you can only get
    stuck back at the start, so what you have is a cycle. If edges are left over, start again from a node on your cycle
    that still has one, and splice the new cycle in. A stack does both at once:
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"```python\n{__import__('inspect').getsource(__import__('seqlab.algo.ch03', fromlist=['x'])._euler)}```")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What breaks an assembly: real sequence

    Take 20 kb of the *Haemophilus influenzae* genome, cut simulated reads from it, and assemble. Three dials matter.
    """)


@app.cell
def _(mo):
    asm = mo.ui.dictionary({
        "k": mo.ui.slider(15, 91, step=4, value=31, label="k", show_value=True),
        "read": mo.ui.slider(50, 300, step=25, value=150, label="Read length", show_value=True),
        "cov": mo.ui.slider(2, 40, value=20, label="Coverage", show_value=True),
        "err": mo.ui.slider(0.0, 0.03, step=0.002, value=0.0, label="Error rate per base", show_value=True),
    })
    mo.hstack(list(asm.values()), justify="start", gap=1.5)
    return (asm,)


@app.cell
def _(asm, contigs, data, io, mo, np):
    _g = max(io.read_fasta(data.fetch("hinf_genome")).values(), key=len).upper()
    REGION = _g[500_000:520_000]

    def assemble(region, k, read_len, coverage, error, seed=0):
        """Cut reads at random positions, add errors, count k-mers, drop the ones seen once, and walk the graph."""
        rng = np.random.default_rng(seed); n = max(int(len(region) * coverage / read_len), 1); counts = {}
        for start in rng.integers(0, len(region) - read_len, n):
            r = list(region[start:start + read_len])
            if error:
                for i in np.flatnonzero(rng.random(read_len) < error): r[i] = "ACGT"[rng.integers(4)]
            r = "".join(r)
            for i in range(read_len - k + 1): w = r[i:i + k]; counts[w] = counts.get(w, 0) + 1
        solid = [w for w, c in counts.items() if c >= (2 if error else 1)]                 # a word seen once is probably an error
        return solid, sorted(contigs(solid), key=len, reverse=True)

    solid_words, assembly = assemble(REGION, asm.value["k"], asm.value["read"], asm.value["cov"], asm.value["err"])
    _lens = np.array([len(c) for c in assembly]); _n50 = _lens[np.cumsum(_lens) >= _lens.sum() / 2][0] if len(_lens) else 0
    _right = sum(c in REGION for c in assembly)
    mo.hstack([mo.stat(f"{len(solid_words):,}", label="k-mers kept", caption=f"of {len(REGION) - asm.value['k'] + 1:,} in the region"),
               mo.stat(len(assembly), label="Contigs"), mo.stat(f"{_lens.max() if len(_lens) else 0:,} bp", label="Longest"),
               mo.stat(f"{_n50:,} bp", label="N50"), mo.stat(f"{_right}/{len(assembly)}", label="Exactly right", caption="found in the real sequence")], justify="start", gap=1.5)
    return REGION, assembly


@app.cell(hide_code=True)
def _(C, REGION, assembly, plt):
    _fig, _ax = plt.subplots(figsize=(9, 2.2)); _at, _y = 0, 0
    for _c in assembly[:60]:
        _i = REGION.find(_c); _ax.barh(0, len(_c), left=_i if _i >= 0 else _at, height=0.6, color=C["blue"] if _i >= 0 else C["orange"], edgecolor="white", lw=0.5); _at += len(_c)
    _ax.set(xlabel="Position in the 20 kb region (bp)", yticks=[], xlim=(0, len(REGION)), title=f"Contigs, longest first (orange: not found in the real sequence)"); _ax.set_ylim(-0.5, 0.5); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try, in this order:

    - **k = 31, coverage 20, no errors.** One contig. The region has no repeat longer than k, so the graph is a single path.
    - **Lower the coverage to 4.** Gaps appear: some words are never read. Assembly needs the *k-mer* coverage, which is
      always lower than the read coverage, by a factor (read − k + 1) / read.
    - **Add errors at 0.01 with k = 91.** Nearly every long word now contains an error, so almost nothing survives. Large k
      needs clean reads. This is the trade-off that every assembler tunes: large k resolves repeats, small k tolerates errors.

    ## 3. Repeats, exactly

    Here is the thing a de Bruijn graph cannot do. Build a sequence that contains the same 700 bp twice.
    """)


@app.cell
def _(mo):
    repeat_k = mo.ui.slider(21, 901, step=20, value=201, label="k", show_value=True)
    repeat_k
    return (repeat_k,)


@app.cell
def _(REGION, contigs, mo, repeat_k):
    _a, _b, _r = REGION[:4000], REGION[12000:16000], REGION[9000:9700]
    with_repeat = _a + _r + REGION[6000:9000] + _r + _b                                    # the same 700 bp twice
    _words = sorted({with_repeat[i:i + repeat_k.value] for i in range(len(with_repeat) - repeat_k.value + 1)})
    repeat_contigs = sorted(contigs(_words), key=len, reverse=True)
    mo.vstack([mo.md(f"A {len(with_repeat):,} bp sequence containing a **700 bp repeat**, assembled with k = {repeat_k.value}: "
                     f"**{len(repeat_contigs)} contigs**, the longest {len(repeat_contigs[0]):,} bp."),
               mo.callout("k is longer than the repeat, so one word spans it and the graph is a simple path again." if repeat_k.value > 700 else
                          "The repeat collapses into one piece of graph with two ways in and two ways out. Nothing in the data says which entry goes with which exit, so the assembler stops at the junction.", kind="success" if repeat_k.value > 700 else "warn")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That is the whole story of assembly in one slider. Every rule follows from it:

    - Short reads cannot resolve repeats longer than a read. Bacterial genomes have a few; the human genome is about half
      repeats, which is why short-read human assemblies were never finished.
    - **Read pairs** (BA3J, BA3L) put two words a known distance apart, which spans repeats shorter than that distance.
    - **Long reads** solve it directly: a 20 kb nanopore read crosses almost everything. This is how the first complete
      human genome was finished in 2022.
    - **Contigs** (BA3K) are what an assembler reports instead of a genome: the unbranched stretches of the graph (BA3M),
      which are the parts that the data determine.

    ## 4. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick03 = bench.picker(3)
    pick03
    return bench, pick03


@app.cell
def _(bench, pick03):
    form03, view03 = bench.editor(pick03.value)
    view03
    return (form03,)


@app.cell
def _(bench, form03, pick03):
    bench.result(pick03.value, form03)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Reads are 150 bp, coverage 30×, and k = 101. What is the expected k-mer coverage?",
                ["30×", "20×", "10×", "3×"], 2, "30 × (150 − 101 + 1) / 150 = 10×. Every read contributes only 50 words of length 101."),
        ui.quiz("An assembly of a bacterial genome gives 180 contigs with an N50 of 45 kb. The most likely cause is",
                ["Too little sequencing", "Repeats, such as the ribosomal RNA operons", "A bad choice of assembler", "Contamination"], 1,
                "Deep short-read data of a clean isolate still breaks at the seven nearly identical rRNA operons and at insertion sequences."),
        mo.md("## Limits"), ui.limitations("A03"),
        mo.accordion({"Exercises": mo.md(r"""
    1. At coverage 6 and no errors, plot N50 against k from 15 to 91. Where is the best k, and why does it fall on both sides?
    2. Implement BA3J (paired reconstruction) and use it on the repeat sequence above with a gap larger than 700.
    3. The repeat here is exact. Make the second copy differ at 2% of positions and repeat the k sweep. Which k separates them?
    4. **Real tools:** SPAdes, Velvet, MEGAHIT (short reads); Flye, Canu, hifiasm (long reads); QUAST for assessment.
    """)})])


if __name__ == "__main__":
    app.run()
