import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A02 Motif search")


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
    ui.header("A02 · Which patterns are regulatory motifs? Search in the dark", 60, [
        "score a set of motifs by entropy, and build a profile from counts",
        "compare an exhaustive search, a greedy one, random restarts and Gibbs sampling",
        "recognise the compositional trap that catches motif finders on real promoters",
    ], ["yeast_genome", "yeast_gtf"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The problem, and why it is hard

    Twenty promoters are regulated by the same protein. Each contains a binding site of about ten letters, in an unknown
    position, and no two sites are identical. Find them.

    The difficulty is that the answer is defined by a score, not by a pattern. Two different-looking sets of words can be
    compared, but there are $(L-k+1)^t$ sets to compare, which for 20 strings of 600 bp is about $10^{57}$.

    ## 2. Scoring a set of motifs

    Stack the chosen words and count letters per column. **Score** is the number of letters that differ from the column's
    most common letter; **entropy** is a gentler version that cares how one-sided each column is.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch02 import gibbs_sampler, greedy_with_pseudocounts, make_profile, median_string, motif_score, randomized_motif_search

    motifs = mo.ui.text_area("TCGGGGGTTTTT\nCCGGTGACTTAC\nACGGGGATTTTC\nTTGGGGACTTTT\nAAGGGGACTTCC\nTTGGGGACTTCC\nTCGGGGATTCAT\nTCGGGGATTCCT\nTAGGGGAACTAC\nTCGGGTATAACC",
                             label="One motif per line (the book's example)", rows=10, full_width=True)
    motifs
    return (
        gibbs_sampler,
        greedy_with_pseudocounts,
        make_profile,
        motif_score,
        motifs,
        randomized_motif_search,
    )


@app.cell
def _(make_profile, mo, motif_score, motifs, np):
    chosen = [l.strip().upper() for l in motifs.value.splitlines() if l.strip()]
    profile_now = np.array(make_profile(chosen, 1))                                          # rows A, C, G, T with pseudocounts
    entropy = float(-(profile_now * np.log2(profile_now)).sum())
    mo.hstack([mo.stat(motif_score(chosen), label="Score", caption="letters that differ from the consensus"),
               mo.stat(f"{entropy:.2f} bits", label="Total entropy", caption=f"{2 * len(chosen[0]) - entropy:.2f} bits of information"),
               mo.stat("".join(max("ACGT", key=c.count) for c in map("".join, zip(*chosen))), label="Consensus")], justify="start", gap=2)
    return chosen, profile_now


@app.cell(hide_code=True)
def _(C, chosen, np, plt, profile_now):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.2)); _k = len(chosen[0]); _b = np.arange(_k)
    _bot = np.zeros(_k)
    for _i, _c in enumerate("ACGT"): _ax[0].bar(_b, profile_now[_i], bottom=_bot, color=[C["green"], C["blue"], C["gold"], C["orange"]][_i], label=_c); _bot += profile_now[_i]
    _ax[0].set(xlabel="Position", ylabel="Frequency", title="Profile (with pseudocounts)", ylim=(0, 1)); _ax[0].legend(ncols=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    _e = -(profile_now * np.log2(profile_now)).sum(0); _ax[1].bar(_b, 2 - _e, color=C["purple"]); _ax[1].set(xlabel="Position", ylabel="Information (bits)", title="A tall column is a conserved one", ylim=(0, 2)); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A column of pure A has entropy 0 and carries 2 bits; a column with all four letters equally carries none. This is what
    a sequence logo draws, and notebook 10 builds one from a real ChIP-seq experiment.

    **Pseudocounts matter.** A profile built from counts alone gives probability 0 to any word with an unseen letter, and
    zero times anything is zero. Adding one imaginary count to every cell removes that cliff. Rosalind has BA2D and BA2E as
    separate problems for exactly this reason.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("From counts to a score", [
        (r"p_{b}=\frac{n_b}{t}", "In one column of t aligned motifs, count each base and divide."),
        (r"H=-\sum_{b\in\{A,C,G,T\}}p_b\log_2 p_b", "Entropy: 0 bits if the column is one base, 2 bits if all four are equally common."),
        (r"I=2-H", "Information content: what the column tells you. The height of a letter stack in a sequence logo."),
        (r"\text{Score}=\sum_{\text{columns}}\left(t-\max_b n_b\right)", "The book's simpler score: letters that disagree with the consensus. Lower is better."),
        (r"\Pr(\text{k-mer}\mid\text{profile})=\prod_{i=1}^{k}p_{i,\,x_i}", "A profile scores any k-mer: multiply the frequencies of its letters, column by column."),
        (r"p_b=\frac{n_b+1}{t+4}", "One zero would make the whole product zero. Pseudocounts (Laplace's rule) prevent that."),
    ])


@app.cell(hide_code=True)
def _(mo, np, ui):
    col_map, _view = ui.formula_map({
        "t": dict(tex=r"t=\tangle{a}+\tangle{c}+\tangle{g}+\tangle{u}", fn=lambda a, c, g, u: a + c + g + u, label="motifs in the column"),
        "h": dict(tex=r"H(\tangle{a},\tangle{c},\tangle{g},\tangle{u})=-\sum_b p_b\log_2 p_b", symbol="H", fn=lambda a, c, g, u: float(-sum(x / max(a + c + g + u, 1) * np.log2(x / max(a + c + g + u, 1)) for x in (a, c, g, u) if x > 0)), label="entropy (bits)"),
        "i": dict(tex=r"I=2-\use{h}", fn=lambda h: 2 - h, label="information (bits)"),
        "s": dict(tex=r"\text{Score}=\use{t}-\max(\tangle{a},\tangle{c},\tangle{g},\tangle{u})", symbol=r"\text{Score}", fn=lambda t, a, c, g, u: t - max(a, c, g, u), label="letters off the consensus"),
    }, dict(a=ui.num(8, 0, 10, 1, "n_A", "A"), c=ui.num(1, 0, 10, 1, "n_C", "C"), g=ui.num(1, 0, 10, 1, "n_G", "G"), u=ui.num(0, 0, 10, 1, "n_T", "T")))
    mo.vstack([mo.md("**Drag the four counts of one column.** Find two columns with the same score and different entropy: that is what the simple score cannot see."), _view])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Four ways to search
    """)


@app.cell(hide_code=True)
def _(mo, pd):
    mo.ui.table(pd.DataFrame([
        {"problem": "BA2B", "method": "Median string", "idea": "Try all 4^k words, keep the one closest to all strings", "finds": "the exact best", "cost": "4^k · t · L"},
        {"problem": "BA2D/E", "method": "Greedy", "idea": "Fix a word in string 1, then take the best match in each next string", "finds": "often poor", "cost": "L² · t · k"},
        {"problem": "BA2F", "method": "Randomised restarts", "idea": "Random start, then alternate profile and best words until stable", "finds": "good with many restarts", "cost": "runs · steps · t · L"},
        {"problem": "BA2G", "method": "Gibbs sampling", "idea": "Change one string at a time, and draw rather than take the best", "finds": "usually best", "cost": "starts · N · (t + L)"},
    ]), selection=None, pagination=False, show_column_summaries=False, wrapped_columns=["idea"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The last two are the interesting pair. Both climb towards a better score; the difference is that the randomised search
    replaces every word at once and only ever moves downhill in score, so it stops at the first local optimum it reaches
    and needs restarts to escape. Gibbs changes one string at a time and *samples*, so it can take a worse step and walk
    out of a valley.

    ### Watch them run

    A planted motif: random sequences, with one copy of a hidden word inserted in each, mutated at the chosen rate.
    """)


@app.cell
def _(mo):
    plant = mo.ui.dictionary({
        "k": mo.ui.slider(6, 12, value=9, label="Motif length", show_value=True),
        "t": mo.ui.slider(5, 25, value=12, label="Sequences", show_value=True),
        "L": mo.ui.slider(60, 400, step=20, value=200, label="Sequence length", show_value=True),
        "rate": mo.ui.slider(0.0, 0.4, step=0.05, value=0.15, label="Mutations per position", show_value=True),
    })
    mo.hstack(list(plant.values()), justify="start", gap=1.5)
    return (plant,)


@app.cell
def _(
    gibbs_sampler,
    greedy_with_pseudocounts,
    mo,
    motif_score,
    np,
    pd,
    plant,
    randomized_motif_search,
):
    def plant_motif(k, t, L, rate, seed=0):
        rng = np.random.default_rng(seed); letters = np.array(list("ACGT")); hidden = "".join(rng.choice(letters, k)); out = []
        for _ in range(t):
            s = list(rng.choice(letters, L)); at = rng.integers(0, L - k + 1)
            s[at:at + k] = [c if rng.random() > rate else rng.choice(letters) for c in hidden]; out.append("".join(s))
        return hidden, out

    planted_word, planted = plant_motif(**plant.value)
    _rows = []
    for _name, _f in (("Greedy with pseudocounts", lambda: greedy_with_pseudocounts(plant.value["k"], plant.value["t"], planted)),
                      ("Randomised, 200 restarts", lambda: randomized_motif_search(plant.value["k"], plant.value["t"], planted, 200)),
                      ("Gibbs, 10 starts × 200 steps", lambda: gibbs_sampler(plant.value["k"], plant.value["t"], 200, planted, 10))):
        _t0 = __import__("time").perf_counter(); _m = _f(); _found = "".join(max("ACGT", key=c.count) for c in map("".join, zip(*_m)))
        _rows.append({"method": _name, "score": motif_score(_m), "consensus found": _found,
                      "differences from the planted word": min(sum(a != b for a, b in zip(_found, planted_word)), sum(a != b for a, b in zip(_found[::-1], planted_word))),
                      "seconds": round(__import__("time").perf_counter() - _t0, 2)})
    search_results = pd.DataFrame(_rows)
    mo.vstack([mo.md(f"The planted word was **`{planted_word}`**."), mo.ui.table(search_results, selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Push the mutation rate up. Around 0.25 the greedy search collapses first, the randomised search follows, and Gibbs
    holds on longest. At 0.35 nothing works, and no method could: the sites no longer look alike.

    ## 4. The trap: real promoters

    Now the same search on real sequence. Take the 300 bp in front of sixteen yeast genes of amino-acid biosynthesis,
    which share a regulator, and look for a nine-letter motif.
    """)


@app.cell
def _(data, gibbs_sampler, io, mo, motif_score):
    _g = io.read_gtf(data.fetch("yeast_gtf"), ("exon",)).groupby("gene_id").agg(name=("gene_name", "first"), chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"), strand=("strand", "first"))
    _genome = {k: v.upper() for k, v in io.read_fasta(data.fetch("yeast_genome")).items()}
    PROMOTER_GENES = ["ARG1", "ARG3", "ARG4", "ARG8", "HIS3", "HIS4", "HIS5", "ILV1", "ILV2", "TRP2", "TRP3", "TRP4", "ADE4", "LEU4", "LYS1", "HIS1"]
    promoters = {}
    for _n in PROMOTER_GENES:
        _r = _g[_g.name == _n]
        if len(_r):
            _r = _r.iloc[0]
            promoters[_n] = _genome[_r.chrom][max(_r.start - 300, 0):_r.start] if _r.strand == "+" else io.revcomp(_genome[_r.chrom][_r.end:_r.end + 300])
    real_motifs = gibbs_sampler(9, len(promoters), 300, list(promoters.values()), 10)
    _consensus = "".join(max("ACGT", key=c.count) for c in map("".join, zip(*real_motifs)))
    mo.md(f"Gibbs sampling on {len(promoters)} real promoters returns the consensus **`{_consensus}`**, with score {motif_score(real_motifs)}.")
    return (promoters,)


@app.cell(hide_code=True)
def _(mo, np, promoters):
    _at = np.mean([s.count("A") + s.count("T") for s in promoters.values()]) / 300
    mo.callout(mo.md(f"""**That is not a binding site, it is the base composition.** Yeast promoters are {_at:.0%} A+T, and long runs of A or T are everywhere. A poly-T stretch scores beautifully because every column agrees, and it means nothing.

    The real site for these genes is Gcn4's `TGACTCA`, seven letters, often only one copy per promoter.

    What fixes it in practice:
    - **A background model.** Score a motif against how likely it is under the genome's own composition, not against a uniform one. That is the odds ratio of notebook 10, section 5, and MEME's zero-order background.
    - **A control set.** Ask whether the motif is more common in these promoters than in 1,000 random ones.
    - **Masking.** Low-complexity filters (`dust`, `RepeatMasker`) remove poly-A and similar runs before the search."""), kind="warn")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is why the ChIP-seq notebook can find CTCF's motif easily and this notebook cannot find Gcn4's: there, hundreds
    of bound regions are known from the data itself, and the background is matched. Here, sixteen guesses and a uniform
    background are not enough.

    ## 5. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick02 = bench.picker(2)
    pick02
    return bench, pick02


@app.cell
def _(bench, pick02):
    form02, view02 = bench.editor(pick02.value)
    view02
    return (form02,)


@app.cell
def _(bench, form02, pick02):
    bench.result(pick02.value, form02)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why must a profile use pseudocounts in the randomised and Gibbs searches?",
                ["To make it faster", "A zero in one column makes the whole product zero, so a good word is rejected for one mismatch", "To avoid overflow", "To make the entropy finite"], 1,
                "Without them a single unseen letter sets the probability to 0, and the search can never move through that word."),
        ui.quiz("Gibbs sampling draws the new word rather than taking the best one. Why?",
                ["It is faster", "The best word would be a tie", "A worse step can lead out of a local optimum", "To use the pseudocounts"], 2,
                "That is the whole difference from the randomised search, which only ever improves and therefore gets stuck."),
        mo.md("## Limits"), ui.limitations("A02"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Run the planted-motif comparison ten times at rate 0.2. How often does each method find the word? That spread is
       why papers report the best of many runs.
    2. Score the real promoters against a background: divide each column's frequency by the genome-wide frequency of that
       letter before multiplying. Does `TGACTC` come up?
    3. Implement BA2B (median string) and run it with k = 9 on the planted data. How long would k = 12 take?
    4. **Real tools:** MEME, STREME, HOMER, DREME, Centrimo.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A02

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A02.py` and marked with `pixi run grade A02`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA02, viewA02 = panel.editor("A02")
    viewA02
    return (formA02,)


@app.cell(hide_code=True)
def _(formA02, panel):
    panel.result("A02", formA02)


if __name__ == "__main__":
    app.run()
