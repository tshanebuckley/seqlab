import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="A09 Suffix arrays and the Burrows-Wheeler transform",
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
    ui.header("A09 · How do we find a pattern in a genome? Indexes", 70, [
        "build a suffix array and search it by halving",
        "transform a text with Burrows-Wheeler and get it back again",
        "count occurrences of a pattern with two table look-ups per letter",
        "index a real chromosome and measure what the index costs and saves",
    ], ["yeast_genome"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Why an index

    Finding a 100-letter read in a 3 Gb genome by sliding it along takes 3 billion comparisons. For 100 million reads
    that is impossible. The genome does not change between searches, so build a structure once and search it many times.

    This chapter builds three, each a rearrangement of the one before: a **trie**, a **suffix array**, and the
    **Burrows-Wheeler transform**, which is what BWA and bowtie2 actually use.

    ## 2. Suffix arrays

    Write down every suffix of the text and sort them alphabetically. Store only their starting positions.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch09 import bwt, inverse_bwt, lcp_array, rank_tables, backward_search, suffix_array, suffix_tree

    text_in = mo.ui.text("panamabananas$", label="A text, ending in $")
    text_in
    return (
        backward_search,
        bwt,
        inverse_bwt,
        lcp_array,
        rank_tables,
        suffix_array,
        text_in,
    )


@app.cell
def _(bwt, lcp_array, mo, pd, suffix_array, text_in):
    TEXT = (text_in.value or "panamabananas$").strip()
    TEXT = TEXT if TEXT.endswith("$") else TEXT + "$"
    sa = suffix_array(TEXT)
    lcp = lcp_array(TEXT, sa)
    suffix_frame = pd.DataFrame({"rank": range(len(sa)), "position": sa, "suffix": [TEXT[i:][:28] for i in sa],
                                 "shared with the one above": lcp, "last letter of the rotation": list(bwt(TEXT))})
    mo.ui.table(suffix_frame, selection=None, page_size=12, show_column_summaries=False)
    return TEXT, sa


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two things fall out of this table for free:

    - **Searching.** Every suffix that starts with your pattern sits in one block of consecutive rows, because the array
      is sorted. Two binary searches find the block's ends, so a pattern of length k costs about $k\log n$ comparisons
      instead of $nk$ (BA9H).
    - **Repeats.** The `shared` column is the LCP array: how many letters a suffix shares with the one above it. Its
      largest value is the longest repeated substring (BA9D), and the same idea finds the longest substring shared by two
      texts (BA9E) once you concatenate them.

    Building the array by `sorted(range(n), key=lambda i: text[i:])` is one line and quadratic, because each comparison
    copies a suffix. `suffix_array` here doubles the number of letters it sorts by at each round, which is $O(n\log^2 n)$
    and is what makes a real chromosome possible below.

    ## 3. The Burrows-Wheeler transform

    Take every rotation of the text, sort them, and read off the **last column**. That is BWT (BA9I).
    """)


@app.cell
def _(TEXT, bwt, inverse_bwt, mo):
    _rot = sorted(TEXT[i:] + TEXT[:i] for i in range(len(TEXT)))
    transform = bwt(TEXT)
    mo.vstack([mo.md("```\n" + "\n".join(f"{r[:-1]}  {r[-1]}" for r in _rot[:14]) + ("\n…" if len(_rot) > 14 else "") + "\n```"),
               mo.md(f"**BWT = `{transform}`** (the last column), and `inverse_bwt` gives back `{inverse_bwt(transform)}`.")])
    return (transform,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two surprising facts make this useful:

    1. **It is reversible** (BA9J), even though the last column looks like the text shuffled. The reason is the
       **last-to-first** property: the i-th copy of a letter in the last column and the i-th copy in the first column are
       the same occurrence in the text. So you can hop from row to row and read the text backwards.
    2. **It compresses.** Sorting the rotations brings together positions that are followed by the same context, so
       equal letters end up in runs. That is why `bzip2` uses it.

    ### Searching backwards

    The property that reverses the transform also searches it. Keep a block of rows whose suffixes start with the part of
    the pattern you have read so far, and extend the pattern by one letter *from the right*:

    $$\text{top} \leftarrow \text{first}[c] + \text{count}[c][\text{top}], \qquad \text{bottom} \leftarrow \text{first}[c] + \text{count}[c][\text{bottom}]$$

    `first[c]` is how many rows begin with a letter smaller than c, and `count[c][i]` is how many c's appear in the first
    i letters of the transform. Two look-ups per letter, no comparison with the genome at all.
    """)


@app.cell
def _(mo):
    query = mo.ui.text("ana", label="Pattern to search for")
    query
    return (query,)


@app.cell
def _(mo, pd, query, rank_tables, sa, transform):
    _first, _count = rank_tables(transform)
    _steps, _top, _bottom = [], 0, len(transform)
    for _c in reversed(query.value or "ana"):
        _old = (_top, _bottom)
        _top, _bottom = (_first[_c] + _count[_c][_top], _first[_c] + _count[_c][_bottom]) if _c in _first else (0, 0)
        _steps.append({"letter added at the front": _c, "rows before": f"{_old[0]}–{_old[1] - 1}", "rows after": f"{_top}–{_bottom - 1}" if _bottom > _top else "none", "matches": max(_bottom - _top, 0)})
    mo.vstack([mo.ui.table(pd.DataFrame(_steps), selection=None, show_column_summaries=False),
               mo.md(f"**{max(_bottom - _top, 0)} occurrences**" + (f" at positions `{sorted(sa[_top:_bottom])}`." if _bottom > _top else "."))])


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Backward search", [
        (r"\text{BWT}=\text{last column of the sorted rotations}", "Sort all rotations of the text. Keep only the last letters."),
        (r"\text{the } j\text{-th } c \text{ in Last is the } j\text{-th } c \text{ in First}", "First-last property: the copies of a letter keep their order between the two columns."),
        (r"C[c]=\#\{\text{letters smaller than } c\},\qquad \text{rank}_c(i)=\#\{c \text{ in Last}[0..i)\}", "Two small tables: where the block of c starts in First, and how many c precede a row in Last."),
        (r"\text{LF}(i)=C[c]+\text{rank}_c(i)", "Together they jump from a row to the row of the preceding text position."),
        (r"lo\leftarrow C[c]+\text{rank}_c(lo),\qquad hi\leftarrow C[c]+\text{rank}_c(hi)", "Rows [lo, hi) start with the part of the pattern matched so far. Prepend one letter c and the range moves, in two look-ups."),
        (r"\text{matches}=hi-lo", "After the last letter, the size of the range is the number of occurrences. An empty range means no match."),
        (r"\text{time}=O(|\text{pattern}|)", "The length of the genome does not appear. That is why read mappers are fast."),
    ])


@app.cell(hide_code=True)
def _(mo, ui):
    bw_step, _view = ui.play("Letters of 'ana' matched, from the right", 3, value=0, step=1, ms=1400)
    mo.vstack([mo.md("**Search `ana` in `panamabananas$`, one letter at a time, backwards.** The marked rows are those whose rotation starts with what has been matched."), _view])
    return (bw_step,)


@app.cell(hide_code=True)
def _(bw_step, mo):
    _t, _pat = "panamabananas$", "ana"; _rot = sorted(_t[p:] + _t[:p] for p in range(len(_t))); _last = "".join(r[-1] for r in _rot); _Cc = {c: sum(x < c for x in _t) for c in set(_t)}
    _lo, _hi, _hist = 0, len(_t), [(0, len(_t), "")]
    for _ch in reversed(_pat): _lo, _hi = _Cc[_ch] + _last[:_lo].count(_ch), _Cc[_ch] + _last[:_hi].count(_ch); _hist.append((_lo, _hi, _ch))
    _s = int(bw_step.value["value"]); _lo, _hi, _ch = _hist[_s]; _done = _pat[len(_pat) - _s:]
    _rows = "\n".join(f"| {q} | {'**▶**' if _lo <= q < _hi else ''} | `{r[0]}` | `{r}` | `{r[-1]}` | {len(_t) - 1 - r.index('$') if _lo <= q < _hi and _s == len(_pat) else ''} |" for q, r in enumerate(_rot))
    _how = "All rows match the empty pattern." if _s == 0 else f"Prepended `{_ch}`: lo = C[{_ch}] + rank({_hist[_s - 1][0]}) = {_Cc[_ch]} + {_last[:_hist[_s - 1][0]].count(_ch)} = **{_lo}**, hi = C[{_ch}] + rank({_hist[_s - 1][1]}) = {_Cc[_ch]} + {_last[:_hist[_s - 1][1]].count(_ch)} = **{_hi}**."
    mo.md(f"Matched so far: **`{_done or '(nothing)'}`**. Rows [{_lo}, {_hi}): {_hi - _lo} match(es). {_how}\n\n| Row | | First | Rotation | Last (BWT) | Position in the text |\n|---|---|---|---|---|---|\n{_rows}")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. A real chromosome

    Yeast chromosome I, 230 kb. Building the index is the slow part and happens once; every search afterwards is cheap.
    """)


@app.cell
def _(data, io, mo, rank_tables, suffix_array):
    _g = {k: v.upper() for k, v in io.read_fasta(data.fetch("yeast_genome")).items()}
    CHR1 = _g["I"] + "$"
    import time

    _t0 = time.perf_counter(); chr1_sa = suffix_array(CHR1); _t1 = time.perf_counter()
    chr1_bwt = "".join(CHR1[i - 1] for i in chr1_sa); chr1_first, chr1_count = rank_tables(chr1_bwt); _t2 = time.perf_counter()
    mo.hstack([mo.stat(f"{len(CHR1):,}", label="Letters"), mo.stat(f"{_t1 - _t0:.1f} s", label="Suffix array"),
               mo.stat(f"{_t2 - _t1:.1f} s", label="BWT and rank tables"),
               mo.stat(f"{(len(chr1_sa) * 8 + sum(len(v) * 8 for v in chr1_count.values())) / 1e6:.0f} MB", label="Index in memory", caption="as plain Python lists")], justify="start", gap=1.5)
    return CHR1, chr1_count, chr1_first, time


@app.cell
def _(mo):
    reads = mo.ui.slider(100, 5000, step=100, value=1000, label="Reads to search for", show_value=True)
    read_len = mo.ui.slider(12, 60, step=4, value=25, label="Read length", show_value=True)
    mo.hstack([reads, read_len], justify="start", gap=2)
    return read_len, reads


@app.cell
def _(
    CHR1,
    backward_search,
    chr1_count,
    chr1_first,
    mo,
    np,
    pd,
    read_len,
    reads,
    time,
):
    rng = np.random.default_rng(0)
    _starts = rng.integers(0, len(CHR1) - read_len.value - 1, reads.value)
    _queries = [CHR1[s:s + read_len.value] for s in _starts]
    _t0 = time.perf_counter()
    _hits = [backward_search(chr1_first, chr1_count, len(CHR1), q) for q in _queries]
    _index_time = time.perf_counter() - _t0
    _t0 = time.perf_counter()
    _scan = sum(CHR1.count(q) for q in _queries[:50])                                   # the honest comparison: scanning the text
    _scan_time = (time.perf_counter() - _t0) / 50 * reads.value
    _n = np.array([b - a for a, b in _hits])
    search_summary = pd.DataFrame([{"reads": reads.value, "found": int((_n > 0).sum()), "unique": int((_n == 1).sum()), "repeated": int((_n > 1).sum()),
                                    "index search (s)": round(_index_time, 3), "scanning instead (s)": round(_scan_time, 3), "speed-up": f"{_scan_time / max(_index_time, 1e-9):.0f}×"}])
    mo.ui.table(search_summary, selection=None, show_column_summaries=False)
    return (rng,)


@app.cell(hide_code=True)
def _(C, CHR1, backward_search, chr1_count, chr1_first, mo, np, plt, rng):
    _lens = range(8, 33, 2); _uni = []
    for _k in _lens:
        _q = [CHR1[s:s + _k] for s in rng.integers(0, len(CHR1) - 40, 400)]
        _c = np.array([backward_search(chr1_first, chr1_count, len(CHR1), q)[1] - backward_search(chr1_first, chr1_count, len(CHR1), q)[0] for q in _q])
        _uni.append((_c == 1).mean())
    _fig, _ax = plt.subplots(figsize=(7, 3)); _ax.plot(list(_lens), np.array(_uni) * 100, "o-", color=C["blue"])
    _ax.axhline(95, color=C["grey"], ls="--"); _ax.set(xlabel="Read length", ylabel="Reads with exactly one position (%)", ylim=(0, 102), title="How long must a read be to place it in yeast chromosome I?")
    mo.vstack([_fig, mo.md(f"At 8 letters only {_uni[0]:.0%} of reads have a single position; by {next((k for k, u in zip(_lens, _uni) if u > 0.95), 32)} letters it is over 95%. "
                           f"A word of length k has 4^k possibilities, so it becomes unique once 4^k is well past the genome size: the length needed grows like the **logarithm** of the genome. "
                           f"For the human genome, 13,000 times larger, that adds only about seven letters.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What this index cannot do

    Everything above finds **exact** matches. Real reads have errors and real genomes differ from the reference, so an
    aligner has to allow mismatches. The usual trick is the pigeonhole principle (BA9O): cut the read into d + 1 pieces,
    and if at most d mismatches exist, at least one piece is exact. Find those pieces with the index, then check the
    whole read around each candidate.

    That is what BWA and bowtie2 do, and it is why they slow down as the error rate rises: more pieces, more candidates,
    more checking. Notebook 02 builds the simpler k-mer index that `seqlab.align` uses, which is the same idea with the
    pieces fixed in advance.

    ## 6. The bench

    Chapter 9 is the largest, eighteen problems. BA9G (suffix array), BA9I/BA9J (transform and its inverse) and BA9M
    (fast counting) are the backbone; the rest build on them.
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick09 = bench.picker(9)
    pick09
    return bench, pick09


@app.cell
def _(bench, pick09):
    form18, view18 = bench.editor(pick09.value)
    view18
    return (form18,)


@app.cell
def _(bench, form18, pick09):
    bench.result(pick09.value, form18)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Why does backward search read the pattern from right to left?",
                ["Convention", "The rows are sorted by what follows a position, so adding a letter in front refines the block", "It is faster", "Because of the $ sign"], 1,
                "Rows are sorted by suffix. The block for `na` can be narrowed to `ana` by looking at which of those rows have an `a` in the last column."),
        ui.quiz("An index of the human genome stores the suffix array as 4-byte integers. How much memory is that, before any compression?",
                ["About 3 GB", "About 12 GB", "About 100 MB", "About 400 GB"], 1,
                "3.1 billion positions × 4 bytes ≈ 12 GB. The partial suffix array (BA9Q) is the standard fix: keep every K-th entry and walk back to it."),
        mo.md("## Limits"), ui.limitations("A09"),
        mo.accordion({"Exercises": mo.md(r"""
    1. Time `suffix_array` on 50 kb, 100 kb and 230 kb of chromosome I. Does the growth look like n log² n?
    2. Use the LCP array to find the longest repeat in chromosome I. What is it, and does its position make sense?
    3. Implement BA9Q, keep every 32nd entry of the suffix array, and measure how much slower a lookup becomes.
    4. **Real tools:** BWA-MEM, bowtie2, minimap2 (long reads), `samtools faidx`, and `sdsl-lite` for the data structures themselves.
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A09

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A09.py` and marked with `pixi run grade A09`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA09, viewA09 = panel.editor("A09")
    viewA09
    return (formA09,)


@app.cell(hide_code=True)
def _(formA09, panel):
    panel.result("A09", formA09)


if __name__ == "__main__":
    app.run()
