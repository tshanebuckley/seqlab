import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="A00 Algorithms: the textbook track",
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
    return mo, pd, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("A00 · Algorithms: where the methods come from", 20, [
        "see how the eleven algorithm notebooks fit together",
        "write your own solution, test it, and run it on a real Rosalind dataset",
        "find every problem of the textbook track and the notebook that explains it",
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The notebooks 01 to 48 use algorithms: alignment, de Bruijn graphs, EM, hidden Markov models. This section takes
    them apart. It follows **Bioinformatics Algorithms: An Active Learning Approach** by Phillip Compeau and Pavel
    Pevzner ([bioinformaticsalgorithms.org](https://www.bioinformaticsalgorithms.org/)) and its exercises on
    [Rosalind](https://rosalind.info/problems/list-view/?location=bioinformatics-textbook-track).

    You do not need the book. Each notebook explains its ideas and ends with a bench where you write code. But the book
    is worth reading, and the chapters here follow its order, so the two fit together.

    ## The eleven chapters
    """)


@app.cell(hide_code=True)
def _(mo, pd):
    mo.ui.table(pd.DataFrame([{"chapter": f"A{c:02d}", "question the chapter asks": q, "ideas": i, "problems": n} for (c, q), i, n in zip(
        sorted(__import__("seqlab.algo", fromlist=["x"]).CHAPTERS.items()),
        ["Word counting, skew, neighbourhoods", "Profiles, entropy, greedy and randomised search, Gibbs sampling",
         "Eulerian paths, de Bruijn graphs, read pairs, contigs", "Brute force with branch and bound, spectral convolution",
         "Dynamic programming: one table, many alignments; affine gaps; linear space", "Permutations, breakpoints, 2-breaks, synteny",
         "Distance matrices, limb lengths, UPGMA, neighbour joining, parsimony", "k-means, soft k-means, hierarchical clustering",
         "Tries, suffix arrays, Burrows-Wheeler transform, backward search", "Viterbi, forward-backward, Baum-Welch, profile HMMs",
         "Peptide vectors, spectral dictionaries, spectral alignment"],
        [14, 8, 13, 13, 14, 11, 7, 5, 18, 11, 10])],
    ), selection=None, pagination=False, show_column_summaries=False, wrapped_columns=["ideas"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How the bench works

    Every chapter notebook ends with a practice bench and, below it, a graded project on real data (A01 to A11: `pixi run project A05`, `pixi run grade A05`). It has four parts:

    1. **Pick a problem.** The identifiers (BA1A, BA5J, …) are Rosalind's own.
    2. **Write a function** with the given name and arguments. It is saved in `solutions/`, so you can also edit it in your
       own editor, and import one solution from another.
    3. **Press Save and test.** Your function runs on ten random datasets of growing size, in a separate process, and its
       answers are compared with a reference solution. A loop that never ends is stopped after 30 seconds.
    4. **Run it on the real thing.** Download the dataset from Rosalind, choose the file, and press the run button. You get
       the answer in Rosalind's format, ready to paste or upload.

    Where several answers are correct, as in *any* longest common subsequence, the check tests whether yours is one of
    them, not whether it matches.

    The same works from a terminal:

    ```bash
    pixi run problem BA1A          # write solutions/BA1A.py and print the Rosalind link
    pixi run check BA1A            # test it
    pixi run solve BA1A ~/Downloads/rosalind_ba1a.txt
    ```

    Each problem also carries one reference solution, hidden behind a toggle. Try it yourself first: reading a solution
    teaches far less than failing a test and working out why.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({"A worked example: BA1B, the most frequent words": mo.md(r"""
    Count every word of length `k`, then keep the most common ones.

    ```python
    from collections import Counter

    def frequent_words(text, k):
        counts = Counter(text[i:i + k] for i in range(len(text) - k + 1))
        top = max(counts.values())
        return sorted(w for w, c in counts.items() if c == top)
    ```

    The bench calls your function with `text` and `k` and accepts the words in any order. A test looks like this:

    | dataset | your answer | reference |
    |---|---|---|
    | `ACGTTGCATGTCGCATGATGCATGAGAGCT`, 4 | `['CATG', 'GCAT']` | `['CATG', 'GCAT']` |
    """)})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Every problem

    A tick marks the ones you have solved. Progress lives in `solutions/progress.json`; it is cleared for a problem when
    you change its file, so a passing solution is one that passes now.
    """)


@app.cell
def _():
    from seqlab.algo import bench

    bench.overview()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What this section is not

    These are teaching implementations: short, readable, and slow. The real tools do the same things with far more care,
    and the main notebooks name them. The point is to be able to read their papers and know what they do.

    Next: **[A01 Replication origins](A01_replication_origins.py)**, or jump to the chapter whose method you need.
    """)


if __name__ == "__main__":
    app.run()
