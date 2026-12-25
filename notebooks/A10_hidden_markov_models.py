import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="A10 Hidden Markov models")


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
    ui.header("A10 · Why is HIV hard to vaccinate against? Hidden Markov models", 70, [
        "compute the probability of a path, of an outcome, and of both together",
        "decode the most likely hidden states with Viterbi, and all state probabilities with forward-backward",
        "learn the parameters when nothing is labelled, and watch EM converge to the wrong answer",
        "find AT-rich islands in a real genome, and build a profile HMM of an alignment",
    ], ["hinf_genome"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One model behind many methods

    A hidden Markov model has a chain of hidden states that you cannot see, each emitting one symbol that you can. Two
    tables define it: **transition** (state to state) and **emission** (state to symbol).

    That description fits a surprising number of problems in this repository: copy-number segmentation (notebook 07),
    chromatin states, gene finding, and sequence families. The chapter's own question is about HIV: variants of a protein
    differ by insertions and deletions, so a motif of fixed length cannot describe them, and a **profile HMM** can.

    Four questions, four algorithms:
    """)


@app.cell(hide_code=True)
def _(mo, pd):
    mo.ui.table(pd.DataFrame([
        {"problem": "BA10A/B", "question": "How likely is this path, or these symbols given the path?", "algorithm": "Multiply along the chain", "cost": "O(n)"},
        {"problem": "BA10C", "question": "Which hidden path best explains the symbols?", "algorithm": "Viterbi: max over the previous state", "cost": "O(n k²)"},
        {"problem": "BA10D", "question": "How likely are these symbols, over all paths?", "algorithm": "Forward: sum over the previous state", "cost": "O(n k²)"},
        {"problem": "BA10J", "question": "How likely is each state at each position?", "algorithm": "Forward × backward", "cost": "O(n k²)"},
        {"problem": "BA10H/I/K", "question": "What are the parameters, given only symbols?", "algorithm": "Counting; Viterbi learning; Baum-Welch", "cost": "iterations × O(n k²)"},
    ]), selection=None, pagination=False, show_column_summaries=False, wrapped_columns=["question", "algorithm"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Viterbi and forward are the same loop with `max` replaced by `sum`. That is worth knowing: it is the difference
    between "the single best explanation" and "all explanations weighted by probability", and it recurs everywhere.

    ## 2. The crooked dealer

    The standard example: a dealer swaps between a fair coin and a biased one, and you see only the throws.
    """)


@app.cell
def _(mo):
    from seqlab.algo.ch10 import align_to_profile, baum_welch, forward_backward, outcome_likelihood, profile_hmm_pseudocounts, soft_decoding, viterbi

    coin = mo.ui.dictionary({"bias": mo.ui.slider(0.5, 0.95, step=0.05, value=0.8, label="P(heads) with the biased coin", show_value=True),
                             "swap": mo.ui.slider(0.01, 0.4, step=0.01, value=0.08, label="P(swapping coins each throw)", show_value=True),
                             "n": mo.ui.slider(60, 400, step=20, value=200, label="Throws", show_value=True)})
    mo.hstack(list(coin.values()), justify="start", gap=1.5)
    return (
        align_to_profile,
        baum_welch,
        coin,
        outcome_likelihood,
        profile_hmm_pseudocounts,
        soft_decoding,
        viterbi,
    )


@app.cell
def _(coin, mo, np, outcome_likelihood, soft_decoding, viterbi):
    _rng = np.random.default_rng(2); bias_p, swap_q, n_throws = coin.value["bias"], coin.value["swap"], coin.value["n"]
    true_state, _obs = [], []
    _s = "F"
    for _ in range(n_throws):
        true_state.append(_s); _obs.append("H" if _rng.random() < (0.5 if _s == "F" else bias_p) else "T")
        if _rng.random() < swap_q: _s = "B" if _s == "F" else "F"
    throws = "".join(_obs); truth = "".join(true_state)
    T_true = {"F": {"F": 1 - swap_q, "B": swap_q}, "B": {"F": swap_q, "B": 1 - swap_q}}
    E_true = {"F": {"H": 0.5, "T": 0.5}, "B": {"H": bias_p, "T": 1 - bias_p}}
    decoded = viterbi(throws, list("HT"), list("FB"), T_true, E_true)
    posterior = np.array(soft_decoding(throws, list("HT"), list("FB"), T_true, E_true))
    mo.hstack([mo.stat(f"{sum(a == b for a, b in zip(decoded, truth)) / n_throws:.1%}", label="Viterbi agrees with the truth"),
               mo.stat(f"{truth.count('B') / n_throws:.0%}", label="Time on the biased coin"),
               mo.stat(f"{outcome_likelihood(throws, list('HT'), list('FB'), T_true, E_true):.2e}", label="P(these throws)")], justify="start", gap=2)
    return E_true, T_true, bias_p, decoded, n_throws, posterior, throws, truth


@app.cell(hide_code=True)
def _(C, decoded, n_throws, np, plt, posterior, truth):
    _fig, _ax = plt.subplots(3, 1, figsize=(10, 4), sharex=True, height_ratios=[1, 1, 2])
    _x = np.arange(n_throws)
    _ax[0].imshow([[c == "B" for c in truth]], aspect="auto", cmap="Oranges", extent=(0, n_throws, 0, 1)); _ax[0].set(yticks=[], ylabel="truth", xlim=(0, n_throws))
    _ax[1].imshow([[c == "B" for c in decoded]], aspect="auto", cmap="Blues", extent=(0, n_throws, 0, 1)); _ax[1].set(yticks=[], ylabel="Viterbi")
    _ax[2].plot(_x, posterior[:, 1], color=C["purple"], lw=1.2, label="P(biased | all throws)")
    _ax[2].fill_between(_x, 0, [c == "B" for c in truth], color=C["orange"], alpha=0.2, label="Truth")
    _ax[2].set(xlabel="Throw", ylabel="Probability", ylim=(0, 1)); _ax[2].legend(fontsize=8, ncols=2); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Viterbi gives one path and has to commit; the posterior gives a probability at every position and admits when it does
    not know. Raise the swap probability and watch Viterbi's blocks become unreliable while the posterior correctly turns
    to grey. **When you report segments, say which of the two you used**: a Viterbi path is confident everywhere by
    construction.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Three questions, one table", [
        (r"P(x,\pi)=\prod_{i=1}^{n}a_{\pi_{i-1}\pi_i}\,e_{\pi_i}(x_i)", "A path of hidden states and the symbols it emits: multiply transition and emission probabilities."),
        (r"v_k(i)=e_k(x_i)\,\max_{l}\,v_l(i-1)\,a_{lk}", "Viterbi: the best path ending in state k at position i. Take the best predecessor."),
        (r"f_k(i)=e_k(x_i)\,\sum_{l}f_l(i-1)\,a_{lk},\qquad P(x)=\sum_k f_k(n)", "Forward: replace max by sum. Now it is the probability of the data over all paths."),
        (r"b_k(i)=\sum_{l}a_{kl}\,e_l(x_{i+1})\,b_l(i+1)", "Backward: the same from the other end."),
        (r"P(\pi_i=k\mid x)=\frac{f_k(i)\,b_k(i)}{P(x)}", "Together: how sure we are of the state at each position. Viterbi gives one path and no confidence."),
        (r"\log v_k(i)=\log e_k(x_i)+\max_l\left[\log v_l(i-1)+\log a_{lk}\right]", "Products of many small numbers underflow. Work with logarithms, or rescale each column."),
    ])


@app.cell(hide_code=True)
def _(mo, ui):
    fwd_map, _view = ui.formula_map({
        "ff": dict(tex=r"f_F=\tangle{ef}\left[\tangle{pf}\cdot\tangle{st}+\tangle{pb}\,(1-\tangle{st})\right]", fn=lambda ef, pf, pb, st: ef * (pf * st + pb * (1 - st)), label="forward value, fair"),
        "fb": dict(tex=r"f_B=\tangle{eb}\left[\tangle{pb}\cdot\tangle{st}+\tangle{pf}\,(1-\tangle{st})\right]", fn=lambda eb, pf, pb, st: eb * (pb * st + pf * (1 - st)), label="forward value, biased"),
        "post": dict(tex=r"P(\text{biased}\mid x_1\ldots x_i)=\frac{\use{fb}}{\use{ff}+\use{fb}}", symbol="P", fn=lambda ff, fb: fb / (ff + fb), label="belief after this flip"),
    }, dict(pf=ui.num(0.5, 0.01, 0.99, 0.01, "f_F^{\\,prev}", "belief in fair before", 2), pb=ui.num(0.5, 0.01, 0.99, 0.01, "f_B^{\\,prev}", "belief in biased before", 2), st=ui.num(0.9, 0.5, 0.99, 0.01, "a_{stay}", "probability of keeping the coin", 2),
            ef=ui.num(0.5, 0.05, 0.95, 0.05, "e_F(x)", "chance of this flip from the fair coin", 2), eb=ui.num(0.75, 0.05, 0.95, 0.05, "e_B(x)", "chance of this flip from the biased coin", 2)))
    mo.vstack([mo.md("**One step of the forward algorithm.** The defaults are a head, when the biased coin shows heads three times in four. Set $e_B$ to 0.25 for a tail. How many heads in a row does it take to believe in the biased coin?"), _view])


@app.cell(hide_code=True)
def _(mo, ui):
    vit_step, _view = ui.play("Flips seen", 60, value=60, step=1, ms=250)
    mo.vstack([mo.md("**Viterbi as the evidence arrives** (simulated flips). The decoded path is recomputed after each flip. Watch it revise its earlier opinion."), _view])
    return (vit_step,)


@app.cell(hide_code=True)
def _(C, np, plt, vit_step):
    _rng = np.random.default_rng(3); _T = 60; _state = np.zeros(_T, int)
    for _q in range(1, _T): _state[_q] = _state[_q - 1] ^ int(_rng.random() < 0.1)
    _x = (_rng.random(_T) < np.where(_state == 0, 0.5, 0.75)).astype(int); _la = np.log([[0.9, 0.1], [0.1, 0.9]]); _le = np.log([[0.5, 0.5], [0.25, 0.75]]); _V = np.zeros((_T, 2)); _Bk = np.zeros((_T, 2), int); _V[0] = np.log(0.5) + _le[:, _x[0]]
    for _q in range(1, _T):
        _cand = _V[_q - 1][:, None] + _la; _Bk[_q] = _cand.argmax(0); _V[_q] = _cand.max(0) + _le[:, _x[_q]]
    _n = max(int(vit_step.value["value"]), 1); _path = np.zeros(_n, int); _path[-1] = _V[_n - 1].argmax()
    for _q in range(_n - 1, 0, -1): _path[_q - 1] = _Bk[_q, _path[_q]]
    _fig, _ax = plt.subplots(2, 1, figsize=(10.5, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
    _ax[0].fill_between(np.arange(_T), _state, step="mid", color=C["light"], label="Truth: biased coin in use"); _ax[0].step(np.arange(_n), _path, where="mid", color=C["orange"], lw=2, label="Viterbi path, given the flips so far"); _ax[0].scatter(np.arange(_n), np.where(_x[:_n] == 1, 1.18, -0.18), marker="|", color=np.where(_x[:_n] == 1, C["blue"], C["grey"]), s=60)
    _ax[0].set_yticks([-0.18, 0, 1, 1.18], ["tail", "fair", "biased", "head"], fontsize=8); _ax[0].legend(fontsize=7, loc="center right"); _ax[0].set_title(f"After {_n} flips: {(_path == _state[:_n]).mean():.0%} of positions decoded correctly")
    _ax[1].plot(np.arange(_n), (_V[:_n, 1] - _V[:_n, 0]) / np.log(10), color=C["purple"]); _ax[1].axhline(0, color="k", lw=0.6); _ax[1].set(xlim=(-1, _T), xlabel="Flip", ylabel="log10 of best path ending biased\n/ best path ending fair"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Learning without labels

    Now hide the parameters as well. Baum-Welch (BA10K) is EM: use the current parameters to work out expected counts of
    transitions and emissions, re-estimate from those counts, repeat.
    """)


@app.cell
def _(mo):
    restarts = mo.ui.slider(1, 12, value=6, label="Random starts", show_value=True)
    rounds = mo.ui.slider(5, 80, step=5, value=30, label="Rounds of Baum-Welch", show_value=True)
    mo.hstack([restarts, rounds], justify="start", gap=2)
    return restarts, rounds


@app.cell
def _(
    E_true,
    T_true,
    baum_welch,
    bias_p,
    mo,
    np,
    outcome_likelihood,
    pd,
    restarts,
    rounds,
    throws,
):
    _rng2 = np.random.default_rng(7); _fits = []
    for _r in range(restarts.value):
        _a, _b = _rng2.uniform(0.05, 0.5, 2); _c, _d = _rng2.uniform(0.2, 0.8, 2)
        _T = {"F": {"F": 1 - _a, "B": _a}, "B": {"F": _b, "B": 1 - _b}}; _E = {"F": {"H": _c, "T": 1 - _c}, "B": {"H": _d, "T": 1 - _d}}
        _T2, _E2 = baum_welch(rounds.value, throws, list("HT"), list("FB"), _T, _E)
        _ll = np.log(outcome_likelihood(throws, list("HT"), list("FB"), _T2, _E2))
        _fits.append({"start": _r, "log-likelihood": round(_ll, 2), "P(heads | state 1)": round(_E2["F"]["H"], 3), "P(heads | state 2)": round(_E2["B"]["H"], 3),
                      "P(stay in 1)": round(_T2["F"]["F"], 3), "P(stay in 2)": round(_T2["B"]["B"], 3)})
    em_runs = pd.DataFrame(_fits).sort_values("log-likelihood", ascending=False)
    _true_ll = np.log(outcome_likelihood(throws, list("HT"), list("FB"), T_true, E_true))
    mo.vstack([mo.md(f"The true parameters give a log-likelihood of **{_true_ll:.2f}**. Each random start gives:"),
               mo.ui.table(em_runs, selection=None, show_column_summaries=False),
               mo.callout(f"The best run reaches {em_runs['log-likelihood'].iloc[0]:.2f}" +
                          (" and recovers something close to the truth." if abs(em_runs['P(heads | state 2)'].iloc[0] - bias_p) < 0.12 or abs(em_runs['P(heads | state 1)'].iloc[0] - bias_p) < 0.12 else " but the emission probabilities are not the ones that generated the data.") +
                          f" The spread between starts is {em_runs['log-likelihood'].iloc[0] - em_runs['log-likelihood'].iloc[-1]:.2f} in log-likelihood: EM finds a local optimum, and which one depends on where it began.", kind="warn")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two things to notice, and both matter whenever you read "we fitted an HMM":

    - **The labels are arbitrary.** Nothing distinguishes "state 1" from "state 2" except the numbers they end up with, so
      two runs can swap them. Any downstream interpretation has to be made from the emissions, not the state names.
    - **More rounds do not fix a bad start.** The likelihood rises every round, which is EM's guarantee, and it still
      stops at a local optimum. That is why software runs many starts and keeps the best.

    ## 4. A real genome, and a warning

    Bacterial genomes often contain stretches whose base composition differs from the rest, sometimes because the DNA
    arrived from another organism. Cut *Haemophilus influenzae* into windows, label each one low, medium or high GC, and
    fit a two-state HMM that is told nothing about where anything is.
    """)


@app.cell
def _(mo):
    win = mo.ui.radio({"500 bp windows": 500, "1 kb": 1000, "2 kb": 2000, "5 kb": 5000}, value="500 bp windows", label="Window size", inline=True)
    win
    return (win,)


@app.cell
def _(baum_welch, data, io, mo, np, viterbi, win):
    hinf = max(io.read_fasta(data.fetch("hinf_genome")).values(), key=len).upper()
    WINDOW = win.value
    hinf_code = np.frombuffer(hinf.encode(), np.uint8); n_win = len(hinf) // WINDOW
    gc = np.isin(hinf_code[:n_win * WINDOW], [67, 71]).reshape(n_win, WINDOW).mean(1)
    symbols = "".join("lmh"[int(x)] for x in np.digitize(gc, [np.quantile(gc, 1 / 3), np.quantile(gc, 2 / 3)]))
    T_start = {"A": {"A": 0.98, "B": 0.02}, "B": {"A": 0.02, "B": 0.98}}
    E_start = {"A": {"l": 0.6, "m": 0.3, "h": 0.1}, "B": {"l": 0.1, "m": 0.3, "h": 0.6}}
    T_fit, E_fit = baum_welch(30, symbols, list("lmh"), list("AB"), T_start, E_start)
    gc_path = viterbi(symbols, list("lmh"), list("AB"), T_fit, E_fit)
    low_state = min("AB", key=lambda s: E_fit[s]["h"])
    in_island = np.array([c == low_state for c in gc_path])
    segments = [len(r) for r in "".join("x" if b else " " for b in in_island).split() if r]
    mo.hstack([mo.stat(f"{len(symbols):,}", label="Windows"), mo.stat(f"{in_island.mean():.0%}", label="Genome in the AT-rich state"),
               mo.stat(len(segments), label="Segments"), mo.stat(f"{int(np.median(segments) * WINDOW):,} bp", label="Median segment"),
               mo.stat(f"{T_fit[low_state][low_state]:.2f}", label="P(stay in that state)")], justify="start", gap=1.5)
    return E_start, T_start, WINDOW, gc, hinf, hinf_code, in_island


@app.cell(hide_code=True)
def _(C, WINDOW, gc, in_island, np, pd, plt):
    _fig, _ax = plt.subplots(2, 1, figsize=(10, 4), sharex=True, height_ratios=[2, 1])
    _x = np.arange(len(gc)) * WINDOW / 1e6
    _ax[0].plot(_x, gc * 100, color=C["light"], lw=0.5); _ax[0].plot(_x, pd.Series(gc * 100).rolling(max(20_000 // WINDOW, 3), center=True).mean(), color=C["blue"], lw=1)
    _ax[0].axhline(gc.mean() * 100, color="k", lw=0.8); _ax[0].set(ylabel="GC (%)", title=f"GC in {WINDOW} bp windows, and a 20 kb average")
    _ax[1].imshow([in_island], aspect="auto", cmap="Oranges", extent=(0, _x[-1], 0, 1)); _ax[1].set(yticks=[], xlabel="Position (Mb)", ylabel="AT-rich\nstate"); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now change the window size and watch the answer change: at 500 bp the model returns well over a hundred short
    segments, at 5 kb a handful of very long ones. The genome did not change.
    """)


@app.cell(hide_code=True)
def _(
    C,
    E_start,
    T_start,
    baum_welch,
    gc,
    hinf,
    hinf_code,
    mo,
    np,
    pd,
    plt,
    viterbi,
):
    _fig, _ax0 = plt.subplots(figsize=(7, 3))
    _ax0.hist(gc * 100, bins=50, color=C["blue"]); _ax0.axvline(np.quantile(gc, 1 / 3) * 100, color="k", ls="--"); _ax0.axvline(np.quantile(gc, 2 / 3) * 100, color="k", ls="--")
    _ax0.set(xlabel="GC of a window (%)", ylabel="Windows", title="One hump, not two: the dashed lines are the cut-offs we imposed")
    _rows = []
    for _w in (500, 1000, 2000, 5000):
        _n = len(hinf) // _w; _g = np.isin(hinf_code[:_n * _w], [67, 71]).reshape(_n, _w).mean(1)
        _sym = "".join("lmh"[int(x)] for x in np.digitize(_g, [np.quantile(_g, 1 / 3), np.quantile(_g, 2 / 3)]))
        _T, _E = baum_welch(30, _sym, list("lmh"), list("AB"), T_start, E_start); _p = viterbi(_sym, list("lmh"), list("AB"), _T, _E)
        _lo = min("AB", key=lambda s: _E[s]["h"]); _is = np.array([c == _lo for c in _p]); _r = [len(x) for x in "".join("x" if b else " " for b in _is).split() if x]
        _rows.append({"window (bp)": _w, "segments": len(_r), "median segment (bp)": int(np.median(_r) * _w) if _r else 0, "genome in state (%)": round(_is.mean() * 100), "P(stay)": round(_T[_lo][_lo], 3)})
    window_effect = pd.DataFrame(_rows)
    mo.vstack([_fig, mo.ui.table(window_effect, selection=None, show_column_summaries=False)])


@app.cell(hide_code=True)
def _(mo):
    mo.callout(mo.md("""**The GC distribution has one hump.** There is no population of distinct AT-rich islands here to find; there is a continuum, and a two-state model cuts it somewhere. Where it cuts, and how often it switches, is decided by the window size and by the transition probabilities, which Baum-Welch estimates from the same data.

    The model is behaving correctly. The mistake would be to report "we identified 176 horizontally transferred regions" from this output.

    How this is done properly:
    - **Compare with something.** Regions of foreign origin are usually identified by similarity to another organism, by codon usage against the genome's own genes, or by the presence of phage and transposase genes, not by composition alone.
    - **Check stability.** Change the window size and the number of states. A result that survives is worth reporting; this one does not.
    - **Use a model with the right shape.** For copy number (notebook 07), the states are real and discrete, and an HMM is the right tool. Composition here is not."""), kind="warn")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Profile HMMs

    The chapter's own answer to HIV: build a model from an alignment, with one **match** state per conserved column,
    plus **insert** and **delete** states so that a new sequence with an insertion still fits.
    """)


@app.cell
def _(mo):
    profile_in = mo.ui.text_area("ACDEFACADF\nAFDA---CCF\nA--EFD-FDC\nACAEF--A-C\nADDEFAAADF", label="An alignment", rows=5)
    profile_query = mo.ui.text("AEFDFDC", label="A new sequence to align to it")
    mo.hstack([profile_in, profile_query], justify="start", gap=2)
    return profile_in, profile_query


@app.cell
def _(
    align_to_profile,
    mo,
    profile_hmm_pseudocounts,
    profile_in,
    profile_query,
):
    _rows = [l.strip().upper() for l in profile_in.value.splitlines() if l.strip()]
    alphabet = sorted({c for r in _rows for c in r if c != "-"})
    T_prof, E_prof = profile_hmm_pseudocounts(0.35, 0.01, alphabet, _rows)
    _path = align_to_profile(profile_query.value.strip().upper() or "AEFDFDC", 0.35, 0.01, alphabet, _rows)
    mo.vstack([mo.md(f"**{len([s for s in T_prof if s.startswith('M')])} match states** (columns with few gaps), and the new sequence is explained by the path:"),
               mo.md("`" + " → ".join(_path) + "`"),
               mo.md("M = match a column, D = skip a column (deletion), I = extra letter between columns (insertion).")])
    return E_prof, T_prof, alphabet


@app.cell(hide_code=True)
def _(E_prof, T_prof, alphabet, np, plt):
    _states = [s for s in T_prof if s.startswith("M")]
    _fig, _ax = plt.subplots(figsize=(min(1 + 0.6 * len(_states), 10), 2.8))
    _M = np.array([[E_prof[s][c] for s in _states] for c in alphabet])
    _im = _ax.imshow(_M, cmap="Blues", aspect="auto"); _ax.set_yticks(range(len(alphabet)), alphabet); _ax.set_xticks(range(len(_states)), _states, fontsize=7)
    _ax.set(title="Emission probabilities of the match states"); _fig.colorbar(_im, ax=_ax); _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is what Pfam and HMMER are: a profile HMM per protein family, and a search that asks how well a new sequence
    fits. The pseudocount matters as much as it did in A02, and for the same reason: an amino acid never seen in a column
    should be unlikely, not impossible.

    ## 6. The bench
    """)


@app.cell
def _():
    from seqlab.algo import bench

    pick10 = bench.picker(10)
    pick10
    return bench, pick10


@app.cell
def _(bench, pick10):
    form22, view22 = bench.editor(pick10.value)
    view22
    return (form22,)


@app.cell
def _(bench, form22, pick10):
    bench.result(pick10.value, form22)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("Viterbi and the forward algorithm differ in one operation. Which, and what does it change?",
                ["Multiplication to addition: speed", "Maximum to sum: the single best path becomes all paths", "Forward to backward: direction", "Logarithm to exponential: precision"], 1,
                "Everything else, including the recurrence and the cost, is the same."),
        ui.quiz("Baum-Welch is run from eight random starts and gives eight different answers. The right response is",
                ["Average them", "Keep the one with the highest likelihood, and report that the others differed", "Run it longer", "Use Viterbi learning instead"], 1,
                "Averaging parameters of different local optima has no meaning, not least because the state labels may be swapped."),
        mo.md("## Limits"), ui.limitations("A10"),
        mo.accordion({"Exercises": mo.md(r"""
    1. In the coin example, raise the swap probability to 0.3. How well does Viterbi do, and what happens to the posterior?
    2. Multiplying hundreds of probabilities underflows to zero. Where does `forward_backward` avoid that, and how?
    3. Fit the genome HMM with three states instead of two. Does the third state find anything, or does it split one of the others?
    4. **Real tools:** HMMER and Pfam (profile HMMs), pomegranate and `hmmlearn` (general HMMs), ChromHMM (chromatin states), AUGUSTUS (gene finding).
    """)})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Project A10

    A graded project on real data. It is larger than the practice problems above: the inputs are too big for the slowest correct solution. The same file can be edited in your own editor at `solutions/A10.py` and marked with `pixi run grade A10`.
    """)


@app.cell
def _():
    from seqlab.projects import panel

    return (panel,)


@app.cell(hide_code=True)
def _(panel):
    formA10, viewA10 = panel.editor("A10")
    viewA10
    return (formA10,)


@app.cell(hide_code=True)
def _(formA10, panel):
    panel.result("A10", formA10)


if __name__ == "__main__":
    app.run()
