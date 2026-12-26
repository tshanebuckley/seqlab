import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="54 Sequence models")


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
    return C, mo, np, plt, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("48 · A neural network on DNA, and the position weight matrix it turns out to be", 60, [
        "one-hot encode DNA and see that scanning a PWM is exactly a convolution",
        "derive the gradient of a max-pooled convolution, where only the best window learns",
        "train a one-filter network from random noise and watch it rediscover the CTCF motif",
        "compare it with a PWM found by expectation-maximisation on the same peaks",
        "see a classifier reach 0.77 on GC content alone, and what choosing the background does about it",
    ], ["ctcf_chip", "ctcf_input", "hg19_chr20_21"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Deep learning on DNA is usually introduced as something new. It is more useful to see where it comes from: the first layer of every sequence model in genomics is a position weight matrix scan, and the training is a way of finding the matrix without being told what to look for.

    The data are the CTCF ChIP-seq experiment from notebook 22. CTCF is the right protein for this: it binds a long, strong, well-conserved motif, so there is something real to find. The peaks here come from a deliberately simple caller, and each is cut to a **201-base window** around its summit.

    The question the model answers is: given a window, is it a peak?
    """)


@app.cell
def _():
    from seqlab.projects import p48

    peaks, background, shuffled = p48.build_sequences()
    peak_x, background_x, shuffled_x = p48.encode_all(peaks), p48.encode_all(background), p48.encode_all(shuffled)
    return background_x, p48, peak_x, peaks, shuffled_x


@app.cell(hide_code=True)
def _(background_x, mo, p48, peak_x, peaks):
    mo.vstack([mo.hstack([mo.stat(f"{len(peaks):,}", label="CTCF peak windows"), mo.stat(f"{len(peaks[0])} bp", label="window width"),
                          mo.stat(f"{p48.gc_fraction(peak_x).mean():.3f}", label="GC in peaks"),
                          mo.stat(f"{p48.gc_fraction(background_x).mean():.3f}", label="GC in random windows")], justify="start", gap=2),
        mo.md(f"**The negatives are a choice, and the choice is the experiment.** Two are used here.\n\n"
              f"- **Random background**: windows drawn at random from chr20 and chr21. Easy to make, and {p48.gc_fraction(peak_x).mean() - p48.gc_fraction(background_x).mean():.3f} lower in GC than the peaks.\n"
              f"- **Shuffled peaks**: each peak window with its own bases shuffled. The base composition is then identical by construction, so anything the model finds has to be about *order*.\n\n"
              f"Any difference between the peaks and the negatives is something the model may learn, whether or not it is what you meant to study. Section 5 puts a number on that.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A scan is a convolution

    Encode the sequence as four rows of zeros and ones, one per base. A position weight matrix is also a 4-by-$w$ array, holding the log-odds of each base at each position of the motif. Sliding it along and adding up the matching entries is the PWM score of notebook 22; it is also, exactly, a one-dimensional convolution with four input channels.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The same arithmetic, twice", [
        (r"X \in \{0,1\}^{4 \times L}, \qquad X_{b,j} = 1 \iff \text{position } j \text{ is base } b", "The one-hot encoding. Each column has a single 1, so multiplying by it selects a row."),
        (r"\text{score}(j) = \sum_{k=1}^{w} M_{\,s_{j+k-1},\, k}", "The PWM score of the window starting at j: look up each base in the matrix and add. This is how a motif scanner is usually written."),
        (r"\text{score}(j) = \sum_{b=1}^{4} \sum_{k=1}^{w} M_{b,k}\, X_{b,\, j+k-1}", "Written with the one-hot encoding instead, the lookup becomes a sum over all four rows, where three of the terms are zero."),
        (r"\text{score} = X * M", "Which is the definition of a convolution of X with the filter M. The motif scanner and the first layer of a convolutional network are the same operation, differing only in where the numbers come from."),
        (r"M_{b,k} = \log \frac{p_{b,k}}{q_b} \quad\text{(a PWM)} \qquad\text{against}\qquad M \ \text{learned by descent}", "A PWM's entries are log-odds estimated by counting aligned sites. A network's are whatever reduces the loss. Nothing stops a learned filter from being read as a motif, and section 4 reads one."),
    ], height=360)


@app.cell
def _(mo, np, p48, peak_x):
    pwm_demo, bg_demo = p48.motif_em(peak_x[:300], width=19, rounds=10)
    odds_demo = np.log(pwm_demo + 1e-9) - np.log(bg_demo + 1e-9)[:, None]
    which = mo.ui.slider(0, 49, value=3, label="Peak window", show_value=True)
    which
    return odds_demo, which


@app.cell(hide_code=True)
def _(C, mo, np, odds_demo, p48, peak_x, plt, which):
    _s = p48.conv(peak_x[which.value:which.value + 1], odds_demo)[0]
    _fig, _ax = plt.subplots(figsize=(8, 2.8))
    _ax.plot(np.arange(len(_s)), _s, color=C["blue"], lw=1.4)
    _ax.axhline(0, color="k", lw=0.6); _ax.plot(_s.argmax(), _s.max(), "o", color=C["orange"], ms=8)
    _ax.set(xlabel="Position in the window", ylabel="Log-odds score", title="Scanning one peak")
    mo.vstack([_fig, mo.md(f"The best window sits at position **{_s.argmax()}** with a score of **{_s.max():.1f}**, against a median of {np.median(_s):.1f} across the window. "
        f"A single number per sequence is wanted, so the scan has to be reduced: taking the maximum says *the best site anywhere counts*, which is right for a transcription factor that binds one place in the window and could bind it anywhere. "
        f"That reduction is called max pooling, and it is the second layer of the model.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The model, and its gradient

    Three steps, in full: convolve with one filter, take the maximum over positions, and squash the result into a probability.

    $$p_i = \sigma\big(a \cdot \max_j (X_i * W)_j + c\big)$$

    Three parameters groups: the filter $W$ (4 by $w$), a scale $a$ and an offset $c$. Fitted by minimising the cross-entropy. The only part that needs care is differentiating the maximum.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("Only the best window learns", [
        (r"L = -\frac{1}{n}\sum_i \big[ y_i \log p_i + (1-y_i)\log(1-p_i) \big]", "The cross-entropy loss, as for logistic regression."),
        (r"\frac{\partial L}{\partial z_i} = \frac{p_i - y_i}{n}, \qquad z_i = a\,m_i + c", "The sigmoid and the cross-entropy combine so that the derivative is just the error. This is the one piece of luck in the whole derivation."),
        (r"\frac{\partial L}{\partial a} = \sum_i \frac{p_i - y_i}{n} m_i, \qquad \frac{\partial L}{\partial c} = \sum_i \frac{p_i - y_i}{n}", "The scale and offset are as in any logistic model, with the pooled score as the predictor."),
        (r"\frac{\partial m_i}{\partial W} = X_i\big[:,\ j_i^\star : j_i^\star + w\big], \qquad j_i^\star = \arg\max_j (X_i * W)_j", "The maximum equals the score at the winning position, so its derivative is that window alone. Every other position contributes nothing."),
        (r"\frac{\partial L}{\partial W} = \sum_i \frac{p_i - y_i}{n}\, a\, X_i\big[:,\ j_i^\star : j_i^\star + w\big]", "So each sequence pushes the filter towards its own best window, by an amount equal to its error. A positive sequence the model gets wrong pulls the filter towards whatever in it looks most like the filter already. That is how a motif condenses out of noise."),
    ], height=380)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Training it

    Start the filter from small random numbers, with no idea what CTCF looks like, and run plain gradient descent on the whole batch. The negatives here are the shuffled peaks, so composition cannot help.
    """)


@app.cell
def _(np, p48, peak_x, shuffled_x):
    results, learned, em_pwm = p48.sequence_experiment()
    demo_fit = np.concatenate([peak_x[:300], shuffled_x[:300]]); demo_y = np.r_[np.ones(300), np.zeros(300)]
    _, _, _, demo_losses = p48.train(demo_fit, demo_y, np.random.default_rng(1).normal(scale=0.1, size=(4, 19)), 1.0, 0.0, steps=150, rate=0.2)
    return demo_losses, em_pwm, learned, results


@app.cell(hide_code=True)
def _(C, demo_losses, em_pwm, learned, mo, np, p48, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    _ax[0].plot(demo_losses, color=C["blue"], lw=2)
    _ax[0].axhline(np.log(2), color="k", ls="--", lw=0.9)
    _ax[0].set(xlabel="Gradient step", ylabel="Cross-entropy", title="Training on 600 sequences")
    _logo = learned - learned.mean(0)
    _im = _ax[1].imshow(_logo, cmap="RdBu_r", aspect="auto", vmin=-np.abs(_logo).max(), vmax=np.abs(_logo).max())
    for _j, _b in enumerate(_logo.argmax(0)): _ax[1].text(_j, _b, "ACGT"[_b], ha="center", va="center", fontsize=8, weight="bold")
    _ax[1].set(xlabel="Position in the filter", yticks=range(4), yticklabels=list("ACGT"), title="The learned filter, strongest base marked")
    _fig.colorbar(_im, ax=_ax[1], shrink=0.8, label="Weight")
    mo.vstack([_fig, mo.md(f"The loss falls from {demo_losses[0]:.3f} to {demo_losses[-1]:.3f}, against {np.log(2):.3f} for a model that always answers one half.\n\n"
        f"Reading the strongest base at each position of the full-data filter gives **`{p48.consensus(learned)}`**. The expectation-maximisation motif finder, run on the same peaks without any gradient at all, gives **`{p48.consensus(em_pwm)}`**. "
        f"Both contain `CCACCAGGTGGC`, which is the core of the CTCF motif as it appears in every database. Two unrelated procedures, starting from random numbers, recovered the same string from the same DNA.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The comparison, and the trap

    Now the numbers, on held-out windows: the trained network, the EM position weight matrix, and a classifier that uses nothing but the fraction of C and G.
    """)


@app.cell(hide_code=True)
def _(mo, results):
    mo.vstack([mo.ui.table(results.round(3), selection=None),
        mo.md(f"Against **random genomic background**, the network scores **{results.network.iloc[0]:.3f}** and the PWM **{results.pwm.iloc[0]:.3f}**. Both look excellent. "
              f"But **GC content alone scores {results.gc.iloc[0]:.3f}** on the same comparison, and GC content knows nothing whatever about CTCF. A model could reach most of that figure without ever finding the motif, and a paper reporting it would look successful.\n\n"
              f"Against **shuffled peaks**, which have the same base composition by construction, GC content scores **{results.gc.iloc[1]:.3f}**, exactly chance, as it must. The network scores {results.network.iloc[1]:.3f} and the PWM {results.pwm.iloc[1]:.3f}: "
              f"a little lower than before, and now attributable to sequence *order* rather than composition. That is the honest number, and the drop of {results.network.iloc[0] - results.network.iloc[1]:.3f} is the part of the easy score that composition was paying for.\n\n"
              f"**The network and the PWM are within {abs(results.network.iloc[1] - results.pwm.iloc[1]):.3f} of each other.** For a single-motif factor in a short window there is nothing for a neural network to add: the PWM is already the right model, and the network has rediscovered it the hard way. "
              f"The gains reported for deep models on sequence come from the cases this one cannot reach: several motifs at once, their spacing and order, long-range context, and quantitative output rather than a yes or no.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What to take from this

    - **A convolution over one-hot DNA is a motif scan.** Max pooling over positions is "the best site anywhere". Everything above that in a real architecture is combination and context.
    - **The negative set defines the question.** Random background asks "does this look like a peak or like the genome", which composition answers. Shuffled peaks ask "is there a site here", which only order answers. Report which one you used, and preferably both.
    - **Check the simplest baseline.** GC content, sequence length and mappability have all been published as deep-learning results.
    - **A learned filter can be read as a motif,** and should be: if the first layer has not become something recognisable, the model is probably exploiting an artefact.
    - **This model is tiny on purpose.** It has one filter, one strand and one output. The exercises add the reverse complement, which real models always scan, since a binding site is just as good backwards.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A sequence model separates ChIP-seq peaks from random genomic windows with AUC 0.95. What should be checked first?",
                ["Whether a deeper network does better",
                 "What a classifier using only base composition scores on the same comparison, since peaks and random windows differ in GC content before any motif is considered",
                 "Whether the peaks were called with the right threshold",
                 "Whether the model was trained long enough"],
                1, "Here GC content alone reached 0.77 against random background and exactly 0.50 against composition-matched background. The gap between those two numbers is how much of the headline figure was never about binding."),
        ui.quiz("Why does only one window of each sequence receive a gradient in this model?",
                ["Because the sequences are too long to backpropagate through entirely",
                 "Because the pooled score is the maximum, and the derivative of a maximum is the derivative of whichever term attained it",
                 "Because the filter is shorter than the sequence",
                 "Because the other windows have zero score"],
                1, "Max pooling routes the gradient to the argmax alone. Each sequence therefore nudges the filter towards its own best-matching window, which is what makes a motif condense out of random initial weights."),
        ui.quiz("The learned filter and an EM-derived PWM give AUCs within 0.001 of each other on composition-matched data. What does that suggest?",
                ["The network is badly trained",
                 "For a single well-defined motif in a short window, the PWM is already the right model, and the network has learned the same thing by a different route",
                 "The AUC is not sensitive enough to tell them apart",
                 "The EM motif finder is a neural network"],
                1, "The equivalence is structural, not coincidental: a one-filter max-pooled convolution is a PWM scan. Deep models earn their keep on combinations, spacing and context, none of which is present in this task."),
        mo.md("## Limits"), ui.limitations("48"),
        mo.accordion({"Exercises": mo.md("""
    1. **Both strands.** A binding site reads the same on the reverse complement. Add a second scan with the reversed, complemented filter and pool over both; the gradient then flows to whichever strand won. How much does the held-out AUC improve, and does the learned motif become cleaner?
    2. **More filters.** Extend the model to k filters with a linear layer on their pooled scores. At what k does the held-out AUC stop improving on this task, and what do the extra filters contain?
    3. **A harder negative.** Replace the shuffled negatives with a dinucleotide-preserving shuffle, which keeps CpG depletion intact. Does the AUC fall further, and what does that say about what the model was using?
    4. **Where the sites are.** Plot the position of the winning window across the peaks. Does the model put the site at the summit, and what would it mean if it did not?
    5. **The filter as a logo.** Convert the learned filter to probabilities with a softmax down each column and draw it as an information-content logo beside the EM matrix. Where do the two disagree, and is the disagreement at the informative positions?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form48, view48 = panel.editor("P48")
    view48
    return form48, panel


@app.cell
def _(form48, panel):
    panel.result("P48", form48)


if __name__ == "__main__":
    app.run()
