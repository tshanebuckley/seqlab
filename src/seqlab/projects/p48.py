"""P48: a convolutional network on DNA, and the position weight matrix it turns out to be."""
import numpy as np
import pandas as pd

from .. import data, io
from .core import cases, close, project

P = project("P48", "A sequence model, by hand",
            "1,023 CTCF peaks from a real ChIP-seq experiment on chr20 and chr21, as 201-base windows, against two kinds of background. "
            "One-hot encode the sequence, show that scanning a position weight matrix is a convolution, then write the forward pass, the gradients and the training loop of a small network and watch it learn the motif.",
            "48_sequence_models")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))
BASES = "ACGT"
INDEX = {c: i for i, c in enumerate(BASES)}


def _cache(name):
    folder = data.DATA_DIR / "ml"; folder.mkdir(parents=True, exist_ok=True); return folder / name


# ------------------------------------------------------------------ the dataset
def build_sequences(half_width=100, wanted=2000, bin_size=50, fragment=150, seed=0):
    """CTCF peak windows and two backgrounds, built once from the ChIP-seq reads and the chr20/21 sequence.
    Returns (peaks, random_background, shuffled_peaks) as arrays of equal-length uppercase strings.
    The peaks come from a deliberately simple caller: bin the fragment midpoints, subtract the scaled input, smooth, and keep separated local maxima. Notebook 22 does this properly."""
    path = _cache(f"ctcf_windows_{half_width}_{wanted}.npz")
    if path.exists():
        z = np.load(path); return z["peaks"], z["background"], z["shuffled"]
    files = data.fetch_many("ctcf_chip", "ctcf_input", "hg19_chr20_21")

    def tags(p):
        b = pd.read_csv(p, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["chrom", "start", "end", "strand"], dtype={"chrom": "category", "strand": "category"})
        b = b[b.chrom.isin(["chr20", "chr21"])]
        five = np.where(b.strand == "+", b.start, b.end - 1)
        return {c: {s: np.unique(five[(b.chrom == c) & (b.strand == s)]) for s in "+-"} for c in ["chr20", "chr21"]}

    genome = {f"chr{k}": v.upper() for k, v in io.read_fasta(files["hg19_chr20_21"]).items()}

    def coverage(t):
        out = {}
        for c in t:
            v = np.zeros(len(genome[c]) // bin_size + 2)
            for s in "+-":
                np.add.at(v, np.clip((t[c][s] + (fragment // 2 if s == "+" else -fragment // 2)) // bin_size, 0, len(v) - 1), 1)
            out[c] = v
        return out
    chip, control = coverage(tags(files["ctcf_chip"])), coverage(tags(files["ctcf_input"]))
    scale = sum(v.sum() for v in chip.values()) / sum(v.sum() for v in control.values())
    peaks = []
    for c in chip:
        smooth = np.convolve(chip[c] - control[c] * scale, np.ones(3) / 3, "same")
        taken = np.zeros(len(smooth), bool); got = 0
        for i in np.argsort(-smooth):
            if smooth[i] < 5 or got >= wanted: break
            if taken[max(0, i - 10):i + 11].any(): continue
            taken[i] = True; got += 1
            window = genome[c][i * bin_size + bin_size // 2 - half_width: i * bin_size + bin_size // 2 + half_width + 1]
            if len(window) == 2 * half_width + 1 and "N" not in window: peaks.append(window)
    rng = np.random.default_rng(seed); background = []
    while len(background) < len(peaks):
        c = str(rng.choice(list(genome))); p = int(rng.integers(half_width, len(genome[c]) - half_width - 1))
        w = genome[c][p - half_width: p + half_width + 1]
        if "N" not in w: background.append(w)
    shuffled = []
    for w in peaks:
        a = list(w); rng.shuffle(a); shuffled.append("".join(a))
    out = (np.array(peaks), np.array(background), np.array(shuffled))
    np.savez_compressed(path, peaks=out[0], background=out[1], shuffled=out[2]); return out


# ------------------------------------------------------------------ tasks
def _seqs(n=6, length=30, seed=0):
    r = np.random.default_rng(seed); return ["".join(r.choice(list(BASES), length)) for _ in range(n)]


def _batch(n=40, length=60, width=8, seed=1):
    r = np.random.default_rng(seed)
    X = np.array([one_hot(s) for s in _seqs(n, length, seed)])
    return X, (r.random(n) < 0.5).astype(float), r.normal(scale=0.3, size=(4, width))


@P.task(3, "One-hot encode a sequence. Return a 4 by L array where row 0 marks every A, row 1 every C, row 2 every G and row 3 every T, with a 1 in the column of each position. "
           "Any other letter leaves its column all zeros, which is the right treatment for an N: it contributes nothing to any score.",
        "x[[INDEX[c] for c in s], np.arange(len(s))] = 1 after building the zeros, with unknown letters handled first.",
        cases(lambda s: one_hot(s), lambda: [("ACGT",), ("AANCG",), (_seqs(1, 40)[0],)], label=lambda a: f"{len(a[0])} bases"))
def one_hot(sequence):
    x = np.zeros((4, len(sequence)))
    for j, c in enumerate(sequence):
        if c in INDEX: x[INDEX[c], j] = 1.0
    return x


@P.task(5, "Scanning is convolution. Given one-hot sequences X as (n, 4, L) and a filter W as (4, w), return the scores at every position: an (n, L-w+1) array whose entry (i, j) is the sum over the 4 by w block of X[i] starting at column j, multiplied elementwise by W. "
           "When W holds the log-odds of a position weight matrix this is exactly the PWM scan of notebook 22; when W is learned by gradient descent it is the first layer of a convolutional network. They are the same operation.",
        "np.lib.stride_tricks.sliding_window_view(X, w, axis=2) gives every window at once, then np.einsum with W.",
        cases(lambda X, W: conv(X, W), lambda: [(_batch()[0], _batch()[2]), (_batch(5, 20, 4, 3)[0], _batch(5, 20, 4, 3)[2])],
              label=lambda a: f"{a[0].shape[0]} sequences of {a[0].shape[2]}, filter {a[1].shape[1]}", **SOFT))
def conv(X, W):
    X = np.asarray(X, float); W = np.asarray(W, float)
    windows = np.lib.stride_tricks.sliding_window_view(X, W.shape[1], axis=2)
    return np.einsum("nbjw,bw->nj", windows, W)


@P.task(4, "The forward pass of the smallest useful sequence model: convolve, take the best position, and squash. "
           "Return (probability, best_position): the probability that each sequence is a peak, sigmoid(weight * max_j score_ij + bias), and which position gave the maximum. "
           "Taking the maximum over positions is what makes the model indifferent to where the motif sits, which is the whole point for a 201-base window containing one site.",
        "scores.max(1) and scores.argmax(1); sigmoid(z) = 1 / (1 + exp(-z)), computed so that large negative z does not overflow.",
        cases(lambda X, W, w, b: forward(X, W, w, b), lambda: [(_batch()[0], _batch()[2], 1.3, -0.4), (_batch(5, 20, 4, 3)[0], _batch(5, 20, 4, 3)[2], -0.8, 0.2)],
              label=lambda a: f"{a[0].shape[0]} sequences", **SOFT))
def forward(X, W, weight, bias):
    scores = conv(X, W)
    best = scores.argmax(1); top = scores.max(1)
    z = weight * top + bias
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z)))), best


@P.task(6, "The gradients, by hand. With the cross-entropy loss mean(-y log p - (1-y) log(1-p)), return (dW, dweight, dbias). "
           "The derivative of the loss through the sigmoid is (p - y) / n. That flows to the weight as the best score, to the bias as 1, and back through the maximum to the filter: "
           "only the window that achieved the maximum gets any gradient, so dW is the sum over sequences of (p_i - y_i) / n * weight * X[i][:, best_i : best_i + w]. "
           "This is why a max-pooled convolution learns a motif: each sequence votes only for the window it liked best.",
        "Loop over the sequences once, adding each one's contribution at its own best position.",
        cases(lambda X, y, W, w, b: gradients(X, y, W, w, b), lambda: [(_batch()[0], _batch()[1], _batch()[2], 1.3, -0.4), (_batch(5, 20, 4, 3)[0], _batch(5, 20, 4, 3)[1], _batch(5, 20, 4, 3)[2], -0.8, 0.2)],
              label=lambda a: f"{a[0].shape[0]} sequences, filter {a[2].shape[1]}", **SOFT))
def gradients(X, y, W, weight, bias):
    X = np.asarray(X, float); y = np.asarray(y, float)
    p, best = forward(X, W, weight, bias)
    scores = conv(X, W); top = scores[np.arange(len(X)), best]
    delta = (p - y) / len(X)
    dW = np.zeros_like(W)
    for i, b in enumerate(best): dW += delta[i] * weight * X[i][:, b:b + W.shape[1]]
    return dW, float((delta * top).sum()), float(delta.sum())


@P.task(5, "Train it. Starting from the given filter, weight and bias, take `steps` gradient-descent steps of size `rate` on the whole batch, and return (W, weight, bias, losses) with the cross-entropy after each step. "
           "Full-batch descent is enough here: the data are small and the point is to see the filter become a motif.",
        "Call gradients, subtract rate times each, and record the loss from a fresh forward pass.",
        cases(lambda *a: train(*a), lambda: [(_batch()[0], _batch()[1], _batch()[2], 0.5, 0.0, 15, 0.5), (_batch(30, 40, 6, 7)[0], _batch(30, 40, 6, 7)[1], _batch(30, 40, 6, 7)[2], 0.5, 0.0, 25, 0.3)],
              label=lambda a: f"{a[0].shape[0]} sequences, {a[5]} steps", **SOFT))
def train(X, y, W, weight, bias, steps=200, rate=0.5):
    W = np.array(W, float); losses = []
    for _ in range(steps):
        dW, dweight, dbias = gradients(X, y, W, weight, bias)
        W -= rate * dW; weight -= rate * dweight; bias -= rate * dbias
        p = forward(X, W, weight, bias)[0]
        losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
    return W, weight, bias, losses


# ------------------------------------------------------------------ the motif finder and the experiments
def motif_em(X, width=19, rounds=25, seed=0):
    """A position weight matrix found by expectation-maximisation, assuming one site per sequence: score every window with the current matrix,
    take each sequence's best window, recount, repeat. Notebook 22 derives this. Returns (pwm, background) as a 4 by width matrix of probabilities and 4 base frequencies."""
    X = np.asarray(X, float)
    pwm = np.random.default_rng(seed).dirichlet(np.ones(4) * 8, size=width).T
    background = X.mean((0, 2))
    for _ in range(rounds):
        odds = np.log(pwm + 1e-9) - np.log(background + 1e-9)[:, None]
        best = conv(X, odds).argmax(1)
        counts = np.zeros((4, width))
        for i, b in enumerate(best): counts += X[i][:, b:b + width]
        pwm = (counts + 0.5) / (counts.sum(0) + 2)
    return pwm, background


def best_hit(X, odds):
    """The best log-odds score in each sequence, scanning one strand."""
    return conv(X, odds).max(1)


def consensus(pwm):
    """The most likely base at each position, as a string."""
    return "".join(BASES[i] for i in np.asarray(pwm).argmax(0))


def encode_all(sequences):
    """One-hot every sequence into an (n, 4, L) array."""
    return np.array([one_hot(s) for s in sequences])


def gc_fraction(X):
    """The share of C and G in each one-hot sequence."""
    return np.asarray(X)[:, [1, 2], :].sum((1, 2)) / np.asarray(X).sum((1, 2))


def sequence_experiment(width=19, steps=400, rate=0.2, seed=0, test_share=0.3):
    """Train the one-filter network against each background in turn, and score it, a PWM found by EM, and GC content alone on held-out sequences.
    Returns (results, filter_against_shuffled, pwm)."""
    path = _cache(f"sequence_models_{width}_{steps}.npz")
    peaks, background, shuffled = build_sequences()
    P_, N_, S_ = encode_all(peaks), encode_all(background), encode_all(shuffled)
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return pd.DataFrame(z["results"].tolist()), z["filter"], z["pwm"]
    from .p45 import auc
    rng = np.random.default_rng(seed); cut = int(len(P_) * (1 - test_share))
    order = rng.permutation(len(P_)); fit, test = order[:cut], order[cut:]
    pwm, bg = motif_em(P_[fit], width=width, rounds=25, seed=seed)
    odds = np.log(pwm + 1e-9) - np.log(bg + 1e-9)[:, None]
    rows = []; kept = None
    for name, Neg in (("random background", N_), ("shuffled peaks", S_)):
        X_fit = np.concatenate([P_[fit], Neg[fit]]); y_fit = np.r_[np.ones(len(fit)), np.zeros(len(fit))]
        X_test = np.concatenate([P_[test], Neg[test]]); y_test = np.r_[np.ones(len(test)), np.zeros(len(test))]
        W0 = rng.normal(scale=0.1, size=(4, width))
        W, weight, bias, losses = train(X_fit, y_fit, W0, 1.0, 0.0, steps=steps, rate=rate)
        rows.append(dict(background=name,
                         network=auc(y_test, forward(X_test, W, weight, bias)[0]),
                         pwm=auc(y_test, best_hit(X_test, odds)),
                         gc=auc(y_test, gc_fraction(X_test)),
                         final_loss=losses[-1]))
        if name == "shuffled peaks": kept = W
    results = pd.DataFrame(rows)
    np.savez_compressed(path, results=np.array(results.to_dict("records"), dtype=object), filter=kept, pwm=pwm)
    return results, kept, pwm
