"""P28: chromatin states: a hidden Markov model over combinations of histone marks along the genome."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P28", "Segmenting the genome into chromatin states",
            "Nine chromatin marks, present or absent in every 200 bp bin of chromosome 11, in two cell lines. Write the pieces of a hidden Markov model with on/off emissions: the probability of a bin's marks in each state, "
            "the forward pass, the most likely path, and the overlap enrichment used to name the states.", "28_chromatin_states")

BIN = 200


def load_marks(segment=1000):
    """Binarised ChIP-seq signal on chromosome 11 (ENCODE, as distributed with ChromHMM). Returns a dictionary: `marks` (names; the input control track is dropped), `cells`,
    `X` (cells × bins × marks, 0 or 1), and `segments`: the same data cut into pieces of `segment` bins and stacked (pieces × segment × marks), which lets the model be trained on many pieces at once."""
    tables = {c: pd.read_csv(data.fetch(f"chromhmm_{c.lower()}"), sep="\t", skiprows=1) for c in ("GM12878", "K562")}; marks = [m for m in tables["GM12878"].columns if m != "WCE"]
    X = np.stack([tables[c][marks].to_numpy(np.uint8) for c in tables]); n = X.shape[1] // segment * segment
    return dict(marks=np.array(marks), cells=np.array(list(tables)), X=X, segments=X[:, :n].reshape(-1, segment, len(marks)))


def load_annotation(n_bins):
    """Where the bins of chromosome 11 lie relative to genes. Returns a table of boolean columns, one row per 200 bp bin: `tss` (contains a transcription start site), `near_tss` (within 2 kb of one), `cpg_island`, `gene_body`."""
    def covered(name, pad=0):
        b = pd.read_csv(data.fetch(name), sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"]); b = b[b.chr == "chr11"]; out = np.zeros(n_bins + 1, int)
        np.add.at(out, np.clip((b.start - pad) // BIN, 0, n_bins), 1); np.add.at(out, np.clip((b.end - 1 + pad) // BIN + 1, 0, n_bins), -1); return np.cumsum(out)[:n_bins] > 0
    return pd.DataFrame(dict(tss=covered("hg18_tss"), near_tss=covered("hg18_tss", 2000), cpg_island=covered("hg18_cpg"), gene_body=covered("hg18_genes")))


def fit(segments, n_states, iterations=40, seed=0):
    """Baum-Welch for a hidden Markov model with independent on/off emissions, run on all segments at once. Returns a dictionary: `emission` (states × marks, probability that the mark is present),
    `transition` (states × states), `start`, and `loglik` (per iteration). States are ordered by how often they occur, most frequent first."""
    X = np.asarray(segments, np.float64); S, L, M = X.shape; r = np.random.default_rng(seed); freq = X.reshape(-1, M).mean(0)
    emission = np.clip(freq * np.exp(r.normal(0, 1.5, (n_states, M))), 1e-3, 0.95); transition = np.full((n_states, n_states), 0.2 / (n_states - 1)); np.fill_diagonal(transition, 0.8); start = np.full(n_states, 1 / n_states); history = []
    for _ in range(iterations):
        B = np.exp(log_emission(X.reshape(-1, M), emission)).reshape(S, L, n_states); alpha = np.empty((S, L, n_states)); scale = np.empty((S, L))
        a = start * B[:, 0]; scale[:, 0] = a.sum(1); alpha[:, 0] = a / scale[:, :1]
        for t in range(1, L): a = (alpha[:, t - 1] @ transition) * B[:, t]; scale[:, t] = a.sum(1); alpha[:, t] = a / scale[:, t:t + 1]
        beta = np.ones((S, n_states)); gamma = np.empty((S, L, n_states)); gamma[:, -1] = alpha[:, -1]; counts = np.zeros((n_states, n_states))
        for t in range(L - 2, -1, -1):
            w = B[:, t + 1] * beta / scale[:, t + 1:t + 2]; counts += transition * (alpha[:, t].T @ w); beta = w @ transition.T; gamma[:, t] = alpha[:, t] * beta
        history.append(float(np.log(scale).sum())); g = gamma.reshape(-1, n_states); weight = g.sum(0)
        emission = np.clip((g.T @ X.reshape(-1, M)) / weight[:, None], 1e-4, 1 - 1e-4); transition = counts / counts.sum(1, keepdims=True); start = gamma[:, 0].mean(0)
    order = np.argsort(-weight)
    return dict(emission=emission[order], transition=transition[np.ix_(order, order)], start=start[order], loglik=np.array(history))


def decode(X, model, segment=1000):
    """The most likely state of every bin (Viterbi) for a bins × marks array. The chromosome is cut into pieces of `segment` bins that are decoded side by side."""
    X = np.asarray(X); n = len(X); pad = (-n) % segment; logB = log_emission(np.r_[X, np.zeros((pad, X.shape[1]), X.dtype)], model["emission"]).reshape(-1, segment, len(model["start"])); logT = np.log(model["transition"])
    v = np.log(model["start"]) + logB[:, 0]; back = np.zeros(logB.shape, np.int16)
    for t in range(1, segment): score = v[:, :, None] + logT[None]; back[:, t] = score.argmax(1); v = logB[:, t] + score.max(1)
    path = np.empty(logB.shape[:2], int); path[:, -1] = v.argmax(1); rows = np.arange(len(path))
    for t in range(segment - 1, 0, -1): path[:, t - 1] = back[rows, t, path[:, t]]
    return path.reshape(-1)[:n]


def fitted(n_states, seed=0, every=4, iterations=30):
    """A model fitted on every `every`-th piece of both cell lines, kept next to the downloads so that it is computed once."""
    cache = data.DATA_DIR / "chromatin" / f"model_{n_states}_{seed}_{every}_{iterations}.npz"
    if not cache.exists(): np.savez(cache, **fit(load_marks()["segments"][::every], n_states, iterations, seed))
    return dict(np.load(cache))


def _toy(seed, n=60, m=4, k=3):
    r = np.random.default_rng(seed); E = r.uniform(0.05, 0.9, (k, m)); T = r.dirichlet(np.ones(k) * 0.5, k) * 0.3 + 0.7 * np.eye(k); z = [0]
    for _ in range(n - 1): z.append(r.choice(k, p=T[z[-1]]))
    return (r.random((n, m)) < E[z]).astype(np.uint8), E, T, np.full(k, 1 / k)


@P.task(3, "`X` is bins × marks (0 or 1) and `emission` is states × marks: the probability that each mark is present in each state, marks being independent given the state. "
           "Return the bins × states array of log-probabilities of each bin's marks under each state: Σ over marks of x·log(p) + (1 − x)·log(1 − p).",
        "X @ np.log(emission).T + (1 − X) @ np.log(1 − emission).T.", cases(lambda X, E: log_emission(X, E), lambda: [_toy(0)[:2], _toy(1, 10, 9, 5)[:2], (np.array([[1, 0], [0, 0]]), np.array([[0.9, 0.1], [0.5, 0.5]]))], label=lambda a: f"{a[0].shape[0]} bins, {a[1].shape[0]} states"))
def log_emission(X, emission):
    X = np.asarray(X, float); return X @ np.log(emission).T + (1 - X) @ np.log(1 - emission).T


def _hmm_case(seed, n=60): X, E, T, s = _toy(seed, n); return log_emission(X, E), np.log(T), np.log(s)


@P.task(5, "The forward pass in log space. `logB` is bins × states (log emission probabilities), `logT` the log transition matrix (from row to column) and `logstart` the log starting probabilities. "
           "Return the log-likelihood of the whole sequence: with a₀ = logstart + logB[0] and a_t[j] = logB[t, j] + logsumexp_i(a_{t−1}[i] + logT[i, j]), the answer is logsumexp(a_last).",
        "scipy.special.logsumexp(a[:, None] + logT, axis=0) does one step.", cases(lambda B, T, s: forward_loglik(B, T, s), lambda: [_hmm_case(0), _hmm_case(1, 300), _hmm_case(2, 1)], label=lambda a: f"{len(a[0])} bins"))
def forward_loglik(logB, logT, logstart):
    from scipy.special import logsumexp
    a = logstart + logB[0]
    for t in range(1, len(logB)): a = logB[t] + logsumexp(a[:, None] + logT, axis=0)
    return float(logsumexp(a))


@P.task(5, "The Viterbi path. With the same inputs, return the single most likely sequence of states (one integer per bin). Keep, for every bin and state, the best score of any path ending there and the previous state that achieved it; then trace back from the best final state. On ties take the lowest state index.",
        "score = v[:, None] + logT; back[t] = score.argmax(0); v = logB[t] + score.max(0). Trace back with path[t−1] = back[t][path[t]].", cases(lambda B, T, s: viterbi(B, T, s), lambda: [_hmm_case(0), _hmm_case(1, 300), _hmm_case(2, 1)], label=lambda a: f"{len(a[0])} bins"))
def viterbi(logB, logT, logstart):
    n, k = logB.shape; v = logstart + logB[0]; back = np.zeros((n, k), int)
    for t in range(1, n): score = v[:, None] + logT; back[t] = score.argmax(0); v = logB[t] + score.max(0)
    path = np.empty(n, int); path[-1] = int(v.argmax())
    for t in range(n - 1, 0, -1): path[t - 1] = back[t][path[t]]
    return path


@P.task(3, "Naming states by what they overlap. `states` gives the state of every bin (0 … n_states − 1) and `feature` is a boolean array (for example: the bin contains a transcription start site). "
           "Return, per state, the fold enrichment: the share of that state's bins that carry the feature, divided by the share of all bins that do. A state with no bins gets 0.",
        "For each state s: feature[states == s].mean() / feature.mean().", cases(lambda s, f, k: enrichment(s, f, k), lambda: [(lambda r: (r.integers(0, 4, 500), r.random(500) < 0.1, 4))(np.random.default_rng(0)), (np.array([0, 0, 1, 1, 1, 2]), np.array([True, False, True, True, False, False]), 4)], label=lambda a: f"{len(a[0])} bins, {a[2]} states"))
def enrichment(states, feature, n_states):
    states, feature = np.asarray(states), np.asarray(feature, bool); base = feature.mean()
    return np.array([feature[states == s].mean() / base if (states == s).any() else 0.0 for s in range(n_states)])


@P.task(2, "How fragmented is a segmentation? Return the mean length, in bins, of the runs of identical consecutive states.",
        "The number of runs is 1 + the number of positions where the state changes; divide the number of bins by it.", cases(lambda s: mean_run(s), lambda: [(np.array([0, 0, 0, 1, 1, 2]),), (np.random.default_rng(0).integers(0, 3, 400),), (np.zeros(7, int),)], label=lambda a: f"{len(a[0])} bins"))
def mean_run(states):
    states = np.asarray(states); return float(len(states) / (1 + (states[1:] != states[:-1]).sum()))
