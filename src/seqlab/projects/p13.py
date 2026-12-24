"""P13: Hi-C contact maps."""
import numpy as np

from .core import cases, project

P = project("P13", "Hi-C contact maps",
            "Balance a contact map, remove the decay with distance, and find compartments and domain boundaries. The checks use simulated maps, where the truth is known.", "13_hic")


def simulate_map(seed=0, n=120):
    """A symmetric contact map with distance decay, two compartments, domains and a bias per bin. Returns (observed counts, the unbiased map, compartment of each bin, bias)."""
    r = np.random.default_rng(seed); comp = np.repeat(r.permutation(np.r_[np.ones(4), -np.ones(4)]), n // 8)[:n]; d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    T = 200 / (1 + d) ** 0.9 * np.exp(0.5 * np.outer(comp, comp)); bias = r.uniform(0.4, 1.6, n); M = r.poisson(T * np.outer(bias, bias) * 5).astype(float); M = np.triu(M) + np.triu(M, 1).T
    return M, T, comp, bias


def _decay_cases(): return [(simulate_map(0, 40)[0],), (np.arange(16.0).reshape(4, 4) + np.arange(16.0).reshape(4, 4).T,)]


@P.task(2, "Return the mean contact count at each genomic distance: element d is the mean of the d-th diagonal of the square matrix `M`.", "np.diagonal(M, d).mean() for d from 0 to n − 1.",
        cases(lambda M: distance_decay(M), _decay_cases, label=lambda a: f"{len(a[0])} bins"))
def distance_decay(M):
    return np.array([np.diagonal(M, d).mean() for d in range(len(M))])


@P.task(2, "Return the observed-over-expected matrix: every entry divided by the mean of its diagonal.", "The expected value of entry (i, j) is distance_decay(M)[|i − j|].",
        cases(lambda M: observed_over_expected(M), _decay_cases, label=lambda a: f"{len(a[0])} bins"))
def observed_over_expected(M):
    e = distance_decay(M); i = np.arange(len(M)); return M / e[np.abs(i[:, None] - i[None])]


def _ice(fn):
    M, T, comp, bias = simulate_map(1); B = np.asarray(fn(M.copy(), 60), float)
    if B.shape != M.shape or not np.allclose(B, B.T, rtol=1e-6, atol=1e-9): return 0.0, "Return a symmetric matrix of the same shape."
    rows = B.sum(1); cv = rows.std() / rows.mean(); before = M.sum(1).std() / M.sum(1).mean(); near = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M)))) <= 10; r = np.corrcoef(np.log(B[near] + 1e-9), np.log(T[near]))[0, 1]; r0 = np.corrcoef(np.log(M[near] + 1e-9), np.log(T[near]))[0, 1]
    return (1.0 if cv < 0.01 and r > 0.97 else 0.0), f"Simulated map with a bias per bin. Row sums vary by {before:.0%} before and {cv:.2%} after balancing (less than 1% needed). Correlation with the unbiased truth within 10 bins of the diagonal, on a log scale: {r0:.3f} before, {r:.3f} after (0.97 needed)."


@P.task(5, "Balance a symmetric contact map by iterative correction (ICE): repeatedly divide every row and column by the row sums, scaled to mean 1, for `iterations` rounds. Return the balanced matrix.",
        "In each round: s = M.sum(1); s = s / s.mean(); M = M / np.outer(s, s). The idea: each bin has one unknown bias, and a contact is seen with the product of two biases.", _ice)
def ice_balance(M, iterations=50):
    M = M.astype(float).copy()
    for _ in range(iterations):
        s = M.sum(1); s = s / s[s > 0].mean(); s[s == 0] = 1; M = M / np.outer(s, s)
    return M


def _compartments(fn):
    score = []
    for seed in (2, 3):
        M, T, comp, bias = simulate_map(seed); v = np.asarray(fn(ice_balance(M)), float)
        if v.shape != comp.shape: return 0.0, f"Expected one value per bin ({len(comp)}), got shape {v.shape}."
        score.append(abs(np.corrcoef(v, comp)[0, 1]))
    return (1.0 if min(score) > 0.9 else 0.5 if min(score) > 0.7 else 0.0), f"Two simulated maps: correlation of your vector with the true compartments {score[0]:.2f} and {score[1]:.2f}, sign ignored (full marks above 0.9)."


@P.task(5, "Return the compartment signal of a balanced map: take observed over expected, compute the correlation matrix of its rows, and return the eigenvector of that matrix with the largest eigenvalue.",
        "np.corrcoef on the O/E matrix, then np.linalg.eigh, whose last column belongs to the largest eigenvalue. The sign is arbitrary; real analyses orient it with GC content or gene density.", _compartments)
def compartment_vector(M):
    return np.linalg.eigh(np.corrcoef(observed_over_expected(M)))[1][:, -1]


@P.task(4, "Return the insulation score of every bin i: the mean of the square block of contacts between the `w` bins ending at i and the `w` bins starting at i + 1, that is M[i−w+1 : i+1, i+1 : i+w+1]. "
           "Where the block does not fit inside the matrix, return NaN.", "Low values mean few contacts cross the point: a domain boundary.",
        cases(lambda *a: insulation_score(*a), lambda: [(simulate_map(0, 40)[0], 5), (simulate_map(4, 40)[0], 3), (np.ones((6, 6)), 2)],
              same=lambda x, y: np.allclose(np.asarray(x, float), y, equal_nan=True), label=lambda a: f"{len(a[0])} bins, w = {a[1]}"))
def insulation_score(M, w):
    n = len(M); return np.array([M[i - w + 1:i + 1, i + 1:i + w + 1].mean() if i - w + 1 >= 0 and i + w < n else np.nan for i in range(n)])
