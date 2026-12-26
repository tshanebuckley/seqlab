"""A08: clustering."""
import numpy as np

from .core import cases, project

P = project("A08", "Cluster real cells three ways",
            "Pick well-spread starting centres, run Lloyd's k-means, and compute the soft assignments of the expectation step, on 2,638 blood cells described by their first 10 principal components.", "A08_clustering")


def cells(n=None, components=10):
    """Principal components of the PBMC 3k cells (rows: cells)."""
    from .p29 import embed, load_pbmc
    X = embed(load_pbmc()[0], components); return X if n is None else X[:n]


def _blobs(seed, n=300, d=2, k=4): r = np.random.default_rng(seed); return r.normal(0, 1, (n, d)) + r.normal(0, 6, (k, d))[r.integers(0, k, n)]


def _first_cases(): return [(np.array([[0.0, 0], [5, 5], [0, 5], [1, 2], [2, 3]]), 3), (_blobs(1), 4), (cells(), 8)]


@P.task(3, "`X` holds one point per row. Choose k centres: start with row 0, then repeatedly add the point whose distance to its nearest chosen centre is largest. Return the list of the k row numbers in the order chosen.",
        "Keep one array: each point's distance to its nearest centre so far. After adding a centre, update it with a minimum.", cases(lambda *a: farthest_first(*a), _first_cases, same=lambda a, b: list(a) == list(b), label=lambda a: f"{a[0].shape[0]} points in {a[0].shape[1]} dimensions, k = {a[1]}"))
def farthest_first(X, k):
    chosen = [0]; nearest = np.linalg.norm(X - X[0], axis=1)
    while len(chosen) < k:
        chosen.append(int(nearest.argmax())); nearest = np.minimum(nearest, np.linalg.norm(X - X[chosen[-1]], axis=1))
    return chosen


def _lloyd_cases():
    out = [(np.array([[1.3, 1.1], [1.3, 0.2], [0.6, 2.8], [3.0, 3.2], [1.2, 0.7], [1.4, 1.6], [1.2, 1.0], [1.2, 1.1], [0.6, 1.5], [1.8, 2.6], [1.2, 1.3], [1.2, 1.0], [0.0, 1.9]]), np.array([[1.3, 1.1], [1.3, 0.2]]))]
    X = _blobs(2); out.append((X, X[farthest_first(X, 4)])); X = cells(); out.append((X, X[farthest_first(X, 8)])); return out


@P.task(5, "Run Lloyd's algorithm from the given starting `centres` until no point changes its cluster: assign every point to its nearest centre, then move every centre to the mean of its points. "
           "Return (centres, labels): the final k × d array of centres and the cluster number of every point.",
        "Squared distances of all points to all centres in one array, argmin along the centres. No cluster becomes empty in the graded cases.",
        cases(lambda *a: lloyd(*a), _lloyd_cases, same=lambda a, b: np.allclose(a[0], b[0], atol=1e-6) and list(a[1]) == list(b[1]), label=lambda a: f"{a[0].shape[0]} points, k = {len(a[1])}"))
def lloyd(X, centres):
    centres = np.array(centres, float); labels = None
    while True:
        new = ((X[:, None, :] - centres[None]) ** 2).sum(2).argmin(1)
        if labels is not None and (new == labels).all(): return centres, labels
        labels = new; centres = np.array([X[labels == c].mean(0) for c in range(len(centres))])


def _soft_cases():
    X = cells(500); c = X[farthest_first(X, 5)]; B = _blobs(3); return [(np.array([[0.0, 0], [1, 0], [10, 0]]), np.array([[0.0, 0], [10, 0]]), 1.0), (B, B[:4], 0.5), (X, c, 0.1), (X, c, 50.0), (X * 30, c * 30, 50.0)]


@P.task(5, "Return the n × k matrix of soft assignments: entry (i, j) is exp(−beta · distance(point i, centre j)) divided by the sum of that quantity over all centres, so that every row sums to 1. "
           "The last cases have distances and beta large enough for exp() to return 0 for every centre.",
        "Work with logarithms: subtract each row's largest value of −beta · distance before exponentiating. The row maximum then becomes exp(0) = 1 and nothing divides by zero.",
        cases(lambda *a: soft_assignments(*a), _soft_cases, same=lambda a, b: np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1e-8), label=lambda a: f"{a[0].shape[0]} points, k = {len(a[1])}, beta = {a[2]}"))
def soft_assignments(X, centres, beta):
    logit = -beta * np.sqrt(((X[:, None, :] - centres[None]) ** 2).sum(2)); weight = np.exp(logit - logit.max(1, keepdims=True))
    return weight / weight.sum(1, keepdims=True)
