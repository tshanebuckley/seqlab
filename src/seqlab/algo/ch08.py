"""Chapter 8: how did yeast become a wine maker? Clustering."""
import numpy as np

from .core import any_order, close, lines_of, problem


def points_text(ps): return "\n".join(" ".join(f"{x:.3f}" for x in p) for p in ps)


def _points(r, n, k, m):
    c = [[r.uniform(0, 20) for _ in range(m)] for _ in range(k)]; return [[round(x + r.gauss(0, 1.5), 1) for x in c[i % k]] for i in range(k * (3 + 2 * n))]


def _data(extra=""):
    def make(r, n):
        k, m = r.randint(2, 4), r.randint(2, 3); return f"{k} {m}\n{extra}" + "\n".join(" ".join(map(str, p)) for p in _points(r, n, k, m))
    return make


@problem("BA8A", "ii *F", points_text, _data(), "Farthest-first traversal: start with the first point, then `k` - 1 times add the point farthest from all chosen centres.",
         "Keep, for each point, its distance to the nearest centre so far.", "O(n k m)")
def farthest_first(k, m, data):
    X = np.array(data); centers = [X[0]]; d = ((X - X[0]) ** 2).sum(1)
    for _ in range(k - 1): c = X[d.argmax()]; centers.append(c); d = np.minimum(d, ((X - c) ** 2).sum(1))
    return np.array(centers)


def _read_distortion(t): l = lines_of(t); k, m = map(int, l[0].split()); f = [[float(x) for x in r.split()] for r in l[1:] if r.strip("-")]; return f[:k], f[k:]


@problem("BA8B", _read_distortion, lambda x: f"{x:.3f}", lambda r, n: (lambda p: f"2 2\n{points_text(p[:2])}\n--------\n{points_text(p[2:])}")(_points(r, n, 2, 2)), "Return the mean squared distance of the points to their nearest centre.", "This is the quantity that k-means lowers.", "O(n k m)")
def distortion(centers, data):
    X, C = np.array(data), np.array(centers)
    return float(((X[:, None] - C) ** 2).sum(2).min(1).mean())


@problem("BA8C", "ii *F", points_text, _data(), "Lloyd's algorithm for k-means, with the first `k` points as starting centres. Return the final centres.",
         "Assign points to centres, move centres to means, repeat until nothing moves. Each half-step can only lower the distortion.", "O(steps · n k m)")
def lloyd(k, m, data):
    X = np.array(data); C = X[:k].copy()
    while True:
        near = ((X[:, None] - C) ** 2).sum(2).argmin(1)
        new = np.array([X[near == j].mean(0) if (near == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C, atol=1e-10): return new
        C = new


@problem("BA8D", "ii f *F", points_text, _data("2.7\n"), "Soft k-means with stiffness `beta`: 100 steps from the first `k` points. Return the centres.",
         "Responsibility of centre j for point i is proportional to exp(-beta · distance), the distance not squared. Subtract the largest exponent first to avoid 0/0.", "O(steps · n k m)", lambda a, b: close(a, b, 5e-3))
def soft_kmeans(k, m, beta, data):
    X = np.array(data); C = X[:k].copy()
    for _ in range(100):
        e = -beta * np.sqrt(((X[:, None] - C) ** 2).sum(2)); R = np.exp(e - e.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)      # who belongs to whom
        C = R.T @ X / R.sum(0)[:, None]                                                                                       # weighted means
    return C


def _matrix(r, n):
    P = np.array(_points(r, n, 3, 2)); D = np.sqrt(((P[:, None] - P) ** 2).sum(2)); return f"{len(P)}\n" + "\n".join(" ".join(f"{x:.2f}" for x in row) for row in D)


@problem("BA8E", "i *F", lambda cs: "\n".join(" ".join(map(str, c)) for c in cs), _matrix, "Hierarchical clustering with average distance. Return the new cluster made at each of the n - 1 steps, as lists of points numbered from 1.",
         "Same merging as UPGMA (BA7D), without heights.", "O(n³)", lambda a, b: len(a) == len(b) and all(any_order(x, y) for x, y in zip(a, b)))
def hierarchical_clustering(n, D):
    D = np.array(D, float); np.fill_diagonal(D, np.inf); clusters, out = {i: [i + 1] for i in range(n)}, []
    for _ in range(n - 1):
        i, j = sorted(np.unravel_index(D.argmin(), D.shape)); a, b = len(clusters[i]), len(clusters[j])
        D[i] = D[:, i] = (a * D[i] + b * D[j]) / (a + b); D[i, i] = np.inf; D[j] = D[:, j] = np.inf                       # i holds the merged cluster
        clusters[i] = clusters[i] + clusters.pop(j); out.append(clusters[i])
    return out
