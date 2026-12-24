"""P27: pseudotime. Order 3,696 real cells of the developing mouse pancreas along their differentiation."""
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .. import data
from .core import cases, project
from .p20 import embed

P = project("P27", "Pseudotime",
            "Cells in a snapshot of a developing tissue are at different stages. Build a neighbour graph, measure how far each cell is from a starting cell along the graph, "
            "and check your ordering against the known stages of pancreas development.", "27_pseudotime")

STAGES = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Endocrine"]


def load_pancreas():
    """Counts (cells × genes), gene names, the coarse stage of each cell, the fine cell type, and the cell-cycle S score."""
    import warnings
    import anndata as ad
    warnings.simplefilter("ignore"); a = ad.read_h5ad(data.fetch("pancreas_velocity"))
    return np.asarray(a.X.toarray(), float), np.array(a.var_names), a.obs["clusters_coarse"].astype(str).to_numpy(), a.obs["clusters"].astype(str).to_numpy(), a.obs["S_score"].to_numpy()


def embedding(counts, components=30, genes=2000):
    """Log-normalised, variable genes, principal components (the same steps as in notebook 09), on genes seen in at least 10 cells."""
    return embed(counts[:, (counts > 0).sum(0) >= 10], components, genes)


def _points(seed=0, n=40): r = np.random.default_rng(seed); t = np.sort(r.random(n)); return np.c_[np.cos(3 * t), np.sin(3 * t)] + r.normal(0, 0.03, (n, 2))


@P.task(4, "Return the k-nearest-neighbour graph of the rows of `X` as a dense symmetric matrix: entry (i, j) is the Euclidean distance between i and j if j is among the k nearest neighbours of i or i among those of j, and 0 otherwise.",
        "Compute all pairwise distances, find each row's k smallest (not counting itself) with np.argsort, fill them in, then take the element-wise maximum of the matrix and its transpose.",
        cases(lambda *a: knn_graph(*a), lambda: [(_points(0), 5), (_points(1, 25), 3), (np.arange(6.0)[:, None], 1)], label=lambda a: f"{len(a[0])} points, k = {a[1]}"))
def knn_graph(X, k):
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)); G = np.zeros_like(d); nearest = np.argsort(d, axis=1)[:, 1:k + 1]
    rows = np.repeat(np.arange(len(X)), k); G[rows, nearest.ravel()] = d[rows, nearest.ravel()]
    return np.maximum(G, G.T)


@P.task(4, "Given a neighbour graph (symmetric, 0 where there is no edge, otherwise the edge length) and the index of a root cell, return each cell's shortest-path distance from the root along the graph. "
           "Cells that cannot be reached get infinity.",
        "scipy.sparse.csgraph.dijkstra(scipy.sparse.csr_matrix(G), indices=root). Walking along the graph follows the shape of the data; a straight line through expression space would cut corners.",
        cases(lambda *a: graph_distance(*a), lambda: [(knn_graph(_points(0), 5), 0), (knn_graph(_points(1, 25), 3), 24), (np.array([[0, 1, 0, 0], [1, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0.0]]), 0)],
              same=lambda x, y: np.allclose(np.asarray(x, float), y, equal_nan=True), label=lambda a: f"{len(a[0])} cells, root {a[1]}"))
def graph_distance(G, root):
    return csgraph.dijkstra(sparse.csr_matrix(G), indices=root)


def sparse_knn(E, k):
    """The same graph as knn_graph for many cells, as a sparse matrix (uses scikit-learn)."""
    from sklearn.neighbors import NearestNeighbors
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E); n = len(E)
    G = sparse.csr_matrix((dist[:, 1:].ravel(), (np.repeat(np.arange(n), k), idx[:, 1:].ravel())), shape=(n, n)); return G.maximum(G.T)


def default_root(E, stage):
    """The ductal cell furthest from the average endocrine cell: a simple, stated choice of where development starts."""
    d = np.linalg.norm(E - E[stage == "Endocrine"].mean(0), axis=1); d[stage != "Ductal"] = -1; return int(d.argmax())


def _pseudotime(fn):
    from scipy.stats import spearmanr
    counts, genes, stage, fine, s_score = load_pancreas(); E = embedding(counts); root = default_root(E, stage); t = np.asarray(fn(E.copy(), root), float)
    if t.shape != (len(E),) or not np.isfinite(t).all(): return 0.0, f"Expected one finite number per cell ({len(E)}), got shape {t.shape}" + ("" if t.shape != (len(E),) else " with missing or infinite values (is the graph connected?)") + "."
    rho = spearmanr(t, [STAGES.index(s) for s in stage]).statistic; medians = [float(np.median(t[stage == s])) for s in STAGES]; ordered = all(a < b for a, b in zip(medians[:4], medians[1:4])) and medians[4] > medians[2]
    return (1.0 if rho >= 0.8 and ordered else 0.5 if rho >= 0.65 else 0.0), (f"Rank correlation between your pseudotime and the five known stages: {rho:.2f} (full marks from 0.80, with the first four stage medians in order and the endocrine cells "
                                                                               f"after the Ngn3-high progenitors: " + ("they are" if ordered else "they are not") + "). The endocrine cells are four fates that branch, so they need not all come after the pre-endocrine cells.")


@P.task(6, "`E` holds the principal components of 3,696 pancreas cells (cells × 30) and `root` is the index of a starting cell. Return a pseudotime for every cell: a number that grows along differentiation.",
        "Build a neighbour graph with about 15 neighbours (seqlab.projects.p27.sparse_knn is fast enough for all cells) and return the shortest-path distance from the root. If some cells are unreachable, use more neighbours.", _pseudotime)
def pseudotime(E, root, k=15):
    return csgraph.dijkstra(sparse_knn(E, k), indices=root)


def _trend_cases():
    r = np.random.default_rng(0); t = r.random(500); return [(t, np.sin(3 * t) + r.normal(0, 0.1, 500), 10), (t, (t > 0.5).astype(float), 4), (np.arange(12.0), np.arange(12.0) ** 2, 3)]


@P.task(3, "Return the mean of `values` in `bins` groups of cells of equal size along pseudotime (the first group holds the earliest cells). If the cells do not divide evenly, the earlier groups get one more.",
        "Sort the cells by pseudotime, then np.array_split the sorted values into `bins` parts and take each part's mean.", cases(lambda *a: trend(*a), _trend_cases, label=lambda a: f"{len(a[0])} cells, {a[2]} bins"))
def trend(pseudotime_values, values, bins):
    return np.array([part.mean() for part in np.array_split(np.asarray(values)[np.argsort(pseudotime_values, kind="stable")], bins)])


def diffusion_pseudotime(E, root, k=20, components=10):
    """Diffusion pseudotime (Haghverdi and colleagues, 2016): a Gaussian kernel on the neighbour graph with a bandwidth per cell, the leading
    eigenvectors of its symmetric normalisation, each weighted by λ/(1 − λ) (the sum over random walks of all lengths), and the distance to the root in that space."""
    from scipy.sparse.linalg import eigsh
    from sklearn.neighbors import NearestNeighbors
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E); n = len(E); sigma = dist[:, -1]
    w = np.exp(-dist[:, 1:] ** 2 / (sigma[:, None] * sigma[idx[:, 1:]]))
    W = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), idx[:, 1:].ravel())), shape=(n, n)); W = W.maximum(W.T)
    deg = np.asarray(W.sum(1)).ravel(); S = sparse.diags(1 / np.sqrt(deg)) @ W @ sparse.diags(1 / np.sqrt(deg))
    val, vec = eigsh(S, k=components + 1, which="LA", v0=np.ones(n) / np.sqrt(n)); order = np.argsort(-val); val, vec = val[order], vec[:, order]
    M = (vec / np.sqrt(deg)[:, None])[:, 1:] * (val[1:] / (1 - val[1:]))
    return np.linalg.norm(M - M[root], axis=1)


def fate_probabilities(E, time, terminals, k=20):
    """Where does each cell end up? A random walk on the neighbour graph that may only step to a neighbour that is at least as late in pseudotime, until it reaches one of the terminal groups.
    `terminals` maps a fate name to the cells that define its end. Returns (names, cells × fates array): the probability that a walk from each cell is absorbed in each fate.
    Cells from which no terminal can be reached get equal probabilities."""
    from scipy.sparse.linalg import spsolve
    from sklearn.neighbors import NearestNeighbors
    n = len(E); idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[1][:, 1:]; names = list(terminals)
    absorbing = np.full(n, -1); rows, cols, vals = [], [], []
    for f, name in enumerate(names): absorbing[np.asarray(terminals[name])] = f
    for i in range(n):
        if absorbing[i] >= 0: continue
        forward = idx[i][time[idx[i]] >= time[i]]
        if len(forward) == 0: forward = idx[i][[np.argmax(time[idx[i]])]]                      # a dead end: step to the latest neighbour
        rows += [i] * len(forward); cols += list(forward); vals += [1 / len(forward)] * len(forward)
    T = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n)); free = np.flatnonzero(absorbing < 0)
    R = np.column_stack([np.asarray(T[free][:, np.flatnonzero(absorbing == f)].sum(1)).ravel() for f in range(len(names))])
    B = spsolve((sparse.identity(len(free)) * (1 + 1e-9) - T[free][:, free]).tocsc(), sparse.csc_matrix(R)); B = np.asarray(B.todense() if sparse.issparse(B) else B).reshape(len(free), len(names))
    out = np.zeros((n, len(names))); out[free] = B; out[absorbing >= 0, absorbing[absorbing >= 0]] = 1
    out = np.clip(out, 0, None); total = out.sum(1, keepdims=True); return names, np.where(total > 1e-9, out / np.maximum(total, 1e-12), 1 / len(names))
