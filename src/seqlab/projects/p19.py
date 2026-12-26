"""P19: single-cell basics on real blood cells."""
import numpy as np

from .core import cases, project
from .p29 import embed, load_pbmc

P = project("P19", "Single cells: normalise, aggregate, cluster",
            "Normalise single-cell counts, add cells up into pseudobulk samples, measure spatial autocorrelation, and cluster 2,638 real blood cells well enough to agree with the published cell types.", "19_single_cell_spatial")


def _small(seed=0, cells=30, genes=12):
    return np.random.default_rng(seed).poisson(1.5, (cells, genes)).astype(float) + np.eye(cells, genes)


@P.task(2, "`counts` is cells × genes. Scale every cell to a total of `target` and return log(1 + x).", "Divide each row by its sum, multiply by target, np.log1p.",
        cases(lambda *a: log_normalise(*a), lambda: [(_small(0), 1e4), (_small(1, 8, 5), 1e6)], label=lambda a: f"{a[0].shape[0]} cells × {a[0].shape[1]} genes"))
def log_normalise(counts, target=1e4):
    return np.log1p(counts / counts.sum(1, keepdims=True) * target)


def _pb_cases():
    r = np.random.default_rng(0); out = []
    for cells in (40, 15): out.append((_small(cells, cells, 6), r.choice(["d1", "d2", "d3"], cells), r.choice(["T", "B"], cells)))
    return out


@P.task(3, "Add up raw counts over the cells of each (sample, cell type) pair. Return (sums, keys): `sums` has one row per pair that occurs and `keys` lists the (sample, cell type) pairs in sorted order, matching the rows.",
        "Sum counts, never normalised values: the sums are what count-based tests such as DESeq2 expect. sorted(set(zip(sample, cell_type))) gives the keys.",
        cases(lambda *a: pseudobulk(*a), _pb_cases, same=lambda x, y: [tuple(k) for k in x[1]] == [tuple(k) for k in y[1]] and np.allclose(np.asarray(x[0], float), y[0]), label=lambda a: f"{len(a[1])} cells"))
def pseudobulk(counts, sample, cell_type):
    keys = sorted(set(zip(sample, cell_type)))
    return np.array([counts[(np.asarray(sample) == s) & (np.asarray(cell_type) == c)].sum(0) for s, c in keys]), keys


def _moran_cases():
    r = np.random.default_rng(0); xy = r.random((60, 2)); d = np.linalg.norm(xy[:, None] - xy[None], axis=2); W = ((d < 0.2) & (d > 0)).astype(float)
    return [(xy[:, 0], W), (r.normal(size=60), W), (np.sin(6 * xy[:, 0]) + xy[:, 1], W)]


@P.task(4, "Return Moran's I of `values` at n spots with spatial weights `W` (n × n, zero on the diagonal): I = (n / ΣW) · Σᵢⱼ Wᵢⱼ zᵢ zⱼ / Σᵢ zᵢ², with z the values minus their mean.",
        "z @ W @ z is the double sum.", cases(lambda *a: morans_i(*a), _moran_cases, label=lambda a: f"{len(a[0])} spots"))
def morans_i(values, W):
    z = values - values.mean(); return float(len(z) / W.sum() * (z @ W @ z) / (z @ z))


def _clusters(fn):
    from sklearn.metrics import adjusted_rand_score
    counts, genes, label = load_pbmc(); got = np.asarray(fn(counts.copy(), 8))
    if got.shape != (len(counts),): return 0.0, f"Expected one cluster label per cell ({len(counts)}), got shape {got.shape}."
    ari = adjusted_rand_score(label, got)
    return (1.0 if ari >= 0.45 else 0.5 if ari >= 0.3 else 0.0), f"Adjusted Rand index against the published cell types: {ari:.2f}, with {len(set(got.tolist()))} clusters (full marks from 0.45, half from 0.3; 0 is chance, 1 is identical)."


@P.task(6, "Cluster the cells of a count matrix (cells × genes) into about `k` groups and return one label per cell. Any method is allowed. The grader compares with the published cell types of 2,638 blood cells.",
        "Normalise, take logs, keep the most variable genes, reduce to about 20 principal components (seqlab.projects.p29.embed does these four steps), then cluster the components, "
        "for example with sklearn.cluster.KMeans or with a nearest-neighbour graph and Leiden as in notebook 19.", _clusters)
def cluster_cells(counts, k):
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=10, random_state=0).fit_predict(embed(counts, 20, 1000))
