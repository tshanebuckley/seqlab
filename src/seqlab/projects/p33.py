"""P33: RNA and protein in the same cells, and two runs that must be made comparable."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .. import data
from .core import cases, project, threshold

P = project("P33", "Proteins on the cell surface, and two batches",
            "CITE-seq counts antibody tags next to RNA in every cell. Normalise the tags, then use the proteins as labels that do not depend on RNA to judge how well two sequencing runs "
            "have been merged: measure the mixing of the runs and the purity of the cell types, find mutual nearest neighbours, and correct one run onto the other.", "33_cite_seq_integration")

MARKERS = ["CD3E", "CD4", "CD8A", "CD19", "MS4A1", "CD14", "FCGR3A", "NCAM1", "LYZ", "NKG7", "IL7R", "CCR7"]
RNA_OF = {"CD3": "CD3E", "CD4": "CD4", "CD8a": "CD8A", "CD14": "CD14", "CD16": "FCGR3A", "CD19": "CD19", "CD56": "NCAM1", "CD127": "IL7R", "CD25": "IL2RA", "PD-1": "PDCD1", "TIGIT": "TIGIT"}


def load_cite(n_genes=2000):
    """Two 10x runs of blood cells with antibody tags (5k and 10k cells). Returns a dictionary: `rna` (cells × genes counts, the most variable shared genes plus marker genes),
    `genes`, `protein` (cells × 14 counts, the antibodies both runs used), `proteins`, `batch` (0 or 1) and `total` (RNA counts per cell, all genes). Built once and kept next to the downloads."""
    cache = data.DATA_DIR / "cite" / f"combined_{n_genes}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    import warnings
    import anndata as ad
    warnings.simplefilter("ignore"); runs = [ad.read_h5ad(data.fetch(n)) for n in ("cite_pbmc5k", "cite_pbmc10k")]
    names = [[p.replace("_TotalSeqB", "") for p in r.uns["protein_names"]] for r in runs]; proteins = [p for p in names[1] if p in names[0]]
    genes = np.array(sorted(set(runs[0].var_names) & set(runs[1].var_names))); X = [np.asarray(r[:, genes].X, dtype=np.float32) for r in runs]; total = np.concatenate([np.asarray(r.X).sum(1) for r in runs])
    logs = [np.log1p(x / x.sum(1, keepdims=True) * 1e4) for x in X]; variance = np.mean([l.var(0) / (l.mean(0) + 0.1) for l in logs], axis=0)
    keep = np.zeros(len(genes), bool); keep[np.argsort(-variance)[:n_genes]] = True; keep |= np.isin(genes, MARKERS + list(RNA_OF.values()))
    out = dict(rna=np.vstack([x[:, keep] for x in X]).astype(np.int32), genes=genes[keep].astype(str), proteins=np.array(proteins),
               protein=np.vstack([np.asarray(r.obsm["protein_expression"])[:, [n.index(p) for p in proteins]] for r, n in zip(runs, names)]).astype(np.int32),
               batch=np.repeat([0, 1], [len(x) for x in X]), total=total.astype(np.float32))
    np.savez_compressed(cache, **out); return out


def otsu(values, bins=100):
    """The threshold that best splits values into a low and a high group (largest variance between the groups)."""
    h, edges = np.histogram(values, bins); mid = (edges[:-1] + edges[1:]) / 2; w = np.cumsum(h) / h.sum(); m = np.cumsum(h * mid) / h.sum()
    with np.errstate(divide="ignore", invalid="ignore"): between = (m[-1] * w - m) ** 2 / (w * (1 - w))
    return float(mid[np.nanargmax(between[:-1])])


def gate(clr_values, proteins, batch):
    """Cell types from surface proteins, as in flow cytometry: each protein is called present above a threshold found separately in each run. Returns one label per cell."""
    on = {}
    for j, p in enumerate(proteins):
        on[p] = np.zeros(len(clr_values), bool)
        for b in np.unique(batch): on[p][batch == b] = clr_values[batch == b, j] > otsu(clr_values[batch == b, j])
    label = np.full(len(clr_values), "other", dtype=object); t = on["CD3"]
    label[t & on["CD4"] & ~on["CD8a"]] = "CD4 T"; label[t & on["CD8a"] & ~on["CD4"]] = "CD8 T"; label[~t & on["CD19"] & ~on["CD14"]] = "B"
    label[~t & on["CD14"] & ~on["CD19"]] = "CD14 monocyte"; label[~t & ~on["CD19"] & ~on["CD14"] & (on["CD56"] | on["CD16"])] = "NK or CD16 monocyte"
    return label.astype(str)


def embed(rna, components=20, batch=None):
    """Normalise, log, scale every gene, and project on the first principal components. With `batch`, every gene is centred and scaled within each run first (the simplest batch correction)."""
    L = np.log1p(rna / rna.sum(1, keepdims=True) * 1e4)
    if batch is None: Z = (L - L.mean(0)) / (L.std(0) + 1e-9)
    else:
        Z = np.empty_like(L)
        for b in np.unique(batch): Z[batch == b] = (L[batch == b] - L[batch == b].mean(0)) / (L[batch == b].std(0) + 1e-9)
    u, s, vt = np.linalg.svd(Z, full_matrices=False); return u[:, :components] * s[:components]


def _counts(seed, n=40, m=6): return np.random.default_rng(seed).poisson(np.random.default_rng(seed).uniform(0.5, 300, m), (n, m))


@P.task(3, "Centred log-ratio: for a cells × proteins array of counts, take log(count + 1) and subtract, in every cell, the mean of that cell's values over the proteins. Return the array.",
        "np.log1p, then subtract the row means (keepdims=True).", cases(lambda c: clr(c), lambda: [(_counts(0),), (np.array([[0, 0, 0]]),), (load_cite()["protein"][:500],)], label=lambda a: f"{a[0].shape[0]} cells, {a[0].shape[1]} proteins"))
def clr(counts):
    L = np.log1p(counts); return L - L.mean(1, keepdims=True)


def _points(seed, n=300, shift=0.0):
    r = np.random.default_rng(seed); kind = r.integers(0, 3, n); E = r.normal(0, 1, (n, 5)) + 5 * np.eye(3, 5)[kind]; batch = r.integers(0, 2, n); E[batch == 1] += shift; return E, batch, kind


def _mixing_cases():
    d = load_cite(); E = embed(d["rna"][::4]); out = [(*_points(0)[:2], 10), (*_points(1, shift=3.0)[:2], 10), (*_points(2, 80, 100.0)[:2], 5), (E, d["batch"][::4], 30)]; return out


@P.task(5, "How well are two runs mixed? For every cell find its `k` nearest neighbours in the embedding `E` (not counting itself) and the share of them that come from the other run. "
           "Divide by the share you would expect if the runs were perfectly mixed: (number of cells of the other run) / (number of cells − 1). Return the mean over all cells: 1 is perfect mixing, 0 is complete separation.",
        "sklearn.neighbors.NearestNeighbors with k + 1 neighbours; drop the first column (the cell itself).", cases(lambda *a: mixing(*a), _mixing_cases, label=lambda a: f"{len(a[0])} cells, k = {a[2]}"))
def mixing(E, batch, k=30):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[1][:, 1:]; other = (batch[idx] != batch[:, None]).mean(1)
    expected = np.array([(batch != b).sum() for b in batch]) / (len(batch) - 1); return float((other / expected).mean())


def _purity_cases():
    out = []
    for seed, shift in ((0, 0.0), (1, 3.0)): E, batch, kind = _points(seed, shift=shift); lab = np.array(["a", "b", "other"])[kind]; out.append((E, lab, 10))
    d = load_cite(); out.append((embed(d["rna"][::4]), gate(clr(d["protein"]), d["proteins"], d["batch"])[::4], 30)); return out


@P.task(4, "Are the cell types still apart? `labels` holds a cell type per cell, or 'other' for cells without one. For every cell that has a type, compute the share of its `k` nearest neighbours (among all cells, not counting itself) that have the same type. Return the mean.",
        "The same neighbour search; average only over the rows whose label is not 'other'.", cases(lambda *a: purity(*a), _purity_cases, label=lambda a: f"{len(a[0])} cells, k = {a[2]}"))
def purity(E, labels, k=30):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[1][:, 1:]; known = labels != "other"
    return float((labels[idx[known]] == labels[known, None]).mean())


def _pair_cases():
    r = np.random.default_rng(0); A = r.normal(0, 1, (60, 3)); B = r.normal(0.5, 1, (80, 3)); d = load_cite(); E = embed(d["rna"][::8]); b = d["batch"][::8]
    return [(np.array([[0.0], [1.0], [10.0]]), np.array([[0.2], [9.0], [20.0]]), 1), (A, B, 3), (A, B, 10), (E[b == 0], E[b == 1], 20)]


@P.task(5, "Mutual nearest neighbours: return the list of pairs (i, j), sorted, such that row j of `B` is among the `k` nearest rows of B to row i of `A`, and row i of A is among the k nearest rows of A to row j of B.",
        "Two neighbour searches, one in each direction; keep the pairs found in both. A set of tuples makes the intersection one line.",
        cases(lambda *a: mutual_neighbours(*a), _pair_cases, same=lambda a, b: sorted(map(tuple, a)) == sorted(map(tuple, b)), label=lambda a: f"{len(a[0])} and {len(a[1])} cells, k = {a[2]}"))
def mutual_neighbours(A, B, k=20):
    a_to_b = NearestNeighbors(n_neighbors=min(k, len(B))).fit(B).kneighbors(A)[1]; b_to_a = NearestNeighbors(n_neighbors=min(k, len(A))).fit(A).kneighbors(B)[1]
    forward = {(i, int(j)) for i, row in enumerate(a_to_b) for j in row}; return sorted((int(i), j) for j, row in enumerate(b_to_a) for i in row if (int(i), j) in forward)


def _correction_quality(fn):
    d = load_cite(); sub = slice(None, None, 3); E = embed(d["rna"][sub]); batch = d["batch"][sub]; labels = gate(clr(d["protein"]), d["proteins"], d["batch"])[sub]
    A, B = E[batch == 0], E[batch == 1]; new = np.asarray(fn(A.copy(), B.copy(), 20))
    if new.shape != B.shape: raise ValueError("Return the corrected copy of B, with the same shape.")
    merged = E.copy(); merged[batch == 1] = new; before, after = purity(E, labels), purity(merged, labels); gain = mixing(merged, batch) - mixing(E, batch)
    return gain if after >= before - 0.02 else 0.0


@P.task(7, "Correct run `B` onto run `A` (both are cells × components, in the same space). For every mutual-nearest-neighbour pair (i, j) the vector A[i] − B[j] says how B is displaced near cell j. "
           "Move every cell of B by a weighted average of these vectors, with weights exp(−d² / (2·sigma²)), d being the distance from the cell to B[j]; take sigma as the median distance from a cell of B to its `k`-th nearest neighbour in B. "
           "Return the corrected B. Graded on the two real runs: mixing must rise by at least 0.25 while the purity of the protein-defined cell types does not fall by more than 0.02.",
        "Only the cells of B that occur in a pair carry a vector; average the vectors of each such cell first. The weights form a (cells of B) × (paired cells) matrix: normalise its rows.",
        threshold(_correction_quality, 0.25, 0.12, text="mixing rose by {:.2f}"))
def mnn_correct(A, B, k=20):
    pairs = np.array(mutual_neighbours(A, B, k)); anchors = np.unique(pairs[:, 1])
    vectors = np.array([(A[pairs[pairs[:, 1] == j, 0]] - B[j]).mean(0) for j in anchors])
    sigma = np.median(NearestNeighbors(n_neighbors=k + 1).fit(B).kneighbors(B)[0][:, -1])
    d2 = ((B[:, None, :] - B[anchors][None]) ** 2).sum(2); w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma ** 2))
    return B + (w / w.sum(1, keepdims=True)) @ vectors
