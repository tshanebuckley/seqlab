"""P45: co-expression networks: correlation, hidden factors, known complexes as a yardstick, soft thresholds, topological overlap and modules."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P45", "Building a co-expression network",
            "The expression of thousands of genes in 445 cell lines. Correlate genes, remove broad components of variation, score how well correlations recover protein complexes, "
            "and build the pieces of a weighted network: adjacency, connectivity, topological overlap and a module's summary profile.", "45_coexpression_networks")

FAMILIES = {"Cytosolic ribosome": r"^RP[LS]\d+[AXYL]?\d*$", "Mitochondrial ribosome": r"^MRP[LS]\d+$", "Proteasome": r"^PSM[ABCD]\d+$", "Respiratory complex I": r"^NDUF[ABCSV]\d+$", "MHC class II": r"^HLA-D",
            "Histones": r"^HIST\dH", "MCM helicase": r"^MCM[2-7]$", "Interferon response": r"^(IFI\d+|IFIT\d+|ISG\d+|MX[12]|OAS[123L]+)$"}


def load_lcl(background=0.15, seed=0):
    """Gene expression in 445 lymphoblastoid cell lines (GEUVADIS; each gene already transformed to a normal distribution). To keep the notebook fast, returns the genes of eight well-known complexes and pathways
    plus a random `background` share of the other named genes. A dictionary: `X` (genes × samples), `symbols`, `family` (complex name, or "" for background genes), `samples`."""
    d = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); names = pd.read_csv(data.fetch("gene_symbols"), sep="\t", header=None, names=["id", "symbol"]).drop_duplicates("id").set_index("id").symbol
    symbol = d["gene_id"].str.split(".").str[0].map(names); family = np.full(len(d), "", dtype=object)
    for name, pattern in FAMILIES.items(): family[symbol.fillna("").str.match(pattern).to_numpy()] = name
    keep = symbol.notna().to_numpy() & ~symbol.duplicated().to_numpy() & ((family != "") | (np.random.default_rng(seed).random(len(d)) < background))
    return dict(X=d.iloc[:, 4:].to_numpy()[keep], symbols=symbol.to_numpy()[keep].astype(str), family=family[keep].astype(str), samples=np.array(d.columns[4:]))


def modules(R, n_modules=20):
    """Cut the genes into modules by average-linkage clustering on 1 − R. Returns one integer label per gene (1 … n_modules)."""
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform
    D = 1 - np.asarray(R, float); D = (D + D.T) / 2; np.fill_diagonal(D, 0)
    return hierarchy.fcluster(hierarchy.linkage(squareform(np.clip(D, 0, None), checks=False), "average"), n_modules, "maxclust")


def _matrix(seed, genes=30, samples=40, factors=2):
    r = np.random.default_rng(seed); return r.normal(0, 1, (genes, factors)) @ r.normal(0, 1, (factors, samples)) * 1.5 + r.normal(0, 1, (genes, samples))


@P.task(3, "`X` is genes × samples. Return the genes × genes matrix of Pearson correlations between rows, without a Python loop.",
        "Centre each row, divide by its length (root of the sum of squares), then Z @ Z.T.", cases(lambda X: correlation_matrix(X), lambda: [(_matrix(0),), (_matrix(1, 5, 8),), (np.array([[1.0, 2, 3, 4], [2, 4, 6, 9], [4, 3, 2, 1]]),)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def correlation_matrix(X):
    Z = np.asarray(X, float); Z = Z - Z.mean(1, keepdims=True); Z = Z / np.sqrt((Z ** 2).sum(1, keepdims=True))
    return Z @ Z.T


@P.task(4, "Remove broad components. Centre every gene (row) of `X`, compute the singular value decomposition, and subtract the part of the centred matrix explained by the first `k` components. Return the residual matrix (rows still centred). With k = 0 return the centred matrix.",
        "U, s, Vt = np.linalg.svd(Xc, full_matrices=False); Xc − (U[:, :k] * s[:k]) @ Vt[:k].", cases(lambda X, k: remove_components(X, k), lambda: [(_matrix(0), 2), (_matrix(1), 0), (_matrix(2, 12, 9, 3), 5)], label=lambda a: f"{a[0].shape[0]} genes, k = {a[1]}"))
def remove_components(X, k):
    Xc = np.asarray(X, float); Xc = Xc - Xc.mean(1, keepdims=True)
    if k == 0: return Xc
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc - (U[:, :k] * s[:k]) @ Vt[:k]


def _scores(seed, n=300): r = np.random.default_rng(seed); truth = r.random(n) < 0.2; return np.round(r.normal(truth * 1.0, 1), 1), truth


@P.task(3, "The area under the ROC curve: the probability that a randomly chosen positive has a higher score than a randomly chosen negative, counting ties as one half. `positive` is a boolean array. Use ranks, not a double loop.",
        "With scipy.stats.rankdata(scores) (average ranks): (sum of the positives' ranks − n₊(n₊+1)/2) / (n₊ · n₋).", cases(lambda s, t: auroc(s, t), lambda: [_scores(0), _scores(1, 2000), (np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])), (np.array([1.0, 1, 1, 1]), np.array([True, False, True, False]))], label=lambda a: f"{len(a[0])} scores"))
def auroc(scores, positive):
    from scipy.stats import rankdata
    positive = np.asarray(positive, bool); n1 = positive.sum(); n0 = len(positive) - n1
    return float((rankdata(scores)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@P.task(2, "Soft thresholding. From a correlation matrix `R` build the weighted adjacency |r|^beta with zeros on the diagonal, and return (adjacency, connectivity), where a gene's connectivity is the sum of its row.",
        "A = np.abs(R) ** beta; np.fill_diagonal(A, 0); A.sum(1).", cases(lambda R, b: soft_network(R, b), lambda: [(correlation_matrix(_matrix(0)), 6), (correlation_matrix(_matrix(1, 8)), 1), (np.array([[1.0, -0.5], [-0.5, 1.0]]), 2)], label=lambda a: f"{len(a[0])} genes, beta = {a[1]}"))
def soft_network(R, beta):
    A = np.abs(np.asarray(R, float)) ** beta; np.fill_diagonal(A, 0)
    return A, A.sum(1)


@P.task(4, "Topological overlap. Two genes overlap when they are connected to each other and to the same other genes. For an adjacency `A` (zero diagonal, connectivity k), return the matrix with entries "
           "(Σ_u a_iu·a_uj + a_ij) / (min(k_i, k_j) + 1 − a_ij) and ones on the diagonal.",
        "shared = A @ A; k = A.sum(1); (shared + A) / (np.minimum.outer(k, k) + 1 − A); then fill the diagonal with 1.", cases(lambda A: topological_overlap(A), lambda: [(soft_network(correlation_matrix(_matrix(0)), 4)[0],), (soft_network(correlation_matrix(_matrix(1, 6)), 1)[0],), (np.array([[0.0, 1, 1], [1, 0, 0], [1, 0, 0]]),)], label=lambda a: f"{len(a[0])} genes"))
def topological_overlap(A):
    A = np.asarray(A, float); k = A.sum(1); T = (A @ A + A) / (np.minimum.outer(k, k) + 1 - A); np.fill_diagonal(T, 1.0)
    return T


@P.task(3, "A module's eigengene. `X` holds the genes of one module (genes × samples). Standardise every gene (mean 0, standard deviation 1), take the first right singular vector (one value per sample), "
           "and flip its sign if needed so that it correlates positively with the mean of the standardised genes. Return it.",
        "Z = (X − mean) / std by row; Vt[0] from np.linalg.svd(Z, full_matrices=False); if np.corrcoef(v, Z.mean(0))[0, 1] < 0: v = −v.", cases(lambda X: eigengene(X), lambda: [(_matrix(0, 12, 40, 1),), (-_matrix(1, 6, 15, 1),), (_matrix(2, 3, 9, 1) * 100 + 5,)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def eigengene(X):
    X = np.asarray(X, float); Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True); v = np.linalg.svd(Z, full_matrices=False)[2][0]
    return -v if np.corrcoef(v, Z.mean(0))[0, 1] < 0 else v
