"""P27: linking accessible chromatin to genes across sixteen blood cell types, with a null that respects how related the cell types are."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P27", "Linking regulatory elements to genes",
            "Chromatin accessibility in 451,283 peaks and the expression of every gene, measured in the same sixteen sorted blood cell populations. Normalise, find each peak's nearest gene, "
            "correlate accessibility with expression, and judge the correlations against random pairs instead of a textbook formula.", "27_linking_peaks_to_genes")


def load_blood():
    """Matched ATAC-seq and RNA-seq of sixteen human blood cell populations (Corces et al. 2016). Returns a dictionary: `types`; `atac` (peaks × types, log2 counts per million + 1);
    `peaks` (one row per peak: `chr`, `mid`, `nearest` gene, `distance` to its transcription start site in base pairs, `gene_row` = row of that gene in `rna`, or −1);
    `rna` (genes × types, log2 CPM + 1); `genes`; `tss` (chr, pos, gene)."""
    cache = data.DATA_DIR / "regulation" / "blood.npz"
    if not cache.exists():
        A = pd.read_csv(data.fetch("heme_atac_counts"), sep="\t"); B = pd.read_csv(data.fetch("heme_atac_peaks"), sep="\t", header=None, names=["chr", "start", "end"])
        R = pd.read_csv(data.fetch("heme_rna_counts"), sep="\t").groupby("Genes").sum(); T = pd.read_csv(data.fetch("heme_tss"), sep="\t", header=None, names=["chr", "pos", "end", "tx", "gene", "strand"]).drop_duplicates(["chr", "pos", "gene"])
        types = [c for c in R.columns if c in A.columns]; mid = ((B.start + B.end) // 2).to_numpy(); nearest = np.full(len(B), "", dtype=object); distance = np.full(len(B), -1)
        for c, g in T.groupby("chr"):
            m = (B.chr == c).to_numpy()
            if m.any(): g = g.sort_values("pos"); i, d = nearest_tss(mid[m], g.pos.to_numpy()); nearest[m] = g.gene.to_numpy()[i]; distance[m] = d
        at = {g: i for i, g in enumerate(R.index)}
        np.savez_compressed(cache, types=np.array(types), atac=log_cpm(A[types].to_numpy()).astype(np.float32), chr=B.chr.to_numpy().astype(str), mid=mid, nearest=nearest.astype(str), distance=distance,
                            gene_row=np.array([at.get(g, -1) for g in nearest]), rna=log_cpm(R[types].to_numpy()).astype(np.float32), genes=R.index.to_numpy().astype(str), tss_chr=T.chr.to_numpy().astype(str), tss_pos=T.pos.to_numpy(), tss_gene=T.gene.to_numpy().astype(str))
    z = np.load(cache)
    return dict(types=z["types"], atac=z["atac"], peaks=pd.DataFrame(dict(chr=z["chr"], mid=z["mid"], nearest=z["nearest"], distance=z["distance"], gene_row=z["gene_row"])), rna=z["rna"], genes=z["genes"],
                tss=pd.DataFrame(dict(chr=z["tss_chr"], pos=z["tss_pos"], gene=z["tss_gene"])))


def _table(seed, rows=50, cols=5): r = np.random.default_rng(seed); return r.poisson(r.gamma(1, 20, (rows, 1)) * r.uniform(0.5, 3, cols))


@P.task(2, "`counts` is features × samples. Return log2(counts per million + 1), where each sample (column) is scaled by its own total.",
        "counts / counts.sum(0) * 1e6, then np.log2(… + 1).", cases(lambda c: log_cpm(c), lambda: [(_table(0),), (_table(1, 8, 3),), (np.array([[1, 10], [3, 30]]),)], label=lambda a: f"{a[0].shape[0]} features × {a[0].shape[1]} samples"))
def log_cpm(counts):
    counts = np.asarray(counts, float); return np.log2(counts / counts.sum(0) * 1e6 + 1)


def _positions(seed, n=200, m=30): r = np.random.default_rng(seed); return r.integers(0, 100000, n), np.sort(r.choice(100000, m, replace=False))


@P.task(4, "`peaks` holds positions on one chromosome and `starts` the **sorted** positions of transcription start sites on it. Return (index, distance): for every peak the index in `starts` of the nearest start site and the absolute distance to it. On a tie take the one on the left.",
        "np.searchsorted(starts, peaks) gives the first start site at or right of each peak. Clip it to 1…len−1, compare with its left neighbour.",
        cases(lambda p, s: nearest_tss(p, s), lambda: [_positions(0), _positions(1, 50, 2), (np.array([5, 10, 15, 100]), np.array([0, 10, 20])), (np.array([7]), np.array([3, 50]))], label=lambda a: f"{len(a[0])} peaks, {len(a[1])} start sites"))
def nearest_tss(peaks, starts):
    peaks, starts = np.asarray(peaks), np.asarray(starts); i = np.clip(np.searchsorted(starts, peaks), 1, len(starts) - 1); left, right = peaks - starts[i - 1], starts[i] - peaks
    take_left = np.abs(left) <= np.abs(right); return np.where(take_left, i - 1, i), np.where(take_left, np.abs(left), np.abs(right))


def _pairs(seed, n=40, k=16): r = np.random.default_rng(seed); X = r.normal(0, 1, (n, k)); return X, 0.6 * X + r.normal(0, 1, (n, k))


@P.task(3, "`X` and `Y` have the same shape (pairs × samples). Return the Pearson correlation of each row of X with the same row of Y, without a Python loop. A row with no variation gives 0.",
        "Centre both along axis 1; (Xc*Yc).sum(1) / sqrt((Xc**2).sum(1) * (Yc**2).sum(1)), guarding a zero denominator.",
        cases(lambda X, Y: row_correlation(X, Y), lambda: [_pairs(0), _pairs(1, 5, 4), (np.array([[1.0, 2, 3], [1, 1, 1]]), np.array([[2.0, 4, 7], [3, 2, 1]]))], label=lambda a: f"{a[0].shape[0]} pairs"))
def row_correlation(X, Y):
    X = X - X.mean(1, keepdims=True); Y = Y - Y.mean(1, keepdims=True); den = np.sqrt((X ** 2).sum(1) * (Y ** 2).sum(1))
    return np.where(den > 0, (X * Y).sum(1) / np.where(den > 0, den, 1), 0.0)


@P.task(3, "An empirical p-value. `observed` holds test statistics and `null` the same statistic for pairs known to be unrelated. For each observed value return (1 + number of null values at least as large) / (1 + number of null values).",
        "Sort the null once; np.searchsorted(sorted_null, observed, side='left') counts the null values below each observed one.",
        cases(lambda o, n: empirical_p(o, n), lambda: [(np.random.default_rng(0).normal(0.5, 1, 30), np.random.default_rng(1).normal(0, 1, 500)), (np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.0, 1.5])), (np.array([9.0]), np.arange(5.0))], label=lambda a: f"{len(a[0])} observed, {len(a[1])} null"))
def empirical_p(observed, null):
    null = np.sort(np.asarray(null, float)); return (1 + len(null) - np.searchsorted(null, np.asarray(observed, float), side="left")) / (1 + len(null))


@P.task(3, "The share of false links at a threshold. Return (share of `null` values ≥ threshold) / (share of `observed` values ≥ threshold), capped at 1; return 1 if no observed value passes.",
        "Two means of boolean arrays and a guard.", cases(lambda o, n, t: false_share(o, n, t), lambda: [(np.random.default_rng(0).normal(0.5, 1, 300), np.random.default_rng(1).normal(0, 1, 500), 1.0), (np.array([0.1, 0.9]), np.array([0.2, 0.95, 0.99]), 0.8), (np.array([0.1]), np.array([0.5]), 0.3), (np.array([0.5, 0.6, 0.7, 0.8]), np.array([0.0, 0.1, 0.2, 0.75]), 0.7)], label=lambda a: f"threshold {a[2]}"))
def false_share(observed, null, threshold):
    seen = (np.asarray(observed) >= threshold).mean()
    return float(min(1.0, (np.asarray(null) >= threshold).mean() / seen)) if seen > 0 else 1.0
