"""P28: clean a single-cell dataset. Find doublets and remove ambient RNA in 2,638 real blood cells."""
import numpy as np

from .. import data
from .core import cases, close, project, threshold

P = project("P28", "Clean a single-cell dataset",
            "Before clustering, two artefacts have to go: droplets that caught two cells, and the thin soup of free RNA that every droplet contains. "
            "You will write a doublet detector and an ambient-RNA correction, and the grader will test them on real blood cells into which doublets and soup "
            "of known size have been mixed.", "28_single_cell_cleanup")


def load_pbmc():
    """Counts (cells x genes), gene names and the published cell-type label of each cell."""
    import warnings
    import anndata as ad
    warnings.simplefilter("ignore", FutureWarning)
    a = ad.read_h5ad(data.fetch("pbmc3k"))
    return np.rint(np.expm1(a.raw.X.toarray())), np.array(a.raw.var_names), a.obs["louvain"].astype(str).to_numpy()


def embed(counts, components=20, genes=1000):
    """Normalise, log, keep the most variable genes, scale, and project on the first principal components."""
    L = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    Z = L[:, np.argsort(-L.var(0))[:genes]]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    return Z @ np.linalg.svd(Z, full_matrices=False)[2][:components].T


@P.task(2, "Two cells in one droplet can only be recognised if they are of different types. Given the proportions of the cell types (summing to 1), "
           "return the fraction of random doublets that are heterotypic.",
        "A doublet is homotypic when both cells are of type i, which happens with probability p_i squared.",
        cases(lambda p: heterotypic_fraction(p), [([0.5, 0.5],), ([1.0],), ([0.43, 0.18, 0.13, 0.12, 0.06, 0.06, 0.02],), ([0.25] * 4,)]))
def heterotypic_fraction(proportions):
    return 1 - float(np.sum(np.square(proportions)))


def _sim_ok(fn):
    r = np.random.default_rng(0); C = r.poisson(2, (50, 30)).astype(float)
    D, pairs = fn(C, 200, np.random.default_rng(1)); D, pairs = np.asarray(D), np.asarray(pairs)
    if D.shape != (200, 30) or pairs.shape != (200, 2): return 0.0, f"Expected 200 x 30 counts and 200 x 2 indices, got {D.shape} and {pairs.shape}."
    if not np.array_equal(D, C[pairs[:, 0]] + C[pairs[:, 1]]): return 0.0, "A doublet must be the sum of the two cells named in `pairs`."
    if len(np.unique(pairs)) < 40: return 0.5, "The pairs use only a few of the cells. Draw both partners at random from all cells."
    return 1.0, "200 doublets, each the sum of its two parents."


@P.task(2, "Make `n` artificial doublets by adding the counts of two randomly chosen cells. Return (doublet counts: n x genes, pairs: n x 2 array of the cell indices used). Use the generator `rng`.",
        "rng.integers(0, number_of_cells, (n, 2)) draws the pairs. Fancy indexing does the rest.", _sim_ok)
def simulate_doublets(counts, n, rng):
    pairs = rng.integers(0, len(counts), (n, 2))
    return counts[pairs[:, 0]] + counts[pairs[:, 1]], pairs


def _knn_cases():
    out = []
    for seed, n, k in ((0, 60, 5), (1, 200, 15), (2, 40, 39)):
        r = np.random.default_rng(seed); out.append((r.normal(size=(n, 4)), r.random(n) < 0.4, k))
    return out


@P.task(4, "For every row of `embedding`, return the fraction of its `k` nearest neighbours (Euclidean distance, not counting itself) that are simulated doublets. `is_simulated` is a boolean array.",
        "Squared distances from |a|² + |b|² − 2a·b. np.argpartition finds the k + 1 smallest per row without a full sort; the row itself is one of them.",
        cases(lambda *a: knn_score(*a), _knn_cases, label=lambda a: f"{len(a[0])} points, k = {a[2]}"))
def knn_score(embedding, is_simulated, k):
    sq = (embedding ** 2).sum(1); out = np.empty(len(embedding))
    for start in range(0, len(embedding), 500):                                     # in blocks, to keep memory small
        block = slice(start, start + 500)
        d = sq[block, None] + sq[None] - 2 * embedding[block] @ embedding.T
        d[np.arange(d.shape[0]), np.arange(start, start + d.shape[0])] = -1          # the row itself comes first
        nearest = np.argpartition(d, k, axis=1)[:, :k + 1]
        out[block] = (is_simulated[nearest].sum(1) - is_simulated[block]) / k
    return out


def auc(scores, truth):
    from scipy.stats import rankdata
    r = rankdata(scores); n1 = truth.sum(); return float((r[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(truth) - n1)))


def planted(seed=0, n=150):
    """Real cells with n artificial doublets appended. Returns (counts, True for the planted rows, True where the two parents differ in type)."""
    counts, genes, label = load_pbmc(); r = np.random.default_rng(seed); i, j = r.integers(0, len(counts), (2, n))
    return np.vstack([counts, counts[i] + counts[j]]), np.r_[np.zeros(len(counts), bool), np.ones(n, bool)], label[i] != label[j]


def _detector(fn):
    C, truth, hetero = planted(); s = np.asarray(fn(C.copy()), float)
    if s.shape != (len(C),): return 0.0, f"Expected one score per cell ({len(C)}), got shape {s.shape}."
    a = auc(s, truth); return (1.0 if a >= 0.93 else 0.5 if a >= 0.85 else 0.0), f"AUC {a:.3f} for 150 planted doublets among {len(C) - 150} real cells (full marks from 0.93, half from 0.85)."


@P.task(5, "Put it together: given a count matrix (cells x genes), return a doublet score for every cell, higher meaning more likely a doublet.",
        "Simulate about as many doublets as there are cells, embed real and simulated cells together (seqlab.projects.p28.embed), and score with knn_score. Return only the scores of the real cells.",
        _detector)
def doublet_scores(counts, k=30, seed=0):
    simulated, _ = simulate_doublets(counts, len(counts), np.random.default_rng(seed))
    is_sim = np.r_[np.zeros(len(counts), bool), np.ones(len(simulated), bool)]
    return knn_score(embed(np.vstack([counts, simulated])), is_sim, k)[:len(counts)]


def contaminate(counts, fraction, seed=0):
    """Add soup to real cells: Poisson counts drawn from the average profile, so that `fraction` of each cell's final total is ambient."""
    r = np.random.default_rng(seed); soup = counts.sum(0) / counts.sum()
    return counts + r.poisson(np.outer(counts.sum(1) * fraction / (1 - fraction), soup)), soup


def _amb_cases():
    counts, genes, label = load_pbmc(); idx = np.flatnonzero(np.isin(genes, ["LYZ", "S100A8", "S100A9"])); cells = np.isin(label, ["CD4 T cells", "CD8 T cells", "B cells", "NK cells"])
    return [(contaminate(counts, f, 1)[0], counts.sum(0) / counts.sum(), idx, cells) for f in (0.0, 0.1, 0.25)]


@P.task(3, "Estimate the ambient fraction. `marker_genes` (indices) are genes that the cells in `clean_cells` (boolean) do not make themselves, so every count of them there is soup. "
           "Return (their counts in those cells) / (all counts of those cells × the share of those genes in `soup`).",
        "If a fraction rho of a cell's N molecules is soup, it holds rho × N × soup[g] molecules of gene g on average. Solve for rho.",
        cases(lambda *a: ambient_fraction(*a), _amb_cases, label=lambda a: "real cells with added soup"))
def ambient_fraction(counts, soup, marker_genes, clean_cells):
    sub = counts[clean_cells]
    return float(sub[:, marker_genes].sum() / (sub.sum() * soup[marker_genes].sum()))


def _removal(fn):
    counts, genes, label = load_pbmc(); dirty, soup = contaminate(counts, 0.15, 2)
    fixed = np.asarray(fn(dirty.copy(), soup, 0.15), float)
    if fixed.shape != dirty.shape or (fixed < 0).any(): return 0.0, "Return a matrix of the same shape with no negative values."
    lyz = np.flatnonzero(genes == "LYZ")[0]; t = np.isin(label, ["CD4 T cells", "CD8 T cells"])
    leak = lambda M: float(M[t, lyz].sum() / M[t].sum() * 1e4)
    before, after, truth = leak(dirty), leak(fixed), leak(counts)
    removed = (before - after) / (before - truth)
    kept = float(fixed.sum() / dirty.sum())
    ok = 0.7 <= removed <= 1.3 and 0.8 <= kept <= 0.92
    return (1.0 if ok else 0.0), f"LYZ in T cells per 10,000 counts: {before:.1f} with soup, {after:.1f} after your correction, {truth:.1f} originally. {kept:.0%} of all counts kept (about 85 to 90% expected)."


@P.task(4, "Remove the soup: subtract from each cell the counts expected from ambient RNA, `rho` × (the cell's total) × soup, and do not go below zero. Return the corrected matrix (it need not be whole numbers).",
        "np.outer(totals * rho, soup) is the expected soup in every cell and gene. np.maximum(…, 0) keeps the result valid.", _removal)
def remove_ambient(counts, soup, rho):
    return np.maximum(counts - np.outer(counts.sum(1) * rho, soup), 0)


# ------------------------------------------------------------------ which droplets hold a cell?
def simulate_droplets(seed=0, n_empty=6000, n_small=300):
    """Real cells mixed with simulated empty droplets (soup only) and simulated small cells (real cells thinned to 100-300 molecules).
    Returns (counts, kind, soup profile, cell type), with kind 'cell', 'small cell' or 'empty'."""
    counts, genes, label = load_pbmc(); r = np.random.default_rng(seed); soup = counts.sum(0) / counts.sum()
    totals = np.clip(r.lognormal(np.log(40), 0.7, n_empty), 5, 400).astype(int)
    empty = np.array([r.multinomial(n, soup) for n in totals])
    pick = r.choice(len(counts), n_small, replace=False); keep = r.uniform(100, 300, n_small) / counts[pick].sum(1)
    small = r.binomial(counts[pick].astype(int), np.clip(keep, 0, 1)[:, None]) + np.array([r.multinomial(15, soup) for _ in range(n_small)])
    kind = np.r_[np.full(len(counts), "cell"), np.full(n_small, "small cell"), np.full(n_empty, "empty")]
    return np.vstack([counts, small, empty]).astype(float), kind, soup, np.r_[label, label[pick], np.full(n_empty, "")]


def split_threshold(totals):
    """The total that best splits the droplets into two groups on a log scale (Otsu's method): the cut that makes the two groups' means differ most, weighted by their sizes."""
    y = np.sort(np.log10(np.asarray(totals, float)[np.asarray(totals) > 0])); n = len(y); c = np.cumsum(y); k = np.arange(1, n)
    left, right = c[:-1] / k, (c[-1] - c[:-1]) / (n - k); best = int(np.argmax(k * (n - k) * (left - right) ** 2))
    return float(10 ** ((y[best] + y[best + 1]) / 2))


def _calls(fn):
    counts, kind, soup, _ = simulate_droplets(3); got = np.asarray(fn(counts.sum(1))).astype(bool)
    if got.shape != kind.shape: return 0.0, f"Expected one True or False per droplet ({len(kind)}), got shape {got.shape}."
    found, false = got[kind == "cell"].mean(), got[kind == "empty"].mean()
    return (1.0 if found >= 0.97 and false <= 0.01 else 0.5 if found >= 0.9 and false <= 0.05 else 0.0), (f"Real cells mixed with simulated empty droplets: you call {found:.1%} of the {int((kind == 'cell').sum())} ordinary cells and {false:.1%} of the "
                                                                                              f"{int((kind == 'empty').sum())} empty droplets (full marks: at least 97% and at most 1%). You also call {got[kind == 'small cell'].mean():.0%} of the small cells, which no threshold on totals can separate from empty droplets.")


@P.task(3, "Given the total number of molecules in every droplet of a run, return a boolean array: True for droplets that hold a cell. Most droplets are empty and contain only ambient RNA.",
        "On a log scale the totals have two humps: empty droplets and cells. Put the threshold where it separates the two groups best (seqlab.projects.p28.split_threshold does this), or at the knee of the barcode-rank plot.", _calls)
def call_cells(totals):
    return np.asarray(totals) > split_threshold(totals)


def ambient_test(counts, soup, n_genes=300, draws=400, seed=0):
    """For each droplet: is its profile unlike the soup? A likelihood-ratio statistic G on the 300 commonest soup genes plus 'all others'.
    Its distribution for droplets of pure soup depends on their size, so it is simulated at a grid of sizes, summarised by a gamma distribution
    with the same mean and variance, and interpolated. Returns p-values (the idea of EmptyDrops)."""
    from scipy import stats
    r = np.random.default_rng(seed); top = np.argsort(-soup)[:n_genes]; p = np.r_[soup[top], 1 - soup[top].sum()]; O = np.c_[counts[:, top], counts.sum(1) - counts[:, top].sum(1)]; n = O.sum(1)
    def g(obs, size): e = np.asarray(size, float)[..., None] * p; return 2 * np.where(obs > 0, obs * np.log(np.maximum(obs, 1e-12) / e), 0).sum(-1)
    grid = np.unique(np.round(np.logspace(np.log10(max(n.min(), 2)), np.log10(max(n.max(), 3)), 16)).astype(int)); null = np.array([[x.mean(), x.std()] for x in (g(r.multinomial(k, p, draws), k) for k in grid)])
    mean = np.interp(np.log(np.maximum(n, 1)), np.log(grid), null[:, 0]); sd = np.interp(np.log(np.maximum(n, 1)), np.log(grid), null[:, 1])
    return stats.gamma.sf(g(O, n), (mean / sd) ** 2, scale=sd ** 2 / mean)


def load_raw_droplets(min_total=5):
    """A real raw 10x matrix (PBMC 1k, v3 chemistry): every barcode the instrument saw, not only the ones called cells.
    Returns a dictionary: `all_totals` (counts of every barcode with at least one count), `counts` (sparse, barcodes × genes, for the barcodes with at least `min_total` counts),
    `total` and `called` for those barcodes (called = in Cell Ranger's filtered matrix), `genes`, and `n_barcodes` (all barcodes on the list, most never seen)."""
    import h5py
    from scipy import sparse

    def read(path):
        with h5py.File(path, "r") as h:
            g = h["matrix"]; data_, idx, ptr = g["data"][:], g["indices"][:], g["indptr"][:]; shape = tuple(g["shape"][:])
            if not ((ptr[1:] >= ptr[:-1]).all() and (len(idx) == 0 or (idx.min() >= 0 and idx.max() < shape[0]))): raise ValueError(f"{path}: the matrix positions do not fit its shape")
            return sparse.csc_matrix((data_, idx, ptr), shape=shape), np.array([b.decode() for b in g["barcodes"][:]]), np.array([b.decode() for b in g["features"]["name"][:]])
    raw, barcodes, genes = read(data.fetch("tenx_pbmc1k_raw")); kept = read(data.fetch("tenx_pbmc1k_filtered"))[1]
    totals = np.asarray(raw.sum(0)).ravel(); keep = totals >= min_total
    return dict(all_totals=totals[totals > 0], counts=raw[:, keep].T.tocsr(), total=totals[keep], called=np.isin(barcodes[keep], kept), genes=genes, n_barcodes=len(barcodes))
