"""P31: what is in each spot? Deconvolution of spatial transcriptomics with a single-cell reference."""
import numpy as np
from scipy import optimize
from sklearn.neighbors import NearestNeighbors

from .. import data
from .core import cases, project, threshold

P = project("P31", "What is in each spot?",
            "A spatial bead captures RNA from whatever lay on it, often parts of two cells. With a single-cell reference, estimate the mixture of cell types on each bead: "
            "build the reference profiles, fit the mixture by least squares and by a Poisson model, and measure how well neighbouring beads agree.", "31_spatial_deconvolution")


def load_spatial(per_type=120):
    """Slide-seq beads of a mouse brain section and a single-cell reference of the hippocampus. The section is cerebellum, as its marker genes show: the reference is from the wrong region,
    which notebook 31 uses on purpose. Returns a dictionary: `beads` (beads × genes counts), `xy` (positions in micrometres), `cells` (reference cells × genes counts), `types` (cell type of each
    reference cell), `genes` (only genes that mark a reference type: the `per_type` best for each); and for every gene the two data sets share, `all_genes`, `bead_level` (counts per 10,000 over all beads)
    and `reference_level` (the highest mean per 10,000 in any reference type). Built once and kept next to the downloads."""
    cache = data.DATA_DIR / "spatial" / f"beads_and_reference_{per_type}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    import warnings
    import anndata as ad
    warnings.simplefilter("ignore"); sp = ad.read_h5ad(data.fetch("slideseq_cerebellum")); ref = ad.read_h5ad(data.fetch("hippocampus_reference"))
    ref = ref[ref.obs.liger_ident_coarse != "Choroid"]                              # 44 cells only
    genes = np.array(sorted(set(sp.var_names) & set(ref.var_names))); R = ref[:, genes].X.tocsr(); types = ref.obs.liger_ident_coarse.astype(str).to_numpy().astype(str)
    norm = R.multiply(1e4 / np.asarray(ref.X.sum(1))).tocsr(); names = np.unique(types); mean = np.array([np.asarray(norm[types == t].mean(0)).ravel() for t in names])
    keep = np.zeros(len(genes), bool); seen = np.asarray(sp[:, genes].X.sum(0)).ravel() >= 20                                   # the gene must be seen on the beads at all
    for k in range(len(names)):
        score = np.log((mean[k] + 0.05) / (np.delete(mean, k, 0).max(0) + 0.05)); score[~seen | (mean[k] < 0.3)] = -np.inf; keep[np.argsort(-score)[:per_type]] = True
    xy = np.asarray(sp.obsm["spatial"], float); xy = (xy - xy.min(0)) * 0.65                                                     # pixels to micrometres
    bead_total = np.asarray(sp[:, genes].X.sum(0)).ravel()
    out = dict(all_genes=genes.astype(str), bead_level=(bead_total / bead_total.sum() * 1e4).astype(np.float32), reference_level=mean.max(0).astype(np.float32), beads=sp[:, genes[keep]].X.toarray().astype(np.int16), xy=xy.astype(np.float32), cells=R[:, keep].toarray().astype(np.int16), types=np.asarray(types, dtype=str), genes=genes[keep].astype(str))
    np.savez_compressed(cache, **out); return out


def mixtures(cells, types, profiles_of, n=300, depth=60, seed=0):
    """Beads of known composition, made from real reference cells: each is one cell, or two cells of different types in random proportion, thinned to about `depth` counts.
    Returns (counts, true weights: beads × types in the order of np.unique(types))."""
    r = np.random.default_rng(seed); names = np.unique(types); Y = np.zeros((n, cells.shape[1]), int); W = np.zeros((n, len(names)))
    for b in range(n):
        ks = r.choice(len(names), 2, replace=False) if b % 2 else r.choice(len(names), 1); share = [1.0] if len(ks) == 1 else [(s := r.uniform(0.2, 0.8)), 1 - s]
        for k, s in zip(ks, share):
            c = cells[r.choice(np.flatnonzero(types == names[k]))].astype(float); Y[b] += r.binomial(c.astype(int), min(1.0, s * depth / max(c.sum(), 1))); W[b, k] += s
    return Y, W


def _toy(seed=0, k=3, g=12, n=40):
    r = np.random.default_rng(seed); types = np.array(["a", "b", "c"])[r.integers(0, k, n)]; base = r.gamma(1, 2, (k, g)); return r.poisson(base[np.unique(types, return_inverse=True)[1]] * 5), types


def _profile_cases():
    d = load_spatial(); return [_toy(0), _toy(1, n=9), (d["cells"][::10], d["types"][::10])]


@P.task(3, "Reference profiles. `counts` is cells × genes and `types` the cell type of each cell. For each type, in the order of np.unique(types): divide every cell by its total count, average over the cells of the type, and scale the result to sum to 1. "
           "Return the types × genes array. (A cell with no counts contributes zeros.)",
        "Normalise the cells first, then average: a few large cells should not decide the profile.", cases(lambda *a: type_profiles(*a), _profile_cases, label=lambda a: f"{a[0].shape[0]} cells, {a[0].shape[1]} genes"))
def type_profiles(counts, types):
    share = counts / np.maximum(counts.sum(1, keepdims=True), 1); mean = np.array([share[types == t].mean(0) for t in np.unique(types)])
    return mean / mean.sum(1, keepdims=True)


def _fit_cases():
    d = load_spatial(); M = type_profiles(d["cells"], d["types"]); Y, _ = mixtures(d["cells"], d["types"], M, 6, 60, 1); r = np.random.default_rng(0); m = r.dirichlet(np.ones(8), 3)
    return [(np.array([10.0, 0, 10, 0]), np.array([[0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5]])), (r.poisson(100 * (0.7 * m[0] + 0.3 * m[2])).astype(float), m)] + [(Y[i].astype(float), M) for i in range(6)]


@P.task(4, "Least squares. `y` holds one bead's counts and `profiles` the types × genes reference. Find weights w ≥ 0 that minimise the squared difference between y / sum(y) and w @ profiles. Return w scaled to sum to 1 (all zeros if nothing fits).",
        "scipy.optimize.nnls(profiles.T, y / y.sum()).", cases(lambda *a: nnls_weights(*a), _fit_cases, same=lambda a, b: np.allclose(a, b, atol=1e-4), label=lambda a: f"{int(a[0].sum())} counts, {len(a[1])} types"))
def nnls_weights(y, profiles):
    w = optimize.nnls(profiles.T, y / max(y.sum(), 1))[0]; return w / w.sum() if w.sum() > 0 else w


def _poisson_error(fn):
    d = load_spatial(); M = type_profiles(d["cells"], d["types"]); Y, W = mixtures(d["cells"], d["types"], M, 200, 60, 5); got = np.array([fn(y.astype(float), M.copy()) for y in Y])
    if got.shape != W.shape or (got < -1e-9).any() or not np.allclose(got.sum(1), 1, atol=1e-6): raise ValueError("Return one weight per cell type, none negative, summing to 1.")
    return float(np.abs(got - W).sum(1).mean() / 2)


@P.task(7, "A Poisson model. Each count on the bead is drawn from the mixture w @ profiles. Find the weights that maximise the likelihood, by expectation-maximisation: start with equal weights; repeat 200 times: "
           "for every gene, share its counts among the types in proportion to w[k] · profiles[k, gene]; the new w[k] is the share of all counts given to type k. Return w. "
           "Graded on 200 beads of known content made from real cells at 60 counts each: the average share of a bead assigned to the wrong types must be below 0.27 (least squares gets about 0.39).",
        "This is the algorithm of notebook 17 (reads shared between transcripts). Vectorised: w ← w · (profiles @ (y / (w @ profiles))) / y.sum(), with a tiny number added to the denominator.",
        threshold(_poisson_error, 0.27, 0.33, text="{:.3f} of each bead misassigned", better="lower"))
def poisson_weights(y, profiles):
    w = np.full(len(profiles), 1 / len(profiles)); total = max(y.sum(), 1)
    for _ in range(200): w = w * (profiles @ (y / (w @ profiles + 1e-12))) / total
    return w / w.sum()


def _agree_cases():
    r = np.random.default_rng(0); xy = r.uniform(0, 10, (300, 2)); lab = (xy[:, 0] > 5).astype(int); d = load_spatial()
    return [(xy, lab, 6), (xy, r.permutation(lab), 6), (d["xy"][::20], (d["beads"][::20].sum(1) > 40).astype(int), 10)]


@P.task(3, "Spatial coherence. `xy` holds bead positions and `labels` one label per bead. Return the average, over beads, of the share of a bead's `k` nearest neighbours (not counting itself) that carry the same label.",
        "sklearn.neighbors.NearestNeighbors with k + 1 neighbours; drop the first column.", cases(lambda *a: neighbour_agreement(*a), _agree_cases, label=lambda a: f"{len(a[0])} beads, k = {a[2]}"))
def neighbour_agreement(xy, labels, k=6):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)[1][:, 1:]; return float((labels[idx] == labels[:, None]).mean())


def fit_all(Y, profiles, iterations=200):
    """The Poisson fit of `poisson_weights` for many beads at once (rows of Y)."""
    Y = np.asarray(Y, float); W = np.full((len(Y), len(profiles)), 1 / len(profiles)); total = np.maximum(Y.sum(1, keepdims=True), 1)
    for _ in range(iterations): W = W * ((Y / (W @ profiles + 1e-12)) @ profiles.T) / total
    return W / W.sum(1, keepdims=True)


def neighbour_correlation(xy, values, k=6):
    """Correlation between a bead's value and the mean value of its k nearest neighbours: near 0 for values scattered at random, high for values that form regions."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)[1][:, 1:]; return float(np.corrcoef(values, values[idx].mean(1))[0, 1])
