"""P34: a CRISPR screen read out in single cells: which guide is in which cell, whether the test is calibrated, and whether every guided cell is perturbed."""
import warnings

import numpy as np
from scipy import stats

from .. import data
from .core import cases, project

P = project("P34", "Reading a Perturb-seq screen",
            "20,729 cells, each carrying a guide RNA against one of 26 genes or a guide that targets nothing. Assign guides to cells, normalise, measure what each knockout does, "
            "use the non-targeting guides to check a test, and score single cells for a pathway.", "34_perturb_seq")

CONTROL = "non-targeting"


def load_screen():
    """The screen of Papalexi et al. 2021 as shipped with the sceptre software (genes downsampled). Returns a dictionary: `counts` (cells × genes), `genes`, `guide_counts` (cells × guides),
    `guides`, `guide_target` (the gene each guide targets, or "non-targeting"), `replicate` (per cell) and `total` (counts per cell over the kept genes)."""
    import rdata
    import scipy.sparse as sp
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); d = rdata.read_rda(str(data.fetch("perturbseq_thp1")))["lowmoi_example_data"]
    def dense(m): return sp.coo_matrix((np.asarray(m.x, float), (np.asarray(m.i), np.asarray(m.j))), shape=tuple(int(v) for v in m.Dim)).toarray().T, np.asarray(m.Dimnames[0]).astype(str)
    counts, genes = dense(d["response_matrix"]); guide_counts, guides = dense(d["grna_matrix"]); t = d["grna_target_data_frame"]; target = dict(zip(t.grna_id.astype(str), t.grna_target.astype(str)))
    return dict(counts=counts, genes=genes, guide_counts=guide_counts, guides=guides, guide_target=np.array([target[g] for g in guides]), replicate=d["extra_covariates"].bio_rep.astype(str).to_numpy(), total=counts.sum(1))


def _guide_counts(seed, n=200, g=6):
    r = np.random.default_rng(seed); G = r.poisson(0.4, (n, g)); own = r.integers(0, g, n); G[np.arange(n), own] += r.poisson(40, n) * (r.random(n) < 0.85); second = r.integers(0, g, n); G[np.arange(n), second] += r.poisson(30, n) * (r.random(n) < 0.1); return G


@P.task(3, "`G` is a cells × guides array of guide counts. A guide counts as present in a cell if it has at least `threshold` counts. Return, for every cell, the index of its guide if exactly one is present, and −1 otherwise (none, or several).",
        "present = G >= threshold; where present.sum(1) == 1 take present.argmax(1).", cases(lambda G, t: assign_guides(G, t), lambda: [(_guide_counts(0), 5), (_guide_counts(1), 1), (_guide_counts(2, 50, 3), 20), (np.array([[9, 0], [9, 9], [0, 0], [4, 5]]), 5)], label=lambda a: f"{len(a[0])} cells, threshold {a[1]}"))
def assign_guides(G, threshold=5):
    present = np.asarray(G) >= threshold
    return np.where(present.sum(1) == 1, present.argmax(1), -1)


def _counts(seed, n=300, g=8):
    r = np.random.default_rng(seed); depth = r.gamma(4, 50, n); return r.poisson(depth[:, None] * r.dirichlet(np.ones(g))[None, :]).astype(float), depth


@P.task(2, "`counts` is cells × genes and `total` the number of counts per cell. Return log(1 + counts / total × median(total)): every cell is scaled to the median depth, then logged.",
        "Divide by total[:, None].", cases(lambda c, t: log_normalise(c, t), lambda: [(lambda c: (c, c.sum(1)))(_counts(0)[0]), (lambda c: (c, c.sum(1) + 5))(_counts(1, 40, 3)[0]), (np.array([[1.0, 3], [10, 30]]), np.array([4.0, 40]))], label=lambda a: f"{a[0].shape[0]} cells"))
def log_normalise(counts, total):
    total = np.asarray(total, float); return np.log1p(np.asarray(counts, float) / total[:, None] * np.median(total))


def _groups(seed, n=400, g=10, k=4):
    r = np.random.default_rng(seed); who = r.integers(0, k, n); L = r.normal(0, 1, (n, g)) * r.uniform(0.5, 2, g); L[who == 1, 0] -= 1.5; return L, who


@P.task(4, "The calibration check. `L` is cells × genes, `guide` gives the guide index of every cell and `controls` lists the indices of the non-targeting guides. For each control guide in turn, compare its cells with the cells of all the **other** control guides, "
           "gene by gene, with Welch's t-test (scipy.stats.ttest_ind with equal_var=False). Return the control guides × genes array of p-values. No guide here does anything, so these p-values should be uniform.",
        "For control c: a = guide == c; b = np.isin(guide, controls) & ~a; stats.ttest_ind(L[a], L[b], axis=0, equal_var=False).pvalue.",
        cases(lambda L, g, c: control_pvalues(L, g, c), lambda: [(*_groups(0), [0, 2, 3]), (*_groups(1, 200, 5, 6), [1, 2, 4, 5]), (*_groups(2, 90, 3, 3), [0, 1])], label=lambda a: f"{len(a[2])} control guides, {a[0].shape[1]} genes"))
def control_pvalues(L, guide, controls):
    guide = np.asarray(guide); pool = np.isin(guide, controls)
    return np.stack([stats.ttest_ind(L[guide == c], L[pool & (guide != c)], axis=0, equal_var=False).pvalue for c in controls])


@P.task(3, "What a knockout does. Return, per gene, the mean of `L` over the cells where `perturbed` is True minus the mean over the cells where `control` is True.",
        "Two boolean masks, two means along axis 0.", cases(lambda L, a, b: effect_profile(L, a, b), lambda: [(lambda L, w: (L, w == 1, w == 0))(*_groups(0)), (lambda L, w: (L, w >= 2, w == 0))(*_groups(3, 100, 4)), (np.array([[1.0, 2], [3, 4], [5, 9]]), np.array([True, False, False]), np.array([False, True, True]))], label=lambda a: f"{int(a[1].sum())} against {int(a[2].sum())} cells"))
def effect_profile(L, perturbed, control):
    return L[perturbed].mean(0) - L[control].mean(0)


def _score_case(seed):
    r = np.random.default_rng(seed); L, who = _groups(seed, 500, 12); w = r.normal(0, 0.5, 12); L[who == 1] += w * (r.random((int((who == 1).sum()), 1)) < 0.7); return L, w, who == 0, who == 1, 5


@P.task(5, "A pathway score for single cells. `weights` is an effect profile (one value per gene). Keep the `n_top` genes with the largest absolute weight, and score every cell as the weighted sum of its expression over those genes. "
           "Then rescale so that the median of the `control` cells is 0 and the median of the `reference` cells (the knockout that defined the weights) is 1. Return one score per cell.",
        "top = np.argsort(-np.abs(weights))[:n_top]; raw = L[:, top] @ weights[top]; then (raw − median(raw[control])) / (median(raw[reference]) − median(raw[control])).",
        cases(lambda *a: pathway_score(*a), lambda: [_score_case(0), _score_case(1), (lambda L, w, c, ref, n: (L, w, c, ref, 12))(*_score_case(2))], label=lambda a: f"{a[0].shape[0]} cells, top {a[4]} genes"))
def pathway_score(L, weights, control, reference, n_top=30):
    weights = np.asarray(weights, float); top = np.argsort(-np.abs(weights))[:n_top]; raw = L[:, top] @ weights[top]; zero = np.median(raw[control])
    return (raw - zero) / (np.median(raw[reference]) - zero)
