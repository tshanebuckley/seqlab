"""P42: integrate layers. Three kinds of measurement on 150 tumours, and genes with fatty acids in 40 mice."""
import numpy as np
import pandas as pd
from scipy import stats

from .. import omics
from .core import cases, close, project, threshold

P = project("P42", "Integrate omics layers",
            "150 breast tumours were measured three ways: messenger RNA, microRNA and protein. Combine the layers fairly, measure how much they share, "
            "and build a classifier whose accuracy you can believe. Then use a mouse experiment with two genotypes and five diets to test for an interaction.", "42_multi_omics")


def eta_squared(values, groups):
    """Share of the variance of `values` that lies between the groups."""
    total = ((values - values.mean()) ** 2).sum()
    return float(1 - sum(((values[groups == g] - values[groups == g].mean()) ** 2).sum() for g in np.unique(groups)) / total)


def _blocks(seed=0):
    r = np.random.default_rng(seed); f = r.normal(size=(25, 2))
    return {"a": f @ r.normal(size=(2, 8)) * 5 + r.normal(size=(25, 8)), "b": f @ r.normal(size=(2, 30)) + r.normal(size=(25, 30)) * 3, "c": r.normal(size=(25, 4)) + 100}


def _same_blocks(a, b): return list(a) == list(b) and all(close(np.asarray(a[k]), np.asarray(b[k])) for k in b)


@P.task(3, "Prepare blocks for joint analysis. `blocks` is a dictionary of arrays (samples x features). For each: centre every column and scale it to standard deviation 1 (n − 1), "
           "then divide the whole block by its largest singular value. Return a dictionary of arrays with the same keys.",
        "After the second step every block has a first component of size 1, so a large block cannot dominate just by having more columns. np.linalg.svd(Z, compute_uv=False)[0] is the largest singular value.",
        cases(lambda b: scale_blocks(b), lambda: [(_blocks(0),), (_blocks(1),)], same=_same_blocks, label=lambda a: "three blocks of 8, 30 and 4 features"))
def scale_blocks(blocks):
    out = {}
    for name, X in blocks.items():
        X = np.asarray(X, float); Z = (X - X.mean(0)) / X.std(0, ddof=1)
        out[name] = Z / np.linalg.svd(Z, compute_uv=False)[0]
    return out


@P.task(3, "Return the RV coefficient of two blocks measured on the same samples: with centred columns, trace(AAᵀBBᵀ) / sqrt(trace(AAᵀAAᵀ) · trace(BBᵀBBᵀ)). "
           "It is 1 when the samples are arranged the same way in both blocks and near 0 when the arrangements are unrelated.",
        "AAᵀ is a samples-by-samples matrix of similarities. The RV coefficient is the correlation between two such matrices.",
        cases(lambda a, b: rv_coefficient(a, b), lambda: [(_blocks(0)["a"], _blocks(0)["b"]), (_blocks(0)["a"], _blocks(0)["c"]), (_blocks(2)["b"], _blocks(2)["b"] * 3 + 1)]))
def rv_coefficient(A, B):
    A, B = A - A.mean(0), B - B.mean(0); a, b = A @ A.T, B @ B.T
    return float(np.trace(a @ b) / np.sqrt(np.trace(a @ a) * np.trace(b @ b)))


def _factors(fn):
    (blocks, subtype), _ = omics.load_breast_tcga(); F = np.asarray(fn({k: v.to_numpy() for k, v in blocks.items()}, 3))
    if F.shape != (150, 3): return 0.0, f"Expected 150 x 3 scores, got {F.shape}."
    e = eta_squared(F[:, 0], subtype.to_numpy()); corr = abs(np.corrcoef(F.T)[0, 1])
    if corr > 0.05: return 0.0, f"Factors 1 and 2 are correlated ({corr:.2f}). Principal components are not."
    return (1.0 if e >= 0.8 else 0.5 if e >= 0.6 else 0.0), f"Factor 1 explains {e:.0%} of the differences between subtypes (full marks from 80%)."


@P.task(4, "Joint factors. Scale the blocks with scale_blocks, put them side by side, and return the sample scores on the first `k` principal components (samples x k).",
        "np.hstack, then one SVD: the scores are U[:, :k] * S[:k].", _factors)
def joint_factors(blocks, k):
    W = np.hstack(list(scale_blocks(blocks).values()))
    u, s, _ = np.linalg.svd(W - W.mean(0), full_matrices=False)
    return u[:, :k] * s[:k]


def nearest_centroid(train, labels, test):
    classes = np.unique(labels); centres = np.array([train[labels == c].mean(0) for c in classes])
    return classes[((test[:, None] - centres) ** 2).sum(2).argmin(1)]


def top_features(X, y, k):
    """The k columns that differ most between the classes (one-way ANOVA F)."""
    return np.argsort(-stats.f_oneway(*[X[y == c] for c in np.unique(y)]).statistic)[:k]


def _cv(fn):
    (blocks, subtype), _ = omics.load_breast_tcga(); X = np.hstack([((v - v.mean()) / v.std()).to_numpy() for v in blocks.values()]); y = subtype.to_numpy()
    real = float(fn(X, y, 20, 5, np.random.default_rng(0)))
    fake = float(np.mean([fn(X, np.random.default_rng(s).permutation(y), 20, 5, np.random.default_rng(s)) for s in range(6)]))
    if fake > 0.42: return 0.0, f"With shuffled labels your estimate is {fake:.0%}, where guessing gives about 36%. Information is leaking: choose the features inside each fold, from the training samples only."
    return (1.0 if real >= 0.85 else 0.5 if real >= 0.7 else 0.0), f"Real labels {real:.0%} (full marks from 85%), shuffled labels {fake:.0%} (guessing: about 36%)."


@P.task(5, "Estimate by cross-validation how well subtypes can be predicted. Shuffle the samples with rng.permutation, split them into `folds` parts, and for each part: "
           "choose the `k` best features with top_features, classify the held-out samples with nearest_centroid (both in seqlab.projects.p42), and count the correct ones. Return the overall accuracy.",
        "The whole point is where top_features is called: on the training samples of the fold, never on all samples. The grader shuffles the labels and expects chance.", _cv)
def cross_validate(X, y, k, folds, rng):
    order = rng.permutation(len(y)); right = 0
    for f in range(folds):
        test = order[f::folds]; train = np.setdiff1d(order, test)
        chosen = top_features(X[train], y[train], k)                                  # chosen without looking at the test samples
        right += (nearest_centroid(X[train][:, chosen], y[train], X[test][:, chosen]) == y[test]).sum()
    return right / len(y)


def _anova_cases():
    genes, lipids, meta = omics.load_nutrimouse()
    return [(genes[g].to_numpy(), meta.genotype.to_numpy(), meta.diet.to_numpy()) for g in ("CYP4A10", "PMDCI", "ACAT1", "CYP3A11")] + [(lipids["C22.6n.3"].to_numpy(), meta.genotype.to_numpy(), meta.diet.to_numpy())]


@P.task(5, "Two-way analysis of variance for a balanced design. Given values `y` and two factors `a` and `b` (arrays of labels), return three p-values: for a, for b, and for their interaction. "
           "The sums of squares are: between the levels of a, between the levels of b, between the a×b cells minus those two (the interaction), and within cells (the error).",
        "Every mean square is a sum of squares over its degrees of freedom: levels − 1 for a main effect, their product for the interaction, n − cells for the error. Each F is a mean square over the error mean square.",
        cases(lambda *a: two_way_anova(*a), _anova_cases, same=lambda a, b: close(np.log10(np.asarray(a, float)), np.log10(np.asarray(b, float)), 1e-3), label=lambda a: "a gene in 40 mice"))
def two_way_anova(y, a, b):
    d = pd.DataFrame(dict(y=y, a=a, b=b)); grand = d.y.mean()
    ss_a = sum(len(g) * (g.y.mean() - grand) ** 2 for _, g in d.groupby("a"))
    ss_b = sum(len(g) * (g.y.mean() - grand) ** 2 for _, g in d.groupby("b"))
    cell = d.groupby(["a", "b"]).y.transform("mean")
    ss_ab = ((cell - grand) ** 2).sum() - ss_a - ss_b
    ss_error = ((d.y - cell) ** 2).sum()
    df_a, df_b = d.a.nunique() - 1, d.b.nunique() - 1; df_error = len(d) - d.a.nunique() * d.b.nunique()
    p = lambda ss, df: float(stats.f.sf(ss / df / (ss_error / df_error), df, df_error))
    return p(ss_a, df_a), p(ss_b, df_b), p(ss_ab, df_a * df_b)
