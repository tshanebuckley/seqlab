"""P46: learning from omics data: p > n, cross-validation, and the leaks that inflate it."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .. import data
from .core import cases, close, project

P = project("P46", "Validating a classifier on omics data",
            "The TCGA breast cohort as mixOmics distributes it: 150 training samples with 200 mRNA, 184 miRNA and 142 protein measurements each, 70 held-out samples, and three subtypes. "
            "Build the pieces of an honest estimate: a per-feature t statistic, a ranking, the AUC from first principles, cross-validation with feature selection inside or outside the folds, and a nested estimate.",
            "46_learning_and_leakage")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def _cache(name):
    """Where a cached experiment lives, under the data directory so that nothing lands in the repository."""
    folder = data.DATA_DIR / "ml"; folder.mkdir(parents=True, exist_ok=True); return folder / name


def load_breast(layers=("mrna", "mirna")):
    """The cohort. Returns (X_train, y_train, X_test, y_test) with the named layers side by side; 'protein' exists only in the training set, so asking for it leaves the test set empty."""
    import rdata
    r = rdata.read_rda(data.fetch("breast_tcga"))["breast.TCGA"]

    def block(part, key):
        a = part[key]; return pd.DataFrame(np.asarray(a), columns=[f"{key}:{c}" for c in a.coords[a.dims[1]].values])
    tr, te = r["data.train"], r["data.test"]
    xtr = pd.concat([block(tr, k) for k in layers], axis=1)
    ytr = np.array([str(v) for v in np.asarray(tr["subtype"])])
    have = [k for k in layers if k in te]
    xte = pd.concat([block(te, k) for k in have], axis=1) if have else pd.DataFrame()
    yte = np.array([str(v) for v in np.asarray(te["subtype"])])
    return xtr, ytr, xte, yte


# ------------------------------------------------------------------ tasks
def _xy(seed=0, n_features=60):
    x, y, _, _ = load_breast(); r = np.random.default_rng(seed)
    cols = r.choice(x.shape[1], n_features, replace=False)
    return x.to_numpy(float)[:, cols], (y == "Her2").astype(int)


@P.task(3, "The two-sample t statistic for every feature at once. Given X as (samples, features) and a 0/1 label, return one t per feature: the difference in group means divided by the standard error of that difference, "
           "sqrt(s1^2/n1 + s0^2/n0) with the sample variances (ddof=1). This is Welch's form, which does not assume the two groups have the same variance. Return the signed value, not its magnitude.",
        "X[y == 1].mean(0) - X[y == 0].mean(0), all in array operations; no loop over features.",
        cases(lambda X, y: tstat(X, y), lambda: [_xy(0), _xy(1, 120), (np.array([[1.0, 5], [2, 5], [3, 9], [9, 9]]), np.array([0, 0, 1, 1]))],
              label=lambda a: f"{a[0].shape[0]} samples, {a[0].shape[1]} features", **SOFT))
def tstat(X, y):
    X = np.asarray(X, float); y = np.asarray(y)
    a, b = X[y == 1], X[y == 0]
    with np.errstate(divide="ignore", invalid="ignore"):  # a feature that is constant in both groups has no t statistic
        return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))


@P.task(3, "Rank the features. Return the indices of the `k` features with the largest absolute t statistic, strongest first. Ties broken by the lower index.",
        "np.argsort on the negated magnitude, then take the first k.",
        cases(lambda X, y, k: list(top_k(X, y, k)), lambda: [(*_xy(0), 5), (*_xy(2, 200), 20), (*_xy(3), 1)], label=lambda a: f"top {a[2]} of {a[0].shape[1]}"))
def top_k(X, y, k):
    return np.argsort(-np.abs(tstat(X, y)), kind="stable")[:k]


@P.task(4, "The area under the ROC curve, from its definition rather than from a library. The AUC is the probability that a random positive scores above a random negative, with ties counting a half, "
           "which equals (R - n1(n1+1)/2) / (n1 n0), where R is the sum of the ranks of the positives when all scores are ranked from lowest to highest and tied scores share the average rank.",
        "scipy.stats.rankdata handles the average rank for ties.",
        cases(lambda y, s: auc(y, s), lambda: [(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), (np.array([0, 1, 0, 1]), np.array([1.0, 1, 1, 1])),
                                               (np.r_[np.zeros(30), np.ones(20)], np.random.default_rng(5).normal(size=50)), (np.array([0, 0, 1]), np.array([1.0, 2, 3]))],
              label=lambda a: f"{int(np.sum(a[0]))} positives of {len(a[0])}", **SOFT))
def auc(y_true, score):
    from scipy import stats
    y = np.asarray(y_true); r = stats.rankdata(np.asarray(score, float))
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@P.task(5, "Cross-validated AUC, with the switch that matters. Split into `folds` stratified folds. For each fold, select the `k` best features and fit a logistic regression on the training part, then score the held-out part and take its AUC. "
           "With `select_inside=True` the selection uses only that fold's training samples; with False it is done once on the whole dataset before splitting, which is the usual mistake. Return the mean AUC over the folds. "
           "The signature is cv_auc(X, y, k=20, select_inside=True, folds=5, seed=0, alpha=1.0). Use StratifiedKFold(folds, shuffle=True, random_state=seed) and LogisticRegression(alpha=alpha, max_iter=5000).",
        "The only difference between the two modes is whether top_k sees the held-out samples.",
        cases(lambda X, y, k, ins: cv_auc(X, y, k=k, select_inside=ins), lambda: [(*_xy(0), 10, True), (*_xy(0), 10, False), (*_xy(4, 150), 25, True), (*_xy(4, 150), 25, False)],
              label=lambda a: f"{a[0].shape[1]} features, selection {'inside' if a[3] else 'outside'} the folds", **SOFT))
def cv_auc(X, y, k=20, select_inside=True, folds=5, seed=0, alpha=1.0):
    X = np.asarray(X, float); y = np.asarray(y)
    fixed = None if select_inside else top_k(X, y, k)
    out = []
    for fit, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        idx = top_k(X[fit], y[fit], k) if select_inside else fixed
        m = LogisticRegression(alpha=alpha, max_iter=5000).fit(X[fit][:, idx], y[fit])
        out.append(auc(y[test], m.predict_proba(X[test][:, idx])[:, 1]))
    return float(np.mean(out))


@P.task(4, "A nested estimate. The outer loop holds out a fifth of the data; inside each outer training set, choose the regularisation strength alpha from `grid` by its own cross-validation, then fit with that alpha on the whole outer training set and score the held-out fifth. "
           "Return the mean AUC over the outer folds. Selecting features and choosing alpha both happen inside, so nothing about the held-out fifth is used to build the model.",
        "The inner loop is cv_auc on the outer training data with a smaller `folds`. Larger alpha means more regularisation; older code uses C = 1 / alpha.",
        cases(lambda X, y: nested_cv_auc(X, y, grid=(0.3, 1.0, 30.0), k=10), lambda: [_xy(0), _xy(6, 100)], label=lambda a: f"{a[0].shape[1]} features", **SOFT))
def nested_cv_auc(X, y, grid=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0), k=20, outer=5, inner=4, seed=0):
    X = np.asarray(X, float); y = np.asarray(y); out = []
    for fit, test in StratifiedKFold(outer, shuffle=True, random_state=seed).split(X, y):
        scores = {c: cv_auc(X[fit], y[fit], k=k, folds=inner, seed=seed, alpha=c) for c in grid}
        best = max(scores, key=scores.get)
        idx = top_k(X[fit], y[fit], k)
        m = LogisticRegression(alpha=best, max_iter=5000).fit(X[fit][:, idx], y[fit])
        out.append(auc(y[test], m.predict_proba(X[test][:, idx])[:, 1]))
    return float(np.mean(out))


@P.task(3, "Balanced accuracy, for labels that are not equally common. Return the mean over classes of the share of that class's samples which were given the right label, which is the mean of the diagonal of the row-normalised confusion matrix. "
           "With 70% of samples in one class, calling everything that class gives 70% accuracy and 33% balanced accuracy on three classes.",
        "Loop over np.unique(y_true); for each, the share of its members predicted correctly.",
        cases(lambda t, p: balanced_accuracy(t, p), lambda: [(np.array(list("AAABBC")), np.array(list("AAABCC"))), (np.array(list("AAAAAB")), np.array(list("AAAAAA"))),
                                                             (np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 2]))], label=lambda a: f"{len(set(a[0]))} classes, {len(a[0])} samples", **SOFT))
def balanced_accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in np.unique(y_true)]))


# ------------------------------------------------------------------ cached experiments the notebook uses
def permutation_leak(n_permutations=20, k=20, seed=100):
    """Cross-validated AUC under permuted labels, with feature selection inside and outside the folds. Returns a table with one row per permutation."""
    path = _cache(f"permutation_leak_{n_permutations}_{k}.csv")
    if path.exists(): return pd.read_csv(path)
    x, y, _, _ = load_breast(("mrna", "mirna", "protein")); X = x.to_numpy(float); target = (y == "Basal").astype(int)
    rows = []
    for s in range(n_permutations):
        p = np.random.default_rng(seed + s).permutation(target)
        rows.append(dict(permutation=s, outside=cv_auc(X, p, k=k, seed=s, select_inside=False), inside=cv_auc(X, p, k=k, seed=s, select_inside=True)))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def tuning_leak(n_permutations=8, k=20, seed=7):
    """The smaller leak: choosing C by the same cross-validation that reports the score, with feature selection already inside the folds. Returns a table with one row per permutation."""
    path = _cache(f"tuning_leak_{n_permutations}_{k}.csv")
    if path.exists(): return pd.read_csv(path)
    x, y, _, _ = load_breast(("mrna", "mirna", "protein")); X = x.to_numpy(float); target = (y == "Basal").astype(int)
    grid = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0); rows = []
    for s in range(n_permutations):
        p = np.random.default_rng(seed + s).permutation(target)
        flat = max(cv_auc(X, p, k=k, seed=s, alpha=c) for c in grid)
        rows.append(dict(permutation=s, flat=flat, nested=nested_cv_auc(X, p, grid=grid, k=k, seed=s)))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def learning_curve(label="Her2", fractions=(0.3, 0.5, 0.7, 1.0), repeats=10, k=20):
    """Cross-validated AUC against the number of samples, subsampling each class by the same fraction. Returns a table with one row per fraction."""
    path = _cache(f"learning_curve_{label}_{repeats}_{k}.csv")
    if path.exists(): return pd.read_csv(path)
    x, y, _, _ = load_breast(); X = x.to_numpy(float); target = (y == label).astype(int); rows = []
    for frac in fractions:
        got = []
        for s in range(repeats):
            keep = np.concatenate([np.random.default_rng(s * 10 + c).choice(np.where(target == c)[0], max(6, int((target == c).sum() * frac)), replace=False) for c in (0, 1)])
            got.append(cv_auc(X[keep], target[keep], k=k, seed=s))
        rows.append(dict(fraction=frac, n=int(len(target) * frac), auc=float(np.mean(got)), spread=float(np.std(got, ddof=1))))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def k_sweep(ks=(2, 5, 10, 20, 50, 100), n_permutations=10, seed=200):
    """How the selection leak grows with the number of features chosen. One row per k: the mean AUC under permuted labels with selection outside and inside the folds."""
    path = _cache(f"k_sweep_{len(ks)}_{n_permutations}.csv")
    if path.exists(): return pd.read_csv(path)
    x, y, _, _ = load_breast(("mrna", "mirna", "protein")); X = x.to_numpy(float); target = (y == "Basal").astype(int)
    rows = []
    for k in ks:
        o, i = [], []
        for s in range(n_permutations):
            p = np.random.default_rng(seed + s).permutation(target)
            o.append(cv_auc(X, p, k=k, select_inside=False, seed=s)); i.append(cv_auc(X, p, k=k, select_inside=True, seed=s))
        rows.append(dict(k=k, outside=float(np.mean(o)), inside=float(np.mean(i)), real=cv_auc(X, target, k=k, select_inside=True)))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out
