"""P53: trees, forests and boosting on microbiome data, and what a feature importance is worth."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, close, project

P = project("P53", "Trees, forests and importance",
            "1,158 stool samples from 92 people in the HMP2 inflammatory bowel disease cohort, 87 species each, labelled Crohn's disease or not. "
            "Write the impurity and the split rule a tree uses, build subject-aware folds, measure importance by permutation, and watch a pure-noise feature climb the rankings.",
            "53_trees_and_importance")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def _cache(name):
    folder = data.DATA_DIR / "ml"; folder.mkdir(parents=True, exist_ok=True); return folder / name


def load_microbiome(classes=("CD", "nonIBD")):
    """The cohort. Returns (abundances, label, subject, site, species names): one row per stool sample, with 1 for the first class."""
    taxa = pd.read_csv(data.fetch("hmp2_taxonomy"), sep=None, engine="python", index_col=0)
    meta = pd.read_csv(data.fetch("hmp2_metadata"), sep=None, engine="python")
    keep = meta.diagnosis.isin(classes).to_numpy()
    return (taxa.to_numpy(float)[keep], (meta.diagnosis.to_numpy()[keep] == classes[0]).astype(int),
            meta.subject.to_numpy()[keep], meta.site.to_numpy()[keep], np.array(taxa.columns))


def _toy(seed=0, n=200, p=6):
    r = np.random.default_rng(seed); X = r.normal(size=(n, p))
    y = ((X[:, 0] > 0.3) ^ (X[:, 1] > -0.2)).astype(int)
    return X, y


# ------------------------------------------------------------------ tasks
@P.task(3, "The Gini impurity of a set of labels: 1 - sum of the squared class shares. It is 0 when every label is the same and 0.5 for an even two-class split, and it is the quantity a tree tries to reduce. "
           "Return 0 for an empty set.",
        "np.bincount(y) / len(y) gives the shares for 0/1 labels.",
        cases(lambda y: gini(y), lambda: [(np.array([0, 0, 1, 1]),), (np.array([1, 1, 1]),), (np.array([0, 0, 0, 1]),), (np.array([], dtype=int),)],
              label=lambda a: f"{len(a[0])} labels", **SOFT))
def gini(y):
    y = np.asarray(y)
    if len(y) == 0: return 0.0
    shares = np.bincount(y, minlength=2) / len(y)
    return float(1 - (shares ** 2).sum())


@P.task(5, "The best split on one feature. Try every midpoint between consecutive distinct values of x as a threshold, send samples with x <= threshold left, and score the split by the weighted impurity of the two sides, "
           "(n_left * gini(left) + n_right * gini(right)) / n. Return (threshold, decrease), the threshold with the lowest weighted impurity and how much it lowers the parent's impurity. "
           "If no split separates anything, return (None, 0.0). Ties go to the lower threshold.",
        "np.unique(x) sorted, then midpoints with (v[:-1] + v[1:]) / 2.",
        cases(lambda x, y: best_split(x, y), lambda: [(np.array([1.0, 2, 3, 4]), np.array([0, 0, 1, 1])), (np.array([1.0, 1, 1]), np.array([0, 1, 0])),
                                                      (_toy()[0][:, 0], _toy()[1]), (_toy(1, 60)[0][:, 2], _toy(1, 60)[1])],
              label=lambda a: f"{len(a[0])} samples", **SOFT))
def best_split(x, y):
    x = np.asarray(x, float); y = np.asarray(y); n = len(y)
    values = np.unique(x)
    if len(values) < 2: return None, 0.0
    parent = gini(y); best = (None, 0.0); lowest = parent
    for threshold in (values[:-1] + values[1:]) / 2:
        left = x <= threshold
        score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / n
        if score < lowest - 1e-15:
            lowest = score; best = (float(threshold), float(parent - score))
    return best


@P.task(5, "A decision tree, grown greedily. At each node, if the labels are all the same, the depth limit is reached or fewer than `min_samples` remain, make a leaf holding the share of 1s. "
           "Otherwise take the best split over all features, by the decrease from `best_split`, and recurse. Return the tree as nested dictionaries: a leaf is {'value': share} and a node is {'feature': j, 'threshold': t, 'left': ..., 'right': ...}.",
        "Loop over the columns, keep the (decrease, feature, threshold) with the largest decrease.",
        cases(lambda X, y, d: tree_fit(X, y, max_depth=d), lambda: [(*_toy(0, 120, 4), 2), (*_toy(2, 80, 3), 3), (*_toy(3, 60, 2), 1)],
              label=lambda a: f"{a[0].shape[0]} samples, depth {a[2]}", **SOFT))
def tree_fit(X, y, max_depth=3, min_samples=5, depth=0):
    X = np.asarray(X, float); y = np.asarray(y)
    if depth >= max_depth or len(y) < min_samples or len(np.unique(y)) == 1:
        return {"value": float(np.mean(y)) if len(y) else 0.0}
    best = (0.0, None, None)
    for j in range(X.shape[1]):
        threshold, decrease = best_split(X[:, j], y)
        if decrease > best[0]: best = (decrease, j, threshold)
    if best[1] is None: return {"value": float(np.mean(y))}
    left = X[:, best[1]] <= best[2]
    return {"feature": best[1], "threshold": best[2],
            "left": tree_fit(X[left], y[left], max_depth, min_samples, depth + 1),
            "right": tree_fit(X[~left], y[~left], max_depth, min_samples, depth + 1)}


@P.task(3, "Predict with the tree: walk each sample down to a leaf and return its value. One number per row of X.",
        "A small loop per sample, following 'left' when the value is at or below the threshold.",
        cases(lambda tree, X: tree_predict(tree, X), lambda: [(tree_fit(*_toy(0, 120, 4), max_depth=3), _toy(0, 120, 4)[0]), (tree_fit(*_toy(4, 90, 3), max_depth=2), _toy(4, 90, 3)[0])],
              label=lambda a: f"{len(a[1])} samples", **SOFT))
def tree_predict(tree, X):
    X = np.asarray(X, float); out = np.empty(len(X))
    for i, row in enumerate(X):
        node = tree
        while "value" not in node:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        out[i] = node["value"]
    return out


@P.task(3, "Subject-aware folds. Given one group label per sample, return a list of `folds` arrays of sample indices, where every sample of a group lands in the same fold. "
           "Assign groups to folds in order of decreasing size, each to the fold that currently holds the fewest samples, so the folds end up of similar size. "
           "With repeated samples from the same person, a random split puts the same person on both sides and the estimate is worthless.",
        "sorted(groups, key=size, reverse=True), then a running total per fold.",
        cases(lambda g, k: [sorted(f) for f in group_folds(g, k)], lambda: [(np.array(list("aabbccddee")), 2), (np.repeat(np.arange(9), 3), 3), (np.array([1, 1, 1, 1, 2, 3]), 3)],
              label=lambda a: f"{len(set(a[0]))} groups into {a[1]} folds"))
def group_folds(groups, folds=5):
    groups = np.asarray(groups)
    sizes = sorted(((int((groups == g).sum()), g) for g in np.unique(groups)), key=lambda t: (-t[0], str(t[1])))
    buckets = [[] for _ in range(folds)]; totals = [0] * folds
    for size, g in sizes:
        j = int(np.argmin(totals)); buckets[j].extend(np.where(groups == g)[0]); totals[j] += size
    return [np.array(sorted(b)) for b in buckets]


def _SCORE(X, y):
    """A stand-in score for grading: how well the first two columns added together track the label."""
    return float(np.corrcoef(X[:, 0] + X[:, 1], y)[0, 1])


@P.task(4, "Permutation importance, measured on samples the model has not seen. Shuffle one column of X, score the model again, and report how much the score fell, averaged over `repeats` shuffles. "
           "`score` is a function of (X, y) that returns a number where higher is better. Return the mean drop, which can be negative when a feature carries nothing.",
        "Copy the matrix before shuffling, and use a fresh np.random.default_rng(seed + r) for each repeat.",
        cases(lambda score, X, y, j: permutation_drop(score, X, y, j),
              lambda: [(_SCORE, *_toy(0, 100, 4), 0), (_SCORE, *_toy(0, 100, 4), 3), (_SCORE, *_toy(1, 80, 5), 1)],
              label=lambda a: f"feature {a[3]} of {a[1].shape[1]}", **SOFT))
def permutation_drop(score, X, y, feature, repeats=10, seed=0):
    X = np.asarray(X, float); base = score(X, y); drops = []
    for r in range(repeats):
        shuffled = X.copy()
        shuffled[:, feature] = shuffled[np.random.default_rng(seed + r).permutation(len(X)), feature]
        drops.append(base - score(shuffled, y))
    return float(np.mean(drops))


# ------------------------------------------------------------------ cached experiments
def _forest(seed=0):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(400, random_state=seed, n_jobs=2, min_samples_leaf=3)


def validation_cascade(seed=0):
    """The same forest judged three ways: random folds, folds that keep each person together, and holding out a whole clinical centre. One row per scheme."""
    path = _cache("cascade.csv")
    if path.exists(): return pd.read_csv(path)
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X, y, subject, site, _ = load_microbiome(); rows = []

    def run(splits, name):
        got = [roc_auc_score(y[te], _forest(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in splits]
        rows.append(dict(scheme=name, auc=float(np.mean(got)), spread=float(np.std(got, ddof=1)), parts=len(got)))
    run(list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)), "random folds")
    folds = group_folds(subject, 5)
    run([(np.setdiff1d(np.arange(len(y)), f), f) for f in folds], "each person in one fold")
    sites = [s for s in np.unique(site) if y[site == s].sum() >= 5 and (1 - y[site == s]).sum() >= 5]
    run([(np.where(site != s)[0], np.where(site == s)[0]) for s in sites], "one centre held out")
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def model_comparison(seed=0):
    """Forest, boosting and penalised logistic regression, all judged with each person kept in one fold."""
    path = _cache("models.csv")
    if path.exists(): return pd.read_csv(path)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    X, y, subject, _, _ = load_microbiome(); folds = group_folds(subject, 5); rows = []
    makers = {"random forest": lambda: _forest(seed), "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=seed),
              "penalised logistic": lambda: LogisticRegression(alpha=1.0, max_iter=5000)}
    for name, make in makers.items():
        got = []
        for f in folds:
            tr = np.setdiff1d(np.arange(len(y)), f)
            got.append(roc_auc_score(y[f], make().fit(X[tr], y[tr]).predict_proba(X[f])[:, 1]))
        rows.append(dict(model=name, auc=float(np.mean(got)), spread=float(np.std(got, ddof=1))))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def importance_comparison(seed=0):
    """Both importance measures for every species, with two invented columns of pure noise added: one continuous, one binary.
    Returns (table, overlap, always_in_top_ten): the per-feature importances, the mean overlap of the top ten between folds, and the species in every fold's top ten."""
    path = _cache("importance.csv")
    X, y, subject, _, names = load_microbiome()
    r = np.random.default_rng(seed)
    Xn = np.column_stack([X, r.normal(size=len(y)), r.integers(0, 2, len(y)).astype(float)])
    labels = np.r_[names, ["NOISE continuous", "NOISE binary"]]
    folds = group_folds(subject, 5)
    if path.exists():
        d = pd.read_csv(path)
        return d, float(d.attrs.get("overlap", 0)) or _overlap(Xn, y, folds, labels)[0], _overlap(Xn, y, folds, labels)[1]
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    test = folds[0]; train = np.setdiff1d(np.arange(len(y)), test)
    forest = _forest(seed).fit(Xn[train], y[train])
    perm = permutation_importance(forest, Xn[test], y[test], n_repeats=20, random_state=seed, scoring="roc_auc", n_jobs=2)
    out = pd.DataFrame(dict(feature=labels, impurity=forest.feature_importances_, permutation=perm.importances_mean,
                            held_out_auc=roc_auc_score(y[test], forest.predict_proba(Xn[test])[:, 1])))
    out.to_csv(path, index=False)
    ov, always = _overlap(Xn, y, folds, labels)
    return out, ov, always


def _overlap(Xn, y, folds, labels, seed=0):
    """How much the top ten by impurity importance changes between folds."""
    import itertools
    tops = []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(y)), f)
        imp = _forest(seed).fit(Xn[tr], y[tr]).feature_importances_
        tops.append(set(labels[np.argsort(-imp)[:10]]))
    return float(np.mean([len(a & b) for a, b in itertools.combinations(tops, 2)])), sorted(set.intersection(*tops))
