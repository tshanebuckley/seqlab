"""P46: regularised regression on omics data: ridge in the SVD basis, the lasso by coordinate descent, and what a sparse signature is worth."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, close, project

P = project("P46", "Ridge, lasso and the elastic net",
            "Predicting each of 142 proteins from 200 mRNA measurements in 150 TCGA breast tumours. Write ridge in closed form and read its shrinkage off the singular values, "
            "write the lasso yourself by coordinate descent, and measure how stable a sparse signature really is.",
            "46_regularised_regression")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def _cache(name):
    folder = data.DATA_DIR / "ml"; folder.mkdir(parents=True, exist_ok=True); return folder / name


def load_layers():
    """The training cohort as two matrices: 200 mRNA and 142 proteins on the same 150 tumours, plus the subtype."""
    import rdata
    tr = rdata.read_rda(data.fetch("breast_tcga"))["breast.TCGA"]["data.train"]

    def block(key):
        a = tr[key]; return pd.DataFrame(np.asarray(a), columns=list(a.coords[a.dims[1]].values))
    return block("mrna"), block("protein"), np.array([str(v) for v in np.asarray(tr["subtype"])])


def _demo(seed=0, n=60, p=12):
    r = np.random.default_rng(seed); X = r.normal(size=(n, p))
    y = X[:, 0] * 2 - X[:, 3] + r.normal(scale=0.5, size=n)
    return X - X.mean(0), y - y.mean()


# ------------------------------------------------------------------ tasks
@P.task(3, "Centre and scale. Return (Z, centre, scale): every column of Z has mean 0 and standard deviation 1 (population form, ddof=0), and the two vectors used, so that the same transformation can be applied to new samples. "
           "A column with no variation keeps a scale of 1 rather than dividing by zero. Regularisation penalises coefficients, so features measured on different scales are penalised unequally unless this is done first.",
        "np.where(sd == 0, 1.0, sd) keeps the constant columns finite.",
        cases(lambda X: standardise(X), lambda: [(_demo()[0],), (np.array([[1.0, 5], [3, 5], [5, 5]]),), (_demo(2, 40, 30)[0],)],
              label=lambda a: f"{a[0].shape[0]} by {a[0].shape[1]}", **SOFT))
def standardise(X):
    X = np.asarray(X, float); centre = X.mean(0); scale = X.std(0)
    scale = np.where(scale == 0, 1.0, scale)
    return (X - centre) / scale, centre, scale


@P.task(4, "Ridge regression in closed form. With X centred and y centred, minimise ||y - Xb||^2 + lam ||b||^2, whose solution is b = (X^T X + lam I)^-1 X^T y. "
           "Return the coefficient vector. Unlike least squares this is defined even when there are more features than samples, because adding lam to the diagonal makes the matrix invertible.",
        "np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y).",
        cases(lambda X, y, lam: ridge_fit(X, y, lam), lambda: [(*_demo(), 1.0), (*_demo(1), 100.0), (*_demo(3, 20, 40), 5.0)],
              label=lambda a: f"{a[0].shape[0]} samples, {a[0].shape[1]} features, lam {a[2]:g}", **SOFT))
def ridge_fit(X, y, lam):
    X = np.asarray(X, float); y = np.asarray(y, float)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


@P.task(4, "What ridge actually does, read off the singular values. Write X = U S V^T. The fitted values are then sum_i u_i (d_i^2 / (d_i^2 + lam)) u_i^T y, so each direction of the data is kept in proportion to that factor. "
           "Return (factors, effective_df): one factor per singular value, and their sum, which is the effective number of parameters the fit uses. At lam = 0 every factor is 1 and the effective degrees of freedom equal the rank.",
        "np.linalg.svd(X, full_matrices=False) gives the singular values as the second return value.",
        cases(lambda X, lam: shrinkage(X, lam), lambda: [(_demo()[0], 1.0), (_demo()[0], 1000.0), (_demo(4, 25, 50)[0], 10.0)],
              label=lambda a: f"{a[0].shape[1]} features, lam {a[1]:g}", **SOFT))
def shrinkage(X, lam):
    d = np.linalg.svd(np.asarray(X, float), compute_uv=False)
    f = d ** 2 / (d ** 2 + lam)
    return f, float(f.sum())


@P.task(3, "The soft-thresholding operator, which is the whole difference between ridge and the lasso. Return sign(z) * max(|z| - t, 0): values smaller than the threshold are set exactly to zero and the rest are pulled towards it by t. "
           "This is the solution of minimising (z - b)^2 / 2 + t |b| over b.",
        "np.sign(z) * np.maximum(np.abs(z) - t, 0).",
        cases(lambda z, t: soft_threshold(z, t), lambda: [(np.array([-3.0, -0.4, 0.0, 0.4, 3.0]), 0.5), (np.linspace(-2, 2, 9), 1.0), (np.array([5.0]), 0.0)],
              label=lambda a: f"threshold {a[1]:g}", **SOFT))
def soft_threshold(z, t):
    z = np.asarray(z, float)
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


@P.task(6, "The lasso, by coordinate descent. Minimise ||y - Xb||^2 / (2n) + lam ||b||_1 with X standardised and y centred. Cycle over the features; for each one, compute the partial residual r = y - Xb + x_j b_j, "
           "then set b_j = soft_threshold(x_j . r / n, lam) / (x_j . x_j / n). Start from zeros, run `sweeps` full cycles, and return the coefficients. "
           "Coordinate descent works here because the penalty is separable: with every other coefficient fixed, one coordinate has the closed-form answer above.",
        "Keep a running fitted vector and update it as each coefficient changes, rather than recomputing X @ b every time.",
        cases(lambda X, y, lam: lasso_fit(X, y, lam), lambda: [(*_demo(), 0.05), (*_demo(1), 0.3), (*_demo(5, 30, 25), 0.1)],
              label=lambda a: f"{a[0].shape[1]} features, lam {a[2]:g}", **SOFT))
def lasso_fit(X, y, lam, sweeps=200, tol=1e-10):
    X = np.asarray(X, float); y = np.asarray(y, float); n, p = X.shape
    b = np.zeros(p); fitted = np.zeros(n); norms = (X ** 2).sum(0) / n
    for _ in range(sweeps):
        most = 0.0
        for j in range(p):
            if norms[j] == 0: continue
            partial = y - fitted + X[:, j] * b[j]
            new = float(soft_threshold(np.array([X[:, j] @ partial / n]), lam)[0] / norms[j])
            if new != b[j]:
                fitted = fitted + X[:, j] * (new - b[j]); most = max(most, abs(new - b[j])); b[j] = new
        if most < tol: break
    return b


@P.task(3, "The coefficient of determination on held-out samples: 1 - sum (y - yhat)^2 / sum (y - mean(y))^2, with the mean taken over the samples being scored. "
           "It is negative whenever the model predicts worse than simply answering with the mean, which happens often in this notebook and is not a bug.",
        "Two sums.",
        cases(lambda t, p: r2(t, p), lambda: [(np.array([1.0, 2, 3, 4]), np.array([1.1, 1.9, 3.2, 3.7])), (np.array([1.0, 2, 3]), np.array([2.0, 2, 2])), (np.array([1.0, 2, 3]), np.array([3.0, 2, 1]))],
              label=lambda a: f"{len(a[0])} samples", **SOFT))
def r2(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    return float(1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum())


# ------------------------------------------------------------------ cached experiments
def protein_r2(folds=5, seed=0):
    """Cross-validated R2 for predicting each protein from all 200 mRNA measurements, with ridge, the lasso and the elastic net. One row per protein."""
    path = _cache(f"protein_r2_{folds}_{seed}.csv")
    if path.exists(): return pd.read_csv(path)
    from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    mrna, prot, _ = load_layers(); X = standardise(mrna.to_numpy(float))[0]
    kf = KFold(folds, shuffle=True, random_state=seed); rows = []
    for name in prot.columns:
        y = prot[name].to_numpy(float); y = (y - y.mean()) / y.std()
        rows.append(dict(protein=name,
                         ridge=float(cross_val_score(RidgeCV(alphas=np.logspace(-2, 4, 25)), X, y, cv=kf, scoring="r2").mean()),
                         lasso=float(cross_val_score(LassoCV(cv=4, random_state=seed, max_iter=20000), X, y, cv=kf, scoring="r2").mean()),
                         enet=float(cross_val_score(ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=4, random_state=seed, max_iter=20000), X, y, cv=kf, scoring="r2").mean())))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def bootstrap_selection(protein="ER-alpha", draws=60, seed=0):
    """Refit the lasso on `draws` bootstrap resamples and count how often each gene is kept. Returns (frequencies, alpha, kept_on_full_data)."""
    path = _cache(f"bootstrap_{protein}_{draws}_{seed}.csv")
    from sklearn.linear_model import Lasso, LassoCV
    mrna, prot, _ = load_layers(); X = standardise(mrna.to_numpy(float))[0]
    y = prot[protein].to_numpy(float); y = (y - y.mean()) / y.std()
    full = LassoCV(cv=5, random_state=seed, max_iter=20000).fit(X, y)
    if path.exists(): return pd.read_csv(path), float(full.alpha_), int((full.coef_ != 0).sum())
    counts = np.zeros(X.shape[1])
    for b in range(draws):
        i = np.random.default_rng(seed + b).choice(len(y), len(y), replace=True)
        counts += Lasso(alpha=full.alpha_, max_iter=20000).fit(X[i], y[i]).coef_ != 0
    out = pd.DataFrame(dict(gene=mrna.columns, frequency=counts / draws, full_fit=full.coef_ != 0)).sort_values("frequency", ascending=False)
    out.to_csv(path, index=False); return out, float(full.alpha_), int((full.coef_ != 0).sum())


def lasso_path(protein="ER-alpha", n_lambdas=25, low=-2.6, high=-0.4):
    """The coefficients along a grid of penalties, from the coordinate-descent lasso here. Returns (lambdas, coefficients, gene names)."""
    path = _cache(f"lasso_path_{protein}_{n_lambdas}.npz")
    mrna, prot, _ = load_layers()
    if path.exists():
        z = np.load(path); return z["lams"], z["coefs"], np.array(mrna.columns)
    X = standardise(mrna.to_numpy(float))[0]; y = prot[protein].to_numpy(float); y = (y - y.mean()) / y.std()
    lams = np.logspace(low, high, n_lambdas)
    coefs = np.array([lasso_fit(X, y, lam) for lam in lams])
    np.savez_compressed(path, lams=lams, coefs=coefs); return lams, coefs, np.array(mrna.columns)


def twin_demo(noise=0.1, draws=200, lam=0.08, seed=0):
    """A constructed pair. Take one real gene, add a near-copy of it, and refit on resamples: the lasso puts the weight on one or the other, ridge splits it between them.
    Returns a table with one row per resample holding both coefficients from each method."""
    path = _cache(f"twins_{draws}_{noise}_{lam}.csv")
    mrna, prot, _ = load_layers()
    if path.exists():
        d = pd.read_csv(path); return d, str(d.gene.iloc[0])
    x = standardise(mrna.to_numpy(float))[0]; y = prot["ER-alpha"].to_numpy(float); y = (y - y.mean()) / y.std()
    j = int(np.argmax(np.abs([np.corrcoef(x[:, c], y)[0, 1] for c in range(x.shape[1])])))
    rows = []
    for b in range(draws):
        r = np.random.default_rng(seed + b)
        twin = x[:, j] + r.normal(scale=noise, size=len(y))
        z = standardise(np.column_stack([x[:, j], twin, np.delete(x, j, axis=1)]))[0]
        i = r.choice(len(y), len(y), replace=True)
        lasso = lasso_fit(z[i], y[i] - y[i].mean(), lam)
        ridge = ridge_fit(z[i], y[i] - y[i].mean(), lam * len(y))
        rows.append(dict(draw=b, lasso_a=lasso[0], lasso_b=lasso[1], ridge_a=ridge[0], ridge_b=ridge[1],
                         correlation=float(np.corrcoef(x[:, j], twin)[0, 1])))
    out = pd.DataFrame(rows); out["gene"] = mrna.columns[j]; out.to_csv(path, index=False); return out, str(mrna.columns[j])
