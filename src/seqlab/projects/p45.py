"""P45: heritability from genotypes: relatedness matrices, Haseman-Elston regression, REML, and LD score regression from summary statistics."""
import numpy as np
import pandas as pd

from .. import data, io
from .core import cases, project

P = project("P45", "Estimating heritability",
            "Genotypes of 445 people along chromosome 18 and the expression of its 301 genes. Build a relatedness matrix from variants, estimate the share of variance it explains in two ways, "
            "compute LD scores, and recover heritability from association statistics alone.", "45_heritability")


def _residual(M, C):
    X = np.c_[np.ones(len(C)), C]; return M - X @ np.linalg.lstsq(X, M, rcond=None)[0]


def load_chr18(every=8):
    """GEUVADIS chromosome 18. Returns a dictionary: `Z` (people × variants, every `every`-th variant, covariates removed, each column mean 0 and variance 1), `Z_raw` (the same without removing covariates),
    `pos`, `Y` and `Y_raw` (genes × people, expression with and without covariates removed, each gene mean 0 and variance 1), `genes`, `tss`. Built once and kept next to the downloads."""
    cache = data.DATA_DIR / f"geuvadis_chr18_every{every}.npz"
    if not cache.exists():
        people = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t")["#IID"].tolist(); var = pd.read_csv(data.fetch("geuvadis_pvar"), sep="\t", comment="#", header=None, usecols=[1], names=["pos"])
        idx = np.arange(0, len(var), every); G = np.asarray(io.Pgen(data.fetch("geuvadis_pgen")).read(idx), float); G = G if G.shape[0] == len(people) else G.T; ok = ~np.isnan(G).any(0) & (G.std(0) > 0); G = G[:, ok]
        expr = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); expr = expr[expr["#chr"] == "chr18"]; Y = expr[people].to_numpy(float).T; cov = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[people].to_numpy(float).T
        scale = lambda M: (M - M.mean(0)) / M.std(0)
        np.savez_compressed(cache, Z=scale(_residual(scale(G), cov)).astype(np.float32), Z_raw=scale(G).astype(np.float32), pos=var.pos.to_numpy()[idx][ok], Y=scale(_residual(Y, cov)).T.astype(np.float32), Y_raw=scale(Y).T.astype(np.float32),
                            genes=expr.gene_id.str.split(".").str[0].to_numpy().astype(str), tss=expr.end.to_numpy())
    z = np.load(cache); return {k: (z[k].astype(float) if z[k].dtype == np.float32 else z[k]) for k in z.files}


def cis_estimates(kind="corrected", window=1_000_000, seed=0):
    """Cis-heritability of every chromosome-18 gene from the variants within `window` of its start. `kind` is "corrected" (covariates removed), "uncorrected", or "permuted" (corrected data with the people shuffled in the expression, so that nothing is heritable).
    Returns a table with `gene`, `variants`, `he` (Haseman-Elston), `reml` and `top_r2` (squared correlation with the best single variant). Computed once and kept."""
    cache = data.DATA_DIR / f"geuvadis_cis_h2_{kind}_{window}_{seed}.csv"
    if not cache.exists():
        d = load_chr18(); Z = d["Z_raw"] if kind == "uncorrected" else d["Z"]; Y = d["Y_raw"] if kind == "uncorrected" else d["Y"]
        if kind == "permuted": Y = Y[:, np.random.default_rng(seed).permutation(Y.shape[1])]
        rows = []
        for g in range(len(Y)):
            near = np.abs(d["pos"] - d["tss"][g]) < window
            if near.sum() < 50: continue
            K = grm(Z[:, near]); rows.append(dict(gene=d["genes"][g], variants=int(near.sum()), he=haseman_elston(K, Y[g]), reml=reml_h2(K, Y[g]), top_r2=float(((Z[:, near].T @ Y[g] / len(Y[g])) ** 2).max())))
        pd.DataFrame(rows).to_csv(cache, index=False)
    return pd.read_csv(cache)


def _genotypes(seed, n=60, m=200, blocks=20):
    r = np.random.default_rng(seed); base = r.normal(0, 1, (n, blocks)); Z = np.repeat(base, m // blocks, 1) * 0.8 + r.normal(0, 0.6, (n, m)); return (Z - Z.mean(0)) / Z.std(0)


def _trait(seed, h2=0.5, n=60, m=200):
    r = np.random.default_rng(seed + 100); Z = _genotypes(seed, n, m); g = Z @ r.normal(0, 1, m); y = np.sqrt(h2) * (g - g.mean()) / g.std() + np.sqrt(1 - h2) * r.normal(0, 1, n); return Z, (y - y.mean()) / y.std()


@P.task(2, "The genetic relatedness matrix. `Z` is people × variants with every column standardised (mean 0, variance 1). Return Z·Zᵀ divided by the number of variants: a people × people matrix whose entry (i, j) is the average product of the two people's standardised genotypes.",
        "One line.", cases(lambda Z: grm(Z), lambda: [(_genotypes(0),), (_genotypes(1, 8, 40, 4),), (np.array([[1.0, -1], [-1, 1], [0, 0]]),)], label=lambda a: f"{a[0].shape[0]} people, {a[0].shape[1]} variants"))
def grm(Z):
    Z = np.asarray(Z, float); return Z @ Z.T / Z.shape[1]


@P.task(3, "Haseman-Elston regression. `K` is a relatedness matrix and `y` a standardised trait. Over all pairs of different people (i < j), regress the product y_i·y_j on K_ij through the origin, and return the slope: Σ K_ij·y_i·y_j / Σ K_ij².",
        "i, j = np.triu_indices(len(y), 1).", cases(lambda K, y: haseman_elston(K, y), lambda: [(lambda Z, y: (grm(Z), y))(*_trait(0)), (lambda Z, y: (grm(Z), y))(*_trait(1, 0.0)), (np.array([[1, 0.5, 0], [0.5, 1, 0.2], [0, 0.2, 1]]), np.array([1.0, 0.5, -1.5]))], label=lambda a: f"{len(a[1])} people"))
def haseman_elston(K, y):
    i, j = np.triu_indices(len(y), 1); k = np.asarray(K)[i, j]; y = np.asarray(y, float)
    return float((k * y[i] * y[j]).sum() / (k * k).sum())


@P.task(5, "Restricted-style maximum likelihood on a grid. Model: y ~ Normal(0, σ²·(h·K + (1 − h)·I)). With the eigen-decomposition K = U·diag(s)·Uᵀ and ỹ = Uᵀy, the variances are v_i = h·s_i + (1 − h), and after maximising over σ² the log-likelihood is "
           "−½·(Σ log v_i + n·log(mean(ỹ_i² / v_i))). Evaluate it for h = 0, 0.001, …, 0.999 and return the h with the largest value.",
        "np.linalg.eigh(K) once; then a vectorised grid: v = h[:, None] * s + (1 − h[:, None]).", cases(lambda K, y: reml_h2(K, y), lambda: [(lambda Z, y: (grm(Z), y))(*_trait(0)), (lambda Z, y: (grm(Z), y))(*_trait(1, 0.0)), (lambda Z, y: (grm(Z), y))(*_trait(2, 0.9, 120))], label=lambda a: f"{len(a[1])} people"))
def reml_h2(K, y):
    s, U = np.linalg.eigh(np.asarray(K, float)); yt = (U.T @ np.asarray(y, float)) ** 2; h = np.arange(1000) / 1000; v = np.clip(h[:, None] * s + (1 - h[:, None]), 1e-12, None)
    return float(h[np.argmax(-0.5 * (np.log(v).sum(1) + len(y) * np.log((yt / v).mean(1))))])


def _ld_case(seed, n=80, m=120): Z = _genotypes(seed, n, m, 12); return Z, np.sort(np.random.default_rng(seed).integers(0, 50_000, m)), 5_000


@P.task(4, "LD scores. `Z` is people × variants (standardised), `pos` the sorted positions and `window` a distance. For each variant j return the sum, over all variants k within `window` of it (itself included), of the adjusted squared correlation "
           "r²_jk − (1 − r²_jk)/(n − 2), where n is the number of people. The adjustment removes the upward bias of r² in a small sample.",
        "R = Z.T @ Z / n gives all correlations at this size; mask with np.abs(pos[:, None] − pos[None, :]) <= window.", cases(lambda Z, p, w: ld_scores(Z, p, w), lambda: [_ld_case(0), _ld_case(1, 40, 60), (lambda Z, p, w: (Z, p, 10 ** 9))(*_ld_case(2, 50, 36))], label=lambda a: f"{a[0].shape[1]} variants"))
def ld_scores(Z, pos, window):
    Z = np.asarray(Z, float); n, m = Z.shape; pos = np.asarray(pos); out = np.zeros(m); step = 2000
    for a in range(0, m, step):
        b = min(a + step, m); lo, hi = np.searchsorted(pos, pos[a] - window), np.searchsorted(pos, pos[b - 1] + window, side="right"); r2 = (Z[:, a:b].T @ Z[:, lo:hi] / n) ** 2
        out[a:b] = ((r2 - (1 - r2) / (n - 2)) * (np.abs(pos[a:b, None] - pos[None, lo:hi]) <= window)).sum(1)
    return out


def _chi_case(seed, m=3000, n=5000, h2=0.4, intercept=1.0): r = np.random.default_rng(seed); ld = r.gamma(2, 20, m); return (intercept + n * h2 * ld / m) * r.chisquare(1, m), ld, n


@P.task(3, "LD score regression. `chi2` holds the association statistic of every variant, `ld` its LD score and `n` the number of people. The expected statistic is intercept + n·h²·ld / M, with M the number of variants. "
           "Fit a straight line of chi2 on ld by least squares and return (intercept, h²).",
        "np.polyfit(ld, chi2, 1) gives (slope, intercept); h² = slope · M / n.", cases(lambda c, l, n: ldsc(c, l, n), lambda: [_chi_case(0), _chi_case(1, 500, 300, 0.8, 1.3), (np.array([1.0, 2.0, 3.0]), np.array([0.0, 10.0, 20.0]), 30)], label=lambda a: f"{len(a[0])} variants, n = {a[2]}"))
def ldsc(chi2, ld, n):
    slope, intercept = np.polyfit(np.asarray(ld, float), np.asarray(chi2, float), 1)
    return float(intercept), float(slope * len(ld) / n)
