"""P32: several causal variants, polygenic scores and Mendelian randomisation."""
import numpy as np
import pandas as pd
from scipy import special

from .. import data
from .core import cases, project, threshold
from .p25 import REAL_PAIRS, load_pair, load_region, marginal_effects

P = project("P32", "Beyond one causal variant",
            "Write the core of three methods that build on association statistics: fine-mapping with several causal variants (the 'sum of single effects' model), "
            "a polygenic score by clumping and by ridge regression, and the two basic estimators of Mendelian randomisation.", "32_susie_scores_mr")

SS18, TAF4B = REAL_PAIRS["SS18 and TAF4B"]


def standardised(gene, window=250_000):
    """Genotypes and expression for a gene's region, every column scaled to mean 0 and variance 1; positions and variant ids."""
    X, y, pos, ids, tss = load_region(gene, window); return (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std(), pos, ids


def people():
    """Sample names, and whether each is from the Yoruba (the one African population in these data; the IDs encode the population)."""
    ids = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t")["#IID"].to_numpy(); return ids, np.array([s.startswith("NA") and 18000 <= int(s[2:]) < 20000 for s in ids])


def credible_sets(alpha, X, coverage=0.95, purity=0.5, largest=200):
    """One credible set per row of alpha: the fewest variants whose probabilities add up to `coverage`. Sets whose variants are not all correlated with each other
    (smallest |r| below `purity`), or that are very large, describe no signal and are dropped."""
    sets = []
    for a in alpha:
        order = np.argsort(-a); k = int(np.searchsorted(np.cumsum(a[order]), coverage)) + 1; members = np.sort(order[:k])
        if k <= largest and (k == 1 or np.abs(np.corrcoef(X[:, members].T)).min() >= purity): sets.append(members)
    return sets


def planted(X, seed, n_causal=2, effect=0.45):
    """A trait with a few causal variants, chosen so that they are not in strong LD with each other, on real genotypes."""
    r = np.random.default_rng(seed); m = X.shape[1]; causal = [int(r.integers(m))]
    while len(causal) < n_causal:
        j = int(r.integers(m))
        if all(abs(np.corrcoef(X[:, j], X[:, c])[0, 1]) < 0.3 for c in causal): causal.append(j)
    y = X[:, causal] @ (effect * r.choice([-1, 1], n_causal)) + r.normal(0, 1, len(X)); return (y - y.mean()) / y.std(), causal


def _small(seed, n=150, m=40):
    r = np.random.default_rng(seed); X = r.normal(0, 1, (n, m)); X[:, 1] = X[:, 0] + r.normal(0, 0.3, n); X = (X - X.mean(0)) / X.std(0); y = 0.5 * X[:, 0] + r.normal(0, 1, n); return X, y - y.mean()


def _single_cases():
    X, y = _small(0); Xr, yr, _, _ = standardised(SS18); return [(X, y, 1.0, 0.1), (X, y, float(y.var()), 1.0), (Xr, yr, 1.0, 0.1), (Xr, yr - Xr[:, 0] * 0.1, 0.8, 0.02)]


@P.task(5, "The single-effect regression: assume exactly one variant has an effect on `r`, drawn from a normal prior with variance `prior_var`; the noise has variance `sigma2`. "
           "Return (alpha, mean): for every column of `X`, the posterior probability that it is the one, and the posterior mean of its effect if it is. "
           "With b = x·r / x·x and s² = sigma2 / x·x: log BF = ½·log(s²/(s² + W)) + ½·(b²/s²)·W/(s² + W); alpha is the Bayes factors normalised to sum to 1; the posterior mean is b·W/(W + s²).",
        "Vectorise over the columns. Normalise on the log scale (scipy.special.logsumexp), because the Bayes factors of a strong signal overflow.",
        cases(lambda *a: single_effect(*a), _single_cases, same=lambda a, b: np.allclose(a[0], b[0], atol=1e-8) and np.allclose(a[1], b[1], atol=1e-8), label=lambda a: f"{a[0].shape[1]} variants, sigma2 = {a[2]:.2g}, prior variance {a[3]}"))
def single_effect(X, r, sigma2, prior_var):
    xx = (X ** 2).sum(0); b = X.T @ r / xx; s2 = sigma2 / xx
    log_bf = 0.5 * np.log(s2 / (s2 + prior_var)) + 0.5 * b ** 2 / s2 * prior_var / (s2 + prior_var)
    return np.exp(log_bf - special.logsumexp(log_bf)), b * prior_var / (prior_var + s2)


def _susie_quality(fn):
    X = standardised(SS18)[0]; found = planted_total = false_sets = total_sets = 0
    for seed in range(12):
        y, causal = planted(X, seed); alpha = np.asarray(fn(X.copy(), y.copy(), 5, 0.1))
        if alpha.shape != (5, X.shape[1]) or not np.allclose(alpha.sum(1), 1, atol=1e-6): raise ValueError("Return an array with one row per effect (5) and one column per variant; every row sums to 1.")
        sets = credible_sets(alpha, X); found += sum(any(c in s for s in sets) for c in causal); planted_total += len(causal)
        false_sets += sum(not any(c in s for c in causal) for s in sets); total_sets += len(sets)
    return found / planted_total - false_sets / max(total_sets, 1)


@P.task(7, "Fit the sum of single effects: the trait is the sum of `L` effects, each on one unknown variant. Start with all effects at zero. Repeat: for each effect in turn, subtract the current fit of all the other effects from `y`, "
           "run `single_effect` on what is left (with sigma2 = the variance of y minus the whole current fit), and set this effect's coefficients to alpha × mean. Stop when no coefficient changes by more than 1e-4, or after 100 rounds. "
           "Return the L × variants array of alpha. Graded on real genotypes with two planted causal variants, twelve times: the share of planted variants inside a 95% credible set, minus the share of credible sets that hold none.",
        "Keep an L × variants array B of coefficients; the fit is X @ B.sum(0). Effects that find nothing end with a flat alpha, and their credible sets are dropped as impure: that is how the method chooses the number of signals.",
        threshold(_susie_quality, 0.65, 0.5, text="{:.2f}"))
def susie(X, y, L=5, prior_var=0.1):
    B = np.zeros((L, X.shape[1])); alpha = np.full(B.shape, 1 / X.shape[1])
    for _ in range(100):
        old = B.copy()
        for l in range(L):
            others = X @ (B.sum(0) - B[l]); sigma2 = np.var(y - others - X @ B[l])
            alpha[l], mean = single_effect(X, y - others, sigma2, prior_var); B[l] = alpha[l] * mean
        if np.abs(B - old).max() < 1e-4: break
    return alpha


def _clump_cases():
    X, y = _small(1); z = np.divide(*marginal_effects(X, y)); Xr, yr, _, _ = standardised(SS18); zr = np.divide(*marginal_effects(Xr, yr))
    return [(z, X, 0.2, 2.0), (z, X, 0.9, 0.0), (zr, Xr, 0.1, 3.0), (zr, Xr, 0.5, 5.0)]


@P.task(4, "Clumping: go through the variants with |z| of at least `min_z` from the strongest down. Keep a variant if its squared correlation with every variant already kept is below `r2`. Return the list of kept column numbers, strongest first.",
        "Sort by −|z|. For each candidate, correlate its column with the kept columns only: there is no need for the full correlation matrix.",
        cases(lambda *a: clump(*a), _clump_cases, same=lambda a, b: list(a) == list(b), label=lambda a: f"{len(a[0])} variants, r² below {a[2]}, |z| at least {a[3]}"))
def clump(z, X, r2=0.1, min_z=0.0):
    kept = []; Z = (X - X.mean(0)) / X.std(0)
    for j in np.argsort(-np.abs(z), kind="stable"):
        if abs(z[j]) < min_z: break
        if not kept or ((Z[:, kept].T @ Z[:, j] / len(Z)) ** 2).max() < r2: kept.append(int(j))
    return kept


def _ridge_cases():
    X, y = _small(2); Xr, yr, _, _ = standardised(SS18); return [(X, y, 1.0), (X, y, 100.0), (Xr[:300], yr[:300], 50.0), (Xr[:300], yr[:300], 2000.0)]


@P.task(4, "Ridge regression: return the weights w that minimise |y − Xw|² + lam·|w|². The real cases have 300 people and over 2,000 variants.",
        "w = Xᵀ (X Xᵀ + lam·I)⁻¹ y needs a matrix of size people × people only. np.linalg.solve, not an explicit inverse.",
        cases(lambda *a: ridge_weights(*a), _ridge_cases, same=lambda a, b: np.allclose(a, b, atol=1e-7), label=lambda a: f"{a[0].shape[0]} people, {a[0].shape[1]} variants, lam = {a[2]}"))
def ridge_weights(X, y, lam):
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(len(X)), y)


@P.task(3, "Mendelian randomisation with one variant. `b_zx` ± `se_zx` is the variant's effect on the exposure, `b_zy` ± `se_zy` on the outcome, from independent estimates. "
           "Return (estimate, standard error) of the effect of the exposure on the outcome: the ratio b_zy / b_zx, with the first-order (delta method) standard error sqrt(se_zy²/b_zx² + b_zy²·se_zx²/b_zx⁴).",
        "Two lines.", cases(lambda *a: wald_ratio(*a), [(0.5, 0.05, 0.1, 0.02), (0.2, 0.1, -0.3, 0.1), (-1.0, 0.01, 0.0, 0.05), (0.8, 0.03, 0.4, 0.04)]))
def wald_ratio(b_zx, se_zx, b_zy, se_zy):
    return b_zy / b_zx, float(np.sqrt(se_zy ** 2 / b_zx ** 2 + b_zy ** 2 * se_zx ** 2 / b_zx ** 4))


def _ivw_cases():
    r = np.random.default_rng(3); out = []
    for k, slope in ((3, 0.5), (20, -0.2), (60, 0.0)):
        bx = r.normal(0.2, 0.08, k); se = r.uniform(0.01, 0.05, k); out.append((bx, slope * bx + r.normal(0, se), se))
    return out


@P.task(4, "Mendelian randomisation with several independent variants: the inverse-variance weighted estimate. `b_x` and `b_y` are the variants' effects on exposure and outcome, `se_y` the standard errors of `b_y`. "
           "Return (estimate, standard error): the slope of a regression of b_y on b_x through the origin with weights 1/se_y², and its standard error sqrt(1 / Σ b_x²/se_y²).",
        "estimate = Σ b_x·b_y/se_y² ÷ Σ b_x²/se_y².", cases(lambda *a: ivw(*a), _ivw_cases, label=lambda a: f"{len(a[0])} variants"))
def ivw(b_x, b_y, se_y):
    w = b_x ** 2 / se_y ** 2; return float((b_x * b_y / se_y ** 2).sum() / w.sum()), float(np.sqrt(1 / w.sum()))
