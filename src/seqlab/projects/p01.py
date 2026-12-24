"""P01: the statistics every later notebook leans on."""
import numpy as np
from scipy import optimize, special

from .core import cases, project

P = project("P01", "A small statistics toolkit",
            "Four functions that the rest of the course uses again and again: the negative binomial for counts, its dispersion fitted by maximum likelihood, "
            "the Benjamini-Hochberg correction, and Bayes' rule for a test result.", "01_probability_toolkit")


@P.task(3, "Return the log probability of a count `k` under a negative binomial with mean `mu` and dispersion `alpha` (variance = mu + alpha·mu²). `k` may be an array.",
        "With r = 1/alpha: log Γ(k + r) − log Γ(r) − log Γ(k + 1) + r·log(r / (r + mu)) + k·log(mu / (r + mu)). scipy.special.gammaln is log Γ.",
        cases(lambda *a: nb_logpmf(*a), [(0, 5.0, 0.2), (7, 5.0, 0.2), (np.arange(0, 40, 3), 12.0, 0.8), (np.array([100, 250]), 180.0, 0.05)]))
def nb_logpmf(k, mu, alpha):
    r = 1 / alpha
    return special.gammaln(k + r) - special.gammaln(r) - special.gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu))


def _dispersion(fn):
    worst = 0; rows = []
    for seed, (mu, alpha) in enumerate(((20, 0.1), (50, 0.5), (8, 1.0))):
        x = np.random.default_rng(seed).negative_binomial(1 / alpha, 1 / (1 + alpha * mu), 3000); got = float(fn(x)); worst = max(worst, abs(got - alpha) / alpha); rows.append(f"truth {alpha}: {got:.3f}")
    return (1.0 if worst < 0.15 else 0.5 if worst < 0.4 else 0.0), "Simulated counts. " + "; ".join(rows) + ". Full marks within 15% of the truth."


@P.task(4, "Given an array of counts from one negative binomial, return the maximum-likelihood dispersion `alpha`, taking the sample mean as `mu`.",
        "Sum nb_logpmf over the counts for a trial alpha and let scipy.optimize.minimize_scalar find the best one. Search on log(alpha) so that it stays positive.", _dispersion)
def fit_dispersion(counts):
    counts = np.asarray(counts); mu = counts.mean()
    best = optimize.minimize_scalar(lambda la: -nb_logpmf(counts, mu, np.exp(la)).sum(), bounds=(-10, 5), method="bounded")
    return float(np.exp(best.x))


def _pvals():
    r = np.random.default_rng(0); return [(np.r_[r.uniform(0, 1, 40), r.uniform(0, 0.001, 10)],), (np.array([0.01, 0.04, 0.03, 0.5]),), (np.array([0.2]),), (r.uniform(0, 1, 200),)]


@P.task(3, "Return Benjamini-Hochberg adjusted p-values, in the order of the input.",
        "Sort, multiply the i-th smallest by m / i, then make the result monotone from the largest downwards (np.minimum.accumulate on the reversed array), and cap at 1.",
        cases(lambda p: bh_adjust(p), _pvals, label=lambda a: f"{len(a[0])} p-values"))
def bh_adjust(p):
    p = np.asarray(p, float); order = np.argsort(p); ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p)); out[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1]); return out


@P.task(2, "A test has the given sensitivity and specificity. Return the probability that a positive result is a true positive, when a fraction `prior` of what is tested is truly positive.",
        "Bayes: true positives / all positives = prior·sens / (prior·sens + (1 − prior)·(1 − spec)).",
        cases(lambda *a: positive_predictive_value(*a), [(0.01, 0.99, 0.99), (0.001, 0.95, 0.999), (0.5, 0.8, 0.9), (1e-6, 0.999, 0.9999)]))
def positive_predictive_value(prior, sensitivity, specificity):
    return prior * sensitivity / (prior * sensitivity + (1 - prior) * (1 - specificity))
