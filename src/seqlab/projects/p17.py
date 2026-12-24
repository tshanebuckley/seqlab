"""P17: checks on depth, evenness, strand and design."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P17", "Can you trust it? Four checks",
            "Downsample counts correctly, measure how unevenly a genome is covered, score strand bias at a variant, and put a number on confounding between batch and condition.", "17_can_you_trust_it")


def _thin(fn):
    r = np.random.default_rng(0); c = np.r_[np.full(4000, 100), r.poisson(20, 4000), np.zeros(50, int)]; out = np.asarray(fn(c.copy(), 0.3, np.random.default_rng(1)))
    if out.shape != c.shape or (out < 0).any() or (out > c).any() or not np.allclose(out, np.round(out)): return 0.0, "Return whole numbers between 0 and the original count, one per input."
    mean, var = out[:4000].mean(), out[:4000].var()
    if abs(mean - 30) > 0.5: return 0.0, f"Counts of 100 thinned to 30% average {mean:.1f}; expected 30."
    if not 17 < var < 25: return 0.0, f"Counts of 100 thinned to 30% have variance {var:.1f}. Keeping each read with probability 0.3 gives 100 × 0.3 × 0.7 = 21. Multiplying and rounding gives 0, which makes downsampled data look far too precise."
    return 1.0, f"Counts of 100 thinned to 30%: mean {mean:.1f}, variance {var:.1f} (binomial: 30 and 21)."


@P.task(4, "Downsample an array of counts to a `fraction` of the reads, as if each read had been kept independently with that probability. Use the generator `rng`. Return whole numbers.",
        "rng.binomial(counts, fraction). Multiplying by the fraction and rounding gets the mean right and the noise wrong.", _thin)
def thin_counts(counts, fraction, rng):
    return rng.binomial(np.asarray(counts, int), fraction)


def _depths():
    r = np.random.default_rng(0); return [(r.poisson(30, 5000).astype(float),), (np.full(100, 7.0),), (np.r_[np.zeros(99), 500.0],), (r.negative_binomial(2, 0.05, 5000).astype(float),)]


@P.task(4, "Return the Gini coefficient of an array of depths: 0 if every position has the same depth, close to 1 if a few positions hold all the reads.",
        "Sort the values. With x sorted and i = 1…n: G = 2·Σ i·xᵢ / (n·Σ xᵢ) − (n + 1) / n. It is also 1 minus twice the area under the Lorenz curve.",
        cases(lambda d: gini(d), _depths, label=lambda a: f"{len(a[0])} positions"))
def gini(depth):
    x = np.sort(np.asarray(depth, float)); n = len(x); return float(2 * (np.arange(1, n + 1) * x).sum() / (n * x.sum()) - (n + 1) / n)


@P.task(3, "Return the FisherStrand score of a variant: −10·log10 of the two-sided Fisher exact p-value of the 2 × 2 table of reference and alternative reads on the forward and reverse strands.",
        "scipy.stats.fisher_exact([[ref_fwd, ref_rev], [alt_fwd, alt_rev]])[1]. High values mean the alternative allele is seen mostly on one strand, the mark of an artefact.",
        cases(lambda *a: fisher_strand(*a), [(20, 20, 10, 10), (25, 25, 14, 0), (40, 2, 3, 12), (5, 5, 1, 1), (100, 100, 30, 5)]))
def fisher_strand(ref_fwd, ref_rev, alt_fwd, alt_rev):
    return float(-10 * np.log10(stats.fisher_exact([[ref_fwd, ref_rev], [alt_fwd, alt_rev]])[1]))


def _designs():
    return [(np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 1, 1, 0, 0, 1, 1])), (np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 0, 1, 1, 1])), (np.array([0, 0, 0, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 1])),
            (np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]), np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1]))]


@P.task(4, "`condition` and `batch` are arrays of 0 and 1, one entry per sample. Return the variance inflation factor 1 / (1 − r²), with r their correlation: the factor by which the variance of the "
           "estimated condition effect grows when batch is also in the model. Return infinity if the two coincide.",
        "np.corrcoef(condition, batch)[0, 1]. A balanced design gives 1; batch equal to condition gives infinity: no data can separate them.",
        cases(lambda *a: variance_inflation(*a), _designs, same=lambda x, y: (np.isinf(x) and np.isinf(y)) or abs(x - y) < 1e-9, label=lambda a: f"{len(a[0])} samples"))
def variance_inflation(condition, batch):
    r2 = np.corrcoef(condition, batch)[0, 1] ** 2; return float("inf") if r2 > 1 - 1e-12 else float(1 / (1 - r2))
