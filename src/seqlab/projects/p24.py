"""P24: design and power. How many samples, how deep, and how to lay them out."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P24", "Design and power",
            "Before the experiment: compute the power of a comparison, the sample size it needs, what technical replicates can and cannot buy, the power of an RNA-seq comparison "
            "from depth and dispersion, and a layout that keeps batch and condition apart.", "24_design_and_power")


@P.task(4, "Return the power of a two-sided two-sample t-test with `n` samples per group, a true difference `effect`, standard deviation `sd` within groups, and significance level `alpha`.",
        "Under the alternative the t statistic follows a non-central t distribution with 2n − 2 degrees of freedom and non-centrality effect / (sd·sqrt(2/n)). "
        "Power is the probability that it falls beyond the critical values ±t(1 − alpha/2): scipy.stats.nct.sf and nct.cdf.",
        cases(lambda *a: power_two_sample(*a), [(3, 1.0, 1.0, 0.05), (10, 1.0, 1.0, 0.05), (20, 0.5, 1.0, 0.05), (5, 2.0, 1.0, 0.001), (50, 0.0, 1.0, 0.05), (4, 1.5, 0.7, 0.01)]))
def power_two_sample(n, effect, sd, alpha=0.05):
    df = 2 * n - 2; nc = effect / (sd * np.sqrt(2 / n)); crit = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))


@P.task(3, "Return the smallest number of samples per group for which that power is at least `power`.", "Start at 2 and count up, calling power_two_sample. (The textbook formula 2·(z₁₋α/₂ + z_power)²·sd²/effect² is a good first guess but a little too small for small n.)",
        cases(lambda *a: samples_needed(*a), [(1.0, 1.0, 0.8, 0.05), (0.5, 1.0, 0.8, 0.05), (2.0, 1.0, 0.9, 0.05), (1.0, 1.0, 0.8, 0.001), (0.3, 1.0, 0.9, 0.05)], same=lambda x, y: int(x) == int(y)))
def samples_needed(effect, sd, power=0.8, alpha=0.05):
    n = 2
    while power_two_sample(n, effect, sd, alpha) < power: n += 1
    return n


@P.task(2, "A group mean is taken over `n_bio` biological units, each measured `n_tech` times. The variance between units is `var_bio` and between repeated measurements `var_tech`. Return the variance of the group mean.",
        "var_bio / n_bio + var_tech / (n_bio · n_tech). Only the second term shrinks with more technical replicates.",
        cases(lambda *a: variance_of_mean(*a), [(1.0, 0.5, 3, 1), (1.0, 0.5, 3, 100), (0.2, 2.0, 6, 3), (1.0, 0.0, 4, 2)]))
def variance_of_mean(var_bio, var_tech, n_bio, n_tech):
    return var_bio / n_bio + var_tech / (n_bio * n_tech)


@P.task(4, "RNA-seq. A gene has `mean_count` reads per sample and dispersion `dispersion` (variance = mean + dispersion·mean²). With `n` samples per group, return the approximate power to detect a log2 fold change `lfc` "
           "at two-sided level `alpha`, using a normal test on the log scale: the variance of the log fold change (natural log) is about (2/n)·(1/mean_count + dispersion).",
        "se = sqrt(2/n · (1/mean + dispersion)); the true effect on the natural log scale is lfc·ln 2; power = Φ(effect/se − z) + Φ(−effect/se − z) with z = Φ⁻¹(1 − alpha/2). "
        "Depth only reduces the 1/mean term: beyond a few dozen reads, only replicates help.",
        cases(lambda *a: rnaseq_power(*a), [(100, 0.1, 3, 1.0, 0.05), (10, 0.1, 3, 1.0, 0.05), (1000, 0.1, 3, 1.0, 0.05), (100, 0.4, 6, 1.0, 0.001), (50, 0.02, 4, 0.5, 0.05), (5, 0.0, 10, 2.0, 0.05)]))
def rnaseq_power(mean_count, dispersion, n, lfc, alpha=0.05):
    se = np.sqrt(2 / n * (1 / mean_count + dispersion)); e = abs(lfc) * np.log(2) / se; z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(e - z) + stats.norm.cdf(-e - z))


def _layout(fn):
    cond = np.repeat(["control", "treated", "rescue"], 8); seen = set()
    for seed in range(6):
        b = np.asarray(fn(cond.copy(), 4, np.random.default_rng(seed)))
        if b.shape != cond.shape or set(np.unique(b).tolist()) != {0, 1, 2, 3}: return 0.0, "Return one batch number from 0 to 3 for every sample, using all four batches."
        table = np.array([[((cond == c) & (b == k)).sum() for k in range(4)] for c in np.unique(cond)])
        if table.max() - table.min() > 0 or np.ptp(np.bincount(b)) > 0: return 0.0, f"24 samples of three conditions in 4 batches: every batch should hold 2 of each condition. Yours:\n{table}"
        seen.add(tuple(b.tolist()))
    if len(seen) < 6: return 0.5, "The layout is balanced but the same for different random seeds. Within the balance, who goes where must be random, or a hidden order (cage, date, position) can line up with the batches."
    return 1.0, "Balanced: every batch holds 2 samples of each condition, and the assignment within that is random."


@P.task(5, "Assign samples to batches. `conditions` is an array of labels, one per sample. Return an array of batch numbers (0 to n_batches − 1) such that the samples of each condition are spread as evenly as possible "
           "over the batches, with the assignment within each condition random (use the generator `rng`).",
        "A randomised block design. For each condition: take its samples in random order (rng.permutation) and deal them out to the batches in turn, like cards. Start each condition's deal at a random batch so that leftovers do not pile up in batch 0.",
        _layout)
def randomised_blocks(conditions, n_batches, rng):
    conditions = np.asarray(conditions); batch = np.empty(len(conditions), int); start = 0
    for c in np.unique(conditions):
        who = rng.permutation(np.flatnonzero(conditions == c)); batch[who] = (np.arange(len(who)) + start) % n_batches; start = (start + len(who)) % n_batches
    return batch
