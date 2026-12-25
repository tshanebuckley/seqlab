"""P24: DNA methylation from bisulfite reads."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P24", "Methylation from bisulfite reads",
            "Simulate what bisulfite does to DNA, read methylation back from a converted read, and model counts that vary more than a binomial allows.", "24_methylation")


@P.task(2, "Bisulfite turns unmethylated C into T (after amplification) and leaves methylated C alone. Return the converted top strand of `sequence`, given the set of 0-based positions of methylated cytosines.",
        "One pass over the letters.", cases(lambda *a: bisulfite_convert(*a), [("ACGTCCGA", {1}), ("CCCC", set()), ("CGCG", {0, 2}), ("ATAT", {0})], same=lambda x, y: x == y))
def bisulfite_convert(sequence, methylated):
    return "".join("T" if c == "C" and i not in methylated else c for i, c in enumerate(sequence))


@P.task(4, "A read from the converted top strand is aligned to `reference` without gaps (same length). For every CpG in the reference (a C followed by G), the read shows C if that cytosine was methylated and T if not. "
           "Return (methylated, total): the number of CpGs read as C, and the number read as C or T.",
        "Other letters at a CpG are sequencing errors or variants: do not count them. Cytosines outside CpGs tell you the conversion rate, not methylation.",
        cases(lambda *a: cpg_calls(*a), [("ACGTCGCA", "ACGTTGTA"), ("CGCGCG", "TGTGTG"), ("CGACGTCG", "CGAAGTNG"), ("ACCA", "ATTA"), ("CCGG", "TCGG")], same=lambda x, y: tuple(x) == tuple(y)))
def cpg_calls(reference, read):
    sites = [i for i in range(len(reference) - 1) if reference[i:i + 2] == "CG"]
    return sum(read[i] == "C" for i in sites), sum(read[i] in "CT" for i in sites)


@P.task(4, "Return the log probability of `k` methylated reads out of `n` under a beta-binomial with mean `mu` and overdispersion `rho` (between 0 and 1; 0 would be a plain binomial).",
        "The beta distribution behind it has a = mu·(1 − rho)/rho and b = (1 − mu)·(1 − rho)/rho. scipy.stats.betabinom.logpmf(k, n, a, b).",
        cases(lambda *a: beta_binomial_logpmf(*a), [(3, 10, 0.3, 0.1), (0, 20, 0.5, 0.3), (20, 20, 0.9, 0.05), (7, 15, 0.5, 0.01), (1, 2, 0.2, 0.6)]))
def beta_binomial_logpmf(k, n, mu, rho):
    return float(stats.betabinom.logpmf(k, n, mu * (1 - rho) / rho, (1 - mu) * (1 - rho) / rho))


def _dm(fn):
    r = np.random.default_rng(0); rho = 0.15; a = lambda mu: (mu * (1 - rho) / rho, (1 - mu) * (1 - rho) / rho); false = 0; found = 0; n = 400
    for i in range(n):
        mu1 = r.uniform(0.2, 0.8); mu2 = mu1 if i % 2 == 0 else np.clip(mu1 + r.choice([-0.4, 0.4]), 0.02, 0.98); cov = r.integers(15, 40, (2, 4))
        k = np.array([r.binomial(cov[g], r.beta(*a(m), 4)) for g, m in enumerate((mu1, mu2))]); p = float(fn(k[0], cov[0], k[1], cov[1]))
        false += (i % 2 == 0) and p < 0.05; found += (i % 2 == 1) and p < 0.05
    fp, power = false / (n / 2), found / (n / 2)
    return (1.0 if fp <= 0.09 and power >= 0.6 else 0.5 if fp <= 0.15 and power >= 0.4 else 0.0), (f"Simulated sites, 4 replicates a side, with real variation between replicates. Where nothing differs, {fp:.0%} of your p-values are below 0.05 "
                                                                                           f"(5% expected; at most 9% for full marks). Where methylation differs by 0.4, {power:.0%} are (at least 60% needed). Pooling reads over replicates fails the first number.")


@P.task(5, "Test one CpG for a difference in methylation between two groups of replicates. `k1`, `n1` are arrays of methylated and total reads per replicate of group 1; `k2`, `n2` of group 2. Return a p-value. "
           "The replicates differ from each other more than binomial sampling explains, so a test that pools all reads of a group is too confident.",
        "The simplest valid test treats the replicate, not the read, as the unit: a t-test on the per-replicate methylation fractions k / n.", _dm)
def differential_methylation_p(k1, n1, k2, n2):
    a, b = np.asarray(k1) / np.asarray(n1), np.asarray(k2) / np.asarray(n2)
    if a.std() + b.std() == 0: return 1.0 if a.mean() == b.mean() else 0.0
    return float(stats.ttest_ind(a, b).pvalue)
