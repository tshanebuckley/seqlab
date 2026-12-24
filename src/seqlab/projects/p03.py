"""P03: calling and describing small variants."""
import numpy as np
from scipy import stats

from .. import data, io
from .core import cases, project

P = project("P03", "Genotypes from reads",
            "Turn read counts at one site into genotype probabilities, ask how deep you must sequence to see a subclonal variant, and compute a classic quality statistic on real calls.", "03_variants")


@P.task(3, "At one site, `n_ref` reads show the reference base and `n_alt` the alternative. Each read is wrong with probability `error`. Return the log likelihoods of the three genotypes "
           "(0, 1, 2 alternative alleles) as an array, including the binomial coefficient.",
        "The chance that a read shows the alternative is `error` for genotype 0, one half for genotype 1 and 1 − `error` for genotype 2. scipy.stats.binom.logpmf does the rest.",
        cases(lambda *a: genotype_log_likelihoods(*a), [(10, 0, 0.01), (6, 5, 0.01), (0, 12, 0.001), (30, 2, 0.01), (1, 1, 0.05)]))
def genotype_log_likelihoods(n_ref, n_alt, error):
    return stats.binom.logpmf(n_alt, n_ref + n_alt, [error, 0.5, 1 - error])


@P.task(3, "Return the posterior probabilities of the three genotypes, with prior 1 − 1.5·theta, theta and theta / 2 (theta is the heterozygosity, about 0.001 in humans).",
        "Add the log prior to the log likelihoods, subtract the largest value before exponentiating so that nothing underflows, and divide by the sum.",
        cases(lambda *a: genotype_posteriors(*a), [(10, 0, 0.01, 1e-3), (6, 5, 0.01, 1e-3), (30, 2, 0.01, 1e-3), (30, 3, 0.01, 1e-3), (0, 200, 0.01, 1e-3), (3, 1, 0.01, 1e-3)]))
def genotype_posteriors(n_ref, n_alt, error, theta=1e-3):
    l = stats.binom.logpmf(n_alt, n_ref + n_alt, [error, 0.5, 1 - error]) + np.log([1 - 1.5 * theta, theta, theta / 2])
    p = np.exp(l - l.max()); return p / p.sum()


@P.task(2, "A variant is present in a fraction `vaf` of the reads. Return the probability of seeing it in at least `min_alt` of `depth` reads.", "One minus the binomial distribution function at min_alt − 1: scipy.stats.binom.sf(min_alt − 1, depth, vaf).",
        cases(lambda *a: detection_power(*a), [(30, 0.5, 3), (100, 0.05, 4), (1000, 0.01, 5), (20, 0.1, 1), (50, 0.02, 3)]))
def detection_power(depth, vaf, min_alt):
    return float(stats.binom.sf(min_alt - 1, depth, vaf))


def _snvs():
    v = io.read_vcf(data.fetch("na12878_truth")); v = v[(v.ref.str.len() == 1) & (v.alt.str.len() == 1)]; r = np.random.default_rng(0)
    ref = r.choice(list("ACGT"), 300); alt = np.array([r.choice([b for b in "ACGT" if b != x]) for x in ref])
    return [(v.ref.to_numpy(), v.alt.to_numpy()), (ref, alt), (np.array(["A", "C"]), np.array(["G", "T"]))]


@P.task(3, "Given arrays of reference and alternative bases of single-base variants, return the ratio of transitions (A↔G, C↔T) to transversions (all other changes). Return infinity if there are no transversions.",
        "Purines are A and G, pyrimidines C and T. A change within a class is a transition. Real human variants give about 2; random errors give 0.5, which is why the ratio is a quality check.",
        cases(lambda *a: ts_tv_ratio(*a), _snvs, same=lambda x, y: (np.isinf(x) and np.isinf(y)) or abs(x - y) < 1e-9, label=lambda a: f"{len(a[0])} variants" + (" (Genome in a Bottle, NA12878)" if len(a[0]) not in (2, 300) else "")))
def ts_tv_ratio(ref, alt):
    purine = lambda x: np.isin(x, ["A", "G"]); ts = (purine(ref) == purine(alt)).sum(); tv = len(ref) - ts
    return float(ts / tv) if tv else float("inf")
