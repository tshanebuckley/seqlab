"""P16: screens and genotype-expression associations."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P16", "Screens and eQTLs",
            "Score a pooled CRISPR screen from guide counts, test a variant for association with expression, and compute the two small tests behind permutation and allele-specific analysis.", "16_functional_multiomics")


def _guides():
    r = np.random.default_rng(0); out = []
    for n in (40, 9): out.append((r.poisson(300, n).astype(float), r.poisson(250, n).astype(float), 1.0))
    return out


@P.task(3, "Given guide counts before and after selection, return the log2 fold change of each guide: counts per million for both, plus `pseudocount`, then log2 of after over before.",
        "Scale to the library size first: the two samples are never sequenced to the same depth.", cases(lambda *a: guide_log_fold_change(*a), _guides, label=lambda a: f"{len(a[0])} guides"))
def guide_log_fold_change(before, after, pseudocount=1.0):
    return np.log2((after / after.sum() * 1e6 + pseudocount) / (before / before.sum() * 1e6 + pseudocount))


def _gene_cases():
    r = np.random.default_rng(1); genes = np.repeat([f"G{i}" for i in range(8)], 4); return [(r.normal(0, 1, 32), genes), (np.array([1.0, -3.0, 0.5]), np.array(["A", "A", "B"]))]


@P.task(3, "Summarise guides to genes: return a dictionary from gene to the median log fold change of its guides.", "The median resists the one guide in four that does not cut.",
        cases(lambda *a: gene_scores(*a), _gene_cases, same=lambda x, y: set(x) == set(y) and all(abs(float(x[k]) - y[k]) < 1e-9 for k in y), label=lambda a: f"{len(a[0])} guides"))
def gene_scores(log_fold_changes, genes):
    genes = np.asarray(genes); return {g: float(np.median(log_fold_changes[genes == g])) for g in sorted(set(genes.tolist()))}


def _eqtl_cases():
    r = np.random.default_rng(2); out = []
    for beta, n in ((0.5, 200), (0.0, 150), (-1.2, 60), (0.1, 445)):
        g = r.binomial(2, 0.3, n).astype(float); out.append((g, beta * g + r.normal(0, 1, n)))
    return out


@P.task(4, "Return the p-value for a linear association between genotype (0, 1 or 2 copies of an allele) and the expression of a gene, by simple linear regression (two-sided test of the slope).",
        "scipy.stats.linregress(genotype, expression).pvalue, or by hand: t = r·sqrt((n − 2) / (1 − r²)) with n − 2 degrees of freedom.",
        cases(lambda *a: eqtl_p_value(*a), _eqtl_cases, same=lambda x, y: abs(np.log(x) - np.log(y)) < 1e-6, label=lambda a: f"{len(a[0])} people"))
def eqtl_p_value(genotype, expression):
    return float(stats.linregress(genotype, expression).pvalue)


@P.task(2, "Given an observed statistic and the statistics from permutations, return the permutation p-value for 'as large or larger', counting the observed value as one of the permutations.",
        "(1 + number of permutations ≥ observed) / (1 + number of permutations). It can never be zero, which is the point.",
        cases(lambda *a: permutation_p(*a), [(3.0, np.array([1.0, 2, 3, 4])), (10.0, np.zeros(999)), (0.5, np.random.default_rng(0).normal(size=500)), (-5.0, np.random.default_rng(1).normal(size=99))]))
def permutation_p(observed, permuted):
    return float((1 + (np.asarray(permuted) >= observed).sum()) / (1 + len(permuted)))


@P.task(3, "At a heterozygous site, RNA reads carry the reference allele `n_ref` times and the alternative `n_alt` times. Return the two-sided binomial p-value for a departure from equal expression of the two alleles.",
        "scipy.stats.binomtest(n_ref, n_ref + n_alt, 0.5).pvalue.", cases(lambda *a: allelic_imbalance_p(*a), [(10, 10), (30, 10), (0, 8), (55, 45), (300, 240)]))
def allelic_imbalance_p(n_ref, n_alt):
    return float(stats.binomtest(int(n_ref), int(n_ref + n_alt), 0.5).pvalue)
