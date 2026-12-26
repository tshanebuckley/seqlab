"""P17: differential expression from counts."""
import numpy as np
from scipy import stats

from ..ui import bh
from .core import cases, project

P = project("P17", "Differential expression",
            "Normalise a count table, estimate dispersion, test every gene for a difference between two groups on a simulation where the truth is known, and compute a gene-set enrichment score.", "17_differential_expression")


def simulate(seed=0, genes=3000, n=4, share=0.1):
    """Negative binomial counts for two groups of n samples. Returns (counts: genes × 2n, group labels, True for the genes that truly differ)."""
    r = np.random.default_rng(seed); mean = r.lognormal(4, 1.5, genes); de = r.random(genes) < share; lfc = np.where(de, r.choice([-1, 1], genes) * r.uniform(1, 2.5, genes), 0)
    depth = r.uniform(0.6, 1.6, 2 * n); group = np.repeat([0, 1], n); mu = mean[:, None] * 2 ** (lfc[:, None] * group[None]) * depth[None]; alpha = 0.05 + 2 / mean
    return r.negative_binomial(1 / alpha[:, None], 1 / (1 + alpha[:, None] * mu)).astype(float), group, de


@P.task(3, "`counts` is genes × samples. Return the median-of-ratios size factor of every sample: for each gene the geometric mean over samples, then per sample the median ratio of its counts to those means. "
           "Use only genes with no zero count.", "Work with logs: log counts minus their row mean, then the median down each column, then exp.",
        cases(lambda c: size_factors(c), lambda: [(simulate(0, 500)[0],), (simulate(1, 200, 3)[0],)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def size_factors(counts):
    ok = (counts > 0).all(1); logs = np.log(counts[ok])
    return np.exp(np.median(logs - logs.mean(1, keepdims=True), axis=0))


@P.task(2, "Given normalised counts of replicates (genes × samples), return a moment estimate of each gene's dispersion: (variance − mean) / mean², not below zero. Use the sample variance (n − 1).",
        "The negative binomial has variance mean + alpha·mean². Solve for alpha.", cases(lambda c: moment_dispersion(c), lambda: [(simulate(0, 300)[0][:, :4] + 1,), (simulate(2, 100, 6)[0][:, :6] + 1,)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} replicates"))
def moment_dispersion(normalised):
    m = normalised.mean(1); return np.maximum((normalised.var(1, ddof=1) - m) / m ** 2, 0)


def _de(fn):
    counts, group, truth = simulate(5); p = np.asarray(fn(counts.copy(), group.copy()), float)
    if p.shape != (len(counts),): return 0.0, f"Expected one p-value per gene ({len(counts)}), got shape {p.shape}."
    q = bh(p); hit = q < 0.05; found = int((hit & truth).sum()); false = int((hit & ~truth).sum()); fdp = false / max(hit.sum(), 1)
    ok = found >= 0.55 * truth.sum() and fdp <= 0.10
    return (1.0 if ok else 0.5 if found >= 0.35 * truth.sum() and fdp <= 0.2 else 0.0), (f"Simulated counts, 4 against 4. At q < 0.05 you call {hit.sum()} genes: {found} of the {truth.sum()} that truly differ, and {false} that do not "
                                                                                      f"({fdp:.0%} false discoveries). Full marks: at least 55% found with at most 10% false.")


@P.task(6, "Test every gene for a difference between the two groups (`group` holds 0 and 1). Return one p-value per gene. The grader applies Benjamini-Hochberg and counts true and false discoveries.",
        "A route that works: divide by size factors, take log2(x + 0.5), compute a t-statistic per gene, but shrink each gene's variance towards the median variance first "
        "((4·median + df·s²) / (4 + df), with df + 4 degrees of freedom), as in notebook 17. A plain t-test with 4 against 4 finds far fewer.", _de)
def de_p_values(counts, group):
    x = np.log2(counts / size_factors(counts) + 0.5); a, b = x[:, group == 0], x[:, group == 1]; df = a.shape[1] + b.shape[1] - 2
    var = ((a.shape[1] - 1) * a.var(1, ddof=1) + (b.shape[1] - 1) * b.var(1, ddof=1)) / df; shrunk = (4 * np.median(var) + df * var) / (4 + df)
    t = (b.mean(1) - a.mean(1)) / np.sqrt(shrunk * (1 / a.shape[1] + 1 / b.shape[1]))
    return 2 * stats.t.sf(np.abs(t), df + 4)


def _sets():
    r = np.random.default_rng(0); genes = [f"g{i}" for i in range(200)]
    return [(genes, set(genes[:15])), (genes, set(genes[-10:])), (genes, set(r.choice(genes, 20, replace=False))), (genes, {"g3", "g100", "missing"}), (genes[:6], {"g0", "g5"})]


@P.task(4, "`ranked` is a list of genes from most up to most down. Walk down it: add 1 / (number of set genes in the list) at each gene of `gene_set`, subtract 1 / (number of other genes) otherwise. "
           "Return the running sum's largest deviation from zero, with its sign (the unweighted enrichment score of GSEA).",
        "np.cumsum over the steps, then the value at np.argmax of the absolute running sum.", cases(lambda *a: enrichment_score(*a), _sets, label=lambda a: f"{len(a[0])} genes, set of {len(a[1])}"))
def enrichment_score(ranked, gene_set):
    inside = np.array([g in gene_set for g in ranked]); step = np.where(inside, 1 / inside.sum(), -1 / (~inside).sum()); run = np.cumsum(step)
    return float(run[np.abs(run).argmax()])
