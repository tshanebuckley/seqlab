"""P10: allele frequencies, equilibrium, linkage and population structure in real genotypes."""
import numpy as np
from scipy import stats

from .. import data, io
from .core import cases, project

P = project("P10", "Population genetics on real genotypes",
            "445 people from the GEUVADIS study, chromosome 18. Compute allele frequencies, test Hardy-Weinberg equilibrium, measure linkage disequilibrium, "
            "and find the population structure with a principal component analysis you write yourself.", "10_populations_assembly_metagenomics")


def load_genotypes(n=3000):
    """Genotypes (variants × samples, 0/1/2 copies of the alternative allele, NaN if missing) of evenly spaced variants, and the sample names."""
    g = io.Pgen(data.fetch("geuvadis_pgen")); G = np.asarray(g.read(np.linspace(0, g.n_variants - 1, n).astype(int)), float)
    names = np.array([l.split()[0] for l in open(data.fetch("geuvadis_psam")) if not l.startswith("#")])
    if G.shape[0] == len(names) and G.shape[1] != len(names): G = G.T
    G[(G < 0) | (G > 2)] = np.nan
    return G, names


def _G(k=400): G, _ = load_genotypes(k); return G


@P.task(2, "`G` holds genotypes (variants × samples; 0, 1 or 2 copies of the alternative allele; NaN where missing). Return the alternative allele frequency of every variant.",
        "Each person has two alleles, so it is half the mean genotype. np.nanmean ignores the missing ones.", cases(lambda G: allele_frequency(G), lambda: [(_G(),), (np.array([[0, 1, 2, np.nan], [2, 2, 2, 2.0]]),)], label=lambda a: f"{a[0].shape[0]} variants × {a[0].shape[1]} people"))
def allele_frequency(G):
    return np.nanmean(G, axis=1) / 2


@P.task(3, "Given the numbers of people with genotypes AA, AB and BB, return the p-value of a chi-square test (1 degree of freedom) for Hardy-Weinberg equilibrium.",
        "p = (2·n_AA + n_AB) / 2n. Expected counts are n·p², 2n·p·(1 − p) and n·(1 − p)². Sum (observed − expected)² / expected, then scipy.stats.chi2.sf(x, 1).",
        cases(lambda *a: hwe_p_value(*a), [(250, 500, 250), (300, 400, 300), (90, 420, 490), (10, 0, 990), (120, 180, 145)]))
def hwe_p_value(n_aa, n_ab, n_bb):
    n = n_aa + n_ab + n_bb; p = (2 * n_aa + n_ab) / (2 * n); exp = np.array([n * p * p, 2 * n * p * (1 - p), n * (1 - p) ** 2])
    return float(stats.chi2.sf(((np.array([n_aa, n_ab, n_bb]) - exp) ** 2 / exp).sum(), 1))


def _ld_cases():
    G = _G(); return [(G[i], G[j]) for i, j in ((0, 1), (10, 11), (50, 300), (120, 121), (7, 8))] + [(np.array([0, 1, 2, np.nan, 1, 0.0]), np.array([0, 1, 2, 2, np.nan, 1.0]))]


@P.task(3, "Return the linkage disequilibrium r² between two variants: the squared Pearson correlation of their genotype vectors, using only people with both genotypes.",
        "Mask the pairs where either is NaN, then np.corrcoef.", cases(lambda *a: ld_r2(*a), _ld_cases, label=lambda a: f"two variants in {len(a[0])} people"))
def ld_r2(g1, g2):
    ok = ~(np.isnan(g1) | np.isnan(g2)); return float(np.corrcoef(g1[ok], g2[ok])[0, 1] ** 2)


def _pca(fn):
    G, names = load_genotypes(3000); pcs = np.asarray(fn(G.copy(), 2), float)
    if pcs.shape != (G.shape[1], 2): return 0.0, f"Expected one row per person and 2 columns ({G.shape[1]} × 2), got {pcs.shape}."
    african = np.char.startswith(names, "NA18") | np.char.startswith(names, "NA19"); v = pcs[:, 0]
    eta = 1 - (((v[african] - v[african].mean()) ** 2).sum() + ((v[~african] - v[~african].mean()) ** 2).sum()) / ((v - v.mean()) ** 2).sum()
    return (1.0 if eta > 0.9 else 0.5 if eta > 0.6 else 0.0), f"PC 1 puts {eta:.0%} of its variance between the {african.sum()} Yoruba samples and the {(~african).sum()} European ones (full marks above 90%)."


@P.task(5, "Return the first `k` principal components of the people (samples × k). Before the decomposition, centre each variant and divide it by sqrt(2p(1 − p)), with p its allele frequency; "
           "set missing genotypes to the variant's mean; drop variants with p of 0 or 1.",
        "After scaling, np.linalg.svd(Z, full_matrices=False) gives u, s, vt with variants as rows: the people's coordinates are vt[:k].T * s[:k].", _pca)
def genotype_pca(G, k):
    p = np.nanmean(G, axis=1) / 2; keep = (p > 0) & (p < 1); G, p = G[keep], p[keep]
    Z = (np.where(np.isnan(G), 2 * p[:, None], G) - 2 * p[:, None]) / np.sqrt(2 * p * (1 - p))[:, None]
    u, s, vt = np.linalg.svd(Z, full_matrices=False); return vt[:k].T * s[:k]
