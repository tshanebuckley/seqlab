"""P04: copy number in impure tumours, and mutational signatures."""
import numpy as np
from scipy import optimize

from .core import cases, project

P = project("P04", "Copy number and signatures",
            "A tumour sample is a mixture of tumour and normal cells. Write the formulas that connect copy number, purity and what the sequencer sees, invert them, "
            "and decompose mutation catalogues into known signatures.", "04_copy_number_sv_signatures")


@P.task(3, "Return the expected log2 ratio of tumour to normal depth for a segment with `copies` copies in the tumour cells, when a fraction `purity` of cells are tumour and the tumour's average copy number is `ploidy`.",
        "Depth is proportional to DNA: purity·copies + 2·(1 − purity) in the segment, purity·ploidy + 2·(1 − purity) on average. Take log2 of the ratio.",
        cases(lambda *a: expected_log2_ratio(*a), [(2, 1.0, 2), (1, 1.0, 2), (1, 0.5, 2), (0, 0.3, 2), (4, 0.7, 3.2), (3, 0.6, 2)]))
def expected_log2_ratio(copies, purity, ploidy=2.0):
    return float(np.log2((purity * copies + 2 * (1 - purity)) / (purity * ploidy + 2 * (1 - purity))))


@P.task(3, "At a site that is heterozygous in the germline, the tumour cells carry `b_copies` copies of the B allele out of `copies`. Return the expected fraction of reads with the B allele.",
        "Tumour cells contribute purity·b_copies B alleles and purity·copies in all; normal cells contribute (1 − purity)·1 and (1 − purity)·2.",
        cases(lambda *a: expected_baf(*a), [(1, 2, 1.0), (0, 1, 1.0), (0, 1, 0.5), (2, 3, 0.6), (0, 2, 0.8), (1, 4, 0.4)]))
def expected_baf(b_copies, copies, purity):
    return (purity * b_copies + (1 - purity)) / (purity * copies + 2 * (1 - purity))


@P.task(3, "Invert the first function: from an observed log2 ratio, the purity and the ploidy, return the copy number of the segment in the tumour cells (as a real number; real data rarely give integers).",
        "Solve the formula for `copies`. Never return less than zero.", cases(lambda *a: copies_from_log2_ratio(*a), [(0.0, 1.0, 2), (-1.0, 1.0, 2), (-0.415, 0.5, 2), (0.58, 0.7, 2), (-3.0, 0.4, 2.5), (1.2, 0.3, 3)]))
def copies_from_log2_ratio(log2_ratio, purity, ploidy=2.0):
    return max(0.0, float((2 ** log2_ratio * (purity * ploidy + 2 * (1 - purity)) - 2 * (1 - purity)) / purity))


def _signatures(fn):
    r = np.random.default_rng(0); S = r.dirichlet(np.full(96, 0.15), 5).T; truth = r.gamma(1.5, 400, (5, 12)) * (r.random((5, 12)) < 0.6); M = r.poisson(S @ truth)
    got = np.asarray(fn(M, S), float)
    if got.shape != truth.shape or (got < -1e-9).any(): return 0.0, f"Expected a non-negative array of shape {truth.shape} (signatures × samples), got shape {got.shape}."
    cos = np.mean([got[:, j] @ truth[:, j] / (np.linalg.norm(got[:, j]) * np.linalg.norm(truth[:, j]) + 1e-12) for j in range(12)])
    return (1.0 if cos > 0.97 else 0.5 if cos > 0.9 else 0.0), f"Simulated catalogues of 12 tumours from 5 signatures: mean cosine similarity between your exposures and the truth {cos:.3f} (full marks above 0.97)."


@P.task(5, "`catalog` holds mutation counts (96 mutation types × samples) and `signatures` the known signatures (96 × k, columns summing to 1). Return the exposures (k × samples): "
           "for each sample the non-negative numbers of mutations from each signature that best explain its counts, by least squares.",
        "Ordinary least squares would give negative exposures. scipy.optimize.nnls solves the problem with the constraint, one sample at a time.", _signatures)
def signature_exposures(catalog, signatures):
    return np.column_stack([optimize.nnls(np.asarray(signatures, float), np.asarray(catalog, float)[:, j])[0] for j in range(np.shape(catalog)[1])])
