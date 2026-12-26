"""P37: modifications, isobaric labels and data-independent acquisition."""
from math import comb

import numpy as np
from scipy import stats

from .. import data, io
from .core import cases, project
from .p36 import MONO, PROTON, WATER

P = project("P37", "Modifications, labels and mixed spectra",
            "Count how a variable modification inflates a search, find the fragments that tell two modification sites apart and score the evidence, "
            "measure how pure an isolated precursor is in a real scan, and correct reporter-ion ratios for what purity and isotopes do to them.", "37_proteomics_ptm_tmt_dia")

PHOSPHO = 79.96633


def load_purity_scans():
    """One real MS1 scan and the precursors of the five MS2 scans that followed it: (mz array, intensity array, list of (precursor m/z, charge))."""
    s = list(io.read_mzml(data.fetch("purity_mzml"))); ms1 = s[0]
    return ms1["mz"], ms1["intensity"], [(float(x["precursor_mz"]), int(x["charge"])) for x in s[1:6]]


@P.task(3, "A peptide may carry a modification on any of the residues in `residues` (for example 'STY' for phosphorylation), with at most `max_mods` modified sites. "
           "Return the number of distinct forms the search engine must consider, including the unmodified one.",
        "With n possible sites it is the sum of the binomial coefficients C(n, k) for k from 0 to max_mods.", cases(lambda *a: modified_forms(*a), [("LVNELTEFAK", "STY", 3), ("SSSSSSSSSS", "STY", 2), ("AAAA", "STY", 3), ("MSTYMSTYK", "STYM", 4), ("TSPSYSPTSPSYSPTSPSK", "STY", 3)], same=lambda x, y: int(x) == int(y)))
def modified_forms(peptide, residues, max_mods):
    n = sum(c in residues for c in peptide); return sum(comb(n, k) for k in range(max_mods + 1))


def fragments(peptide, site=None, shift=PHOSPHO):
    """Singly charged b and y ions of a peptide (dictionary name -> m/z), with `shift` added to the residue at 0-based position `site`."""
    m = np.array([MONO[c] for c in peptide]); m[site] += shift if site is not None else 0; pre = np.cumsum(m); n = len(peptide)
    return {**{f"b{i}": float(pre[i - 1] + PROTON) for i in range(1, n)}, **{f"y{i}": float(pre[-1] - pre[n - i - 1] + WATER + PROTON) for i in range(1, n)}}


@P.task(4, "A peptide has one modification, on the residue at 0-based position `site_a` or at `site_b` (site_a < site_b). Return the sorted list of the names of the b and y ions ('b3', 'y5', …) whose mass differs between the two possibilities: the site-determining ions.",
        "A b ion contains the first i residues; a y ion the last i. An ion tells the sites apart if it contains exactly one of them: b ions with site_a < i ≤ site_b, and y ions that contain site_b but not site_a.",
        cases(lambda *a: site_determining_ions(*a), [("LVNESTEFAK", 4, 5), ("SAAAAAAAAS", 0, 9), ("AASAATAAK", 2, 5), ("STK", 0, 1)], same=lambda x, y: list(x) == list(y)))
def site_determining_ions(peptide, site_a, site_b):
    n = len(peptide)
    return sorted([f"b{i}" for i in range(site_a + 1, site_b + 1)] + [f"y{i}" for i in range(n - site_b, n - site_a) if 1 <= i < n], key=lambda s: (s[0], int(s[1:])))


@P.task(3, "Of `n` site-determining ions predicted for one candidate site, `k` are found in the spectrum. A random peak matches a predicted ion with probability `p`. "
           "Return the localisation score −10·log10 of the probability of `k` or more matches by chance.", "Binomial: scipy.stats.binom.sf(k − 1, n, p). This is the idea of the Ascore.",
        cases(lambda *a: localisation_score(*a), [(6, 5, 0.06), (6, 1, 0.06), (10, 0, 0.1), (4, 4, 0.02), (12, 6, 0.08)]))
def localisation_score(n, k, p):
    return float(-10 * np.log10(stats.binom.sf(k - 1, n, p)))


def _purity_cases():
    mz, inten, pre = load_purity_scans(); return [(mz, inten, m, z, 1.0, 10) for m, z in pre] + [(np.array([499.0, 500.0, 500.5, 501.0, 500.7]), np.array([10.0, 100, 50, 25, 80]), 500.0, 2, 1.2, 10)]


@P.task(5, "An instrument isolates everything within `half_width` m/z of a precursor at `target_mz` with charge `charge` and fragments it together. Given the MS1 scan before (arrays `mz`, `intensity`), "
           "return the precursor purity: the intensity that belongs to the target (its peak and its isotope peaks at target + k·1.00335/charge for k = −1, 0, 1, 2, …, each within `ppm`, as far as they fall inside the window) "
           "divided by all intensity inside the window. Return 0 if the window is empty.",
        "First mask the window |mz − target| ≤ half_width. Then, among those peaks, mark the ones within ppm of any isotope position. Everything else in the window is another molecule that will be fragmented along with yours.",
        cases(lambda *a: precursor_purity(*a), _purity_cases, label=lambda a: f"precursor {a[2]:.3f}, charge {a[3]}"))
def precursor_purity(mz, intensity, target_mz, charge, half_width=1.0, ppm=10):
    window = np.abs(mz - target_mz) <= half_width
    if not window.any() or intensity[window].sum() == 0: return 0.0
    k = np.arange(-int(half_width * charge) - 1, int(half_width * charge) + 2); iso = target_mz + k * 1.00335 / charge
    own = window & (np.abs(mz[:, None] - iso[None]) / iso[None] * 1e6 <= ppm).any(1)
    return float(intensity[own].sum() / intensity[window].sum())


@P.task(3, "Two samples are labelled with isobaric tags and their true ratio for a peptide is `true_ratio`. The isolated ions are only `purity` pure; the rest are other peptides present equally in both samples. "
           "Return the ratio that the reporter ions will show.", "Each reporter is a mixture: purity·(its own amount) + (1 − purity)·1. The observed ratio is pulled towards 1: ratio compression.",
        cases(lambda *a: compressed_ratio(*a), [(4.0, 1.0), (4.0, 0.5), (10.0, 0.7), (0.25, 0.5), (1.0, 0.3), (8.0, 0.0)]))
def compressed_ratio(true_ratio, purity):
    return (purity * true_ratio + (1 - purity)) / (purity + (1 - purity))


def _iso_cases():
    r = np.random.default_rng(0); out = []
    for n in (6, 10):
        M = np.eye(n) * 0.92 + np.eye(n, k=1) * 0.05 + np.eye(n, k=-1) * 0.03; true = r.uniform(10, 1000, n); out.append((M @ true, M))
    return out + [(np.array([95.0, 5.0]), np.array([[0.95, 0.0], [0.05, 1.0]]))]


@P.task(3, "Isobaric tags are not isotopically pure: channel j puts a fraction M[i, j] of its signal into channel i (the columns of `M` sum to at most 1). Given the observed reporter intensities, return the corrected ones: "
           "the solution of M · true = observed, with negative values set to zero.", "np.linalg.solve(M, observed), then np.clip. The matrix comes from the certificate of the reagent batch.",
        cases(lambda *a: correct_isotopes(*a), _iso_cases, label=lambda a: f"{len(a[0])} channels"))
def correct_isotopes(observed, M):
    return np.clip(np.linalg.solve(M, observed), 0, None)
