"""P11: ATAC-seq quality measures."""
import numpy as np

from .core import cases, project

P = project("P11", "ATAC-seq quality",
            "Four numbers that say whether an ATAC-seq library worked: where the transposase cut, the nucleosome ladder, the signal at promoters, and the share of fragments in peaks.", "11_atac_nucleosomes")


@P.task(2, "Tn5 inserts as a dimer and leaves a 9-base gap, so the centre of the event is offset from the read ends. Given a fragment as 0-based half-open (start, end), "
           "return the corrected fragment: start moved 4 bases right and end 5 bases left.", "(start + 4, end − 5).", cases(lambda *a: shift_tn5(*a), [(100, 300), (0, 60), (5000, 5147)], same=lambda x, y: tuple(x) == tuple(y)))
def shift_tn5(start, end):
    return start + 4, end - 5


def _lengths():
    r = np.random.default_rng(0); return [(np.r_[r.integers(30, 100, 500), r.integers(180, 248, 300), r.integers(315, 474, 100), r.integers(100, 180, 50)],), (np.array([99, 100, 180, 247, 248, 315, 473, 474]),), (r.integers(30, 600, 1000),)]


@P.task(3, "Given fragment lengths, return three fractions of all fragments: nucleosome-free (shorter than 100), mono-nucleosome (180 to 247) and di-nucleosome (315 to 473), both ends included.",
        "Three boolean masks and their means.", cases(lambda l: fragment_classes(l), _lengths, label=lambda a: f"{len(a[0])} fragments"))
def fragment_classes(lengths):
    l = np.asarray(lengths); return float((l < 100).mean()), float(((l >= 180) & (l <= 247)).mean()), float(((l >= 315) & (l <= 473)).mean())


def _profiles():
    r = np.random.default_rng(0); x = np.arange(-1000, 1001); return [(5 + 40 * np.exp(-(x / 120) ** 2) + r.normal(0, 0.5, len(x)), 100), (np.full(2001, 3.0), 100), (2 + 6 * np.exp(-(x / 300) ** 2), 200)]


@P.task(3, "`profile` is the summed cut-site coverage at each base from −1000 to +1000 around all transcription start sites (2,001 values). "
           "Return the TSS enrichment: the mean of the 11 central values divided by the mean of the first and last `flank` values.",
        "The centre is index len(profile) // 2. The flanks estimate the background.", cases(lambda *a: tss_enrichment(*a), _profiles, label=lambda a: f"flank {a[1]}"))
def tss_enrichment(profile, flank=100):
    mid = len(profile) // 2; return float(profile[mid - 5:mid + 6].mean() / np.r_[profile[:flank], profile[-flank:]].mean())


def _frip_cases():
    r = np.random.default_rng(0); s = r.integers(0, 100_000, 2000); e = s + r.integers(40, 400, 2000); p = np.sort(r.integers(0, 100_000, 40)); peaks = [(int(a), int(a) + 300) for a in p]
    return [(s, e, peaks), (np.array([0, 100, 299, 300]), np.array([100, 101, 301, 400]), [(100, 300)]), (s, e, [])]


@P.task(4, "Return the fraction of fragments that overlap at least one peak. Fragments are arrays of 0-based half-open starts and ends on one chromosome; `peaks` is a list of half-open (start, end) intervals.",
        "Two half-open intervals overlap if each starts before the other ends. Fragments that only touch a peak (end equal to the peak's start) do not overlap.",
        cases(lambda *a: fraction_in_peaks(*a), _frip_cases, label=lambda a: f"{len(a[0])} fragments, {len(a[2])} peaks"))
def fraction_in_peaks(starts, ends, peaks):
    hit = np.zeros(len(starts), bool)
    for a, b in peaks: hit |= (starts < b) & (ends > a)
    return float(hit.mean())
