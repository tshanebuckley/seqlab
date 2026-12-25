"""P20: rates of RNA turnover and translation."""
import numpy as np

from .core import cases, project

P = project("P20", "Turnover and translation",
            "Estimate an RNA half-life from a decay series, predict labelling in a metabolic labelling experiment, detect the three-base rhythm of translating ribosomes, and compute translation efficiency.", "20_transcription_translation_turnover")


def _series():
    r = np.random.default_rng(0); t = np.array([0, 1, 2, 4, 8, 12.0]); return [(t, 100 * np.exp(-np.log(2) / h * t) * np.exp(r.normal(0, s, len(t)))) for h, s in ((2.0, 0.0), (5.0, 0.05), (0.7, 0.1))]


@P.task(3, "After transcription is blocked, an RNA was measured at several `times`. Assuming exponential decay, return its half-life, from a straight-line fit to the logarithm of the values.",
        "log y = log y₀ − k·t, so the slope of np.polyfit(times, np.log(values), 1) is −k, and the half-life is ln 2 / k.", cases(lambda *a: half_life(*a), _series, label=lambda a: f"{len(a[0])} time points"))
def half_life(times, values):
    return float(-np.log(2) / np.polyfit(times, np.log(values), 1)[0])


@P.task(2, "Cells are fed a labelled nucleoside for `t` hours at steady state. Return the fraction of an RNA's molecules that are new (labelled), given its half-life in hours.",
        "Old molecules decay as exp(−k·t) with k = ln 2 / half-life, and at steady state new ones replace them: 1 − exp(−k·t).", cases(lambda *a: new_fraction(*a), [(1, 1), (2, 8), (0, 3), (24, 0.5), (0.25, 4)]))
def new_fraction(t, half_life_hours):
    return float(1 - np.exp(-np.log(2) / half_life_hours * t))


def _profiles():
    r = np.random.default_rng(0); n = 300; per = np.tile([6, 1, 1], n // 3).astype(float)
    return [(r.poisson(per * 3).astype(float),), (r.poisson(np.full(n, 8)).astype(float),), (per,), (r.poisson(np.tile([3, 2, 2], 40) * 4).astype(float),)]


@P.task(5, "`profile` counts ribosome footprint 5′ ends at each position of a coding sequence (length a multiple of 3). Return the share of the profile's variation that lies at a period of exactly three bases: "
           "the squared magnitude of the Fourier coefficient at frequency n/3, counted twice (for its mirror image), divided by the sum of squared magnitudes at all frequencies except zero.",
        "f = np.fft.fft(profile); power = np.abs(f)**2; the period-3 coefficient is index len(profile) // 3 and its mirror is the index 2·len // 3. Translating ribosomes give a large share; RNA fragments give about 2/(n − 1).",
        cases(lambda p: period3_share(p), _profiles, label=lambda a: f"{len(a[0])} positions"))
def period3_share(profile):
    power = np.abs(np.fft.fft(profile)) ** 2; n = len(profile)
    return float(2 * power[n // 3] / power[1:].sum())


def _te_cases():
    r = np.random.default_rng(0); out = []
    for n in (40, 6): out.append((r.poisson(30, n).astype(float), r.poisson(200, n).astype(float)))
    return out


@P.task(3, "Given footprint counts and RNA-seq counts per gene, return each gene's translation efficiency on a log2 scale: add 0.5 to every count, convert both to counts per million, and take log2 of footprints over RNA.",
        "The same scaling as any enrichment: depth first, then the ratio.", cases(lambda *a: translation_efficiency(*a), _te_cases, label=lambda a: f"{len(a[0])} genes"))
def translation_efficiency(footprints, rna):
    f, r = footprints + 0.5, rna + 0.5; return np.log2((f / f.sum()) / (r / r.sum()))
