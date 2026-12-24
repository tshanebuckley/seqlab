"""P06: units of expression."""
import numpy as np

from .core import cases, project

P = project("P06", "Units of expression",
            "Counts depend on depth and gene length. Write the conversions that papers use, and check a library with spike-ins of known concentration.", "06_library_prep")


def _counts(seed=0, genes=50, samples=4):
    r = np.random.default_rng(seed); return r.poisson(r.gamma(0.5, 400, (genes, 1)) * r.uniform(0.5, 3, samples)).astype(float), r.integers(300, 8000, genes).astype(float)


@P.task(2, "`counts` is genes × samples. Return counts per million: each column scaled so that it sums to one million.", "Divide by the column sums and multiply by 1e6.",
        cases(lambda c: cpm(c), lambda: [(_counts(0)[0],), (_counts(1, 8, 2)[0],)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def cpm(counts):
    return counts / counts.sum(0) * 1e6


@P.task(3, "Return transcripts per million: divide each gene's count by its length, then scale every sample to sum to one million.",
        "Length first, then depth. The order is what makes TPM columns comparable: every sample sums to the same total.",
        cases(lambda c, l: tpm(c, l), lambda: [_counts(0), _counts(1, 8, 2)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def tpm(counts, lengths):
    rate = counts / np.asarray(lengths, float)[:, None]; return rate / rate.sum(0) * 1e6


@P.task(3, "Return FPKM: fragments per kilobase of gene per million fragments in the sample.", "counts / (length / 1000) / (column sum / 1e6). Depth first, then length: FPKM columns do not sum to the same total.",
        cases(lambda c, l: fpkm(c, l), lambda: [_counts(0), _counts(1, 8, 2)], label=lambda a: f"{a[0].shape[0]} genes × {a[0].shape[1]} samples"))
def fpkm(counts, lengths):
    return counts / (np.asarray(lengths, float)[:, None] / 1e3) / (counts.sum(0) / 1e6)


def _spikes():
    r = np.random.default_rng(0); conc = 2.0 ** np.arange(-2, 12); out = []
    for slope, noise in ((1.0, 0.05), (0.85, 0.2), (1.1, 0.1)): out.append((conc, np.exp(1.5 + slope * np.log(conc) + r.normal(0, noise, len(conc)))))
    return out


@P.task(3, "Spike-in RNAs were added at known concentrations and measured (both positive arrays). Return the slope of the straight line fitted to log(measured) against log(known). "
           "A slope of 1 means measurement is proportional to amount.", "np.polyfit(np.log(known), np.log(measured), 1)[0].",
        cases(lambda *a: spike_in_slope(*a), _spikes, label=lambda a: f"{len(a[0])} spike-ins"))
def spike_in_slope(known, measured):
    return float(np.polyfit(np.log(known), np.log(measured), 1)[0])
