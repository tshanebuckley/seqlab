"""P18: isoform abundance and splicing."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P18", "Isoforms and splicing",
            "Assign reads that fit several transcripts with the EM algorithm, turn the result into TPM, and estimate how often an exon is included, with its uncertainty.", "18_isoforms_splicing")


def simulate_reads(seed=0, transcripts=6, reads=4000):
    """A compatibility matrix (reads × transcripts, 1 where the read fits) and the true share of reads from each transcript."""
    r = np.random.default_rng(seed); theta = r.dirichlet(np.full(transcripts, 0.7)); origin = r.choice(transcripts, reads, p=theta)
    regions = np.zeros((2 * transcripts, transcripts), bool); regions[:transcripts] = np.eye(transcripts, dtype=bool)   # one region of its own for every transcript, so the shares can be told apart
    for t in range(transcripts): regions[transcripts + r.choice(transcripts, 3, replace=False), t] = True                 # and three shared ones: a read is equally likely to come from each of the four
    C = np.zeros((reads, transcripts), int)
    for i, t in enumerate(origin): C[i] = regions[r.choice(np.flatnonzero(regions[:, t]))]
    return C, theta


def _em(fn):
    worst = 0; err = []
    for seed in (0, 1, 2):
        C, truth = simulate_reads(seed); got = np.asarray(fn(C.copy(), 300), float); want = em_abundances(C, 300)
        if got.shape != truth.shape or abs(got.sum() - 1) > 1e-6: return 0.0, f"Expected {len(truth)} shares that sum to 1, got shape {got.shape} summing to {got.sum():.3f}."
        worst = max(worst, np.abs(got - want).max()); err.append(np.abs(got - truth).max())
    return (1.0 if worst < 0.005 else 0.0), f"Simulated reads. Largest difference from the maximum-likelihood shares: {worst:.4f} (0.005 allowed). Largest error against the truth: {max(err):.3f}, which is sampling noise that no method removes."


@P.task(6, "`compat` is reads × transcripts, with 1 where a read is compatible with a transcript. Return the share of reads that come from each transcript, by `iterations` rounds of EM starting from equal shares.",
        "E-step: give each read to its compatible transcripts in proportion to the current shares (multiply the rows by the shares and divide each row by its sum). M-step: the new shares are the column means.", _em)
def em_abundances(compat, iterations=200):
    theta = np.full(compat.shape[1], 1 / compat.shape[1])
    for _ in range(iterations):
        w = compat * theta; theta = (w / w.sum(1, keepdims=True)).mean(0)
    return theta


@P.task(3, "Turn read shares into TPM. A longer transcript yields more reads per molecule, so divide each share by the transcript's effective length, then scale to sum to one million.",
        "share / length, divided by the sum of those, times 1e6.", cases(lambda *a: shares_to_tpm(*a), [(np.array([0.5, 0.5]), np.array([1000.0, 2000.0])), (np.array([0.1, 0.2, 0.7]), np.array([500.0, 500.0, 3500.0])), (np.array([1.0, 0.0]), np.array([10.0, 10.0]))]))
def shares_to_tpm(shares, effective_lengths):
    rate = np.asarray(shares, float) / np.asarray(effective_lengths, float); return rate / rate.sum() * 1e6


@P.task(2, "An exon is supported by `inclusion` reads across its two flanking junctions and skipped by `exclusion` reads across one junction. Return PSI, the fraction of transcripts that include the exon.",
        "Inclusion has two junctions to be seen at, so halve its reads: (I / 2) / (I / 2 + E).", cases(lambda *a: psi(*a), [(20, 10), (0, 7), (40, 0), (3, 3), (101, 13)]))
def psi(inclusion, exclusion):
    return (inclusion / 2) / (inclusion / 2 + exclusion)


@P.task(3, "Return a 95% credible interval (low, high) for PSI, given `k` inclusion and `n − k` exclusion observations (already corrected for the number of junctions) and a uniform prior.",
        "The posterior is Beta(k + 1, n − k + 1). scipy.stats.beta.ppf gives its 2.5% and 97.5% points.", cases(lambda *a: psi_interval(*a), [(5, 10), (0, 4), (50, 100), (99, 100), (1, 1)]))
def psi_interval(k, n):
    return tuple(float(v) for v in stats.beta.ppf([0.025, 0.975], k + 1, n - k + 1))
