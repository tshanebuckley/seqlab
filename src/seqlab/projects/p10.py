"""P10: peaks and motifs."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P10", "Peaks and motifs",
            "The two calculations inside a peak caller, and the two inside a motif scanner.", "10_chipseq_motifs")


@P.task(2, "A window holds `k` ChIP reads where `lam` are expected by chance. Return the Poisson probability of `k` or more.", "scipy.stats.poisson.sf(k − 1, lam): sf is the probability of strictly more.",
        cases(lambda *a: enrichment_p(*a), [(10, 2.0), (0, 3.0), (3, 3.0), (60, 12.5), (1, 0.01)], same=lambda x, y: abs(np.log(x) - np.log(y)) < 1e-6))
def enrichment_p(k, lam):
    return float(stats.poisson.sf(k - 1, lam))


@P.task(3, "Return the expected number of reads in a window of `window` bases under the local background of MACS: the largest of three rates, each scaled to the window. "
           "The rates are the genome-wide average (`genome_rate`, reads per base), the control reads in the surrounding 1 kb (`control_1k`) and in the surrounding 10 kb (`control_10k`).",
        "max(genome_rate · window, control_1k · window / 1000, control_10k · window / 10000). Taking the largest guards against local biases such as amplified regions.",
        cases(lambda *a: local_lambda(*a), [(200, 0.01, 5, 30), (200, 0.01, 40, 100), (200, 0.01, 2, 400), (300, 0.002, 0, 0), (150, 0.05, 30, 310)]))
def local_lambda(window, genome_rate, control_1k, control_10k):
    return max(genome_rate * window, control_1k * window / 1000, control_10k * window / 10000)


def _count_matrices():
    r = np.random.default_rng(0); return [(r.multinomial(20, [0.7, 0.1, 0.1, 0.1], 8).T.astype(float), 1.0, 0.25), (np.array([[10, 0], [0, 10], [0, 0], [0, 0.0]]), 0.5, 0.25), (r.multinomial(50, [0.25] * 4, 6).T.astype(float), 1.0, 0.25)]


@P.task(3, "`counts` is 4 × L (rows A, C, G, T): how often each base occurs at each motif position. Return the log-odds matrix: log2 of (count + pseudocount) / (column total + 4·pseudocount), divided by `background`.",
        "The pseudocount keeps a base never seen from scoring minus infinity.", cases(lambda *a: log_odds_matrix(*a), _count_matrices, label=lambda a: f"motif of length {a[0].shape[1]}"))
def log_odds_matrix(counts, pseudocount=1.0, background=0.25):
    return np.log2((counts + pseudocount) / (counts.sum(0) + 4 * pseudocount) / background)


def _scan_cases():
    r = np.random.default_rng(1); pwm = log_odds_matrix(np.array([[9, 0, 0, 1, 0, 9], [0, 9, 0, 0, 1, 0], [0, 0, 9, 8, 0, 0], [0, 0, 0, 0, 8, 0.0]])); out = []
    for site in ("ACGGTA", "TACCGT"):
        s = "".join(r.choice(list("ACGT"), 60)); k = int(r.integers(5, 50)); out.append((s[:k] + site + s[k + 6:], pwm))
    return out + [("ACGGT", pwm), ("".join(r.choice(list("ACGT"), 200)), pwm)]


@P.task(5, "Scan a DNA sequence with a log-odds matrix (4 × L, rows A, C, G, T) on both strands. Return (position, strand, score) of the best hit: position is the 0-based start on the forward strand, "
           "strand is '+' or '-', and a '-' hit means the reverse complement of the window matches. Prefer the leftmost, then '+', among equal scores. Return None if the sequence is shorter than the motif.",
        "For each window, score it and its reverse complement by adding the matrix entries of its letters.",
        cases(lambda *a: best_motif_hit(*a), _scan_cases, same=lambda x, y: (x is None and y is None) or (x is not None and y is not None and x[0] == y[0] and x[1] == y[1] and abs(x[2] - y[2]) < 1e-9), label=lambda a: f"sequence of {len(a[0])} bases"))
def best_motif_hit(sequence, pwm):
    L = pwm.shape[1]; row = dict(A=0, C=1, G=2, T=3); comp = str.maketrans("ACGT", "TGCA"); best = None
    for i in range(len(sequence) - L + 1):
        w = sequence[i:i + L]
        for strand, s in (("+", w), ("-", w[::-1].translate(comp))):
            score = float(sum(pwm[row[c], j] for j, c in enumerate(s)))
            if best is None or score > best[2] + 1e-12: best = (i, strand, score)
    return best
