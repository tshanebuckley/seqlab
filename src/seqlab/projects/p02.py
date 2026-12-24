"""P02: reads, alignment and molecule counting."""
import numpy as np
from scipy import optimize

from .core import cases, project

P = project("P02", "Reads, alignment and molecules",
            "Read a quality string, score a local alignment, count molecules with UMIs, and estimate how many distinct molecules a library holds.", "02_reads_alignment_umis")


@P.task(2, "Return the error probability of each base of a FASTQ quality string (Phred + 33), as an array.", "Q = ord(character) − 33 and p = 10^(−Q/10).",
        cases(lambda q: error_probabilities(q), [("IIII",), ("!5?I",), ("#" * 10 + "F" * 5,)]))
def error_probabilities(quality):
    return 10 ** (-(np.frombuffer(quality.encode(), np.uint8).astype(float) - 33) / 10)


def _pairs():
    r = np.random.default_rng(0); out = [("ACGT", "ACGT", 2, -1, -2), ("AAAA", "CCCC", 2, -1, -2), ("GGTTGACTA", "TGTTACGG", 3, -3, -2)]
    for _ in range(5):
        a = "".join(r.choice(list("ACGT"), r.integers(5, 40))); b = a[r.integers(0, 3):] if r.random() < 0.5 else "".join(r.choice(list("ACGT"), r.integers(5, 40)))
        out.append((a, "".join(c if r.random() > 0.15 else r.choice(list("ACGT")) for c in b), 2, -1, -2))
    return out


@P.task(4, "Return the best local alignment score of two strings (Smith-Waterman) with the given scores for a match, a mismatch and a gap of one base.",
        "A table H of size (len(a)+1) × (len(b)+1), all zeros at first. Each cell is the largest of 0, the diagonal plus match or mismatch, the cell above plus gap, the cell to the left plus gap. The answer is the largest cell.",
        cases(lambda *a: local_alignment_score(*a), _pairs, same=lambda x, y: int(x) == int(y), label=lambda a: f"{a[0][:12]}… against {a[1][:12]}…"))
def local_alignment_score(a, b, match=2, mismatch=-1, gap=-2):
    H = np.zeros((len(a) + 1, len(b) + 1), int)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            H[i, j] = max(0, H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), H[i - 1, j] + gap, H[i, j - 1] + gap)
    return int(H.max())


@P.task(2, "Each read is a (chromosome, position, strand, UMI) tuple. Return the number of distinct molecules: reads that agree in all four are copies of one molecule.", "A set of tuples.",
        cases(lambda r: count_molecules(r), [([("1", 5, "+", "AAC"), ("1", 5, "+", "AAC"), ("1", 5, "-", "AAC"), ("1", 6, "+", "AAC"), ("2", 5, "+", "AAC"), ("1", 5, "+", "AAG")],), ([],), ([("x", 1, "+", "A")] * 7,)],
              same=lambda x, y: int(x) == int(y), label=lambda a: f"{len(a[0])} reads"))
def count_molecules(reads):
    return len(set(reads))


@P.task(4, "A library was sequenced to `total` reads, of which `unique` were distinct. Assuming every molecule is equally likely to be read, return the number of distinct molecules C in the library, "
           "which solves unique = C·(1 − exp(−total / C)).",
        "There is no formula for C, so solve numerically: scipy.optimize.brentq on f(C) = C·(1 − exp(−total/C)) − unique, between `unique` and a very large number. If unique equals total, no finite C fits: return infinity.",
        cases(lambda *a: library_size(*a), [(1_000_000, 800_000), (1_000_000, 300_000), (5000, 4999), (200, 200), (10_000_000, 9_000_000)], same=lambda x, y: (np.isinf(x) and np.isinf(y)) or abs(x - y) <= 1e-4 * abs(y)))
def library_size(total, unique):
    if unique >= total: return float("inf")
    return float(optimize.brentq(lambda c: c * (1 - np.exp(-total / c)) - unique, unique, 1e15))
