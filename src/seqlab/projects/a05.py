"""A05: sequence alignment."""
import random

import numpy as np

from .. import data, io
from .core import cases, project

P = project("A05", "Align two sequences three ways",
            "Write the three dynamic programmes that sequence comparison rests on: the best global score, the best local alignment with its traceback, and the score with affine gaps. "
            "The larger cases are pieces of two real Zika virus genomes.", "A05_alignment")


def zika_pair(n=600):
    z = [v.upper() for v in io.read_fasta(data.fetch("zika_genomes")).values()]; return z[0][2000:2000 + n], z[-1][2000:2000 + n]


def _mutated(n, seed, rate=0.15):
    r = random.Random(seed); a = "".join(r.choice("ACGT") for _ in range(n)); b = []
    for c in a:
        u = r.random()
        if u < rate / 3: continue
        b.append(r.choice("ACGT") if u < 2 * rate / 3 else c)
        if u > 1 - rate / 3: b.append(r.choice("ACGT"))
    return a, "".join(b)


def _global_cases(): return [("GAGA", "GAT", 1, -1, -2), ("ACGT", "", 1, -1, -2), ("", "", 1, -1, -2), (*_mutated(60, 1), 2, -3, -4), (*_mutated(200, 2), 1, -1, -1), (*zika_pair(), 1, -1, -2)]


@P.task(4, "Return the best score of a global alignment of `a` and `b` (every letter of both is used): `match` for equal letters, `mismatch` for different ones, `gap` for a letter against a gap. The last case is 600 × 600 letters.",
        "One row at a time: best[i][j] = max(best[i−1][j−1] + match or mismatch, best[i−1][j] + gap, best[i][j−1] + gap), with the first row and column filled with gaps.",
        cases(lambda *a: global_score(*a), _global_cases, same=lambda a, b: a == b, label=lambda a: f"{len(a[0])} × {len(a[1])} letters, scores {a[2:]}"))
def global_score(a, b, match, mismatch, gap):
    y = np.frombuffer(b.encode(), np.uint8); steps = gap * np.arange(len(b) + 1); row = steps.copy()
    for i, c in enumerate(a, 1):
        best = np.empty(len(b) + 1, dtype=np.int64); best[0] = gap * i
        best[1:] = np.maximum(row[:-1] + np.where(y == ord(c), match, mismatch), row[1:] + gap)        # from the diagonal and from above
        row = np.maximum.accumulate(best - steps) + steps                                              # from the left: any number of gaps
    return int(row[-1])


def _local_inputs(): return [("GAGTTCGA", "CCGTTCAA", 1, -1, -2), (*_mutated(80, 3), 2, -3, -4), ("AAAA", "CCCC", 1, -1, -1), ("TT" + _mutated(120, 4)[0] + "GG", "CC" + _mutated(120, 4)[1] + "AA", 1, -2, -2), (*zika_pair(250), 1, -1, -2)]


def _local_ok(fn):
    for n, (a, b, match, mismatch, gap) in enumerate(_local_inputs(), 1):
        want = local_alignment(a, b, match, mismatch, gap)[0]; score, x, y = fn(a, b, match, mismatch, gap)
        if score != want: return 0.0, f"Case {n} ({len(a)} × {len(b)} letters): the best local score is {want}, you returned {score}."
        if len(x) != len(y) or x.replace("-", "") not in a or y.replace("-", "") not in b: return 0.0, f"Case {n}: the two aligned strings must have equal length and, without their gaps, be pieces of a and b."
        columns = sum(gap if "-" in (p, q) else match if p == q else mismatch for p, q in zip(x, y))
        if columns != score: return 0.0, f"Case {n}: you report a score of {score}, but the columns of your alignment add up to {columns}."
    return 1.0, "All 5 alignments are valid and optimal."


@P.task(6, "Return (score, aligned piece of a, aligned piece of b) for the best local alignment: the best-scoring alignment of any piece of `a` with any piece of `b`. "
           "The two strings have equal length and use '-' for gaps. If nothing scores above 0, return (0, '', ''). Any optimal alignment is accepted.",
        "As the global table, but no cell goes below 0 and no row or column starts with gaps. Remember the largest cell; trace back from it until a cell with 0.", _local_ok)
def local_alignment(a, b, match, mismatch, gap):
    S = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int64)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            S[i, j] = max(0, S[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), S[i - 1, j] + gap, S[i, j - 1] + gap)
    i, j = np.unravel_index(S.argmax(), S.shape); score, x, y = int(S[i, j]), [], []
    while S[i, j] > 0:
        if S[i, j] == S[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch): x.append(a[i - 1]); y.append(b[j - 1]); i -= 1; j -= 1
        elif S[i, j] == S[i - 1, j] + gap: x.append(a[i - 1]); y.append("-"); i -= 1
        else: x.append("-"); y.append(b[j - 1]); j -= 1
    return score, "".join(x[::-1]), "".join(y[::-1])


def _affine_cases(): return [("ACGT", "AT", 1, -1, -3, -1), ("AAAA", "", 1, -1, -3, -1), ("ACGTACGT", "ACGT", 2, -2, -5, -1), (*_mutated(40, 5), 1, -3, -4, -1), (*_mutated(100, 6, 0.25), 2, -1, -6, -1),
                              ("ACGTTTTTTTACGT", "ACGTACGT", 1, -1, -2, -2), (*zika_pair(150), 1, -1, -4, -1)]


@P.task(5, "Return the best global alignment score with affine gaps: a run of L gap symbols in a row costs `gap_open` + (L − 1) · `gap_extend` (both negative). A gap in one sequence may be followed directly by a gap in the other.",
        "Three tables: the best score ending in a match or mismatch, ending in a gap in a, ending in a gap in b. A gap table is fed by 'open from any table' or 'extend from itself'.",
        cases(lambda *a: affine_score(*a), _affine_cases, same=lambda a, b: a == b, label=lambda a: f"{len(a[0])} × {len(a[1])} letters, scores {a[2:]}"))
def affine_score(a, b, match, mismatch, gap_open, gap_extend):
    low = float("-inf"); n, m = len(a), len(b)
    M = [[low] * (m + 1) for _ in range(n + 1)]; X = [[low] * (m + 1) for _ in range(n + 1)]; Y = [[low] * (m + 1) for _ in range(n + 1)]; M[0][0] = 0
    for i in range(1, n + 1): X[i][0] = gap_open + (i - 1) * gap_extend                                 # X: a letter of a against a gap
    for j in range(1, m + 1): Y[0][j] = gap_open + (j - 1) * gap_extend                                 # Y: a letter of b against a gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            M[i][j] = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]) + (match if a[i - 1] == b[j - 1] else mismatch)
            X[i][j] = max(max(M[i - 1][j], Y[i - 1][j]) + gap_open, X[i - 1][j] + gap_extend)
            Y[i][j] = max(max(M[i][j - 1], X[i][j - 1]) + gap_open, Y[i][j - 1] + gap_extend)
    return int(max(M[n][m], X[n][m], Y[n][m]))
