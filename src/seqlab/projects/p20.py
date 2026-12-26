"""P20: proximity labelling, crosslinks and RNA structure."""
import numpy as np
from scipy import stats

from .core import cases, project

P = project("P20", "Enrichment, crosslinks and base pairs",
            "Score RNAs for enrichment in a labelled fraction, locate protein-RNA crosslinks from read ends, test a region for binding, and fold an RNA by dynamic programming.", "20_apexseq_clip_structure")


def _count_pairs():
    r = np.random.default_rng(0); out = []
    for n in (30, 8): out.append((r.poisson(50, n).astype(float), r.poisson(80, n).astype(float), 1.0))
    return out + [(np.array([0.0, 10, 100]), np.array([0.0, 10, 50]), 0.5)]


@P.task(3, "Given counts per RNA in a labelled sample and in a control, return the log2 enrichment of each RNA: convert both to counts per million, add `pseudocount` to both, and take log2 of the ratio.",
        "Without the scaling, a deeper library looks enriched everywhere. Without the pseudocount, zeros give infinities.", cases(lambda *a: log2_enrichment(*a), _count_pairs, label=lambda a: f"{len(a[0])} RNAs"))
def log2_enrichment(labelled, control, pseudocount=1.0):
    return np.log2((labelled / labelled.sum() * 1e6 + pseudocount) / (control / control.sum() * 1e6 + pseudocount))


@P.task(3, "In iCLIP the reverse transcriptase stops at the crosslinked base, so the crosslink lies one base before the start of the read. Reads are 0-based half-open (start, end) with a strand. "
           "Return the crosslink position of each read: start − 1 on the '+' strand, and `end` on the '−' strand.",
        "On the minus strand the read's first base is its rightmost one, at end − 1, and 'before' means one further right.",
        cases(lambda *a: crosslink_positions(*a), [(np.array([100, 200, 300]), np.array([140, 230, 350]), np.array(["+", "-", "+"])), (np.array([5]), np.array([9]), np.array(["-"]))], same=lambda x, y: list(map(int, x)) == list(map(int, y))))
def crosslink_positions(starts, ends, strands):
    return np.where(np.asarray(strands) == "+", np.asarray(starts) - 1, np.asarray(ends))


@P.task(3, "A transcript has `n` crosslinks, `k` of them inside a region that covers a fraction `share` of its length. Return the probability of `k` or more in the region if crosslinks fell uniformly.",
        "Binomial: scipy.stats.binom.sf(k − 1, n, share).", cases(lambda *a: region_enrichment_p(*a), [(12, 40, 0.05), (0, 40, 0.05), (3, 3, 0.5), (30, 500, 0.02), (1, 10, 0.1)], same=lambda x, y: abs(np.log(x) - np.log(y)) < 1e-6))
def region_enrichment_p(k, n, share):
    return float(stats.binom.sf(k - 1, n, share))


def _rnas():
    r = np.random.default_rng(0); return [("GGGAAAUCCC", 3), ("GCGCGCGC", 3), ("AAAAAA", 3), ("GGGGAAAACCCCUUUUGGGG", 3), ("".join(r.choice(list("ACGU"), 45)), 3), ("GUGUAAAUGUG", 3), ("GGAAACC", 0)]


@P.task(6, "Return the largest number of base pairs an RNA can form (Nussinov). Allowed pairs are A-U, G-C and G-U. Pairs may nest but not cross, and the two bases of a pair must have at least `min_loop` bases between them.",
        "N[i][j] is the best for the stretch i..j: either j is unpaired (N[i][j−1]) or j pairs with some k in i..j−min_loop−1 (N[i][k−1] + 1 + N[k+1][j−1]). Fill by increasing length.",
        cases(lambda *a: max_base_pairs(*a), _rnas, same=lambda x, y: int(x) == int(y), label=lambda a: f"{a[0][:20]}{'…' if len(a[0]) > 20 else ''}, loop ≥ {a[1]}"))
def max_base_pairs(sequence, min_loop=3):
    n = len(sequence); ok = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}; N = np.zeros((n + 1, n + 1), int)
    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span; best = N[i, j - 1]
            for k in range(i, j - min_loop):
                if (sequence[k], sequence[j]) in ok: best = max(best, (N[i, k - 1] if k > i else 0) + 1 + N[k + 1, j - 1])
            N[i, j] = best
    return int(N[0, n - 1]) if n else 0
