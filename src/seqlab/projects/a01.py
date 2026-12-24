"""A01: find the origin of replication of a real bacterium."""
import random
from collections import defaultdict

import numpy as np

from .. import data, io
from .core import cases, project

P = project("A01", "Find where a genome starts to copy itself",
            "Locate the origin of replication of Haemophilus influenzae from its sequence alone: the minimum of the GC skew, then the words that are unusually "
            "frequent near it when mismatches and the opposite strand are allowed, then words that form clumps.", "A01_replication_origins")


def genome(name="hinf_genome"): return max(io.read_fasta(data.fetch(name)).values(), key=len).upper()


def _random(n, seed): r = random.Random(seed); return "".join(r.choice("ACGT") for _ in range(n))


def _skew_cases(): return [("CATGGGCATCGGCCATACGCC",), ("GAGCCACCGCGATA",), ("AAAA",), (_random(5000, 1),), (genome(),)]


@P.task(3, "The skew after i letters is (number of G) − (number of C) among the first i letters of `text`. Return the list of all i from 1 to len(text) at which the skew is smallest. "
           "The last case is the whole genome, 1.8 million letters.",
        "One pass with a running total. With numpy: a cumulative sum of (+1 for G, −1 for C), then the positions equal to its minimum.",
        cases(lambda *a: skew_minima(*a), _skew_cases, label=lambda a: f"a text of {len(a[0]):,} letters"))
def skew_minima(text):
    letters = np.frombuffer(text.encode(), "S1"); skew = np.cumsum((letters == b"G").astype(int) - (letters == b"C"))
    return (np.flatnonzero(skew == skew.min()) + 1).tolist()


def _window():
    g = genome(); i = skew_minima(g)[0]; return g[i:i + 500]


def _frequent_cases(): return [("ACGTTGCATGTCGCATGATGCATGAGAGCT", 4, 1), ("AAAAAAAAAA", 2, 1), (_random(300, 2), 6, 2), (_window(), 9, 1)]


@P.task(5, "Return the set of k-letter words w for which Count(w) + Count(reverse complement of w) is largest, where Count counts the places in `text` that differ from the word in at most d letters. "
           "The words need not occur in the text. The last case is the 500 letters after the skew minimum of the genome, with k = 9 and d = 1.",
        "Do not try all 4^k words. Every window of the text 'votes' for each word within d mismatches of it, and for each word within d mismatches of its reverse complement.",
        cases(lambda *a: frequent_words_both_strands(*a), _frequent_cases, same=lambda a, b: set(a) == set(b), label=lambda a: f"{len(a[0])} letters, k = {a[1]}, d = {a[2]}"))
def frequent_words_both_strands(text, k, d):
    def neighbours(word, d):
        if d == 0: return {word}
        if len(word) == 1: return set("ACGT")
        out = set()
        for rest in neighbours(word[1:], d):
            if sum(x != y for x, y in zip(rest, word[1:])) < d: out.update(c + rest for c in "ACGT")
            else: out.add(word[0] + rest)
        return out
    complement = str.maketrans("ACGT", "TGCA"); votes = defaultdict(int)
    for i in range(len(text) - k + 1):
        window = text[i:i + k]
        for word in neighbours(window, d): votes[word] += 1
        for word in neighbours(window.translate(complement)[::-1], d): votes[word] += 1
    best = max(votes.values()); return {w for w, v in votes.items() if v == best}


def _clump_cases(): return [("CGGACTCGACAGATGTGAAGAACGACAATGTGAAGACTCGACACGACAGAGTGAAGAGAAGAGGAAACATTGTAA", 5, 50, 4), (_random(3000, 3), 4, 60, 3), ("AAAAAAAA", 2, 4, 3), (genome()[:60_000], 9, 500, 3)]


@P.task(4, "Return the set of k-letter words that occur at least t times inside some window of L letters of `text` (each occurrence must lie wholly inside the window). "
           "The last case is the first 60,000 letters of the genome with k = 9, L = 500 and t = 3.",
        "List the start positions of every word once. A word forms a clump if some t consecutive starts span at most L − k.",
        cases(lambda *a: clumps(*a), _clump_cases, same=lambda a, b: set(a) == set(b), label=lambda a: f"{len(a[0]):,} letters, k = {a[1]}, L = {a[2]}, t = {a[3]}"))
def clumps(text, k, L, t):
    starts = defaultdict(list)
    for i in range(len(text) - k + 1): starts[text[i:i + k]].append(i)
    return {w for w, p in starts.items() if any(p[i + t - 1] - p[i] <= L - k for i in range(len(p) - t + 1))}
