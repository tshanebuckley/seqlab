"""A09: a read mapper from the Burrows-Wheeler transform."""
import random

import numpy as np

from .. import data, io
from .core import cases, project

P = project("A09", "Build the index behind every read mapper",
            "Sort the suffixes of a piece of the yeast genome, undo a Burrows-Wheeler transform, and count the matches of short reads by backward search, without ever looking at the genome itself.", "A09_burrows_wheeler")


def yeast(n=10_000, start=30_000):
    g = io.read_fasta(data.fetch("yeast_genome")); return next(iter(g.values())).upper()[start:start + n] + "$"


def bwt_of(text): sa = suffix_array(text); return "".join(text[i - 1] for i in sa)


def _random(n, seed): r = random.Random(seed); return "".join(r.choice("ACGT") for _ in range(n)) + "$"


def _array_cases(): return [("AACGATAGCGGTAGA$",), ("panamabananas$",), ("AAAAAAAA$",), ("$",), (_random(2000, 1),), (yeast(),)]


@P.task(5, "Return the suffix array of `text`: the list of start positions of its suffixes in alphabetical order. The text ends with '$', which sorts before every letter. The last case is 10,000 letters of yeast chromosome I.",
        "sorted(range(n), key=lambda i: text[i:]) works here but copies every suffix. Faster: sort by the first letter, then by the first 2, 4, 8 … letters, using the ranks from the round before as keys (prefix doubling).",
        cases(lambda *a: suffix_array(*a), _array_cases, same=lambda a, b: list(a) == list(b), label=lambda a: f"{len(a[0]):,} letters"))
def suffix_array(text):
    n = len(text); rank = np.frombuffer(text.encode(), np.uint8).astype(np.int64); k = 1
    while True:
        second = np.r_[rank[k:], np.full(k, -1)][:n]; order = np.lexsort((second, rank))
        new_group = (rank[order][1:] != rank[order][:-1]) | (second[order][1:] != second[order][:-1])
        rank = np.empty(n, np.int64); rank[order] = np.r_[0, np.cumsum(new_group)]
        if rank.max() == n - 1: return order.tolist()
        k *= 2


def _inverse_cases(): return [(bwt_of(t),) for t in ("panamabananas$", "AAAAAAAA$", "$", _random(3000, 2), yeast())]


@P.task(4, "`transform` is the Burrows-Wheeler transform of a text that ends with '$'. Return the text.",
        "Sorting the letters of the transform gives the first column. The i-th A of the last column and the i-th A of the first column are the same letter of the text: a stable sort of the positions gives that mapping. Follow it n times.",
        cases(lambda *a: inverse_bwt(*a), _inverse_cases, same=lambda a, b: a == b, label=lambda a: f"{len(a[0]):,} letters"))
def inverse_bwt(transform):
    last = np.frombuffer(transform.encode(), np.uint8); order = np.argsort(last, kind="stable"); row, out = int(order[0]), []
    for _ in range(len(transform)): row = int(order[row]); out.append(transform[row])
    return "".join(out)


def _count_cases():
    r = random.Random(3); t = yeast(); reads = []
    for _ in range(300):
        i = r.randrange(len(t) - 25); read = list(t[i:i + r.choice((4, 8, 20))])
        if r.random() < 0.3: read[r.randrange(len(read))] = r.choice("ACGT")
        reads.append("".join(read))
    return [(bwt_of("panamabananas$"), ["ana", "a", "nab", "x", "panamabananas", "bananas", "sp"]), (bwt_of("AAAAAAAA$"), ["A", "AAA", "AAAAAAAA", "AAAAAAAAA", "C"]), (bwt_of(t), reads)]


@P.task(6, "`transform` is the Burrows-Wheeler transform of a text. Return, for each pattern, how many times it occurs in the text (overlapping occurrences count), using only the transform.",
        "Backward search. Keep a range [top, bottom) of rows; for each letter c of the pattern from its end: top = first[c] + count of c in transform[:top], bottom = first[c] + count of c in transform[:bottom]. "
        "first[c] is the number of letters smaller than c; precompute the running counts.",
        cases(lambda *a: count_matches(*a), _count_cases, same=lambda a, b: list(a) == list(b), label=lambda a: f"a text of {len(a[0]):,} letters and {len(a[1])} patterns"))
def count_matches(transform, patterns):
    last = np.frombuffer(transform.encode(), np.uint8); letters = sorted(set(transform))
    before = {c: np.r_[0, np.cumsum(last == ord(c))] for c in letters}; first = {c: int((last < ord(c)).sum()) for c in letters}; out = []
    for pattern in patterns:
        top, bottom = 0, len(transform)
        for c in reversed(pattern):
            if c not in first: top = bottom = 0; break
            top, bottom = first[c] + int(before[c][top]), first[c] + int(before[c][bottom])
            if top >= bottom: break
        out.append(max(bottom - top, 0))
    return out
