"""A small exact-match read mapper in numpy, fast enough for a yeast genome on a laptop.

Idea: write each 24-base word as a number in base 4. Sort all words of the genome once; then finding
a read is a binary search. Words that occur more than once are dropped, so every hit is unique.
Reads with an error in the word are lost. bowtie2 and BWA rescue those; use them for real projects.
"""
from __future__ import annotations

import gzip

import numpy as np

K = 24
_CODE = np.full(256, 4, np.uint8)
_CODE[[65, 67, 71, 84]] = range(4)


def words(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All K-base words along the last axis as integers, and whether each is free of N."""
    n = codes.shape[-1] - K + 1
    out = np.zeros(codes.shape[:-1] + (n,), np.int64)
    ok = np.ones(out.shape, bool)
    for i in range(K):
        c = codes[..., i:i + n]
        out = out * 4 + np.minimum(c, 3)
        ok &= c < 4
    return out, ok


class GenomeIndex:
    def __init__(self, genome: dict[str, str]):
        self.names, self.sizes, keys, pos = list(genome), [len(s) for s in genome.values()], [], []
        offset = 0
        self.offset = []
        for s in genome.values():
            self.offset.append(offset)
            w, ok = words(_CODE[np.frombuffer(s.encode(), np.uint8)])
            keys.append(w[ok])
            pos.append(np.flatnonzero(ok) + offset)
            offset += len(s)
        keys, pos = np.concatenate(keys), np.concatenate(pos)
        order = np.argsort(keys, kind="stable")
        keys, pos = keys[order], pos[order]
        once = np.r_[True, keys[1:] != keys[:-1]] & np.r_[keys[1:] != keys[:-1], True]
        self.keys, self.pos = keys[once], pos[once]
        self.offset = np.array(self.offset)

    def lookup(self, w):
        i = np.minimum(np.searchsorted(self.keys, w), len(self.keys) - 1)
        return np.where(self.keys[i] == w, self.pos[i], -1)

    def map(self, codes: np.ndarray):
        """Map the first K bases of each read. Returns the 5' end in genome-wide coordinates (-1 if
        not found uniquely) and whether the read lies on the reverse strand."""
        head = codes[:, :K]
        good = (head < 4).all(1)
        fwd = self.lookup(words(head)[0][:, 0])
        rev = self.lookup(words(np.where(head < 4, 3 - head, 4)[:, ::-1])[0][:, 0])
        f, r = good & (fwd >= 0) & (rev < 0), good & (rev >= 0) & (fwd < 0)
        return np.where(f, fwd, np.where(r, rev + K - 1, -1)), r

    def chrom(self, p):
        """Split genome-wide positions into (chromosome number, position)."""
        c = np.searchsorted(self.offset, p, "right") - 1
        return c, p - self.offset[c]


def read_codes(path, length: int = 50, skip: int = 0) -> np.ndarray:
    """Bases of a FASTQ file as a matrix of 0..3 (4 = N or past the end of the read)."""
    with gzip.open(path, "rb") as fh:
        seqs = fh.read().split(b"\n")[1::4]
    out = np.full((len(seqs), length), 4, np.uint8)
    for i, s in enumerate(seqs):
        a = np.frombuffer(s, np.uint8)[skip:skip + length]
        out[i, :len(a)] = _CODE[a]
    return out


def map_pairs(index: GenomeIndex, r1, r2, max_len: int = 1000) -> dict[str, np.ndarray]:
    """Map read pairs. Keeps pairs that face each other on one chromosome."""
    p1, s1 = index.map(read_codes(r1, K))
    p2, s2 = index.map(read_codes(r2, K))
    ok = (p1 >= 0) & (p2 >= 0) & (s1 != s2)
    a, b = np.where(s1, p2, p1), np.where(s1, p1, p2) + 1
    c1, start = index.chrom(np.maximum(a, 0))
    c2, _ = index.chrom(np.maximum(b - 1, 0))
    ok &= (c1 == c2) & (b > a) & (b - a <= max_len)
    return dict(chrom=c1[ok], start=start[ok], end=(start + b - a)[ok], read1_reverse=s1[ok], total=len(p1))
