"""Minimal, readable parsers for common sequencing formats (standard library + numpy).

Real pipelines use samtools/pysam. These are short enough to read in one sitting
and work on every platform, including native Windows.
"""
from __future__ import annotations

import gzip
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import pandas as pd


def opener(path):
    """Open plain or gzipped text."""
    return gzip.open(path, "rt") if str(path).endswith((".gz", ".bgz")) else open(path)


# --------------------------------------------------------------------- FASTQ/A
def read_fastq(path, limit: int | None = None) -> Iterator[tuple[str, str, str]]:
    """Yield (name, sequence, quality string)."""
    with opener(path) as fh:
        n = 0
        while (name := fh.readline().rstrip()) and (limit is None or n < limit):
            seq = fh.readline().rstrip()
            fh.readline()  # the '+' separator
            yield name[1:], seq, fh.readline().rstrip()
            n += 1


def read_fasta(path, only: set[str] | None = None) -> dict[str, str]:
    out, name, parts = {}, None, []
    with opener(path) as fh:
        for line in fh:
            if line[0] == ">":
                if name is not None:
                    out[name] = "".join(parts)
                name, parts = line[1:].split()[0], []
                if only is not None and name not in only:
                    name = None
            elif name is not None:
                parts.append(line.strip())
    if name is not None:
        out[name] = "".join(parts)
    return out


_COMP = str.maketrans("ACGTUNacgtun", "TGCAANtgcaan")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


# ------------------------------------------------------------------------- GTF
def read_gtf(path, features=("exon", "CDS")) -> pd.DataFrame:
    """GTF as a table with 0-based half-open coordinates."""
    d = pd.read_csv(
        path, sep="\t", comment="#", header=None, dtype={0: str},
        names=["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attr"],
    )
    if features is not None:
        d = d[d.feature.isin(features)].copy()
    d["start"] -= 1
    for key in ("gene_id", "gene_name", "transcript_id"):
        d[key] = d.attr.str.extract(rf'{key} "([^"]*)"', expand=False)
    return d.drop(columns=["attr", "score", "source"]).reset_index(drop=True)


# ------------------------------------------------------------------------- BAM
_SEQ = np.frombuffer(b"=ACMGRSVTWYHKDBN", dtype=np.uint8)
CIGAR_OPS = "MIDNSHP=X"


@dataclass
class Read:
    """One alignment. Positions are 0-based."""
    name: str
    flag: int
    chrom: str | None
    pos: int
    mapq: int
    cigar: list[tuple[str, int]]
    mate_pos: int
    tlen: int
    seq: str
    qual: np.ndarray

    @property
    def is_reverse(self): return bool(self.flag & 16)
    @property
    def is_unmapped(self): return bool(self.flag & 4)
    @property
    def is_duplicate(self): return bool(self.flag & 1024)
    @property
    def is_secondary(self): return bool(self.flag & 0x900)
    @property
    def is_read1(self): return bool(self.flag & 64)
    @property
    def is_paired(self): return bool(self.flag & 1)

    @property
    def end(self) -> int:
        return self.pos + sum(n for op, n in self.cigar if op in "MDN=X")

    def blocks(self) -> list[tuple[int, int, int]]:
        """Aligned blocks as (reference start, read start, length)."""
        r, q, out = self.pos, 0, []
        for op, n in self.cigar:
            if op in "M=X":
                out.append((r, q, n)); r += n; q += n
            elif op in "DN":
                r += n
            elif op in "IS":
                q += n
        return out

    def junctions(self) -> list[tuple[int, int]]:
        """Introns: reference spans skipped by an N operation."""
        r, out = self.pos, []
        for op, n in self.cigar:
            if op == "N":
                out.append((r, r + n))
            if op in "MDN=X":
                r += n
        return out


def read_bam(path) -> Iterator[Read]:
    """Iterate over a BAM file.

    BAM is BGZF (many small gzip members back to back), so Python's gzip module
    can read it. Inside is a header, then fixed-layout binary records.
    """
    with gzip.open(path, "rb") as fh:
        assert fh.read(4) == b"BAM\1", "not a BAM file"
        fh.read(struct.unpack("<i", fh.read(4))[0])
        chroms = []
        for _ in range(struct.unpack("<i", fh.read(4))[0]):
            ln = struct.unpack("<i", fh.read(4))[0]
            chroms.append(fh.read(ln)[:-1].decode())
            fh.read(4)
        while len(size := fh.read(4)) == 4:
            b = fh.read(struct.unpack("<i", size)[0])
            tid, pos, lname, mapq, _bin, ncig, flag, lseq, _mt, mpos, tlen = struct.unpack(
                "<iiBBHHHiiii", b[:32])
            o = 32
            name = b[o:o + lname - 1].decode(); o += lname
            cig = [(CIGAR_OPS[c & 15], c >> 4) for c in struct.unpack(f"<{ncig}I", b[o:o + 4 * ncig])]
            o += 4 * ncig
            packed = np.frombuffer(b, np.uint8, (lseq + 1) // 2, o); o += (lseq + 1) // 2
            nib = np.empty(packed.size * 2, np.uint8)
            nib[::2], nib[1::2] = packed >> 4, packed & 15
            seq = _SEQ[nib[:lseq]].tobytes().decode()
            qual = np.frombuffer(b, np.uint8, lseq, o)
            yield Read(name, flag, chroms[tid] if tid >= 0 else None, pos, mapq, cig, mpos, tlen, seq, qual)


# ------------------------------------------------------------------------ Hi-C
def read_cool(path, chrom: str, weight: str | None = None) -> tuple[np.ndarray, int]:
    """Dense symmetric contact matrix for one chromosome from a .cool (HDF5) file."""
    with h5py.File(path, "r") as h:
        names = [c.decode() for c in h["chroms/name"][:]]
        i = names.index(chrom)
        lo, hi = h["indexes/chrom_offset"][i], h["indexes/chrom_offset"][i + 1]
        a, b = h["indexes/bin1_offset"][lo], h["indexes/bin1_offset"][hi]
        x, y, v = h["pixels/bin1_id"][a:b], h["pixels/bin2_id"][a:b], h["pixels/count"][a:b]
        keep = y < hi
        m = np.zeros((hi - lo, hi - lo))
        m[x[keep] - lo, y[keep] - lo] = v[keep]
        m = np.triu(m) + np.triu(m, 1).T
        if weight:
            w = h[f"bins/{weight}"][lo:hi]
            m = m * w[:, None] * w[None, :]
        return m, int(h.attrs["bin-size"])


def read_vcf(path) -> pd.DataFrame:
    rows = []
    with opener(path) as fh:
        for line in fh:
            if line[0] != "#":
                f = line.rstrip("\n").split("\t")
                gt = re.split(r"[/|]", f[9].split(":")[0]) if len(f) > 9 else []
                rows.append((f[0], int(f[1]) - 1, f[3], f[4], sum(g not in "0." for g in gt)))
    return pd.DataFrame(rows, columns=["chrom", "pos", "ref", "alt", "n_alt"])


def read_gmt(path) -> dict[str, list[str]]:
    with open(path) as fh:
        return {p[0]: p[2:] for p in (line.rstrip().split("\t") for line in fh)}


# ----------------------------------------------------------- PLINK 2 genotypes
class Pgen:
    """Read hard-call genotypes from a PLINK 2 .pgen file (variable-width records, biallelic).

    Each variant is stored in whichever way is smallest: raw 2-bit codes, 1 bit per person for
    the two common values, or a list of differences from a constant or from an earlier variant.
    """

    def __init__(self, path):
        self.b = np.fromfile(path, np.uint8)
        assert bytes(self.b[:3]) == b"\x6c\x1b\x10", "unsupported .pgen storage mode"
        self.n_variants, self.n = (int(x) for x in self.b[3:11].view("<u4"))
        ctl = int(self.b[11])
        wide_type, len_bytes = bool(ctl & 4), (ctl & 3) + 1
        allele_bytes, flags = (ctl >> 4) & 3, ctl >> 6
        assert not allele_bytes, "multiallelic files are not supported"
        blocks = -(-self.n_variants // 65536)
        first = self.b[12:12 + 8 * blocks].view("<u8")
        p = 12 + 8 * blocks
        self.kind, self.start = np.empty(self.n_variants, np.uint8), np.empty(self.n_variants, np.int64)
        for k in range(blocks):
            lo = k * 65536
            m = min(65536, self.n_variants - lo)
            if wide_type:
                t = self.b[p:p + m]; p += m
            else:
                x = self.b[p:p + (m + 1) // 2]; p += (m + 1) // 2
                t = np.stack([x & 15, x >> 4], 1).ravel()[:m]
            raw = self.b[p:p + m * len_bytes].reshape(m, len_bytes).astype(np.int64); p += m * len_bytes
            size = (raw << (8 * np.arange(len_bytes))).sum(1)
            if flags == 3:
                p += -(-m // 8)
            self.kind[lo:lo + m] = t & 7
            self.start[lo:lo + m] = int(first[k]) + np.r_[0, np.cumsum(size[:-1])]
        # differences refer to the last variant that is not itself stored as a difference (types 2 and 3)
        self.base = np.maximum.accumulate(np.where((self.kind & 6) == 2, -1, np.arange(self.n_variants)))
        self._id_bytes = 1 if self.n <= 256 else 2 if self.n <= 65536 else 3

    def _codes(self, p, count):
        """Unpack 2-bit codes, lowest bits first."""
        x = self.b[p:p + (count + 3) // 4]
        return np.stack([x & 3, (x >> 2) & 3, (x >> 4) & 3, x >> 6], 1).ravel()[:count]

    def _patch(self, g, p):
        """Apply a list of (person, genotype) differences starting at byte p."""
        b, count, shift = self.b, 0, 0
        while True:                                       # variable-length integer: 7 bits per byte
            x = int(b[p]); p += 1; count |= (x & 127) << shift; shift += 7
            if x < 128:
                break
        if not count:
            return
        groups, w = (count + 63) // 64, self._id_bytes
        ids = b[p:p + groups * w].reshape(groups, w).astype(np.int64)
        ids = (ids << (8 * np.arange(w))).sum(1); p += groups * w + groups - 1
        val = self._codes(p, count); p += (count + 3) // 4
        need = count - groups                             # the rest are gaps from the previous person
        raw = b[p:p + 3 * need]
        ends = np.flatnonzero(raw < 128)[:need]
        if need and ends[-1] == need - 1:                 # usual case: every gap fits in one byte
            gaps = raw[:need].astype(np.int64)
        else:
            gaps = np.array([sum((int(v) & 127) << (7 * i) for i, v in enumerate(c)) for c in np.split(raw[:ends[-1] + 1], ends[:-1] + 1)]) if need else np.empty(0, np.int64)
        who = np.empty(count, np.int64)
        head = np.arange(count) % 64 == 0
        who[head], who[~head] = ids, gaps
        for s in range(0, count, 64):
            who[s:s + 64] = np.cumsum(who[s:s + 64])
        g[who] = val

    def _decode(self, i):
        k, p = int(self.kind[i]), int(self.start[i])
        if k == 0:
            return self._codes(p, self.n).copy()
        if k == 1:
            c = int(self.b[p]); nb = (self.n + 7) // 8
            g = (c >> 2) + (c & 3) * np.unpackbits(self.b[p + 1:p + 1 + nb], bitorder="little")[:self.n]
            self._patch(g, p + 1 + nb)
            return g
        if k in (2, 3):
            if self._cache[0] != self.base[i]:
                self._cache = (int(self.base[i]), self._decode(int(self.base[i])))
            g = self._cache[1].copy()
            self._patch(g, p)
            if k == 3:
                g = np.array([2, 1, 0, 3], np.uint8)[g]
            return g
        g = np.full(self.n, k & 3, np.uint8)
        self._patch(g, p)
        return g

    _cache = (-1, None)

    def read(self, variants) -> np.ndarray:
        """Alternative-allele counts (0, 1, 2; -1 = missing) for the given variant indices."""
        out = np.empty((len(variants), self.n), np.int8)
        for r, i in enumerate(variants):
            out[r] = self._decode(int(i))
        out[out == 3] = -1
        return out


# ---------------------------------------------------------------- mass spectrometry
def read_mzml(path):
    """Yield one dictionary per spectrum of an mzML file: level, rt (seconds), mz and intensity arrays, and for MS2 the
    precursor m/z and charge. mzML is XML with the peak lists packed as base64 text, sometimes zlib-compressed."""
    import base64
    import xml.etree.ElementTree as ET
    import zlib

    tag = lambda e: e.tag.rsplit("}", 1)[-1]
    for _, el in ET.iterparse(path):
        if tag(el) != "spectrum": continue
        s = dict(id=el.get("id"), level=1, rt=np.nan, precursor_mz=np.nan, charge=0)
        for p in el.iter():
            name, value = p.get("name"), p.get("value")
            if tag(p) != "cvParam": continue
            if name == "ms level": s["level"] = int(value)
            elif name == "scan start time": s["rt"] = float(value) * (60 if p.get("unitName") == "minute" else 1)
            elif name == "selected ion m/z": s["precursor_mz"] = float(value)
            elif name == "charge state": s["charge"] = int(value)
        for arr in el.iter():
            if tag(arr) != "binaryDataArray": continue
            names = {p.get("name") for p in arr if tag(p) == "cvParam"}
            raw = base64.b64decode(next(b.text or "" for b in arr if tag(b) == "binary"))
            if "zlib compression" in names: raw = zlib.decompress(raw)
            values = np.frombuffer(raw, "<f8" if "64-bit float" in names else "<f4").astype(float)
            s["mz" if "m/z array" in names else "intensity"] = values
        el.clear()
        yield s
