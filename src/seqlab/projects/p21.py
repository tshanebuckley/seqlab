"""P21: isoforms from long reads. Real nanopore reads on the start of chromosome 22."""
import numpy as np

from .. import data, io
from .core import cases, project

P = project("P21", "Isoforms from long reads",
            "A long read can cover a whole transcript, so its chain of introns names the isoform directly. Extract intron chains from real nanopore alignments, "
            "compare them with the annotation, and decide which reads are known isoforms, fragments of them, or something new.", "21_long_read_isoforms")

LIBRARIES = {"K562 direct RNA": "lr_k562_drna", "MCF7 direct RNA": "lr_mcf7_drna", "K562 direct cDNA": "lr_k562_cdna", "MCF7 direct cDNA": "lr_mcf7_cdna"}


def load_reads(name):
    """Primary alignments of one library."""
    return [r for r in io.read_bam(data.fetch(name)) if not r.is_unmapped and not r.is_secondary and not r.flag & 0x800]


def load_transcripts():
    """Transcript id -> dict(gene, name, strand, start, end, introns), with introns as (exon end, next exon start), 0-based half-open like the alignments."""
    g = io.read_gtf(data.fetch("chr22_gtf")); g = g[g.feature == "exon"]; out = {}
    for t, d in g.groupby("transcript_id"):
        d = d.sort_values("start")
        out[t] = dict(gene=d.gene_id.iloc[0], name=d.gene_name.iloc[0] if isinstance(d.gene_name.iloc[0], str) else d.gene_id.iloc[0], strand=d.strand.iloc[0], start=int(d.start.min()), end=int(d.end.max()),
                      introns=tuple((int(a), int(b)) for a, b in zip(d.end.to_numpy()[:-1], d.start.to_numpy()[1:])))
    return out


def _cigars():
    reads = load_reads("lr_mcf7_drna"); pick = [r for r in reads if r.junctions()][:6] + [r for r in reads if not r.junctions()][:2]
    return [(r.pos, list(r.cigar)) for r in pick] + [(100, [("M", 10), ("N", 50), ("M", 5), ("D", 3), ("M", 5), ("I", 2), ("N", 20), ("M", 4)]), (0, [("S", 5), ("M", 20)])]


@P.task(3, "An alignment starts at 0-based position `pos` and has a CIGAR given as a list of (operation, length) pairs. Return its introns as a list of (start, end), 0-based half-open: the stretches skipped by N operations.",
        "Walk along the reference. M, D, N, = and X advance the position; I, S, H and P do not. Each N gives one intron from the current position to the position plus its length.",
        cases(lambda *a: introns_from_cigar(*a), _cigars, same=lambda x, y: [tuple(map(int, v)) for v in x] == [tuple(map(int, v)) for v in y], label=lambda a: f"alignment at {a[0]:,} with {len(a[1])} operations"))
def introns_from_cigar(pos, cigar):
    out = []
    for op, n in cigar:
        if op == "N": out.append((pos, pos + n))
        if op in "MDN=X": pos += n
    return out


@P.task(2, "Return the N50 of a list of read lengths: the length L such that reads of length L or longer hold at least half of all bases.", "Sort from longest to shortest, add up, and stop when the running total reaches half of the sum.",
        cases(lambda l: n50(l), lambda: [([len(r.seq) for r in load_reads("lr_k562_cdna")],), ([10, 10, 10, 10],), ([100, 1, 1, 1],), ([5, 4, 3, 2, 1],)], same=lambda x, y: int(x) == int(y), label=lambda a: f"{len(a[0])} reads"))
def n50(lengths):
    l = np.sort(np.asarray(lengths))[::-1]; return int(l[np.searchsorted(np.cumsum(l), l.sum() / 2)])


def chains(transcripts): return {t: v["introns"] for t, v in transcripts.items() if v["introns"]}


def is_subchain(part, whole):
    """True if `part` occurs in `whole` as a run of consecutive introns."""
    n = len(part); return any(whole[i:i + n] == part for i in range(len(whole) - n + 1))


def _chain_cases():
    tx = chains(load_transcripts()); reads = load_reads("lr_k562_cdna") + load_reads("lr_mcf7_drna"); seen = {}
    for r in reads: seen.setdefault(classify_chain(tuple(r.junctions()), tx), []).append(tuple(r.junctions()))
    return [(c, tx) for group in seen.values() for c in group[:6]]


@P.task(6, "Classify the intron chain of a read against the annotation (`transcripts`: id → tuple of introns). Return 'unspliced' if the read has no intron; 'full match' if its chain equals a transcript's whole chain; "
           "'fragment' if it is a run of consecutive introns of a transcript; 'novel combination' if every intron start and every intron end is annotated somewhere but the chain is none of the above; "
           "and 'novel site' if any start or end is not annotated.",
        "Test in that order. For the last two, collect the set of all annotated intron starts and the set of all ends. These are the SQANTI classes FSM, ISM, NIC and NNC.",
        cases(lambda *a: classify_chain(*a), _chain_cases, same=lambda x, y: x == y, label=lambda a: f"a read with {len(a[0])} introns"))
def classify_chain(chain, transcripts):
    chain = tuple(chain)
    if not chain: return "unspliced"
    if any(chain == t for t in transcripts.values()): return "full match"
    if any(is_subchain(chain, t) for t in transcripts.values()): return "fragment"
    starts = {a for t in transcripts.values() for a, _ in t}; ends = {b for t in transcripts.values() for _, b in t}
    return "novel combination" if all(a in starts and b in ends for a, b in chain) else "novel site"


def _compat_cases():
    tx = chains(load_transcripts()); out = []
    for r in load_reads("lr_k562_cdna"):
        c = tuple(r.junctions())
        if c and len(compatible_transcripts(c, tx)) > 1: out.append((c, tx))
        if len(out) == 8: break
    return out + [((), tx), (((1, 2),), tx)]


@P.task(3, "Return the sorted list of transcript ids that a read's intron chain is compatible with: those of which the chain is the whole chain or a run of consecutive introns. An empty chain is compatible with none.",
        "The helper is_subchain in seqlab.projects.p21 does the comparison. A fragment is often compatible with several isoforms: that ambiguity is what the EM of notebook 17 resolves.",
        cases(lambda *a: compatible_transcripts(*a), _compat_cases, same=lambda x, y: list(x) == list(y), label=lambda a: f"a read with {len(a[0])} introns"))
def compatible_transcripts(chain, transcripts):
    chain = tuple(chain)
    return sorted(t for t, c in transcripts.items() if chain and is_subchain(chain, c))


@P.task(4, "Snap an intron chain to the annotation: move each intron start to the nearest annotated intron start if one lies within `tolerance` bases, and likewise each end. Return the corrected chain as a tuple. "
           "`starts` and `ends` are sorted arrays of annotated positions.",
        "np.searchsorted finds the neighbours of a position in a sorted array; compare the one on each side. Alignments of noisy reads often miss a splice site by a few bases, and without this step they look novel.",
        cases(lambda *a: snap_chain(*a), [(((100, 200), (303, 398)), np.array([98, 300, 500]), np.array([201, 400]), 3), (((100, 200),), np.array([90, 110]), np.array([200]), 5), (((10, 20),), np.array([]), np.array([]), 5), (((100, 200), (300, 400)), np.array([100, 300]), np.array([200, 400]), 0)],
              same=lambda x, y: tuple(map(tuple, x)) == tuple(map(tuple, y))))
def snap_chain(chain, starts, ends, tolerance):
    def nearest(x, ref):
        if len(ref) == 0: return x
        i = np.searchsorted(ref, x); best = min((ref[j] for j in (i - 1, i) if 0 <= j < len(ref)), key=lambda v: (abs(v - x), v))
        return int(best) if abs(best - x) <= tolerance else x
    return tuple((nearest(a, starts), nearest(b, ends)) for a, b in chain)
