"""P09: structural variants. What a deletion, duplication or fusion does to the genes it touches."""
import numpy as np
import pandas as pd

from .. import api, data, io
from .core import cases, project

P = project("P09", "Structural variants: what do they hit?",
            "Recognise a structural variant from the way a read pair maps, compare variant calls by overlap, list the genes a variant removes, "
            "and work out whether a deletion inside a gene or a fusion of two genes keeps the reading frame.", "09_structural_variants")

UCSC = "https://api.genome.ucsc.edu/getData/track"
REGION = dict(genome="hg38", chrom="chr11", start=5200000, end=5320000)


def load_cluster():
    """The beta-globin cluster: genes (name, start, end, strand) and the ClinVar structural variants that overlap it (start, end, size, type, class, condition, name)."""
    g = pd.DataFrame(api.get_json(UCSC, dict(track="ncbiRefSeqSelect", **REGION))["ncbiRefSeqSelect"])
    genes = pd.DataFrame(dict(name=g.name2, start=g.txStart, end=g.txEnd, strand=g.strand, cds_start=g.cdsStart, cds_end=g.cdsEnd, exon_starts=g.exonStarts, exon_ends=g.exonEnds))
    c = pd.DataFrame(api.get_json(UCSC, dict(track="clinvarCnv", **REGION))["clinvarCnv"])
    svs = pd.DataFrame({"start": c.chromStart, "end": c.chromEnd, "size": c.chromEnd - c.chromStart, "type": c.type, "class": c.clinSign, "condition": c.phenotypeList, "name": c.origName.str.split(" : ").str[-1]}).sort_values("size").reset_index(drop=True)
    return genes, svs


def load_gene(transcript="ENST00000319363"):
    """Coding exon lengths of a real gene with many exons (IL17RA on chromosome 22), in reading order."""
    t = io.read_gtf(data.fetch("chr22_gtf"), features=("exon", "CDS")); c = t[(t.feature == "CDS") & (t.transcript_id == transcript)].sort_values("start")
    return str(c.gene_name.iloc[0]), [int(x) for x in ((c.end - c.start).tolist() if c.strand.iloc[0] == "+" else (c.end - c.start).tolist()[::-1])]


@P.task(4, "A read pair from a library with inserts of `mean` ± `sd` bases maps with its two reads on chromosomes `chrom1`, `chrom2`, at leftmost positions `pos1` ≤ `pos2`, on strands `strand1`, `strand2` "
           "(for the read at pos1 and the read at pos2). Return what it suggests: 'translocation' if the chromosomes differ; 'inversion' if both reads are on the same strand; "
           "'tandem duplication' if the left read is on '-' and the right on '+'; otherwise, by the distance pos2 − pos1: 'deletion' if it is more than mean + 4·sd, 'insertion' if less than mean − 4·sd, and 'normal' if in between.",
        "A normal pair points inwards: left read on '+', right read on '-', about one insert apart. Each structural variant breaks one of those three properties.",
        cases(lambda *a: pair_signature(*a), [("1", 100, "+", "1", 420, "-", 350, 30), ("1", 100, "+", "1", 5400, "-", 350, 30), ("1", 100, "+", "1", 160, "-", 350, 30), ("1", 100, "+", "1", 420, "+", 350, 30),
                                             ("1", 100, "-", "1", 420, "-", 350, 30), ("1", 100, "-", "1", 4000, "+", 350, 30), ("1", 100, "+", "7", 420, "-", 350, 30), ("2", 500, "+", "2", 980, "-", 350, 30)], same=lambda x, y: x == y))
def pair_signature(chrom1, pos1, strand1, chrom2, pos2, strand2, mean, sd):
    if chrom1 != chrom2: return "translocation"
    if strand1 == strand2: return "inversion"
    if strand1 == "-": return "tandem duplication"
    d = pos2 - pos1; return "deletion" if d > mean + 4 * sd else "insertion" if d < mean - 4 * sd else "normal"


@P.task(2, "Return the reciprocal overlap of two half-open intervals: the length of their overlap divided by the length of the longer interval (0 if they do not overlap).",
        "Overlap = min(ends) − max(starts), if positive. Dividing by the longer one means both intervals must be mostly covered: a small call inside a huge one scores low.",
        cases(lambda *a: reciprocal_overlap(*a), [(100, 200, 150, 250), (100, 200, 100, 200), (100, 200, 300, 400), (0, 1000, 400, 500), (10, 20, 20, 30), (0, 10, 5, 10_000)]))
def reciprocal_overlap(start1, end1, start2, end2):
    return max(0, min(end1, end2) - max(start1, start2)) / max(end1 - start1, end2 - start2)


def _gene_cases():
    genes, svs = load_cluster(); g = list(zip(genes.name, genes.start, genes.end)); return [(int(s), int(e), g) for s, e in zip(svs.start[::4], svs.end[::4])] + [(5_210_000, 5_215_000, g)]


@P.task(3, "`genes` is a list of (name, start, end). Return a dictionary for the genes that a variant from `start` to `end` (half-open) touches: 'whole' if the gene lies entirely inside the variant, 'part' if it only overlaps.",
        "Overlap: gene start < variant end and gene end > variant start. Whole: variant start ≤ gene start and gene end ≤ variant end.",
        cases(lambda *a: genes_hit(*a), _gene_cases, same=lambda x, y: dict(x) == dict(y), label=lambda a: f"variant of {a[1] - a[0]:,} bases"))
def genes_hit(start, end, genes):
    return {n: ("whole" if start <= s and e <= end else "part") for n, s, e in genes if s < end and e > start}


def _frame_cases():
    name, exons = load_gene(); return [(exons, 2, 2), (exons, 3, 4), (exons, 2, 6), (exons, 5, 5), (exons, 1, 1), (exons, len(exons), len(exons)), ([90, 100, 110], 2, 2), ([90, 99, 111], 2, 2)]


@P.task(4, "A deletion removes whole coding exons number `first` to `last` (1-based, both included) of a gene whose coding exon lengths, in reading order, are `exon_lengths`. Return 'start lost' if exon 1 is removed, "
           "'end lost' if the last exon is removed (and not the first), 'in frame' if the removed coding bases are a multiple of three, and 'frameshift' otherwise.",
        "Sum the lengths of the removed exons and take the remainder on division by 3. This is the reading-frame rule that separates Becker from Duchenne muscular dystrophy.",
        cases(lambda *a: exon_deletion_effect(*a), _frame_cases, same=lambda x, y: x == y, label=lambda a: f"exons {a[1]} to {a[2]} of {len(a[0])}"))
def exon_deletion_effect(exon_lengths, first, last):
    if first == 1: return "start lost"
    if last == len(exon_lengths): return "end lost"
    return "in frame" if sum(exon_lengths[first - 1:last]) % 3 == 0 else "frameshift"


@P.task(4, "A fusion joins the first `k5` coding exons of a 5′ gene (lengths `exons5`) to the coding exons of a 3′ gene from number `k3` on (lengths `exons3`, 1-based). "
           "Return True if the 3′ gene is read in its own frame, so that a fusion protein with its normal amino acids can be made.",
        "The 5′ part contributes sum(exons5[:k5]) coding bases. The 3′ part normally starts after sum(exons3[:k3 − 1]) bases. The frame is kept if the two numbers leave the same remainder on division by 3.",
        cases(lambda *a: fusion_in_frame(*a), [([90, 60, 33], 2, [120, 45, 90], 2), ([90, 61, 33], 2, [120, 45, 90], 2), ([100, 50], 1, [200, 99], 2), ([100, 50], 2, [30, 60, 99], 3), ([10], 1, [11, 5], 2), ([3], 1, [7, 9], 1)], same=lambda x, y: bool(x) == bool(y)))
def fusion_in_frame(exons5, k5, exons3, k3):
    return sum(exons5[:k5]) % 3 == sum(exons3[:k3 - 1]) % 3
