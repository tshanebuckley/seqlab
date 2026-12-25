"""P08: what does this variant do? Consequences of real ClinVar variants in the beta-globin gene, worked out by hand."""
import json

import pandas as pd

from .. import api
from .core import cases, project, threshold

CODONS = dict(zip((a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"), "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"))
THREE = dict(A="Ala", R="Arg", N="Asn", D="Asp", C="Cys", Q="Gln", E="Glu", G="Gly", H="His", I="Ile", L="Leu", K="Lys", M="Met", F="Phe", P="Pro", S="Ser", T="Thr", W="Trp", Y="Tyr", V="Val")
THREE["*"] = "Ter"
UCSC = "https://api.genome.ucsc.edu/getData/track"
REGION = dict(genome="hg38", chrom="chr11", start=5225000, end=5228000)


def revcomp(s): return s[::-1].translate(str.maketrans("ACGT", "TGCA"))


def load_hbb(live=False):
    """The gene model (from UCSC's RefSeq Select track), the reference sequence (from NCBI) and ClinVar's variants (from UCSC)."""
    row = api.get_json(UCSC, dict(track="ncbiRefSeqSelect", **REGION), live)["ncbiRefSeqSelect"][0]
    fasta = api.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", dict(db="nuccore", id="NC_000011.10", seq_start=5225001, seq_stop=5228000, rettype="fasta", retmode="text"), live)
    gene = dict(name=row["name2"], transcript=row["name"], strand=row["strand"], cds_start=int(row["cdsStart"]), cds_end=int(row["cdsEnd"]), offset=5225000,
                exons=[(int(a), int(b)) for a, b in zip(row["exonStarts"].strip(",").split(","), row["exonEnds"].strip(",").split(","))],
                genome="".join(fasta.split("\n")[1:]).upper())
    rows = api.get_json(UCSC, dict(track="clinvarMain", **REGION), live)["clinvarMain"]
    v = pd.DataFrame(rows); alleles = v.vcfDesc.str.split(":", expand=True)
    v["pos"] = alleles[1].astype(int) - 1                      # VCF counts from 1; we count from 0 like UCSC
    v["ref"], v["alt"] = alleles[2].str.split(">", expand=True)[0], alleles[2].str.split(">", expand=True)[1]
    v["stars"] = v["_starCount"].astype(int); v["hgvs"] = v.origName.str.split(" : ").str[-1]
    v = v[v.ref.str.fullmatch("[ACGT]+") & v.alt.str.fullmatch("[ACGT]+")].reset_index(drop=True)          # a few records use ambiguity codes
    return gene, v


def model(gene): return gene["genome"], gene["offset"], gene["exons"], gene["cds_start"], gene["cds_end"], gene["strand"]


P = project("P08", "What does this variant do?",
            "ClinVar lists about 1,850 short variants in and around HBB, the beta-globin gene. You are given the reference sequence and the gene model. "
            "Work out what each variant does to the protein, and the grader will compare your answers with ClinVar's own annotations for hundreds of real variants. "
            "Positions count from 0 on the forward strand, as UCSC does. HBB lies on the reverse strand.", "08_variant_interpretation")


def _cds_case(fn):
    gene, _ = load_hbb(); got = fn(*model(gene)); want = coding_sequence(*model(gene))
    if got == want: return 1.0, f"{len(want)} bases, starting {want[:9]} and ending {want[-6:]}."
    if isinstance(got, str) and revcomp(got) == want: return 0.3, "Right bases, wrong strand: the gene is on the reverse strand, so reverse-complement at the end."
    return 0.0, f"Expected {len(want)} bases starting {want[:12]}…, got {str(got)[:40]!r} ({len(got) if isinstance(got, str) else 'not a string'})."


@P.task(2, "Return the coding sequence as the ribosome reads it: the parts of the exons between cds_start and cds_end, joined, and reverse-complemented if strand is '-'. "
           "`genome[i]` is the base at genomic position offset + i. Exons are (start, end) pairs, end not included.",
        "Clip each exon to the coding range with max and min, join in genomic order, and flip at the end.", _cds_case)
def coding_sequence(genome, offset, exons, cds_start, cds_end, strand):
    pieces = [genome[max(a, cds_start) - offset:min(b, cds_end) - offset] for a, b in sorted(exons) if min(b, cds_end) > max(a, cds_start)]
    seq = "".join(pieces)
    return revcomp(seq) if strand == "-" else seq


@P.task(1, "Translate a coding sequence into one-letter amino acids, with * for a stop codon. Translate every complete codon, including the stop.",
        "Step through in threes. The table CODONS in seqlab.projects.p08 may be imported.",
        cases(lambda cds: translate(cds), lambda: [("ATGGTGCATCTGACTCCTGAGGAGAAGTCTTAA",), ("ATGTAGAAA",), ("ATGAAACC",), (coding_sequence(*model(load_hbb()[0])),)]))
def translate(cds):
    return "".join(CODONS[cds[i:i + 3]] for i in range(0, len(cds) - len(cds) % 3, 3))


def _positions():
    gene, v = load_hbb(); snv = v[v.type == "single nucleotide variant"]
    return [(int(p), gene["exons"], gene["cds_start"], gene["cds_end"], gene["strand"]) for p in snv.pos.drop_duplicates().sample(300, random_state=0)]


@P.task(3, "Return the 1-based position of a genomic base within the coding sequence (c.1 is the A of ATG), or None if the base is not coding.",
        "Count the coding bases that come before it in reading direction. On the reverse strand, 'before' means at higher genomic positions.",
        cases(lambda *a: coding_position(*a), _positions, same=lambda a, b: a == b))
def coding_position(pos, exons, cds_start, cds_end, strand):
    if not (cds_start <= pos < cds_end and any(a <= pos < b for a, b in exons)): return None
    before = 0
    for a, b in exons:
        a, b = max(a, cds_start), min(b, cds_end)
        if b <= a: continue
        if strand == "+": before += max(0, min(pos, b) - a)
        else: before += max(0, b - max(pos + 1, a))
    return before + 1


def region_of(pos, exons, cds_start, cds_end, strand):
    """Where a non-coding base lies, in ClinVar's words."""
    exons = sorted(exons)
    if pos < exons[0][0] or pos >= exons[-1][1]: return "outside"
    for (a, b), (c, d) in zip(exons, exons[1:]):                                   # the intron between two exons, on the forward strand
        if b <= pos < c:
            left, right = ("donor", "acceptor") if strand == "+" else ("acceptor", "donor")
            if pos < b + 2: return f"splice {left} variant"
            if pos >= c - 2: return f"splice {right} variant"
            return "intron variant"
    upstream = pos < cds_start if strand == "+" else pos >= cds_end
    return "5 prime UTR variant" if upstream else "3 prime UTR variant"


def _agreement(fn, kind):
    gene, v = load_hbb(); snv = v[(v.type == "single nucleotide variant") & v.molConseq.isin(TERMS)]
    got = [fn(int(r.pos), r.ref, r.alt, *model(gene)) for r in snv.itertuples()]
    return float((pd.Series(got, index=snv.index) == snv.molConseq).mean())


TERMS = ["missense variant", "synonymous variant", "nonsense", "initiator codon variant", "stop lost", "splice donor variant", "splice acceptor variant", "intron variant", "5 prime UTR variant", "3 prime UTR variant"]


@P.task(6, "Classify a single-base change, using ClinVar's terms: " + ", ".join(f"'{t}'" for t in TERMS) + ". `ref` and `alt` are forward-strand bases. "
           "The two intron bases next to an exon are the splice donor (start of the intron, in reading direction) or acceptor (end of the intron). Any change to the first codon is an 'initiator codon variant'.",
        "Non-coding first: outside the exons it is intron or splice, inside but outside the coding range it is a UTR. For a coding base, build the old and new codon. On the reverse strand, complement the alternative base.",
        threshold(lambda fn: _agreement(fn, "snv"), 0.97, 0.85, "{:.1%} agreement with ClinVar"))
def snv_consequence(pos, ref, alt, genome, offset, exons, cds_start, cds_end, strand):
    c = coding_position(pos, exons, cds_start, cds_end, strand)
    if c is None: return region_of(pos, exons, cds_start, cds_end, strand)
    cds = coding_sequence(genome, offset, exons, cds_start, cds_end, strand)
    alt = revcomp(alt) if strand == "-" else alt
    start = (c - 1) // 3 * 3; old = cds[start:start + 3]; new = old[:(c - 1) % 3] + alt + old[(c - 1) % 3 + 1:]
    if start == 0: return "initiator codon variant"
    a, b = CODONS[old], CODONS[new]
    return "synonymous variant" if a == b else "nonsense" if b == "*" else "stop lost" if a == "*" else "missense variant"


def _protein_agreement(fn):
    gene, v = load_hbb(); snv = v[(v.type == "single nucleotide variant") & v.molConseq.isin(["missense variant", "nonsense"]) & v.hgvs.str.contains(r"\(p\.")]
    want = snv.hgvs.str.extract(r"\((p\.[A-Za-z]+\d+[A-Za-z]+)\)")[0]
    got = pd.Series([fn(int(r.pos), r.ref, r.alt, *model(gene)) for r in snv.itertuples()], index=snv.index)
    return float((got == want).mean())


@P.task(3, "For a coding single-base change, return the protein change in HGVS form with three-letter amino acids, such as 'p.Glu7Val'. A new stop codon is 'Ter'. Count the first methionine as 1.",
        "The codon number is (c - 1) // 3 + 1. THREE in seqlab.projects.p08 maps one-letter to three-letter codes.",
        threshold(_protein_agreement, 0.99, 0.9, "{:.1%} of ClinVar's protein changes reproduced"))
def protein_change(pos, ref, alt, genome, offset, exons, cds_start, cds_end, strand):
    c = coding_position(pos, exons, cds_start, cds_end, strand)
    cds = coding_sequence(genome, offset, exons, cds_start, cds_end, strand)
    alt = revcomp(alt) if strand == "-" else alt
    start = (c - 1) // 3 * 3; old = cds[start:start + 3]; new = old[:(c - 1) % 3] + alt + old[(c - 1) % 3 + 1:]
    return f"p.{THREE[CODONS[old]]}{start // 3 + 1}{THREE[CODONS[new]]}"


def _indel_agreement(fn):
    gene, v = load_hbb(); ind = v[v.type.isin(["Deletion", "Duplication", "Insertion"]) & v.molConseq.isin(["frameshift variant", "inframe deletion", "inframe insertion", "inframe indel"])]
    want = ind.molConseq.str.split().str[0]; got = pd.Series([fn(r.ref, r.alt) for r in ind.itertuples()], index=ind.index)
    return float((got == want).mean())


@P.task(2, "For an insertion or deletion inside the coding sequence, given the VCF alleles, return 'frameshift' or 'inframe'.",
        "Only the change in length matters, and only whether three divides it.",
        threshold(_indel_agreement, 0.99, 0.9, "{:.1%} agreement with ClinVar"))
def indel_frame(ref, alt):
    return "inframe" if (len(alt) - len(ref)) % 3 == 0 else "frameshift"
