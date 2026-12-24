"""P18: from an accession to data. Build requests and read the answers of six public services, without a client library."""
import json
import urllib.parse

import numpy as np

from .. import api
from .core import cases, close, project

ENA = "https://www.ebi.ac.uk/ena/portal/api/filereport"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
UCSC = "https://api.genome.ucsc.edu/getData/track"
GTEX = "https://gtexportal.org/api/v2/expression/medianGeneExpression"
ENA_FIELDS = "run_accession,sample_title,library_strategy,read_count,base_count,fastq_bytes,fastq_ftp"
CLINVAR_TERM = 'HBB[gene] AND "pathogenic"[Clinical significance] AND "single nucleotide variant"[Type of variation]'

P = project("P18", "From an accession to data",
            "A paper gives you the accession PRJNA276699 and a gene, HBB. Using answers from ENA, NCBI, UCSC, GTEx and the Protein Data Bank (fetched once and kept in data/api_cache), "
            "write the small functions that every data-fetching script needs: build a request, read a table, convert coordinates, pick records out of JSON, "
            "and measure something in a structure. The grader uses real answers from each service, so nothing needs the network.", "18_public_data_apis")


def _same_url(got, want):
    a, b = urllib.parse.urlparse(got), urllib.parse.urlparse(want)
    return (a.scheme, a.netloc, a.path.rstrip("/")) == (b.scheme, b.netloc, b.path.rstrip("/")) and urllib.parse.parse_qs(a.query) == urllib.parse.parse_qs(b.query)


@P.task(2, "Return the address that asks ENA's file report for the runs of a study or run accession, as a tab-separated table with the given fields. "
           "The base is https://www.ebi.ac.uk/ena/portal/api/filereport and the parameters are accession, result=read_run, fields (comma-separated) and format=tsv.",
        "urllib.parse.urlencode turns a dictionary into a query string and escapes what needs escaping.",
        cases(lambda *a: ena_url(*a), [("PRJNA276699", ["run_accession", "fastq_ftp"]), ("SRR1822153", ["run_accession", "read_count", "library_strategy"]), ("ERP 1", ["run_accession"])], same=_same_url))
def ena_url(accession, fields):
    return ENA + "?" + urllib.parse.urlencode(dict(accession=accession, result="read_run", fields=",".join(fields), format="tsv"))


def _report(): return api.get(ENA, dict(accession="PRJNA276699", result="read_run", fields=ENA_FIELDS, format="tsv"))


@P.task(3, "Read ENA's table. Return a list with one dictionary per run: 'run' (accession), 'reads' (integer), 'paired' (True if there are two FASTQ files) "
           "and 'urls' (the FASTQ addresses, each starting with https://). ENA separates several files with a semicolon and leaves out the scheme.",
        "Split the text into lines and each line on tabs. The first line names the columns.",
        cases(lambda t: parse_filereport(t), lambda: [(_report(),), ("\n".join(_report().split("\n")[:3]),), ("run_accession\tread_count\tfastq_ftp\nERR1\t10\tftp.sra.ebi.ac.uk/vol1/ERR1.fastq.gz\n",)]))
def parse_filereport(text):
    lines = [l.split("\t") for l in text.strip().split("\n")]; out = []
    for row in lines[1:]:
        r = dict(zip(lines[0], row)); files = [f for f in r.get("fastq_ftp", "").split(";") if f]
        out.append(dict(run=r["run_accession"], reads=int(r["read_count"]), paired=len(files) == 2, urls=["https://" + f for f in files]))
    return out


@P.task(2, "UCSC counts positions from 0 and leaves the end out; Ensembl, VCF and HGVS count from 1 and include the end. "
           "Convert a UCSC interval (chrom, start, end) to an Ensembl-style string such as '11:5225465-5227071', without the 'chr'.",
        "Only the start moves, by one. The mitochondrial chromosome is chrM at UCSC and MT at Ensembl.",
        cases(lambda *a: ucsc_to_ensembl(*a), [("chr11", 5225464, 5227071), ("chrX", 0, 1), ("chrM", 100, 200), ("chr1", 999, 1000)], same=lambda a, b: a == b))
def ucsc_to_ensembl(chrom, start, end):
    name = "MT" if chrom == "chrM" else chrom.removeprefix("chr")
    return f"{name}:{start + 1}-{end}"


def _clinvar():
    ids = api.get_json(EUTILS + "esearch.fcgi", dict(db="clinvar", term=CLINVAR_TERM, retmax=20, retmode="json"))["esearchresult"]["idlist"]
    return api.get(EUTILS + "esummary.fcgi", dict(db="clinvar", id=",".join(ids[:8]), retmode="json"))


@P.task(3, "Given the text of an E-utilities esummary answer for ClinVar (JSON), return a list of (title, classification, consequences) for each record, in the order of result['uids']. "
           "The classification is germline_classification['description']; the consequences are the list molecular_consequence_list.",
        "json.loads, then walk result[uid] for each uid. The 'uids' entry is a list, not a record.",
        cases(lambda t: clinvar_records(t), lambda: [(_clinvar(),)], same=lambda a, b: [tuple(x[:2]) + (list(x[2]),) for x in a] == [tuple(x[:2]) + (list(x[2]),) for x in b]))
def clinvar_records(text):
    result = json.loads(text)["result"]
    return [(result[u]["title"], result[u]["germline_classification"]["description"], result[u]["molecular_consequence_list"]) for u in result["uids"]]


def _gtex(): return api.get(GTEX, dict(gencodeId="ENSG00000229807.10", datasetId="gtex_v8"))


@P.task(2, "Given the text of GTEx's median-expression answer for one gene (JSON), return the `n` tissues with the highest median, as (tissue, TPM) pairs, highest first.",
        "The records are under 'data', with 'tissueSiteDetailId' and 'median'.",
        cases(lambda t, n: top_tissues(t, n), lambda: [(_gtex(), 3), (_gtex(), 1), (_gtex(), 10)], same=lambda a, b: [x[0] for x in a] == [x[0] for x in b] and close([x[1] for x in a], [x[1] for x in b])))
def top_tissues(text, n):
    rows = sorted(json.loads(text)["data"], key=lambda r: -r["median"])
    return [(r["tissueSiteDetailId"], r["median"]) for r in rows[:n]]


def read_atoms(pdb_text):
    """ATOM and HETATM lines of a PDB file as dictionaries. The format is fixed-width: columns matter, not spaces."""
    out = []
    for l in pdb_text.splitlines():
        if l.startswith(("ATOM", "HETATM")):
            out.append(dict(het=l.startswith("HETATM"), atom=l[12:16].strip(), residue=l[17:20].strip(), chain=l[21], number=int(l[22:26]),
                            xyz=np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), element=l[76:78].strip()))
    return out


def _pdb(): return api.get("https://files.rcsb.org/download/4HHB.pdb")


@P.task(4, "In a PDB file, find the amino acids of one chain that have any atom within `cutoff` ångström of the iron atom (element FE) of that chain's haem group. "
           "Return them as a sorted list of (residue number, three-letter name). Coordinates are in columns 31-38, 39-46 and 47-54 of ATOM and HETATM lines; "
           "the chain is column 22, the residue number columns 23-26, the residue name 18-20, the atom name 13-16 and the element 77-78.",
        "Slice by column, never split on spaces: fields run together when numbers are large. Find the FE atom of the chain first, then measure every protein atom of that chain against it.",
        cases(lambda t, c, d: near_iron(t, c, d), lambda: [(_pdb(), "A", 3.0), (_pdb(), "B", 3.0), (_pdb(), "A", 5.0), (_pdb(), "D", 4.5)], label=lambda a: f"4HHB chain {a[1]}, {a[2]} Å"))
def near_iron(pdb_text, chain, cutoff):
    atoms = [a for a in read_atoms(pdb_text) if a["chain"] == chain]
    iron = next(a["xyz"] for a in atoms if a["het"] and a["element"] == "FE")
    return sorted({(a["number"], a["residue"]) for a in atoms if not a["het"] and np.linalg.norm(a["xyz"] - iron) <= cutoff})
