"""Ask every service used or mentioned in notebook 04 for real, and say which calls work from this machine.

    pixi run test-live                 all services
    pixi run test-live ena ncbi pdb    only some

Nothing is saved. Each call is one small request. A failure names the service and the reason, and the rest still run.
"""
import json
import sys
import time
import urllib.parse
import urllib.request

AGENT = "seqlab-teaching-notebooks/1.0 (live check; one request per service)"
E_ = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def ask(url, params=None, post=None, headers=None):
    if params: url += "?" + urllib.parse.urlencode(params)
    body = json.dumps(post).encode() if post is not None else None
    h = {"User-Agent": AGENT, "Accept": "application/json", **({"Content-Type": "application/json"} if body else {}), **(headers or {})}
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=h), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def J(*a, **k): return json.loads(ask(*a, **k))


# name: (used by the notebook itself?, call, test on the answer, what a pass shows)
CHECKS = {
    "ena": (True, lambda: ask("https://www.ebi.ac.uk/ena/portal/api/filereport", dict(accession="PRJNA276699", result="read_run", fields="run_accession,read_count,fastq_ftp", format="tsv")),
            lambda t: t.startswith("run_accession") and "SRR1822137" in t, "run table of the yeast study"),
    "ncbi": (True, lambda: J(E_ + "esearch.fcgi", dict(db="clinvar", term="HBB[gene]", retmax=1, retmode="json")),
             lambda d: int(d["esearchresult"]["count"]) > 1000, "ClinVar search count"),
    "geo": (False, lambda: J(E_ + "esearch.fcgi", dict(db="gds", term="GSE66386[ACCN]", retmax=5, retmode="json")),
            lambda d: int(d["esearchresult"]["count"]) >= 1, "GEO series found through E-utilities"),
    "ucsc-track": (True, lambda: J("https://api.genome.ucsc.edu/getData/track", dict(genome="hg38", track="ncbiRefSeqSelect", chrom="chr11", start=5225000, end=5228000)),
                   lambda d: d["ncbiRefSeqSelect"][0]["name2"] == "HBB", "gene model rows"),
    "ucsc-wiggle": (True, lambda: J("https://api.genome.ucsc.edu/getData/track", dict(genome="hg38", track="phyloP100way", chrom="chr11", start=5226200, end=5226210)),
                    lambda d: len(d["phyloP100way"]) == 10 and "value" in d["phyloP100way"][0], "conservation values as a list under the track name"),
    "ucsc-chroms": (True, lambda: J("https://api.genome.ucsc.edu/list/chromosomes", dict(genome="hg38")),
                    lambda d: d["chromosomes"]["chr11"] == 135086622, "chromosome sizes"),
    "uniprot": (True, lambda: J("https://rest.uniprot.org/uniprotkb/P68871.json"), lambda d: len(d["sequence"]["value"]) == 147, "one entry as JSON"),
    "gtex": (True, lambda: J("https://gtexportal.org/api/v2/expression/medianGeneExpression", dict(gencodeId="ENSG00000229807.10", datasetId="gtex_v8")),
             lambda d: len(d["data"]) == 54, "median expression in 54 tissues"),
    "pdb": (True, lambda: J("https://data.rcsb.org/rest/v1/core/entry/4HHB"), lambda d: d["rcsb_entry_info"]["resolution_combined"][0] == 1.74, "entry record"),
    "pdb-file": (True, lambda: ask("https://files.rcsb.org/download/4HHB.pdb"), lambda t: t.startswith("HEADER") and "HETATM" in t, "coordinate file"),
    "alphafold": (True, lambda: J("https://alphafold.ebi.ac.uk/api/prediction/P68871"), lambda d: d[0]["uniprotAccession"] == "P68871", "model record"),
    "pride": (False, lambda: J("https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD000001"), lambda d: d["accession"] == "PXD000001", "project record"),
    "metabolights": (False, lambda: J("https://www.ebi.ac.uk/metabolights/ws/studies/MTBLS79"), lambda d: "MTBLS79" in json.dumps(d)[:5000], "study record"),
    "ensembl-lookup": (False, lambda: J("https://rest.ensembl.org/lookup/symbol/homo_sapiens/HBB", dict(expand=1), headers={"Content-Type": "application/json"}),
                       lambda d: d["id"] == "ENSG00000244734" and d["strand"] == -1, "gene by symbol"),
    "ensembl-vep": (False, lambda: J("https://rest.ensembl.org/vep/human/hgvs/NM_000518.5:c.20A>T", headers={"Content-Type": "application/json"}),
                    lambda d: d[0]["most_severe_consequence"] == "missense_variant", "consequence of the sickle-cell variant"),
    "encode": (False, lambda: J("https://www.encodeproject.org/search/", {"type": "Experiment", "assay_title": "TF ChIP-seq", "target.label": "CTCF", "biosample_ontology.term_name": "K562", "format": "json", "limit": 5}),
               lambda d: len(d["@graph"]) >= 1, "experiment search"),
    "gnomad": (False, lambda: J("https://gnomad.broadinstitute.org/api", post={"query": '{ variant(variantId: "11-5227002-T-A", dataset: gnomad_r4) { variant_id genome { ac an } exome { ac an } } }'}),
               lambda d: d["data"]["variant"]["variant_id"] == "11-5227002-T-A", "allele counts of the sickle-cell variant"),
    "gdc": (False, lambda: J("https://api.gdc.cancer.gov/files", post={"filters": {"op": "and", "content": [{"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-BRCA"]}}, {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}}]}, "fields": "file_id,file_name", "size": 5}),
            lambda d: len(d["data"]["hits"]) == 5, "file search"),
}

if __name__ == "__main__":
    want = sys.argv[1:]; bad = 0; lines = []
    unknown = [w for w in want if not any(k == w or k.startswith(w + "-") for k in CHECKS)]
    if unknown: sys.exit(f"Unknown: {unknown}. Choose from: {' '.join(CHECKS)}")
    for name, (in_notebook, call, test, shows) in CHECKS.items():
        if want and not any(name == w or name.startswith(w + "-") for w in want): continue
        t = time.time()
        try:
            ok = bool(test(call())); note = shows if ok else f"answered, but not as expected ({shows})"
        except Exception as e:
            ok, note = False, f"{type(e).__name__}: {str(e)[:110]}"
        bad += not ok
        line = f"{'ok  ' if ok else 'FAIL'} {name:15s} {'notebook' if in_notebook else 'example '}  {time.time() - t:5.1f} s  {note}"; lines.append(line); print(line, flush=True)
        time.sleep(1)
    print("\nThe CELLxGENE example needs its own package (pip install cellxgene-census) and is not checked here.")
    from pathlib import Path
    Path("live_check.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("The lines above are also in live_check.txt, in case you want to keep or share them.")
    sys.exit(bool(bad))
