"""Numbers quoted in the prose of notebooks 04, 08, 28, 35, 38 and 42. If data or code change, these fail and the text must be revisited.
Notebooks 04 and 08 read web services whose databases are updated: their numbers are checked as ranges."""
import numpy as np
import pandas as pd
from scipy import stats

from seqlab import api, omics, ui
from seqlab.projects import p04, p08, p28, p35, p38, p42


def test_notebook_04_haem_contacts():
    pdb = p04._pdb()
    assert p04.near_iron(pdb, "A", 2.5) == [(87, "HIS")] and p04.near_iron(pdb, "B", 2.5) == [(92, "HIS")]
    assert (63, "HIS") in p04.near_iron(pdb, "B", 5.0)                               # the distal histidine appears when the distance is widened
    assert [t for t, _ in p04.top_tissues(p04._gtex(), 2)] == ["Ovary", "Uterus"]


def test_notebook_08_variant_numbers():
    gene, cv = p08.load_hbb(); m = p08.model(gene); cds = p08.coding_sequence(*m)
    assert cds[18:21] == "GAG" and p08.protein_change(5227001, "T", "A", *m) == "p.Glu7Val"
    snv = cv[cv.type == "single nucleotide variant"].copy(); snv["cons"] = [p08.snv_consequence(int(p), r, a, *m) for p, r, a in zip(snv.pos, snv.ref, snv.alt)]
    path = snv.clinSign.str.contains("athogenic") & ~snv.clinSign.str.contains("onflicting"); benign = snv.clinSign.str.contains("enign")
    mis = snv[snv.cons == "missense variant"]
    # ClinVar is updated, so these are ranges around the values of December 2026 (477, 108, 20; 3 and 14; 0.17; 0.75; 9)
    assert 430 <= len(mis) <= 560 and 90 <= path[mis.index].sum() <= 140 and 12 <= benign[mis.index].sum() <= 40
    assert path[snv.cons == "synonymous variant"].sum() <= 8 and 8 <= path[snv.cons == "intron variant"].sum() <= 30
    coding = snv[snv.cons.isin(["missense variant", "synonymous variant", "nonsense", "initiator codon variant", "stop lost"])]
    assert 0.12 <= (coding.cons[path[coding.index]] == "nonsense").mean() <= 0.24
    ph = pd.DataFrame(api.get_json("https://api.genome.ucsc.edu/getData/track", dict(track="phyloP100way", genome="hg38", chrom="chr11", start=5225400, end=5227100))["phyloP100way"]).set_index("start").value
    a, b = mis.pos[path[mis.index]].map(ph).dropna(), mis.pos[benign[mis.index]].map(ph).dropna()
    assert 0.65 <= stats.mannwhitneyu(a, b).statistic / len(a) / len(b) <= 0.85
    non = snv[snv.cons == "nonsense"]; c = np.array([p08.coding_position(int(p), *m[2:]) for p in non.pos])
    assert 6 <= (c > 265).sum() <= 14 and set(c[non.phenotypeList.str.contains("ominant").to_numpy()]) <= set(c[c > 265])
    odds = lambda pts, prior=0.1: prior / (1 - prior) * 350 ** (pts / 8)
    assert round(odds(3) / (1 + odds(3)), 2) == 0.50 and odds(6) / (1 + odds(6)) >= 0.8995 and odds(10) / (1 + odds(10)) > 0.99 and odds(-7) / (1 + odds(-7)) < 0.001


def test_notebook_28_numbers():
    counts, genes, label = p28.load_pbmc(); p = pd.Series(label).value_counts(normalize=True).to_numpy()
    assert round(p28.heterotypic_fraction(p), 2) == 0.74
    g = {x: i for i, x in enumerate(genes)}; mk = np.array([g[x] for x in ("LYZ", "S100A8", "S100A9", "PPBP", "PF4", "HBB", "HBA1") if x in g]); ly = np.isin(label, ["CD4 T cells", "CD8 T cells", "B cells", "NK cells"]); soup = counts.sum(0) / counts.sum()
    base = p28.ambient_fraction(counts, soup, mk, ly); assert 0.05 < base < 0.07
    added = p28.ambient_fraction(p28.contaminate(counts, 0.1, 1)[0], soup, mk, ly); assert abs((added - base) / (1 - base) - 0.1) < 0.01
    t = np.isin(label, ["CD4 T cells", "CD8 T cells"]); assert 0.45 < (counts[t, g["LYZ"]] >= 1).mean() < 0.55
    C, truth, hetero = p28.planted(); s = p28.doublet_scores(C); assert p28.auc(s, truth) > 0.95
    top = s >= np.quantile(s, 0.92); assert top[truth][hetero].mean() > top[truth][~hetero].mean() + 0.1


def test_notebook_35_numbers():
    pep, prot_of, ups = omics.load_cptac(); a = [c for c in pep if c.startswith("6A")]; b = [c for c in pep if c.startswith("6B")]
    keep = (pep[a].notna().sum(1) >= 2) & (pep[b].notna().sum(1) >= 2); x = pep[keep] - pep[keep].median(); pr = x.groupby(prot_of[keep]).median(); pr = pr[(pr[a].notna().sum(1) >= 2) & (pr[b].notna().sum(1) >= 2)]
    u = pr.index.str.contains("ups", case=False); na, nb = pr[a].notna().sum(1), pr[b].notna().sum(1); df = na + nb - 2; lfc = pr[b].mean(1) - pr[a].mean(1); var = ((na - 1) * pr[a].var(1) + (nb - 1) * pr[b].var(1)) / df
    assert u.sum() == 29 and prot_of[ups].nunique() - u.sum() == 15 and abs(np.median(lfc[u]) - 1.52) < 0.02
    found = {}
    for d0 in (0, 4, 20):
        s = (d0 * var.median() + df * var) / (d0 + df); q = ui.bh(2 * stats.t.sf(np.abs(lfc / np.sqrt(s * (1 / na + 1 / nb))), df + d0)); found[d0] = ((q < 0.05)[u].sum(), (q < 0.05)[~u].sum())
    assert found == {0: (4, 0), 4: (14, 0), 20: (26, 3)}
    assert abs(p35.peptide_mass("LVNELTEFAK") - 1162.6234) < 1e-3


def test_notebook_38_numbers():
    raw, meta = omics.load_mtbls79(); qc = (meta.group == "QC").to_numpy(); b = meta.batch.to_numpy()
    pq = p38.pqn(raw, raw[qc].median()); co = p38.batch_correct(pq, b, qc)
    med = [round(float(p38.rsd(X[qc]).median()), 1) for X in (raw, pq, co)]; n20 = [int((p38.rsd(X[qc]) < 20).sum()) for X in (raw, pq, co)]
    assert med == [24.2, 18.5, 10.5] and n20 == [855, 1372, 2114]
    X, m = p38.cleaned(); bio = (m.group != "QC").to_numpy()
    assert int((p38.species_test(X[bio], m[bio]) < 0.05).sum()) == 987


def test_notebook_42_numbers():
    (blocks, sub), (tb, tsub) = omics.load_breast_tcga(); B = {k: v.to_numpy() for k, v in blocks.items()}; y = sub.to_numpy(); z = lambda X: (X - X.mean(0)) / X.std(0)
    assert round(p42.rv_coefficient(z(B["mrna"]), z(B["mirna"])), 2) == 0.58 and round(p42.rv_coefficient(z(B["mrna"]), z(B["protein"])), 2) == 0.45
    C = z(B["mirna"]).T @ z(B["mrna"]) / 150; assert int((np.abs(C) > 0.5).sum()) == 458
    pred = lambda keys: (p42.nearest_centroid(*(lambda tr, te: ((tr - tr.mean(0)) / tr.std(0), y, (te - tr.mean(0)) / tr.std(0)))(np.hstack([B[k] for k in keys]), np.hstack([tb[k].to_numpy() for k in keys]))) == tsub.to_numpy()).mean()
    assert round(pred(["mrna"]), 3) == 0.971 and round(pred(["mrna", "mirna"]), 3) == 0.943 and round(pred(["mirna"]), 3) == 0.814
    gene, lipid, mice = omics.load_nutrimouse(); P = np.array([p42.two_way_anova(gene[c].to_numpy(), mice.genotype.to_numpy(), mice.diet.to_numpy()) for c in gene])
    assert [int((ui.bh(P[:, k]) < 0.05).sum()) for k in range(3)] == [44, 22, 14] and list(gene.columns[np.argsort(P[:, 2])[:2]]) == ["CYP4A14", "CYP4A10"]
    r = z(gene.to_numpy()).T @ z(lipid.to_numpy()) / 40; assert round(float(np.abs(r).max()), 2) == 0.78 and int((np.abs(r) > 0.7).sum()) == 11
