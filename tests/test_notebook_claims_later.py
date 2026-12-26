"""Projects P03 to P05: reference solutions against other libraries, simulation or brute force, and the numbers quoted in notebooks 29 and 03 to 31."""
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from seqlab import ui
from seqlab.projects import p29, p03, p11, p09, p30, p22, p37, p41, p05, p12


def test_p24_against_statsmodels_and_simulation():
    from statsmodels.stats.power import TTestIndPower
    for n, d in ((3, 1.0), (10, 1.0), (20, 0.5)): assert abs(p03.power_two_sample(n, d, 1) - TTestIndPower().power(d, n, 0.05)) < 1e-9
    assert p03.samples_needed(1, 1) == int(np.ceil(TTestIndPower().solve_power(1, power=0.8, alpha=0.05))) and round(p03.power_two_sample(3, 1, 1), 2) == 0.16      # notebook 03: about one in six
    r = np.random.default_rng(0); mu, a, n, l = 100, 0.1, 3, 1.0; se = np.sqrt(2 / n * (1 / mu + a))
    hit = np.mean([abs(np.log(r.negative_binomial(1 / a, 1 / (1 + a * mu * 2), n).mean() + 0.5) - np.log(r.negative_binomial(1 / a, 1 / (1 + a * mu), n).mean() + 0.5)) / se > 1.96 for _ in range(3000)])
    assert abs(hit - p03.rnaseq_power(mu, a, n, l)) < 0.04
    b = p03.randomised_blocks(np.repeat(["a", "b"], 6), 3, np.random.default_rng(1)); assert all(((np.repeat(["a", "b"], 6) == c) & (b == k)).sum() == 2 for c in "ab" for k in range(3))


def test_p25_against_scipy_and_its_own_logic():
    X, y = p11._small(0); b, se = p11.marginal_effects(X, y); fit = stats.linregress(X[:, 3], y)
    assert abs(b[3] - fit.slope) < 1e-10 and abs(se[3] - fit.stderr) < 1e-10
    pip = p11.posterior_probabilities(p11.log_bayes_factor(b, se)); assert abs(pip.sum() - 1) < 1e-12 and pip[p11.credible_set(pip)].sum() >= 0.95 and pip[p11.credible_set(pip)[:-1]].sum() < 0.95
    one = np.array([0.0, 0, 15, 0, 0]); assert p11.coloc_posteriors(one, one)[4] > 0.95 and p11.coloc_posteriors(one, np.array([15.0, 0, 0, 0, 0]))[3] > 0.95 and p11.coloc_posteriors(one, np.zeros(5))[1] > 0.85
    assert abs(p11.coloc_posteriors(np.array([3.0, 9, 8]), np.array([2.0, 7, 9])).sum() - 1) < 1e-12
    assert [p11.symbol(g) for g in p11.GENES] == ["RAB31", "SERPINB8", "ELP2", "POLI", "HDHD2"]                          # the gene names shown in notebook 11


def test_p25_real_region_and_calibration():
    X, y, pos, ids, tss = p11.load_region(p11.GENES[1]); y = y - y.mean(); b, se = p11.marginal_effects(X, y); z = b / se
    assert X.shape == (445, 2564) and round(float(np.abs(z).max()), 1) == 21.4 and len(p11.credible_set(p11.posterior_probabilities(p11.log_bayes_factor(b, se)))) == 3
    score, message = p11._coverage(p11.credible_set); assert score == 1, message


def test_p26_real_variants():
    genes, svs = p09.load_cluster(); g = list(zip(genes.name, genes.start, genes.end)); globins = {"HBB", "HBD", "HBG1", "HBG2", "HBE1"}
    assert 35 <= len(svs) <= 60 and svs["size"].min() <= 100 and svs["size"].max() > 1e6                 # ClinVar is updated: ranges, not exact counts (42 variants in December 2026)
    none = svs[[not (set(p09.genes_hit(s, e, g)) & globins) for s, e in zip(svs.start, svs.end)]]
    assert 1 <= len(none) <= 6 and {126, 4860} <= set(svs["size"]) and none.condition.str.contains("halassemia").any()   # notebook 09
    name, exons = p09.load_gene(); assert name == "IL17RA" and len(exons) == 13 and p09.exon_deletion_effect(exons, 4, 5) == ("in frame" if (113 + 127) % 3 == 0 else "frameshift")


def test_p27_graph_against_sklearn_and_stages():
    from sklearn.neighbors import kneighbors_graph
    X = p30._points(0); G = p30.knn_graph(X, 5); K = kneighbors_graph(X, 5, mode="distance").toarray(); assert np.allclose(G, np.maximum(K, K.T))
    from scipy.stats import spearmanr
    counts, genes, stage, fine, s_score = p30.load_pancreas(); E = p30.embedding(counts); root = p30.default_root(E, stage); pt = p30.pseudotime(E, root)
    assert round(spearmanr(pt, [p30.STAGES.index(s) for s in stage]).statistic, 2) == 0.85
    assert np.median(pt[fine == "Alpha"]) < np.median(pt[stage == "Pre-endocrine"]) < np.median(pt[fine == "Delta"])       # notebook 30: fates cannot be ranked on one axis
    assert spearmanr(pt[stage == "Ductal"], s_score[stage == "Ductal"]).statistic < -0.5                                  # and the cell cycle is in the axis


def test_p28_real_reads():
    import collections
    tx = p22.chains(p22.load_transcripts()); starts = {a for c in tx.values() for a, _ in c}; ends = {b for c in tx.values() for _, b in c}; novel = collections.Counter()
    for name in p22.LIBRARIES.values():
        for r in p22.load_reads(name):
            assert p22.introns_from_cigar(r.pos, list(r.cigar)) == list(r.junctions())                                  # our CIGAR walk agrees with the reader's
            novel.update(i for i in r.junctions() if not (i[0] in starts and i[1] in ends))
    length = np.array([b - a for a, b in novel]); support = np.array(list(novel.values()))
    assert len(novel) == 525 and round((length < 70).mean(), 2) == 0.04 and round((support == 1).mean(), 2) == 0.86 and (support >= 3).sum() == 46   # notebook 22
    assert p22.n50([10, 8, 6, 4, 2]) == 8


def test_p29():
    for pep, a, b in (("LVNESTEFAK", 4, 5), ("AASAATAAK", 2, 5), ("SAAAAAAAAS", 0, 9)):
        fa, fb = p37.fragments(pep, a), p37.fragments(pep, b); assert sorted(k for k in fa if abs(fa[k] - fb[k]) > 1e-6) == sorted(p37.site_determining_ions(pep, a, b))
    mz, inten, pre = p37.load_purity_scans(); pur = [round(p37.precursor_purity(mz, inten, m, z, 1.0), 2) for m, z in pre]; assert pur == [1.0, 0.52, 0.65, 0.53, 0.96]     # notebook 37: from complete to about half
    assert abs(p37.compressed_ratio(4, 0.7) - 3.1) < 1e-9 and p37.modified_forms("AAAA", "STY", 3) == 1


def test_p30_real_run():
    scans, rt = p41.load_run(); found = p41.find_features(scans, rt); truth = p41.openms_features()
    assert len(truth) == 74 and len(found) == 1761 and round(p41.recall(found, truth), 2) == 0.88                          # notebook 41
    r = np.random.default_rng(0); a = np.sort(r.uniform(100, 900, 300)); b = 1.02 * a - 7 + r.normal(0, 1, 300); bad = r.random(300) < 0.45; b[bad] = r.uniform(100, 900, bad.sum())
    s, i = p41.fit_alignment(a, b); assert abs(s - 1.02) < 0.005 and np.abs(s * a + i - (1.02 * a - 7)).max() < 2          # holds with 45% wrong matches


def test_p31():
    order = p05.run_order(p05.VARIANTS); assert all(order.index(d) < order.index(k) for k, v in p05.VARIANTS.items() for d in v if d in p05.VARIANTS)
    assert p05.stale(p05.RNASEQ, {"reads"}) == {"trimmed", "quant", "summary"}                                              # what the real Snakemake run redid, too
    import hashlib, tempfile, os
    f = tempfile.NamedTemporaryFile(delete=False); f.write(b"abc" * 100000); f.close(); assert p05.file_checksum(f.name) == hashlib.sha256(b"abc" * 100000).hexdigest(); os.unlink(f.name)


def test_notebook_29_cell_calling():
    drops, kind, soup, cell_type = p29.simulate_droplets(0); total = drops.sum(1); cut = p29.split_threshold(total); below = total <= cut
    assert (total[kind == "cell"] > cut).all() and (total[kind == "empty"] > cut).mean() < 0.01 and (total[kind == "small cell"] > cut).mean() < 0.15
    p = p29.ambient_test(drops[below], soup); k = kind[below]; assert 0.03 < (p[k == "empty"] < 0.05).mean() < 0.07                   # calibrated on pure soup
    q = ui.bh(p) < 0.01; t = cell_type[below]; assert q[k == "empty"].sum() == 0 and q[(k == "small cell") & (t == "CD14+ Monocytes")].mean() > 0.3 > 0.1 > q[(k == "small cell") & (t == "CD4 T cells")].mean()


def test_notebook_03_airway_numbers():
    from seqlab import data
    from seqlab.projects import p17
    c = pd.read_csv(data.fetch("airway_counts"), index_col=0); m = pd.read_csv(data.fetch("airway_meta")).set_index("id").loc[c.columns]; x = c[(c > 0).all(1)].to_numpy(float); x = x / p17.size_factors(x)
    tr = (m.dex == "treated").to_numpy(); ex = x.mean(1) > 50; assert round(float(np.median(((p17.moment_dispersion(x[:, tr]) + p17.moment_dispersion(x[:, ~tr])) / 2)[ex])), 3) == 0.014
    l = np.log2(x[ex] / x[ex].sum(0) * 1e6 + 1); d = m.celltype.to_numpy(); ic = [np.flatnonzero((d == k) & ~tr)[0] for k in np.unique(d)]; it = [np.flatnonzero((d == k) & tr)[0] for k in np.unique(d)]
    paired = (ui.bh(stats.ttest_rel(l[:, it], l[:, ic], axis=1).pvalue) < 0.05).sum(); unpaired = (ui.bh(stats.ttest_ind(l[:, it], l[:, ic], axis=1).pvalue) < 0.05).sum()
    assert 1.2 < paired / unpaired < 1.45                                                                                # "about a third more genes"


def test_diffusion_pseudotime_orders_a_noisy_line_and_is_zero_at_the_root():
    rng = np.random.default_rng(0); t = np.sort(rng.uniform(0, 10, 400))
    E = np.c_[t, np.sin(t / 3)] + rng.normal(0, 0.05, (400, 2))
    d = p30.diffusion_pseudotime(E, 0, k=10, components=5)
    from scipy.stats import spearmanr
    assert d[0] == 0 and spearmanr(d, t).statistic > 0.98


def test_breakpoint_evidence_formulas_match_a_simulation():
    """Notebook 09: expected odd pairs f·c(μ−2L)/2L and split reads f·c(L−2m)/L at one breakpoint."""
    rng = np.random.default_rng(0); G, c, mu, L, m = 2_000_000, 30, 350, 150, 20; n = int(c * G / (2 * L)); bp = rng.integers(10_000, G - 10_000, 300)
    start = np.sort(rng.integers(0, G - mu, n)); lo = np.searchsorted(start, bp - mu, "right"); pairs = split = 0
    for b, a in zip(bp, lo):
        s = start[a:np.searchsorted(start, b, "right")]
        pairs += ((s + L <= b) & (b <= s + mu - L)).sum()
        split += sum((((r + m <= b) & (b <= r + L - m)).sum() for r in (s, s + mu - L)))
    assert abs(pairs / len(bp) - c * (mu - 2 * L) / (2 * L)) < 0.4 and abs(split / len(bp) - c * (L - 2 * m) / L) < 1.2


def test_real_gene_pairs_colocalise_as_the_notebook_says():
    """Notebook 11, section 6: three shared pairs, two distinct, one undecided, and one that breaks the single-variant assumption."""
    got = {}
    for name, (a, b) in p11.REAL_PAIRS.items():
        X, ya, yb, pos, ids = p11.load_pair(a, b); ba, sa = p11.marginal_effects(X, ya); bb, sb = p11.marginal_effects(X, yb)
        post = p11.coloc_posteriors(p11.log_bayes_factor(ba, sa), p11.log_bayes_factor(bb, sb)); la, lb = np.abs(ba / sa).argmax(), np.abs(bb / sb).argmax()
        got[name] = (post[3], post[4], np.corrcoef(X[:, la], X[:, lb])[0, 1] ** 2, abs((ba / sa)[lb]), abs((ba / sa)[la]))
    assert all(got[n][1] > 0.95 for n in ("PPP4R1 and RAB31", "SEH1L and CEP192", "DSC3 and DSC2")) and all(got[n][0] > 0.95 for n in ("TUBB6 and SLMO1", "ROCK1P1 and USP14"))
    assert 0.3 < got["USP14 and THOC1"][1] < 0.7 and 0.3 < got["ROCK1P1 and USP14"][2] < 0.7
    assert got["SS18 and TAF4B"][1] > 0.9 and got["SS18 and TAF4B"][2] < 0.1
    assert 7.5 < got["SS18 and TAF4B"][3] < got["SS18 and TAF4B"][4] < 9                       # SS18 is almost as strong at TAF4B's lead as at its own


def test_notebook_12_claims_on_real_data():
    """Two signals per gene with one in common; SS18's own signal does not move TAF4B; scores lose accuracy out of sample and in the Yoruba."""
    X, ys, pos, ids = p12.standardised(p12.SS18); yt = p11.load_pair(p12.SS18, p12.TAF4B)[2]; yt = (yt - yt.mean()) / yt.std()
    ss, st = p12.credible_sets(p12.susie(X, ys), X), p12.credible_sets(p12.susie(X, yt), X)
    assert len(ss) == 2 and len(st) == 2 and sorted(len(set(a) & set(b)) for a in ss for b in st)[-2:] == [0, 12]
    assert len(p12.credible_sets(p12.susie(X, ys, 1), X)) == 0 and len(p12.credible_sets(p12.susie(X, ys, 8), X)) == 2      # one effect: an impure mix of both signals
    own = next(s for s in ss if not any(set(s) & set(t) for t in st)); j = int(own[np.abs(X[:, own].T @ ys).argmax()])
    bs, ses = (float(v[0]) for v in p11.marginal_effects(X[:, [j]], ys)); bt, set_ = (float(v[0]) for v in p11.marginal_effects(X[:, [j]], yt))
    est, err = p12.wald_ratio(bs, ses, bt, set_); assert abs(bs / ses) > 8 and abs(est) < err < 0.2
    ids_, yor = p12.people(); assert yor.sum() == 87 and len(ids_) == 445
    eur = np.random.default_rng(0).permutation(np.flatnonzero(~yor)); train, test = eur[:240], eur[240:]; lower = 0
    for g in p11.GENES:
        Xg, yg, _, _ = p12.standardised(g); b, se = p11.marginal_effects(Xg[train] - Xg[train].mean(0), yg[train] - yg[train].mean()); k = p12.clump(b / se, Xg[train], 0.1, 5.0); s = Xg[:, k] @ b[k]
        r2 = lambda who: np.corrcoef(s[who], yg[who])[0, 1] ** 2; lower += r2(np.flatnonzero(yor)) < r2(test)
        w = p12.ridge_weights(Xg[train], yg[train], 10.0); fit = Xg @ w
        assert np.corrcoef(fit[train], yg[train])[0, 1] ** 2 > 0.95 and np.corrcoef(fit[test], yg[test])[0, 1] ** 2 < 0.6          # more variants than people: a perfect fit that does not carry over
    assert lower >= 4


def test_susie_against_exhaustive_search_on_a_small_region():
    """With few variants every pair can be tried: the pair with the highest likelihood should lie in SuSiE's two sets."""
    import itertools
    r = np.random.default_rng(1); X = p12.standardised(p12.SS18)[0][:, ::60]; hits = 0
    for seed in range(8):
        causal = r.choice(X.shape[1], 2, replace=False); y = X[:, causal] @ np.array([0.6, -0.6]) + r.normal(0, 1, len(X)); y = (y - y.mean()) / y.std()
        best = min(itertools.combinations(range(X.shape[1]), 2), key=lambda p: np.linalg.lstsq(X[:, p], y, rcond=None)[1][0] if np.linalg.matrix_rank(X[:, p]) == 2 else np.inf)
        sets = p12.credible_sets(p12.susie(X, y), X); hits += all(any(b in s for s in sets) for b in best)
    assert hits >= 7


def test_notebook_31_claims_on_real_data():
    """Protein-positive cells mostly lack the RNA; the runs do not mix uncorrected; centring fails when composition differs and mutual nearest neighbours does not."""
    from seqlab.projects import p31
    d = p31.load_cite(); adt = p31.clr(d["protein"]); proteins, genes, batch = list(d["proteins"]), list(d["genes"]), d["batch"]
    seen = {}
    for p, g in p31.RNA_OF.items():
        on = adt[:, proteins.index(p)] > p31.otsu(adt[:, proteins.index(p)]); r = d["rna"][:, genes.index(g)]; seen[p] = (r[on] > 0).mean()
        assert np.median(d["protein"][~on, proteins.index(p)]) > 0                                         # background: cells without the protein still have tags
    assert seen["CD4"] < 0.5 and seen["CD56"] < 0.5 and seen["CD19"] < 0.5 and seen["CD3"] > 0.9 and seen["CD14"] > 0.9 and sum(v < 0.5 for v in seen.values()) >= 5
    types = p31.gate(adt, d["proteins"], batch); assert (types != "other").mean() > 0.9
    sub = slice(None, None, 2); rna, b, t = d["rna"][sub], batch[sub], types[sub]; E = p31.embed(rna); Ec = p31.embed(rna, batch=b); Em = E.copy(); Em[b == 1] = p31.mnn_correct(E[b == 0], E[b == 1], 20)
    mix = [p31.mixing(x, b) for x in (E, Ec, Em)]; pur = [p31.purity(x, t) for x in (E, Ec, Em)]
    assert mix[0] < 0.08 and mix[0] < mix[1] < mix[2] and mix[2] > 0.3 and min(pur) > max(pur) - 0.02 and min(pur) > 0.9
    keep = ~((b == 0) & np.isin(t, ["CD14 monocyte", "B"])); rk, bk, tk = rna[keep], b[keep], t[keep]; shared = ~((bk == 1) & np.isin(tk, ["CD14 monocyte", "B"]))
    def mix_shared(X):
        from sklearn.neighbors import NearestNeighbors
        idx = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X)[1][:, 1:]; other = (bk[idx] != bk[:, None]).mean(1); return (other / (np.array([(bk != v).sum() for v in bk]) / (len(bk) - 1)))[shared].mean()
    Ek = p31.embed(rk); Ekc = p31.embed(rk, batch=bk); Ekm = Ek.copy(); Ekm[bk == 1] = p31.mnn_correct(Ek[bk == 0], Ek[bk == 1], 20)
    assert mix_shared(Ekc) < 0.6 * mix[1] and mix_shared(Ekm) > 0.3


def test_mutual_neighbours_against_brute_force():
    from seqlab.projects import p31
    r = np.random.default_rng(0); A, B = r.normal(0, 1, (40, 3)), r.normal(0.3, 1, (55, 3)); D = ((A[:, None] - B[None]) ** 2).sum(2); k = 4
    brute = sorted((i, j) for i in range(40) for j in range(55) if j in np.argsort(D[i])[:k] and i in np.argsort(D[:, j])[:k])
    assert p31.mutual_neighbours(A, B, k) == brute
    cells = np.c_[r.normal(0, 1, (400, 3)), r.normal(0, 0.01, 400)]; across = np.array([0, 0, 0, 3.0]); along = np.array([0.3, 0, 0, 0])
    assert np.abs(p31.mnn_correct(cells, cells + across, 20) - cells)[:, 3].mean() < 0.1                 # a shift across the cells' spread is removed
    assert (p31.mnn_correct(cells, cells + along, 20) - cells)[:, 0].mean() > 0.2                        # a shift within their spread is not seen: the method's stated assumption


def test_notebook_38_claims_on_real_data():
    """Counts of proteins under three rules, the rise of the error rate from peptides to proteins, and the two summaries against the known spike-in ratio."""
    import itertools
    from seqlab.projects import p38
    cover = p38.parsimonious_set(p38.TOY); assert sorted(cover) == ["A", "C", "D", "E", "G"]
    best = min(len(c) for k in range(1, 9) for c in itertools.combinations("ABCDEFGH", k) if all(v & set(c) for v in p38.TOY.values())); assert best == len(cover)       # greedy is optimal on the toy
    assert all(v & {"A", "B", "D", "F", "G"} for v in p38.TOY.values())                                    # the alternative named in the notebook
    T = p38.load_peptides(); m = p38.mapping(T); u = p38.unique_counts(m); g = p38.protein_groups(m); c = p38.parsimonious_set(m)
    assert len(T) == 11466 and T.decoy.sum() == 30 and len(u) == 1692 and len(g) == 1616 and sum(v > 0 for v in u.values()) == 1495 and len(c) == 1532 and max(map(len, g)) == 12
    assert all(v & set(c) for v in m.values()) and sum(len(x) for x in g) == len(u)
    real = T[~T.decoy & ~T.contaminant]; assert len({x for l in real.groups.str.split(";") for x in l}) == 1537
    pep_rate = T.decoy.sum() / (~T.decoy).sum(); r1, r2 = (p38.protein_error_rate(T.razor.to_numpy(), T.decoy.to_numpy(), k)[2] for k in (1, 2)); assert pep_rate < 0.003 and r1 > 0.012 and r2 < 0.006
    med, summed = [], []
    for name, rows in real[real.spiked].groupby("razor"):
        a, b = rows[["A1", "A2", "A3"]].to_numpy(), rows[["B1", "B2", "B3"]].to_numpy(); med.append(p38.protein_log_ratio(a, b)); sa, sb = np.nansum(2 ** a), np.nansum(2 ** b); summed.append(np.log2(sb / sa) if sa > 0 else np.nan)
    assert abs(np.nanmedian(med) - p38.TRUE_LOG2_RATIO) < 0.2 and np.nanmedian(summed) - p38.TRUE_LOG2_RATIO > 0.5


def test_notebook_32_claims_on_real_data():
    """Poisson beats least squares at every depth; the beads are cerebellum by their genes; a hippocampal reference calls them interneurons; oligodendrocytes form regions."""
    from seqlab.projects import p32
    d = p32.load_spatial(); M = p32.type_profiles(d["cells"], d["types"]); names = list(np.unique(d["types"]))
    Y, W = p32.mixtures(d["cells"], d["types"], M, 40, 60, 3); assert np.allclose(p32.fit_all(Y, M), [p32.poisson_weights(y.astype(float), M) for y in Y], atol=1e-8)
    errors = []
    for depth in (15, 60, 500):
        Y, W = p32.mixtures(d["cells"], d["types"], M, 200, depth, 2); a = np.abs(p32.fit_all(Y, M) - W).sum(1).mean() / 2; b = np.abs(np.array([p32.nnls_weights(y.astype(float), M) for y in Y]) - W).sum(1).mean() / 2; errors.append(a); assert a < b - 0.08
    assert errors[0] > 0.3 and errors[1] < 0.25 and errors[2] > 0.1                                        # rough at a real bead's depth, and a floor that depth does not remove
    level = dict(zip(d["all_genes"], zip(d["bead_level"], d["reference_level"])))
    assert all(level[g][0] > 2 and level[g][1] < 2 for g in ("Pcp2", "Car8", "Ppp1r17", "Cbln3")) and level["Ttr"][0] > 20 and level["Ttr"][1] < 1
    ok = d["beads"].sum(1) >= 30; Wb = p32.fit_all(d["beads"][ok], M); top = np.array(names)[Wb.argmax(1)]; share = {t: (top == t).mean() for t in names}
    assert max(share, key=share.get) == "Interneuron" and share["Interneuron"] > 0.25 and int(np.median(d["beads"].sum(1))) == 15
    k = names.index("Oligodendrocyte"); assert p32.neighbour_correlation(d["xy"][ok], Wb[:, k]) > 0.4 and abs(p32.neighbour_correlation(d["xy"][ok], np.random.default_rng(0).permutation(Wb[:, k]))) < 0.05


def test_fate_probabilities_on_a_fork_and_on_the_real_pancreas():
    """A walker on a Y: cells on an arm reach that arm's end; cells on the stem are split. On the real data the notebook's two findings hold."""
    r = np.random.default_rng(0); stem = np.c_[np.linspace(0, 1, 60), np.zeros(60)]; up = np.c_[1 + np.linspace(0.02, 1, 60), np.linspace(0.02, 1, 60)]; down = up * [1, -1]
    E = np.vstack([stem, up, down]) + r.normal(0, 0.004, (180, 2)); time = E[:, 0]; names, prob = p30.fate_probabilities(E, time, {"up": np.arange(115, 120), "down": np.arange(175, 180)}, 6)
    assert np.allclose(prob.sum(1), 1) and prob[70:115, 0].min() > 0.95 and prob[130:175, 1].min() > 0.95 and abs(prob[:40, 0].mean() - 0.5) < 0.2
    counts, genes, stage, fine, s = p30.load_pancreas(); E = p30.embedding(counts); root = p30.default_root(E, stage); fates = ["Alpha", "Beta", "Delta", "Epsilon"]
    def right(time, k):
        ends = {f: np.flatnonzero(fine == f)[np.argsort(-time[fine == f])[:15]] for f in fates}; prob = p30.fate_probabilities(E, time, ends, k)[1]; end = np.zeros(len(E), bool)
        for v in ends.values(): end[v] = True
        return {f: (np.array(fates)[prob[(fine == f) & ~end].argmax(1)] == f).mean() for f in fates}, prob, end
    short, diff = p30.pseudotime(E, root), p30.diffusion_pseudotime(E, root)
    assert np.median(short[fine == "Alpha"]) < np.median(short[fine == "Pre-endocrine"])
    a = right(short, 20)[0]; assert a["Alpha"] < 0.3 and min(a["Beta"], a["Delta"], a["Epsilon"]) > 0.9
    b, prob, end = right(diff, 10); assert min(b["Alpha"], b["Beta"], b["Delta"]) > 0.9 and b["Epsilon"] < 0.8
    assert prob[(fine == "Epsilon") & ~end].mean(0)[0] > 0.3 and right(diff, 40)[0]["Epsilon"] < 0.3                   # epsilon cells leak towards alpha, more with larger k


def test_notebook_42_claims_on_real_data():
    """One person's samples are far closer than different people's; counting samples instead of people inflates every test."""
    from scipy import stats
    from seqlab.projects import p42
    from seqlab.ui import bh
    T, M = p42.load_hmp2(); X = T.to_numpy(); person = M.subject.to_numpy(); dx = M.diagnosis.to_numpy(); per = M.groupby("subject").diagnosis.first()
    assert X.shape == (1595, 87) and len(per) == 130 and per.value_counts().to_dict() == dict(CD=65, UC=38, nonIBD=27) and M.groupby("subject").diagnosis.nunique().max() == 1
    H = p42.shannon(X); hp = M.assign(H=H).groupby("subject").H.mean(); assert np.median(H[dx == "CD"]) < np.median(H[dx == "UC"]) < np.median(H[dx == "nonIBD"])
    assert stats.mannwhitneyu(H[dx == "CD"], H[dx == "nonIBD"]).pvalue < 1e-12 and 1e-4 < stats.mannwhitneyu(hp[per == "CD"], hp[per == "nonIBD"]).pvalue < 0.05
    D = p42.bray_curtis(X); same = person[:, None] == person[None]; iu = np.triu_indices(len(D), 1); assert np.median(D[iu][same[iu]]) < 0.45 and np.median(D[iu][~same[iu]]) > 0.7
    assert p42.pcoa(D, 2)[1].sum() < 0.25
    C = p42.clr(X); a, b = dx == "CD", dx == "nonIBD"; by_sample = bh(np.array([stats.mannwhitneyu(C[a, j], C[b, j]).pvalue for j in range(87)]))
    cp = pd.DataFrame(C).groupby(person).mean(); d = per[cp.index].to_numpy(); by_person = bh(np.array([stats.mannwhitneyu(cp[d == "CD"].to_numpy()[:, j], cp[d == "nonIBD"].to_numpy()[:, j]).pvalue for j in range(87)]))
    assert (by_sample < 0.05).sum() > 50 and (by_person < 0.05).sum() < 15
    thin = np.arange(0, len(D), 4); Dt, pt = D[np.ix_(thin, thin)], person[thin]; r = np.random.default_rng(0); people, inv = np.unique(pt, return_inverse=True); naive = honest = 0
    for _ in range(8):
        fake = r.permutation(per[people].to_numpy())[inv]; f = p42.pseudo_f(Dt, fake); naive += (1 + sum(p42.pseudo_f(Dt, r.permutation(fake)) >= f for _ in range(99))) / 100 < 0.05; honest += p42.permanova(Dt, fake, pt, 99, r) < 0.05
    assert naive >= 6 and honest <= 2


def test_principal_coordinates_equal_principal_components_for_euclidean_distances():
    from seqlab.projects import p42
    r = np.random.default_rng(0); X = r.normal(0, 1, (25, 4)) * [3, 2, 1, 0.5]; D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)); Y, share = p42.pcoa(D, 4)
    Xc = X - X.mean(0); s = np.linalg.svd(Xc, compute_uv=False); assert np.allclose(share, s ** 2 / (s ** 2).sum()) and np.allclose(np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(2)), D)
    assert np.isclose(p42.shannon(np.ones((1, 7)))[0], np.log(7)) and p42.bray_curtis(np.array([[1.0, 0], [0, 1]]))[0, 1] == 1


def test_notebook_33_claims_on_real_data():
    """Richness follows depth, public receptors have few insertions, disease coincides with lane, and the nearest neighbour predicts the epitope across mice."""
    from scipy import stats
    from seqlab.projects import p33
    reps, meta = p33.load_repertoires(); assert len(reps) == 12 and all(r.clones.sum() == 8500 for r in reps.values()) and meta.status.value_counts().to_dict() == dict(C=6, MS=6)
    assert set(meta.lane[meta.status == "MS"]) == {"C"} and "C" not in set(meta.lane[meta.status == "C"])
    d0 = np.array([len(r) for r in reps.values()]); d2 = np.array([p33.hill(r.clones, 2) for r in reps.values()]); assert d0.max() / d0.min() < 1.6 and d2.max() / d2.min() > 20
    assert stats.mannwhitneyu(d2[meta.status == "MS"], d2[meta.status == "C"]).pvalue > 0.5
    r0 = next(iter(reps.values())); assert np.isclose(p33.expected_richness(r0.clones, 8500), len(r0)) and p33.expected_richness(r0.clones, 2000) / len(r0) < 0.35
    g = np.random.default_rng(0); sim = np.mean([np.count_nonzero(g.multivariate_hypergeometric(r0.clones.to_numpy(), 1000)) for _ in range(40)]); assert abs(sim - p33.expected_richness(r0.clones, 1000)) < 5
    pooled = pd.concat([r.assign(sample=n) for n, r in reps.items()]); n = pooled.groupby("cdr3_aa")["sample"].nunique(); pooled["found"] = pooled.cdr3_aa.map(n).to_numpy()
    assert (n == 1).mean() > 0.97 and pooled.insertions[pooled.found == 1].mean() > 7 and pooled.insertions[pooled.found >= 4].mean() < 2
    sets = {k: set(r.cdr3_aa) for k, r in reps.items()}; names = list(sets); share = lambda a, b: len(sets[a] & sets[b])
    cc = np.mean([share(a, b) for i, a in enumerate(names) for b in names[i + 1:] if meta.status[a] == meta.status[b] == "C"]); mm = np.mean([share(a, b) for i, a in enumerate(names) for b in names[i + 1:] if meta.status[a] == meta.status[b] == "MS"]); assert cc > 1.4 * mm
    t = p33.load_epitopes(); assert len(t) == 1924 and t.subject.nunique() == 78 and t.epitope.nunique() == 7
    D = p33.edit_distances(t.cdr3_a) + p33.edit_distances(t.cdr3_b); ep, mouse = t.epitope.to_numpy(), t.subject.to_numpy()
    for i, j in g.integers(0, len(t), (30, 2)): assert p33.edit_distance(t.cdr3_a[i], t.cdr3_a[j]) + p33.edit_distance(t.cdr3_b[i], t.cdr3_b[j]) == D[i, j]
    loo = (ep[p33.nearest_outside(D, np.arange(len(t)))] == ep).mean(); other = (ep[p33.nearest_outside(D, mouse)] == ep).mean(); assert 0.7 < other <= loo < 0.82 and loo - other < 0.06
    assert (mouse[p33.nearest_outside(D, mouse)] != mouse).all() and pd.Series(ep).value_counts(normalize=True).iloc[0] < 0.35


def test_hill_numbers_and_overlap_have_their_known_values():
    from seqlab.projects import p33
    assert all(np.isclose(p33.hill(np.ones(9), q), 9) for q in (0, 0.5, 1, 2, 3)) and np.isclose(p33.hill([1, 1, 2], 1.000001), p33.hill([1, 1, 2], 1), atol=1e-4)
    assert np.isclose(p33.morisita_horn([3, 1, 0], [30, 10, 0]), 1) and p33.morisita_horn([1, 0], [0, 1]) == 0 and p33.edit_distance("kitten", "sitting") == 3
    assert np.isclose(p33.expected_richness([3, 1], 1), 1) and np.isclose(p33.expected_richness([3, 1], 2), 1.5)


def test_notebook_34_claims_on_real_data():
    """The label-shuffle test passes random gene pairs nearly as often as curated ones; calls repeat only partly between donors; receptor RNA is sparse where the protein is."""
    from seqlab.projects import p34
    pairs_all = p34.load_pairs(); assert 2400 < len(pairs_all) < 2600; a = p34.load_run("cite_pbmc10k", pairs_all); pairs, lig, rec = p34.members(pairs_all, a["genes"]); assert 450 < len(pairs) < 600 and len(a["types"]) == 5
    S, p = p34.shuffle_test(a["E"], a["labels"], a["types"], lig, rec, 200, np.random.default_rng(0)); shown = p34.expressed(a["E"], a["labels"], a["types"], lig, rec); call = (p < 0.05) & shown; share = call.sum() / shown.sum(); assert 0.5 < share < 0.75
    i, m, t = list(pairs.interaction).index("CD86-CD28"), list(a["types"]).index("CD14 monocyte"), list(a["types"]).index("CD4 T"); assert call[i, m, t]
    for seed in (1, 2):
        r = np.random.default_rng(seed); order = r.permutation(len(pairs)); real = set(zip(pairs.ligand, pairs.receptor)); keep = [k for k, j in enumerate(order) if (pairs.ligand[k], pairs.receptor[j]) not in real]
        l2, r2 = [lig[k] for k in keep], [rec[order[k]] for k in keep]; p2 = p34.shuffle_test(a["E"], a["labels"], a["types"], l2, r2, 200, np.random.default_rng(0))[1]; s2 = p34.expressed(a["E"], a["labels"], a["types"], l2, r2)
        assert abs(((p2 < 0.05) & s2).sum() / s2.sum() - share) < 0.12 and s2.mean() < shown.mean()
    b = p34.load_run("cite_pbmc5k", pairs_all); pb, lb, rb = p34.members(pairs_all, b["genes"]); assert list(b["types"]) == list(a["types"])
    Sb, pv = p34.shuffle_test(b["E"], b["labels"], b["types"], lb, rb, 200, np.random.default_rng(0)); sb = p34.expressed(b["E"], b["labels"], b["types"], lb, rb); at = {k: n for n, k in enumerate(pb.interaction)}; common = [k for k in pairs.interaction if k in at]
    ia = [list(pairs.interaction).index(k) for k in common]; ib = [at[k] for k in common]; both = shown[ia] & sb[ib]
    assert 0.45 < p34.jaccard(call[ia], ((pv < 0.05) & sb)[ib]) < 0.72 and np.corrcoef(S[ia][both], Sb[ib][both])[0, 1] > 0.85
    lab, prot, names = b["labels"], b["protein"], list(b["proteins"]); cd4p = [prot[lab == t, names.index("CD4")].mean() for t in b["types"]]; cd4r = [(b["tag_rna"]["CD4"].to_numpy()[lab == t] > 0).mean() for t in b["types"]]
    assert b["types"][int(np.argmax(cd4p))] == "CD4 T" and b["types"][int(np.argmax(cd4r))] == "CD14 monocyte" and (b["tag_rna"]["PDCD1"].to_numpy()[lab == "CD8 T"] > 0).mean() < 0.1


def test_communication_score_uses_the_scarcest_subunit_and_the_shuffle_is_calibrated():
    from seqlab.projects import p34
    M = np.array([[3.0, 0.1, 2.0], [1.0, 1.0, 0.0]]); assert np.allclose(p34.partner_levels(M, [[0, 1], [2]]), [[0.1, 2.0], [1.0, 0.0]])
    assert np.allclose(p34.scores(np.array([[1.0], [3.0]]), np.array([[10.0], [20.0]]))[0], [[5.5, 10.5], [6.5, 11.5]])
    r = np.random.default_rng(0); E = r.gamma(0.5, 1, (300, 6)); lab = np.array(["a", "b", "c"])[r.integers(0, 3, 300)]; p = p34.shuffle_test(E, lab, np.array(["a", "b", "c"]), [[0], [1], [2]], [[3], [4], [5]], 199, r)[1]; assert (p < 0.05).mean() < 0.2
    assert p34.jaccard([True, True, False], [False, True, True]) == 1 / 3 and p34.jaccard([False], [False]) == 0


def test_notebook_35_claims_on_real_data():
    """Guide assignment, on-target RNA, the miscalibrated t-test, the interferon pathway block and the escaper cells of the Perturb-seq screen."""
    from scipy import stats
    from seqlab.projects import p35
    d = p35.load_screen(); assert d["counts"].shape == (20729, 299) and len(d["guides"]) == 110 and (d["guide_target"] == p35.CONTROL).sum() == 9 and len(set(d["guide_target"])) == 27
    G = d["guide_counts"]; assert ((G > 0).sum(1) == 1).mean() < 0.1 and np.median(G.max(1) / G.sum(1)) > 0.9
    guide = p35.assign_guides(G, 5); assert 0.78 < (guide >= 0).mean() < 0.84; target = np.where(guide >= 0, d["guide_target"][np.maximum(guide, 0)], ""); control = target == p35.CONTROL; assert 1800 < control.sum() < 2100
    L = p35.log_normalise(d["counts"], d["total"]); genes = list(d["genes"])
    def relative(t): j = genes.index(t); a = target == t; return (d["counts"][a, j].sum() / d["total"][a].sum()) / (d["counts"][control, j].sum() / d["total"][control].sum())
    assert relative("STAT1") < 0.35 and relative("JAK2") < 0.35 and relative("IFNGR2") > 0.55 and all(relative(t) < 1 for t in ("STAT2", "STAT3", "CMTM6", "NFKBIA", "UBE2L6", "TNFRSF14"))
    controls = np.flatnonzero(d["guide_target"] == p35.CONTROL); tested = (d["counts"][control] > 0).mean(0) >= 0.02; pt = p35.control_pvalues(L, guide, controls)[:, tested].ravel()
    pr = np.stack([stats.mannwhitneyu(L[guide == c], L[control & (guide != c)], axis=0).pvalue for c in controls])[:, tested].ravel()
    assert (pt < 0.001).mean() > 0.005 and (pr < 0.001).mean() < 0.004 and 0.04 < (pr < 0.05).mean() < 0.065 and (pt < 0.05).mean() < 0.09
    E = pd.DataFrame({t: p35.effect_profile(L, target == t, control) for t in ("IFNGR1", "IFNGR2", "JAK2", "STAT1", "ATF2", "BRD4")}).loc[tested]; r = E.corr()
    assert r.loc[["IFNGR1", "IFNGR2", "JAK2", "STAT1"], ["IFNGR1", "IFNGR2", "JAK2", "STAT1"]].to_numpy().min() > 0.9 and abs(r.loc["BRD4", "JAK2"]) < 0.5
    from seqlab import ui
    n_changed = lambda t: int((ui.bh(stats.mannwhitneyu(L[target == t], L[control], axis=0).pvalue[tested]) < 0.05).sum()); assert n_changed("JAK2") > 60 and n_changed("ATF2") <= 2
    score = p35.pathway_score(L, p35.effect_profile(L, target == "JAK2", control), control, target == "JAK2", 30); assert abs(np.median(score[control])) < 1e-9 and abs(np.median(score[target == "JAK2"]) - 1) < 1e-9
    for t in ("IFNGR1", "IFNGR2", "STAT1"): assert 0.55 < (score[target == t] > 0.5).mean() < 0.9
    assert (score[control] > 0.5).mean() < 0.08 and (score[target == "ATF2"] > 0.5).mean() < 0.1
    by = {g: (score[guide == i] > 0.5).mean() for i, g in enumerate(d["guides"]) if d["guide_target"][i] == "IFNGR1"}; assert max(by.values()) - min(by.values()) > 0.2


def test_notebook_27_claims_on_real_data():
    """Accessibility and expression agree on how cell types relate; chance correlations are far wider than the textbook null; links thin out with distance."""
    from scipy import stats
    from seqlab.projects import p27
    b = p27.load_blood(); atac, rna, peaks, genes = b["atac"], b["rna"], b["peaks"], b["genes"]; assert atac.shape == (451283, 16) and rna.shape[1] == 16 and list(b["types"])[:2] == ["HSC", "MPP"]
    usable = (rna.max(1) >= np.log2(11)) & (rna.std(1) > 0.5); promoter = (peaks.distance <= 1000).to_numpy(); has = (peaks.gene_row >= 0).to_numpy(); has[has] = usable[peaks.gene_row[has]]
    iu = np.triu_indices(16, 1); assert stats.spearmanr(np.corrcoef(atac[atac.std(1) > 1].T)[iu], np.corrcoef(rna[usable].T)[iu]).statistic > 0.65
    at = np.flatnonzero(promoter & has & (atac.std(1) > 0)); gene = peaks.gene_row.to_numpy()[at]; r = p27.row_correlation(atac[at], rna[gene]); assert 0.2 < np.median(r) < 0.4 and 0.2 < (r < 0).mean() < 0.35
    for name in ("GATA1", "CD79A", "CD3E", "KLF1"): assert r[genes[gene] == name].max() > 0.7
    null = p27.row_correlation(atac[at], rna[np.random.default_rng(0).permutation(gene)]); textbook = stats.t.sf(0.7 * np.sqrt(14 / (1 - 0.49)), 14)
    assert abs(np.median(null)) < 0.05 and (null >= 0.7).mean() > 8 * textbook and 6 < 1 + 1 / null.var() < 11 and (r >= 0.7).mean() > 3 * (null >= 0.7).mean()
    far = np.flatnonzero(~promoter & has & (atac.std(1) > 0.3)); fg = peaks.gene_row.to_numpy()[far]; d = peaks.distance.to_numpy()[far]; rf = p27.row_correlation(atac[far], rna[fg]); rn = p27.row_correlation(atac[far], rna[np.random.default_rng(1).permutation(fg)])
    near, distant = (d > 1000) & (d <= 10000), d > 200000; assert (rf[near] >= 0.7).mean() > 1.5 * (rf[distant] >= 0.7).mean() > 1.5 * (rn >= 0.7).mean()
    assert p27.false_share(rf[near], rn, 0.7) < p27.false_share(rf[distant], rn, 0.7) < 0.6 and p27.false_share(rf[near], rn, 0.7) > 0.1


def test_nearest_start_site_and_empirical_p_have_their_known_values():
    from seqlab.projects import p27
    i, d = p27.nearest_tss(np.array([5, 10, 15, 100]), np.array([0, 10, 20])); assert list(i) == [0, 1, 1, 2] and list(d) == [5, 0, 5, 80]
    assert np.allclose(p27.empirical_p(np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.0, 1.5])), [1.0, 0.75, 0.25]) and p27.false_share(np.array([0.1]), np.array([0.5]), 0.3) == 1.0
    x = np.random.default_rng(0).normal(0, 1, (5, 16)); y = np.random.default_rng(1).normal(0, 1, (5, 16)); assert np.allclose(p27.row_correlation(x, y), [np.corrcoef(a, c)[0, 1] for a, c in zip(x, y)])


def test_notebook_50_claims_on_real_data():
    """Survival: our Cox fit equals statsmodels'; best cut-offs inflate; the signature validates modestly; effects fade after five years."""
    import statsmodels.api as sm
    from scipy import stats
    from seqlab import ui
    from seqlab.projects import p50
    c, g = p50.load_breast(); t, e = c.years.to_numpy(), c.event.to_numpy(); assert len(c) == 198 and e.sum() == 51 and g.shape[1] == 76
    X = np.c_[c.age / 10, c["size"], c.grade3, c.er_positive].astype(float); b, se = p50.cox_fit(X, t, e); ref = sm.PHReg(t, X, status=e, ties="breslow").fit(); assert np.allclose(b, ref.params, atol=1e-5) and np.allclose(se, ref.bse, atol=1e-4)
    km = p50.kaplan_meier(t, e); assert np.allclose(km[1], sm.SurvfuncRight(t, e).surv_prob) and 0.78 < km[1][km[0] <= 5][-1] < 0.86
    assert np.isclose(p50.logrank(t, e, c.er_positive.to_numpy())[0], sm.duration.survdiff(t, e, c.er_positive.to_numpy())[0]) and np.exp(b[3]) < 0.7 < np.exp(p50.cox_fit(c.grade3.to_numpy(float), t, e)[0][0])
    Z = ((g - g.mean()) / g.std()).to_numpy(); p = np.array([2 * stats.norm.sf(abs(bb[0] / ss[0])) for bb, ss in (p50.cox_fit(Z[:, [j]], t, e) for j in range(76))]); assert 8 <= (p < 0.05).sum() <= 20 and (ui.bh(p) < 0.05).sum() == 0
    x = g.iloc[:, int(np.argsort(np.abs(p - 0.5))[2])].to_numpy(); cuts = np.quantile(x, np.linspace(0.2, 0.8, 25)); r = np.random.default_rng(0); null = np.array([p50.smallest_p(r.permutation(x), t, e, cuts) for _ in range(100)]); assert (null < 0.05).mean() > 0.12
    inside = p50.concordance(Z @ p50.cox_fit(Z, t, e, 30.0)[0], t, e); cv = np.mean([p50.concordance(p50.cross_validated_risk(g.to_numpy(), t, e, 30.0, seed=s), t, e) for s in range(3)]); assert inside > 0.85 and 0.6 < cv < 0.75 and inside - cv > 0.12
    er = c.er_positive.to_numpy(float); early = p50.cox_fit(er, np.minimum(t, 5), e * (t <= 5)); late = p50.cox_fit(er[t > 5], t[t > 5], e[t > 5]); assert np.exp(early[0][0]) < 0.55 and np.exp(late[0][0] + 1.96 * late[1][0]) > 1 and early[0][0] + 1.96 * early[1][0] < 0


def test_notebook_55_claims_on_real_data():
    """Chemoinformatics: logP tracks solubility, similar molecules are more alike on average with many cliffs, descriptors beat fingerprints, scaffold splits are harder."""
    from sklearn.ensemble import RandomForestRegressor
    from seqlab.projects import p55
    d = p55.load_esol(); y = d.logS.to_numpy(); assert len(d) == 1128 and all(p55.molecule(s) is not None for s in d.smiles[:50]) and p55.molecule("C1CC") is None
    X = p55.describe(d.smiles); cols = ["logp", "mw", "rotatable", "aromatic_share"]; assert np.corrcoef(X.logp, y)[0, 1] < -0.75; b = p55.least_squares(X[cols].to_numpy(), y); fit = b[0] + X[cols].to_numpy() @ b[1:]; assert 0.7 < 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum() < 0.85 and b[1] < 0
    caffeine = p55.describe(["Cn1cnc2c1c(=O)n(C)c(=O)n2C"]).iloc[0]; assert abs(caffeine.mw - 194.2) < 0.1 and caffeine.donors == 0
    F = p55.fingerprints(d.smiles); S = p55.tanimoto(F, F); i, j = np.triu_indices(len(d), 1); s, dy = S[i, j], np.abs(y[i] - y[j]); assert np.allclose(np.diag(S), 1) and np.median(dy[s < 0.1]) > 1.5 * np.median(dy[(s >= 0.6) & (s < 0.8)])
    assert p55.count_cliffs(S, y, 0.8, 2.0) > 30 and S[list(d.name).index("Tetradecane"), list(d.name).index("Nonane")] == 1
    rmse = lambda a, c: float(np.sqrt(np.mean((a - c) ** 2))); order = np.random.default_rng(0).permutation(len(d)); cut = int(0.8 * len(d)); sc = p55.scaffolds(d.smiles); out = {}
    for name, (tr, te) in dict(random=(order[:cut], order[cut:]), scaffold=p55.scaffold_split(sc, 0.2)).items():
        lin = p55.least_squares(X.iloc[tr][cols].to_numpy(), y[tr]); out[name] = dict(lin=rmse(lin[0] + X.iloc[te][cols].to_numpy() @ lin[1:], y[te]), desc=rmse(RandomForestRegressor(200, random_state=0, n_jobs=2).fit(X.iloc[tr], y[tr]).predict(X.iloc[te]), y[te]),
                                                                                 bits=rmse(RandomForestRegressor(100, random_state=0, n_jobs=2).fit(F[tr], y[tr]).predict(F[te]), y[te]), near=np.median(S[np.ix_(te, tr)].max(1)))
        assert not set(sc[tr]) & set(sc[te]) if name == "scaffold" else True
    assert out["random"]["desc"] < out["random"]["lin"] < out["random"]["bits"] and all(out["scaffold"][k] > out["random"][k] for k in ("lin", "desc", "bits")) and out["scaffold"]["near"] < out["random"]["near"]


def test_notebook_45_claims_on_real_data():
    """Co-expression: correlations far wider than chance, known complexes recovered, component removal trades specificity for signal, modules unstable."""
    from sklearn.metrics import adjusted_rand_score
    from seqlab.projects import p45
    d = p45.load_lcl(); X, fam = d["X"], d["family"]; assert X.shape[1] == 445 and 2000 < len(X) < 3500 and (fam == "Cytosolic ribosome").sum() > 60 and (fam == "MCM helicase").sum() == 6
    iu = np.triu_indices(len(X), 1); same = ((fam[:, None] == fam[None, :]) & (fam[:, None] != ""))[iu]; known = ((fam[:, None] != "") & (fam[None, :] != ""))[iu]; R = p45.correlation_matrix(X); v = R[iu]
    assert v.std() > 3.5 / np.sqrt(444) and (np.abs(v) > 0.3).mean() > 0.1 and p45.auroc(v, same) > 0.9 and 0.7 < p45.auroc(v[known], same[known]) < 0.88
    mito, ribo, prot = fam == "Mitochondrial ribosome", fam == "Cytosolic ribosome", fam == "Proteasome"; within = lambda M, a: M[np.ix_(a, a)][np.triu_indices(a.sum(), 1)].mean(); assert within(R, mito) > 0.35 and R[np.ix_(mito, prot)].mean() > 0.3
    R2 = p45.correlation_matrix(p45.remove_components(X, 2)); assert within(R2, mito) < 0.15 and abs(R2[np.ix_(mito, prot)].mean()) < 0.1 and within(R2, ribo) > 0.45 and within(R2, fam == "Histones") > 0.4 and p45.auroc(R2[iu], same) < p45.auroc(v, same) - 0.1
    A, k = p45.soft_network(np.clip(R2, 0, None), 6); T = p45.topological_overlap(A); assert p45.auroc(T[iu], same) > p45.auroc(R2[iu], same) and np.allclose(T, T.T) and T.max() <= 1 + 1e-9
    h = np.random.default_rng(1).permutation(445); a, b = h[:222], h[222:]; rep = lambda kk: np.corrcoef(p45.correlation_matrix(p45.remove_components(X[:, a], kk))[iu], p45.correlation_matrix(p45.remove_components(X[:, b], kk))[iu])[0, 1]; assert rep(0) > 0.85 > rep(10)
    lab = p45.modules(R2, 25); hist = lab[fam == "Histones"]; assert np.bincount(hist).max() >= 20 and adjusted_rand_score(p45.modules(p45.correlation_matrix(p45.remove_components(X[:, a], 2)), 25), p45.modules(p45.correlation_matrix(p45.remove_components(X[:, b], 2)), 25)) < 0.6
    e = p45.eigengene(X[ribo]); assert np.corrcoef(e, X[ribo].mean(0))[0, 1] > 0.9


def test_notebook_28_claims_on_real_data():
    """Chromatin states: the model finds a promoter state enriched at start sites, smooths the segmentation, and its states are shared unequally between cell lines."""
    from seqlab.projects import p28
    d = p28.load_marks(); X = d["X"]; assert X.shape == (2, 672261, 9) and "WCE" not in d["marks"] and 0.8 < (X.sum(2) == 0).mean() < 0.92
    m = p28.fitted(8); E = pd.DataFrame(m["emission"], columns=d["marks"]); assert np.all(np.diff(m["loglik"]) > -1e-6) and np.allclose(m["transition"].sum(1), 1) and E.iloc[0].max() < 0.05
    z = [p28.decode(X[c], m) for c in range(2)]; ann = p28.load_annotation(X.shape[1]); tss = p28.enrichment(z[0], ann.tss.to_numpy(), 8); prom = int(tss.argmax())
    assert tss[prom] > 10 and E.H3K4me3[prom] > 0.7 and p28.enrichment(z[0], ann.cpg_island.to_numpy(), 8)[prom] > 10 and E.CTCF.max() > 0.8
    tx = int(E.H3K36me3.to_numpy().argmax()); assert p28.enrichment(z[0], ann.gene_body.to_numpy(), 8)[tx] > 1.5 and tss[tx] < 1
    piece = slice(100000, 101000); assert (p28.viterbi(p28.log_emission(X[0][piece], m["emission"]), np.log(m["transition"]), np.log(m["start"])) == z[0][piece]).all()
    alone = p28.log_emission(X[0], m["emission"]).argmax(1); assert p28.mean_run(z[0]) > 2.5 * p28.mean_run(alone)
    enh = int(np.argmax(E.H3K4me1 - E.H3K4me3)); shared = lambda s: (z[1][z[0] == s] == s).mean(); assert shared(prom) > 1.5 * shared(enh) and (z[0] == z[1])[(z[0] != 0) | (z[1] != 0)].mean() < 0.5 < (z[0] == z[1]).mean()
    ll = [p28.fitted(k)["loglik"][-1] for k in (4, 8, 12)]; assert ll[0] < ll[1] < ll[2]
    T = np.array([[0.9, 0.1], [0.2, 0.8]]); B = np.log(np.array([[0.5, 0.1], [0.4, 0.3]])); brute = sum(0.5 * np.exp(B[0, i]) * T[i, j] * np.exp(B[1, j]) for i in range(2) for j in range(2)); assert np.isclose(p28.forward_loglik(B, np.log(T), np.log([0.5, 0.5])), np.log(brute))


def test_notebook_13_claims_on_real_data():
    """Heritability: real cis estimates well above a shuffled control, ancestry fakes heritability, precision falls with region size, LD score regression unbiased but noisy."""
    from seqlab.projects import p12, p13
    d = p13.load_chr18(); Z = d["Z"]; n, m = Z.shape; assert n == 445 and 40000 < m < 50000 and len(d["Y"]) == 301 and np.allclose(Z.std(0), 1, atol=1e-3)
    real, null = p13.cis_estimates("corrected"), p13.cis_estimates("permuted"); assert len(real) > 280 and 0.1 < real.he.mean() < 0.25 and 0.1 < real.reml.mean() < 0.22 and abs(null.he.mean()) < 0.01 and null.he.std() < 0.06
    assert (real.he > null.he.quantile(0.95)).mean() > 0.4 and np.corrcoef(real.he, real.reml)[0, 1] > 0.6 and real.top_r2.mean() > 2 * null.top_r2.mean() > 0.03 and (real.he > 1).sum() >= 1
    g = int(np.flatnonzero(d["genes"] == real.sort_values("reml").gene.iloc[-1])[0]); near = np.abs(d["pos"] - d["tss"][g]) < 1_000_000; K = p13.grm(Z[:, near]); assert abs(p13.reml_h2(K, d["Y"][g]) - real.reml.max()) < 1e-9 and np.allclose(np.diag(K).mean(), 1, atol=0.05)
    ids, yoruba = p12.people(); r = np.random.default_rng(0); fake = np.where(yoruba, 1.0, 0.0) + r.normal(0, 1, n); fake = (fake - fake.mean()) / fake.std(); w = np.abs(d["pos"] - d["tss"][150]) < 1_000_000
    assert p13.haseman_elston(p13.grm(d["Z_raw"][:, w]), fake) > 0.25 and 80 < yoruba.sum() < 95
    off = lambda K: K[np.triu_indices(n, 1)]; assert off(p13.grm(Z[:, w])).std() > 2.5 * off(p13.grm(Z)).std() and 0.1 < 1 / np.sqrt((off(p13.grm(Z)) ** 2).sum()) < 0.2
    ld = p13.ld_scores(Z, d["pos"], 1_000_000); assert 5 < np.median(ld) < 15 and ld.min() > -2; est = []
    for _ in range(12):
        beta = np.zeros(m); c = r.choice(m, 2000, replace=False); beta[c] = r.normal(0, 1, 2000); gen = Z @ beta; y = np.sqrt(0.5) * (gen - gen.mean()) / gen.std() + np.sqrt(0.5) * r.normal(0, 1, n); y = (y - y.mean()) / y.std(); est.append(p13.ldsc(n * (Z.T @ y / n) ** 2, ld, n)[1])
    assert 0.1 < np.mean(est) < 0.9 and np.std(est) > 0.2


def test_notebook_51_claims_on_real_data():
    """Diagnostic tests: AUCs and their uncertainty, threshold optimism, predictive values, a model that validates and one that overfits."""
    import statsmodels.api as sm
    from scipy.stats import rankdata
    from seqlab.projects import p51
    a = p51.load_asah(); y = a.poor.to_numpy(); s, k, w = a.s100b.to_numpy(), a.ndka.to_numpy(), a.wfns.to_numpy(float); assert len(a) == 113 and y.sum() == 41
    auc = lambda m, o: (rankdata(m)[o == 1].sum() - o.sum() * (o.sum() + 1) / 2) / (o.sum() * (len(o) - o.sum())); assert np.isclose(p51.roc(s, y)[2], auc(s, y)) and 0.7 < auc(s, y) < 0.76 and auc(k, y) < auc(s, y) < auc(w, y)
    r = np.random.default_rng(0); b = np.array([(auc(s[i], y[i]), auc(k[i], y[i])) for i in (r.integers(0, 113, 113) for _ in range(600))]); d = b[:, 0] - b[:, 1]; assert np.quantile(d, 0.025) < 0 < np.quantile(d, 0.975) and np.quantile(b[:, 0], 0.975) - np.quantile(b[:, 0], 0.025) > 0.12
    cand = np.unique(s); J = [sum(p51.sens_spec(s, y, t)) - 1 for t in cand]; best = cand[int(np.argmax(J))]; se, sp = p51.sens_spec(s, y, best); assert abs(best - 0.22) < 1e-9 and 0.6 < se < 0.68 and 0.78 < sp < 0.84
    assert p51.predictive_values(se, sp, 0.02)[0] < 0.1 < 0.55 < p51.predictive_values(se, sp, y.mean())[0] and np.isclose(p51.predictive_values(0.9, 0.9, 0.01)[0], 9 / 108)
    dev, val = p51.load_pima(); assert (len(dev), len(val)) == (200, 332); beta = p51.logistic(dev[p51.PIMA], dev.diabetes); assert np.allclose(beta, sm.Logit(dev.diabetes, sm.add_constant(dev[p51.PIMA])).fit(disp=0).params, atol=1e-6)
    p = p51.predict(beta, val[p51.PIMA]); yv = val.diabetes.to_numpy(); slope = p51.logistic(np.log(p / (1 - p))[:, None], yv)[1]; assert auc(p, yv) > 0.83 and 0.8 < slope < 1.15 and np.mean((p - yv) ** 2) < 0.16 and auc(p, yv) > auc(val.glu.to_numpy(float), yv)
    Xd = np.c_[dev[p51.PIMA].to_numpy(float), r.normal(0, 1, (200, 25))]; Xv = np.c_[val[p51.PIMA].to_numpy(float), r.normal(0, 1, (332, 25))]; big = p51.logistic(Xd, dev.diabetes); pb = np.clip(p51.predict(big, Xv), 1e-6, 1 - 1e-6)
    assert auc(p51.predict(big, Xd), dev.diabetes.to_numpy()) > auc(p51.predict(beta, dev[p51.PIMA]), dev.diabetes.to_numpy()) and auc(pb, yv) < auc(p, yv) and p51.logistic(np.log(pb / (1 - pb))[:, None], yv)[1] < 0.7
    wgt = np.where(yv == 1, 0.08 / yv.mean(), 0.92 / (1 - yv.mean())); assert np.average(p, weights=wgt) > 0.2 and abs(np.average(p51.shift_prevalence(p, dev.diabetes.mean(), 0.08), weights=wgt) - 0.08) < 0.03
    assert p51.net_benefit(p, yv, 0.2) > p51.net_benefit(np.ones(len(yv)), yv, 0.2) > 0 and p51.net_benefit(np.ones(len(yv)), yv, 0.5) < 0 < p51.net_benefit(p, yv, 0.5)


def test_notebook_52_claims_on_real_data():
    """The trial's overall effect, the discordant subgroups without any interaction, and how often null trials produce subgroup findings."""
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    from seqlab.projects import p52
    t, y, S = p52.load_trial(); assert len(t) == 602 and t.sum() == 295 and y[t == 0].sum() == 52 and y[t == 1].sum() == 27 and S.shape[1] == 16
    rd, se = p52.risk_difference(t, y); rr, lo, hi = p52.relative_risk(t, y); assert abs(rd + 0.078) < 0.002 and rd + 1.96 * se < 0 and 0.5 < rr < 0.58 and hi < 1 and 11 < 1 / abs(rd) < 14
    assert max(abs(p52.standardised_difference(t, S[c])) for c in S) < 0.2
    def row(g): d1, s1 = p52.risk_difference(t[g == 1], y[g == 1]); d0, s0 = p52.risk_difference(t[g == 0], y[g == 0]); return d1, 2 * stats.norm.sf(abs(d1 / s1)), d0, 2 * stats.norm.sf(abs(d0 / s0)), p52.interaction(t, y, g)[1]
    R = np.array([row(S[c].to_numpy()) for c in S]); assert (R[:, [0, 2]] < 0).all() and ((R[:, 1] < 0.05) != (R[:, 3] < 0.05)).sum() >= 10 and (R[:, 4] < 0.05).sum() == 0
    male = row(S["Male"].to_numpy()); assert male[1] > 0.3 and male[3] < 0.01 and male[4] > 0.4 and np.allclose(p52.holm(R[:, 4]), multipletests(R[:, 4], method="holm")[1])
    r = np.random.default_rng(2); G = S.to_numpy(); hits = []
    for _ in range(150):
        tp = r.permutation(t); ben = inter = False
        for j in range(16):
            g = G[:, j]; d1, s1 = p52.risk_difference(tp[g == 1], y[g == 1]); d0, s0 = p52.risk_difference(tp[g == 0], y[g == 0]); ben |= (d1 / s1 < -1.96) or (d0 / s0 < -1.96); inter |= abs((d1 - d0) / np.hypot(s1, s0)) > 1.96
        hits.append((ben, inter))
    hits = np.array(hits); assert 0.15 < hits[:, 0].mean() < 0.45 and 0.4 < hits[:, 1].mean() < 0.7


def test_notebook_56_claims_on_real_data():
    """Virtual screening: similarity enriches the top of the library, varies widely with the query set, and finds fewer scaffolds than compounds."""
    from scipy.stats import rankdata
    from seqlab.projects import p56
    d = p56.load_assay("MUV-846"); y, F, sc = d["active"], d["fingerprints"], d["scaffold"]; assert len(y) == 14714 and y.sum() == 30 and F.shape[1] == 2048 and y.mean() < 0.003
    assert len(set(sc[y == 1])) < int(y.sum()) and p56.scaffold_hits(np.ones(len(y)), y, sc, 1.0) == (len(set(sc[y == 1])), len(set(sc[y == 1])))
    runs = p56.similarity_runs("MUV-846", 5, 20); assert len(runs) == 20 and runs.ef_1.mean() > 10 and runs.ef_1.max() > 3 * runs.ef_1.min() and runs.ef_01.mean() > runs.ef_1.mean() > runs.ef_5.mean()
    q = np.random.default_rng(0).choice(np.flatnonzero(y == 1), 5, replace=False); rest = np.setdiff1d(np.arange(len(y)), q); s = p56.similarity_search(F[rest], F[q]); yr = y[rest]
    curve = p56.hit_curve(s, yr); assert curve[0] == 0 and curve[-1] == yr.sum() and len(curve) == len(rest) + 1 and curve[int(0.01 * len(rest))] >= 5
    auc = lambda v, l: (rankdata(v)[l == 1].sum() - l.sum() * (l.sum() + 1) / 2) / (l.sum() * (len(l) - l.sum()))
    assert 0.7 < auc(s, yr) < 0.95 and p56.enrichment(s, yr, 0.01) > 10 and p56.bedroc(s, yr, 20.0) > 3
    r = np.random.default_rng(3).random(len(rest)); assert abs(p56.bedroc(r, yr, 20.0) - 1) < 1.2 and p56.enrichment(r, yr, 1.0) == 1
    found, total = p56.scaffold_hits(s, yr, sc[rest], 0.01); assert found < total and found <= int(yr[np.argsort(-s, kind="stable")[:int(round(0.01 * len(rest)))]].sum())
    for name in ("MUV-846", "NR-AR"):
        p = p56.model_scores(name); yy = p56.load_assay(name)["active"]; assert len(p) == len(yy) and p56.enrichment(p, yy, 0.01) > p56.similarity_runs(name, 5, 20).ef_1.mean() and auc(p, yy) > 0.7
    tox = p56.load_assay("NR-AhR"); yt = tox["active"]; assert yt.mean() > 0.1 and p56.enrichment(p56.model_scores("NR-AhR"), yt, 0.01) < 1 / yt.mean() < 15


def test_notebook_57_claims_on_real_data():
    """Dose-response: the profile interval is asymmetric, fixing an asymptote moves EC50, the S. alba curves are not parallel, the budworm sexes differ, and the same assay gives six different EC50s."""
    from seqlab.projects import p57
    x, y = p57.load_ryegrass(); assert len(x) == 24 and (x == 0).sum() == 6 and len(set(x)) == 7
    top, bottom, ec50, hill = p57.fit_four_pl(x, y)
    assert 7.5 < top < 8.1 and 0.3 < bottom < 0.7 and 2.9 < ec50 < 3.2 and 2.5 < hill < 3.4
    assert abs(p57.four_pl(np.array([0.0]), top, bottom, ec50, hill)[0] - top) < 1e-12 and abs(p57.four_pl(np.array([ec50]), top, bottom, ec50, hill)[0] - (top + bottom) / 2) < 1e-12
    assert p57.four_pl(np.array([1e12]), top, bottom, ec50, hill)[0] == pytest.approx(bottom, abs=1e-6)
    lo, hi = p57.ec50_interval(x, y); assert lo < ec50 < hi and (hi - ec50) > 1.1 * (ec50 - lo)  # longer on the flat side
    assert p57.fit_fixed_bottom(x, y)[1] > ec50 * 1.04  # fixing the bottom at zero moves EC50 by more than 4%

    sa = p57.load_salba(); names = sorted(sa); free = {k: p57.fit_four_pl(*sa[k]) for k in names}
    assert names == ["Bentazone", "Glyphosate"] and free["Bentazone"][2] < free["Glyphosate"][2] and free["Bentazone"][3] > 1.7 * free["Glyphosate"][3]
    shared = p57.shared_curve(*sa[names[0]], *sa[names[1]]); f, p, rss_shared, rss_free = p57.parallel_test(*sa[names[0]], *sa[names[1]])
    assert rss_shared > rss_free and f > 2 and p < 0.1 and min(free[k][3] for k in names) < shared[4] < max(free[k][3] for k in names)
    at90 = {k: free[k][2] * 9 ** (1 / free[k][3]) for k in names}
    assert abs(at90[names[0]] / at90[names[1]] - shared[2] / shared[3]) > 0.05  # the ratio depends on where it is read

    bud = p57.load_budworm(); assert set(bud) == {"male", "female"} and all(t.sum() == 120 for _, _, t in bud.values())
    (m, ms), (fm, fs) = p57.ld50(*bud["male"]), p57.ld50(*bud["female"]); assert 4 < m < 5.5 and 9 < fm < 11 and fm > 1.8 * m and ms > fs > 1
    d, dead, tot = bud["male"]; pred = 1 / (1 + np.exp(-(ms * np.log(d) - ms * np.log(m)))); assert np.abs(pred - dead / tot).max() < 0.2

    runs = p57.between_run_ec50(); assert len(runs) == 6 and runs.ec50.max() / runs.ec50.min() > 8 and np.isinf(runs.high).sum() >= 2 and (runs.low < runs.ec50).all()
    spread = float(np.std(np.log(runs.ec50), ddof=1)); within = float(np.median(np.log(runs.high.replace(np.inf, np.nan) / runs.low).dropna()) / 3.92)
    assert spread > within  # between runs beats within a run

    g = p57.hormesis_gain(); assert g["low_dose"] > g["control"] > 0 and g["control"] < g["fitted_top"] < g["low_dose"]


def test_notebook_39_claims_on_real_data():
    """Protein structures: the file parses by column, the contact map shows the fold, dihedrals cannot call a sheet, Kabsch recovers a known rotation, and the two flexibility measures agree only on the tail."""
    from seqlab.projects import p39
    text = p39.pdb_text("ubiquitin_xray"); xray = p39.parse_pdb(text)
    assert len(xray) == 683 and int((xray.record == "ATOM").sum()) == 602 and int((xray.resname == "HOH").sum()) == 81 and xray.model.nunique() == 1
    assert sum(int(l[13:17]) for l in text.splitlines() if l.startswith("SEQRES   1")) == 76
    ca, res = p39.ca_coords(xray); assert ca.shape == (76, 3) and res[0] == 1 and res[-1] == 76
    assert p39.sequence(xray).startswith("MQIFVKTLTGK") and p39.sequence(xray).endswith("LRLRGG")

    caps = p39.parse_pdb(p39.pdb_text("hiv_capsid_ctd")); caps_ca, _ = p39.ca_coords(caps)
    cu, cc = p39.contact_map(ca, 8.0), p39.contact_map(caps_ca, 8.0)
    assert not cu.diagonal().any() and (cu == cu.T).all() and 7 < cu.sum(1).mean() < 10
    far = lambda m: m[np.abs(np.subtract.outer(np.arange(len(m)), np.arange(len(m)))) > 6].mean()
    assert far(cu) > 1.6 * far(cc)  # the beta sheet makes long-range contacts; an all-helical domain barely has any
    assert p39.contact_map(ca, 14.0).sum(1).mean() > 3 * cu.sum(1).mean()

    assert abs(p39.dihedral([1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1]) + 90) < 1e-9   # the IUPAC sign, as in the standard formula
    assert abs(p39.dihedral([1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, -1]) - 90) < 1e-9
    assert abs(p39.dihedral([1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0])) < 1e-9                        # eclipsed
    assert abs(abs(p39.dihedral([1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0])) - 180) < 1e-9              # trans
    for k in range(3):  # reversing the four atoms keeps the angle; mirroring the coordinates flips its sign
        q = np.random.default_rng(k).normal(size=(4, 3))
        assert abs(p39.dihedral(*q) - p39.dihedral(*q[::-1])) < 1e-9 and abs(p39.dihedral(*q) + p39.dihedral(*(q * [1, 1, -1]))) < 1e-9
    d = p39.phi_psi(xray); assert len(d) == 76 and np.isnan(d.phi.iloc[0]) and np.isnan(d.psi.iloc[-1]) and d.phi[1:].notna().all()
    assert (d.phi[1:] < 0).mean() > 0.85  # with the sign convention right, almost every residue has a negative phi
    called = p39.assign_secondary(d.phi, d.psi); said = np.array([p39.helix_sheet(text).get(r, "-") for r in d.resseq])
    assert 0.6 < (called == said).mean() < 0.8 and ((said == "-") & (called == "E")).sum() > 2 * ((said == "E") & (called == "-")).sum()

    r = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # a known 90 degree turn
    rot, rms = p39.kabsch(ca @ r.T + 17.0, ca); assert rms < 1e-8 and np.allclose(rot, r.T, atol=1e-8) and abs(np.linalg.det(rot) - 1) < 1e-9
    assert np.allclose(p39.superpose(ca @ r.T + 17.0, ca), ca, atol=1e-8)
    nmr = p39.parse_pdb(p39.pdb_text("ubiquitin_nmr")); models, nres = p39.nmr_models(nmr)
    assert models.shape == (15, 76, 3) and (nres == res).all()
    fit = np.array([p39.kabsch(m, ca)[1] for m in models]); assert 1.2 < fit.min() < 1.8 and 3 < fit.max() < 4.5

    f = p39.rmsf(models); b = p39.bfactor_rmsf(p39.protein_atoms(xray).query("name == 'CA'").drop_duplicates("resseq").bfactor.to_numpy())
    assert abs(p39.bfactor_rmsf(np.array([20.0]))[0] - 0.871) < 0.002 and len(f) == len(b) == 76
    assert f.mean() > 1.8 * b.mean() and 0.1 < stats.spearmanr(f, b).statistic < 0.6
    tail = set(range(72, 77)); assert len(tail & set(nres[np.argsort(-f)[:5]])) >= 3 and len(tail & set(res[np.argsort(-b)[:5]])) >= 3
    assert set(nres[np.argsort(-f)[:6]]) - tail  # the ensemble also moves somewhere the crystal does not


def test_notebook_46_claims_on_real_data():
    """Learning and leakage: p > n makes an in-sample fit vacuous, selection outside the folds scores noise well above chance, and the tuning leak is far smaller."""
    from seqlab.projects import p46
    from sklearn.linear_model import LogisticRegression
    x, y, xt, yt = p46.load_breast(("mrna", "mirna", "protein"))
    assert x.shape == (150, 526) and len(y) == 150 and len(yt) == 70 and set(y) == {"Basal", "Her2", "LumA"}
    assert p46.load_breast(("mrna", "mirna"))[2].shape[1] == 384  # no protein in the held-out samples

    X = x.to_numpy(float); basal = (y == "Basal").astype(int)
    shuffled = np.random.default_rng(0).permutation(basal)
    for lab in (basal, shuffled):  # with 526 features and 150 samples both are separated perfectly
        assert LogisticRegression(alpha=1e-6, max_iter=5000).fit(X, lab).score(X, lab) == 1.0

    t = p46.tstat(X, basal); assert t.shape == (526,) and np.isfinite(t).all()
    assert list(p46.top_k(X, basal, 3)) == list(np.argsort(-np.abs(t), kind="stable")[:3])
    assert p46.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert p46.auc(np.array([0, 1, 0, 1]), np.ones(4)) == 0.5                                   # all ties is chance
    s = np.random.default_rng(1).normal(size=40); lab = np.r_[np.zeros(20), np.ones(20)]
    assert abs(p46.auc(lab, s) + p46.auc(1 - lab, s) - 1) < 1e-12                                # swapping the classes reflects it

    leak = p46.permutation_leak(); assert len(leak) == 20
    assert 0.65 < leak.outside.mean() < 0.80 and 0.45 < leak.inside.mean() < 0.58
    assert leak.outside.mean() - leak.inside.mean() > 0.15 and leak.outside.min() > 0.55
    tuning = p46.tuning_leak(); gap = tuning.flat.mean() - tuning.nested.mean()
    assert 0 < gap < 0.06 and (leak.outside.mean() - leak.inside.mean()) > 5 * gap

    k = p46.k_sweep(); assert (k.real > 0.95).all() and (k.inside.between(0.45, 0.58)).all()
    assert k.loc[k.outside.idxmax(), "k"] <= 20 and k.outside.iloc[-1] < k.outside.max() - 0.04  # the damage peaks on a small panel

    c = p46.learning_curve("Her2")
    assert c.auc.is_monotonic_increasing and c.spread.iloc[0] > 3 * c.spread.iloc[-1] and c.auc.iloc[-1] > 0.94
    assert p46.balanced_accuracy(np.array(list("AAAAAB")), np.array(list("AAAAAA"))) == 0.5


def test_notebook_47_claims_on_real_data():
    """Regularised regression: ridge matches its closed form and shrinks by the singular values, the hand-written lasso matches sklearn, and sparsity is unstable on correlated features."""
    from seqlab.projects import p47
    from sklearn.linear_model import Lasso, Ridge
    X, y = p47._demo(0, 60, 12); Z, centre, scale = p47.standardise(X)
    assert np.allclose(Z.mean(0), 0, atol=1e-12) and np.allclose(Z.std(0), 1, atol=1e-12) and len(centre) == len(scale) == 12
    flat = p47.standardise(np.array([[1.0, 5], [3, 5], [5, 5]]))
    assert flat[2][1] == 1.0 and np.isfinite(flat[0]).all()                                  # a constant column does not divide by zero

    b = p47.ridge_fit(Z, y - y.mean(), 3.0)
    assert np.allclose(b, Ridge(alpha=3.0, fit_intercept=False).fit(Z, y - y.mean()).coef_, atol=1e-10)
    wide = p47.standardise(np.random.default_rng(1).normal(size=(20, 40)))[0]
    assert len(p47.ridge_fit(wide, np.random.default_rng(2).normal(size=20), 1.0)) == 40      # defined with more features than samples

    f0, df0 = p47.shrinkage(Z, 0.0); f1, df1 = p47.shrinkage(Z, 1e6)
    assert np.allclose(f0, 1) and abs(df0 - 12) < 1e-8 and df1 < 0.01 and (np.diff(f0) <= 1e-12).all()
    assert p47.shrinkage(Z, 10.0)[1] < df0                                                   # a penalty always costs degrees of freedom

    assert list(p47.soft_threshold(np.array([-3.0, -0.4, 0.0, 0.4, 3.0]), 0.5)) == [-2.5, 0.0, 0.0, 0.0, 2.5]
    mine = p47.lasso_fit(Z, y - y.mean(), 0.1)
    theirs = Lasso(alpha=0.1, fit_intercept=False, max_iter=100000, tol=1e-12).fit(Z, y - y.mean()).coef_
    assert np.abs(mine - theirs).max() < 1e-8 and ((mine != 0) == (theirs != 0)).all()
    assert (p47.lasso_fit(Z, y - y.mean(), 10.0) == 0).all()                                 # a large enough penalty zeroes everything
    assert (p47.lasso_fit(Z, y - y.mean(), 0.3) != 0).sum() < (mine != 0).sum()

    assert p47.r2(np.array([1.0, 2, 3]), np.array([3.0, 2, 1])) < 0                           # worse than the mean
    assert abs(p47.r2(np.array([1.0, 2, 3]), np.array([1.0, 2, 3])) - 1) < 1e-12

    mrna, prot, sub = p47.load_layers()
    assert mrna.shape == (150, 200) and prot.shape == (150, 142) and set(sub) == {"Basal", "Her2", "LumA"}
    twins, gene = p47.twin_demo(); assert len(twins) == 200 and twins.correlation.mean() > 0.99
    one = ((twins.lasso_a != 0) ^ (twins.lasso_b != 0)).mean(); both_ridge = ((twins.ridge_a != 0) & (twins.ridge_b != 0)).mean()
    assert one > 0.5 and both_ridge > 0.95 and ((twins.lasso_a != 0) & (twins.lasso_b != 0)).mean() < 0.2

    freq, alpha, kept = p47.bootstrap_selection()
    assert 20 < kept < 80 and (freq.frequency > 0.8).sum() < 12 and (freq.frequency > 0).sum() > 120
    assert freq.frequency.between(0, 1).all() and freq.loc[freq.full_fit, "frequency"].mean() > freq.loc[~freq.full_fit, "frequency"].mean()

    t = p47.protein_r2(); assert len(t) == 142
    assert t.ridge.median() < 0.1 and (t.ridge < 0).mean() > 0.25 and t.ridge.median() > t.lasso.median()
    assert t.sort_values("ridge", ascending=False).protein.iloc[0] == "ER-alpha" and t.ridge.max() > 0.6


def test_notebook_48_claims_on_real_data():
    """Trees: the split rule and depth behave as claimed, folds that respect people cut the AUC, and impurity importance is fooled by a noise column."""
    from seqlab.projects import p48
    assert p48.gini(np.array([0, 0, 1, 1])) == 0.5 and p48.gini(np.array([1, 1, 1])) == 0.0 and p48.gini(np.array([], dtype=int)) == 0.0
    t, d = p48.best_split(np.array([1.0, 2, 3, 4]), np.array([0, 0, 1, 1])); assert t == 2.5 and abs(d - 0.5) < 1e-12
    assert p48.best_split(np.array([1.0, 1, 1]), np.array([0, 1, 0])) == (None, 0.0)

    X, y = p48._toy(0, 400, 2)  # an exclusive-or: one split cannot do it, two can
    acc = [float(((p48.tree_predict(p48.tree_fit(X, y, max_depth=k), X) > 0.5).astype(int) == y).mean()) for k in (1, 2, 5)]
    assert acc[0] < 0.7 and acc[1] > 0.8 and acc[2] >= acc[1] and acc[2] > 0.99
    tree = p48.tree_fit(X, y, max_depth=2)
    assert set(tree) == {"feature", "threshold", "left", "right"} and "value" in tree["left"]["left"]

    g = np.repeat(np.arange(10), 4); folds = p48.group_folds(g, 5)
    assert len(folds) == 5 and sum(len(f) for f in folds) == 40
    assert all(len({g[i] for i in f} & {g[j] for k, other in enumerate(folds) if k != n for j in other}) == 0 for n, f in enumerate(folds))
    assert max(len(f) for f in folds) - min(len(f) for f in folds) <= 4

    X, y, subject, site, species = p48.load_microbiome()
    assert X.shape == (1158, 87) and len(set(subject)) == 92 and 0.5 < y.mean() < 0.7 and len(set(site)) == 5
    assert pd.Series(subject).value_counts().median() >= 8                      # repeated samples per person

    c = p48.validation_cascade().set_index("scheme")
    assert c.loc["random folds", "auc"] > 0.68
    assert c.loc["random folds", "auc"] - c.loc["each person in one fold", "auc"] > 0.1
    assert c.loc["one centre held out", "auc"] < 0.55                            # does not transfer between centres
    m = p48.model_comparison().set_index("model")
    assert m.loc["random forest", "auc"] > m.loc["penalised logistic", "auc"]    # thresholds beat a linear fit here
    assert m.auc.max() - m.auc.min() < c.loc["random folds", "auc"] - c.loc["one centre held out", "auc"]

    imp, overlap, always = p48.importance_comparison()
    rank = lambda col, name: int(imp[col].rank(ascending=False)[imp.feature == name].iloc[0])
    assert rank("impurity", "NOISE continuous") <= 10                            # cardinality, not information
    assert rank("permutation", "NOISE continuous") > 3 * rank("impurity", "NOISE continuous")
    assert rank("impurity", "NOISE binary") > 60                                 # one threshold cannot be mined
    assert stats.spearmanr(imp.impurity, imp.permutation).statistic < 0.6 and (imp.permutation <= 0).sum() > 20
    assert 4 <= overlap <= 8 and "Faecalibacterium prausnitzii" in always


def test_notebook_49_claims_on_real_data():
    """Sequence models: a convolution is a PWM scan, the gradients are right, the network rediscovers CTCF, and GC content alone separates peaks from random background."""
    from seqlab.projects import p49
    x = p49.one_hot("ACGTN")
    assert x.shape == (4, 5) and (x.sum(0) == [1, 1, 1, 1, 0]).all() and x[0, 0] == 1 and x[3, 3] == 1

    X, y, W = p49._batch(40, 60, 8, 1)
    s = p49.conv(X, W); assert s.shape == (40, 60 - 8 + 1)
    slow = np.array([[float((X[i][:, j:j + 8] * W).sum()) for j in range(53)] for i in range(40)])
    assert np.abs(s - slow).max() < 1e-10                                        # the convolution is the scan, window by window

    p, best = p49.forward(X, W, 1.3, -0.4)
    assert p.shape == (40,) and (0 < p).all() and (p < 1).all() and (best == s.argmax(1)).all()
    big = p49.forward(X, W, 500.0, 0.0)[0]; assert np.isfinite(big).all()         # no overflow at large scores

    dW, dweight, dbias = p49.gradients(X, y, W, 1.0, 0.0)                         # check every gradient against finite differences
    def loss(Wx, wx, bx):
        q = p49.forward(X, Wx, wx, bx)[0]
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    e = 1e-6
    numeric = np.array([[(loss(W + e * np.eye(4, W.shape[1], k=0) * 0 + e * _unit(W, i, j), 1.0, 0.0) - loss(W - e * _unit(W, i, j), 1.0, 0.0)) / (2 * e)
                         for j in range(W.shape[1])] for i in range(4)])
    assert np.abs(dW - numeric).max() < 1e-6
    assert abs(dweight - (loss(W, 1.0 + e, 0.0) - loss(W, 1.0 - e, 0.0)) / (2 * e)) < 1e-6
    assert abs(dbias - (loss(W, 1.0, e) - loss(W, 1.0, -e)) / (2 * e)) < 1e-6

    _, _, _, losses = p49.train(X, y, W, 1.0, 0.0, steps=40, rate=0.2)
    assert losses[-1] < losses[0] and all(b <= a + 1e-9 for a, b in zip(losses, losses[1:]))  # a gentle rate descends every step

    peaks, background, shuffled = p49.build_sequences()
    assert len(peaks) > 800 and len(peaks) == len(background) == len(shuffled) and len(peaks[0]) == 201
    px, bx, sx = p49.encode_all(peaks), p49.encode_all(background), p49.encode_all(shuffled)
    assert p49.gc_fraction(px).mean() - p49.gc_fraction(bx).mean() > 0.08
    assert abs(p49.gc_fraction(px).mean() - p49.gc_fraction(sx).mean()) < 1e-9     # shuffling keeps composition exactly

    results, learned, pwm = p49.sequence_experiment()
    r = results.set_index("background")
    assert abs(r.loc["shuffled peaks", "gc"] - 0.5) < 0.03 and r.loc["random background", "gc"] > 0.7
    assert r.loc["shuffled peaks", "network"] > 0.85 and r.loc["random background", "network"] > r.loc["shuffled peaks", "network"]
    assert abs(r.loc["shuffled peaks", "network"] - r.loc["shuffled peaks", "pwm"]) < 0.03   # the network is a PWM
    assert "CCACCAGGTGGC" in p49.consensus(learned) and "CCACCAGGTGGC" in p49.consensus(pwm)  # both found CTCF


def _unit(W, i, j):
    u = np.zeros_like(W); u[i, j] = 1.0; return u


def test_notebook_53_claims_on_real_data():
    """Causal inference: the estimators recover a known effect, adjustment barely moves the real estimate, the within-person design moves it a lot, and a negative control shows why."""
    from seqlab.projects import p53
    assert abs(p53.shannon(np.array([[0.5, 0.5]]))[0] - np.log(2)) < 1e-12
    assert p53.shannon(np.array([[1.0, 0.0]]))[0] == 0.0
    assert abs(p53.shannon(np.full((1, 4), 0.25))[0] - np.log(4)) < 1e-12

    assert abs(p53.e_value(2.0) - (2 + np.sqrt(2))) < 1e-12 and p53.e_value(1.0) == 1.0
    assert abs(p53.e_value(0.5) - p53.e_value(2.0)) < 1e-12                       # a protective ratio is flipped
    assert p53.e_value(1.2) < 1.8 < p53.e_value(2.0)

    X, t, y = p53._toy(1, 8000)                                                   # the truth is 0.100 by construction
    e = p53.propensity_scores(X, t)
    assert ((e > 0) & (e < 1)).all() and e[t == 1].mean() > e[t == 0].mean()
    naive = y[t == 1].mean() - y[t == 0].mean()
    assert naive > 0.25                                                           # confounding triples it
    assert abs(p53.ipw_ate(y, t, e) - 0.1) < 0.02                                 # weighting recovers the truth
    coarse = p53.stratified_ate(y, t, np.digitize(X[:, 0], [-1.5, -0.5, 0.5, 1.5]))
    assert 0.1 < coarse < naive                                                   # coarse strata leave some behind
    assert abs(p53.ipw_ate(y, t, e, 0.2) - p53.ipw_ate(y, t, e)) < 0.1            # truncation trades bias for noise
    assert np.isnan(p53.stratified_ate(y, t, np.zeros(len(y)) + t))               # no stratum has both arms

    cohort = p53.load_cohort()
    assert len(cohort) == 1595 and cohort.subject.nunique() == 130 and cohort.antibiotic.sum() == 158
    out = cohort.dysbiosis.to_numpy(float); tr = cohort.antibiotic.to_numpy()
    naive = out[tr == 1].mean() - out[tr == 0].mean()
    assert 0.12 < naive < 0.15 and 1.7 < out[tr == 1].mean() / out[tr == 0].mean() < 2.0
    assert cohort[cohort.diagnosis == "CD"].antibiotic.mean() > 3 * cohort[cohort.diagnosis == "nonIBD"].antibiotic.mean()

    scores = p53.propensity_scores(p53.confounders(cohort), tr)
    assert scores.min() > 0.01 and scores.max() < 0.5                             # overlap: nobody was certain either way
    weights = np.where(tr == 1, 1 / scores, 1 / (1 - scores))
    assert weights.sum() ** 2 / (weights ** 2).sum() < 0.3 * len(tr)              # weighting costs most of the sample
    adjusted = p53.ipw_ate(out, tr, scores)
    assert 0.09 < adjusted < naive                                                # adjustment moves it only a little
    within, people = p53.within_person_ate(out, tr, cohort.subject.to_numpy())
    assert 30 < people < 60 and 0 < within < 0.5 * naive                          # the design moves it a lot

    pairs = cohort.dropna(subset=["previous_dysbiosis"])
    control = pairs[pairs.antibiotic == 1].previous_dysbiosis.mean() - pairs[pairs.antibiotic == 0].previous_dysbiosis.mean()
    assert control > 0.5 * adjusted                                               # the future cannot cause the past
    assert abs((adjusted - control) - within) < 0.05                              # two designs agree on what is left


def test_notebook_54_claims_on_real_data():
    """Meta-analysis: pooling is the minimum-variance combination, latitude explains the BCG heterogeneity, and the magnesium trials reverse with the model."""
    from seqlab.projects import p54
    y, v = np.array([0.2, 0.4]), np.array([0.01, 0.25])
    m, se = p54.fixed_effect(y, v)
    assert abs(m - (0.2 / 0.01 + 0.4 / 0.25) / (1 / 0.01 + 1 / 0.25)) < 1e-12 and se < np.sqrt(v).min()  # at least as precise as the best study
    assert abs(p54.fixed_effect(y, np.array([0.1, 0.1]))[0] - y.mean()) < 1e-12                          # equal variances give the plain mean

    same, sv = p54._toy(1, 6, 0.0)
    assert p54.heterogeneity(same, sv)[1] >= 0 and p54.heterogeneity(*p54._toy(2, 20, 0.8))[2] > 0.5
    spread, spv = p54._toy(2, 20, 0.8)
    assert p54.random_effects(spread, spv)[1] > p54.fixed_effect(spread, spv)[1]                         # allowing for tau widens the interval

    bcg = p54.load_bcg()
    assert len(bcg) == 13 and {"tpos", "tneg", "cpos", "cneg", "ablat"} <= set(bcg.columns)
    yi, vi = p54.log_risk_ratio(bcg.tpos, bcg.tneg, bcg.cpos, bcg.cneg)
    assert np.allclose(yi, bcg.yi) and (vi > 0).all() and (yi < 0).mean() > 0.7                           # most trials favour the vaccine
    Q, tau2, I2 = p54.heterogeneity(yi, vi)
    assert Q > 100 and I2 > 0.85 and tau2 > 0.1 and stats.chi2.sf(Q, len(bcg) - 1) < 1e-10
    fixed, random = p54.fixed_effect(yi, vi), p54.random_effects(yi, vi)
    assert random[1] > 4 * fixed[1] and random[0] < fixed[0]                                              # the models disagree
    coef, err, residual = p54.meta_regression(yi, vi, bcg.ablat)
    assert coef[1] < 0 and abs(coef[1] / err[1]) > 2 and residual < 0.1 and residual < I2 / 5             # latitude explains it

    smoking = p54.load_passive_smoking()
    assert len(smoking) == 37 and p54.heterogeneity(smoking.yi, smoking.vi)[2] < 0.5
    assert np.exp(p54.random_effects(smoking.yi, smoking.vi)[0]) > 1.1
    assert p54.egger_test(smoking.yi, smoking.vi)[1] < 0.05

    mg = p54.load_magnesium(); small = mg["size"] < 1000
    assert len(mg) == 16 and int(small.sum()) == 14 and mg["size"].max() > 50000
    small_only = np.exp(p54.fixed_effect(mg.yi[small], mg.vi[small])[0])
    all_fixed = np.exp(p54.fixed_effect(mg.yi, mg.vi)[0])
    all_random = np.exp(p54.random_effects(mg.yi, mg.vi)[0])
    biggest = float(np.exp(mg.yi[mg["size"].idxmax()]))
    assert small_only < 0.5 and 0.95 < all_fixed < 1.1 and abs(all_fixed - biggest) < 0.1               # fixed effects follow the mega-trial
    assert all_random < 0.6                                                                              # random effects follow the small ones
    assert p54.egger_test(mg.yi, mg.vi)[1] < 0.001

    centres = p54.by_centre()
    assert 3 <= len(centres) <= 5 and (centres.yi > 0).all()
    s = p54.summarise(centres.yi, centres.vi, "centres")
    assert s.p_Q.iloc[0] > 0.05 and s.I2.iloc[0] > 0.2                                                   # neither established nor excluded
    assert s.random_lo.iloc[0] < s.fixed_lo.iloc[0] and s.random_hi.iloc[0] > s.fixed_hi.iloc[0]


def test_notebook_14_claims_on_real_data():
    """Selection and the clock: site counting follows the genetic code, the estimator recovers a known omega, Zika is under purifying selection, and the clock lands on the published rate."""
    from seqlab.projects import p14
    assert abs(p14.codon_sites("TTT")[0] - 1 / 3) < 1e-12 and abs(p14.codon_sites("CTA")[0] - 4 / 3) < 1e-12
    assert p14.codon_sites("ATG")[0] == 0.0 and p14.codon_sites("TGG")[0] == 0.0          # methionine and tryptophan have one codon each
    assert all(abs(sum(p14.codon_sites(c)) - 3) < 1e-12 for c in list(p14.SENSE)[:20])

    assert p14.codon_differences("TTT", "TTC") == (1.0, 0.0) and p14.codon_differences("TTT", "TTA") == (0.0, 1.0)
    assert p14.codon_differences("AAA", "AAA") == (0.0, 0.0)
    s, n = p14.codon_differences("TTT", "GTA"); assert abs(s + n - 2) < 1e-12 and 0 < s < 1   # two paths disagree, so the counts are fractional

    assert p14.jukes_cantor(0.0) == 0.0 and p14.jukes_cantor(0.1) > 0.1                       # the correction only ever increases distance
    assert p14.jukes_cantor(0.6) > 2 * 0.6 and p14.jukes_cantor(0.8) != p14.jukes_cantor(0.8)  # nan past the ceiling

    for truth in (0.1, 0.3, 1.0):                                                             # the estimator on a known answer
        omega = p14.dn_ds(*p14.simulate(2000, truth, 0.12, 7))[2]
        assert abs(omega - truth) < 0.15 * max(truth, 0.2)

    coding, samples = p14.load_zika()
    assert len(coding) == 20 and all(len(v) == 10269 for v in coding.values())
    assert samples.year.min() < 2014 and samples.year.max() > 2016 and samples.country.nunique() > 8
    assert (samples.year.diff().dropna() >= 0).all()                                          # returned in time order

    whole = p14.pooled_selection()
    assert len(whole) == 1 and 0.02 < whole.omega.iloc[0] < 0.12                              # strong purifying selection
    assert whole.dS.iloc[0] > 10 * whole.dN.iloc[0] and whole.S.iloc[0] < whole.N.iloc[0] / 2
    windows = p14.pooled_selection(40, 300)
    assert len(windows) == 12 and (windows.omega < 1).all() and windows.omega.max() > 4 * windows.omega.min()

    strains = list(coding)
    D = p14.distance_matrix([coding[s] for s in strains])
    assert D.shape == (20, 20) and (np.diag(D) == 0).all() and np.allclose(D, D.T) and D.max() < 0.02
    years = samples.set_index("strain").loc[strains, "year"].to_numpy()
    rate, tmrca, r2 = p14.pairwise_clock(D, years)
    assert 5e-4 < rate < 2e-3 and 2012 < tmrca < 2015                                         # the published rate and ancestor
    assert 0 < r2 < 0.5                                                                       # highly significant but a poor fit

    boot = p14.clock_bootstrap()
    assert len(boot) > 150 and boot.tmrca.quantile(0.975) - boot.tmrca.quantile(0.025) > 2    # a five-year window, not a date
    assert boot.tmrca.median() == boot.tmrca.median() and abs(boot.tmrca.median() - tmrca) < 1
    assert boot.tmrca.min() < 2000                                                            # a ratio estimator with heavy tails
