"""Projects P24 to P31: reference solutions against other libraries, simulation or brute force, and the numbers quoted in notebooks 20 and 24 to 31."""
import numpy as np
import pandas as pd
from scipy import stats

from seqlab import ui
from seqlab.projects import p20, p24, p25, p26, p27, p28, p29, p30, p31, p32


def test_p24_against_statsmodels_and_simulation():
    from statsmodels.stats.power import TTestIndPower
    for n, d in ((3, 1.0), (10, 1.0), (20, 0.5)): assert abs(p24.power_two_sample(n, d, 1) - TTestIndPower().power(d, n, 0.05)) < 1e-9
    assert p24.samples_needed(1, 1) == int(np.ceil(TTestIndPower().solve_power(1, power=0.8, alpha=0.05))) and round(p24.power_two_sample(3, 1, 1), 2) == 0.16      # notebook 24: about one in six
    r = np.random.default_rng(0); mu, a, n, l = 100, 0.1, 3, 1.0; se = np.sqrt(2 / n * (1 / mu + a))
    hit = np.mean([abs(np.log(r.negative_binomial(1 / a, 1 / (1 + a * mu * 2), n).mean() + 0.5) - np.log(r.negative_binomial(1 / a, 1 / (1 + a * mu), n).mean() + 0.5)) / se > 1.96 for _ in range(3000)])
    assert abs(hit - p24.rnaseq_power(mu, a, n, l)) < 0.04
    b = p24.randomised_blocks(np.repeat(["a", "b"], 6), 3, np.random.default_rng(1)); assert all(((np.repeat(["a", "b"], 6) == c) & (b == k)).sum() == 2 for c in "ab" for k in range(3))


def test_p25_against_scipy_and_its_own_logic():
    X, y = p25._small(0); b, se = p25.marginal_effects(X, y); fit = stats.linregress(X[:, 3], y)
    assert abs(b[3] - fit.slope) < 1e-10 and abs(se[3] - fit.stderr) < 1e-10
    pip = p25.posterior_probabilities(p25.log_bayes_factor(b, se)); assert abs(pip.sum() - 1) < 1e-12 and pip[p25.credible_set(pip)].sum() >= 0.95 and pip[p25.credible_set(pip)[:-1]].sum() < 0.95
    one = np.array([0.0, 0, 15, 0, 0]); assert p25.coloc_posteriors(one, one)[4] > 0.95 and p25.coloc_posteriors(one, np.array([15.0, 0, 0, 0, 0]))[3] > 0.95 and p25.coloc_posteriors(one, np.zeros(5))[1] > 0.85
    assert abs(p25.coloc_posteriors(np.array([3.0, 9, 8]), np.array([2.0, 7, 9])).sum() - 1) < 1e-12
    assert [p25.symbol(g) for g in p25.GENES] == ["RAB31", "SERPINB8", "ELP2", "POLI", "HDHD2"]                          # the gene names shown in notebook 25


def test_p25_real_region_and_calibration():
    X, y, pos, ids, tss = p25.load_region(p25.GENES[1]); y = y - y.mean(); b, se = p25.marginal_effects(X, y); z = b / se
    assert X.shape == (445, 2564) and round(float(np.abs(z).max()), 1) == 21.4 and len(p25.credible_set(p25.posterior_probabilities(p25.log_bayes_factor(b, se)))) == 3
    score, message = p25._coverage(p25.credible_set); assert score == 1, message


def test_p26_real_variants():
    genes, svs = p26.load_cluster(); g = list(zip(genes.name, genes.start, genes.end)); globins = {"HBB", "HBD", "HBG1", "HBG2", "HBE1"}
    assert len(svs) == 42 and svs["size"].min() == 75 and 18e6 < svs["size"].max() < 19e6
    none = svs[[not (set(p26.genes_hit(s, e, g)) & globins) for s, e in zip(svs.start, svs.end)]]
    assert len(none) == 2 and set(none["size"]) == {126, 4860} and none["class"].eq("Pathogenic").all() and none.condition.str.contains("Thalassemia").all()   # notebook 26
    name, exons = p26.load_gene(); assert name == "IL17RA" and len(exons) == 13 and p26.exon_deletion_effect(exons, 4, 5) == ("in frame" if (113 + 127) % 3 == 0 else "frameshift")


def test_p27_graph_against_sklearn_and_stages():
    from sklearn.neighbors import kneighbors_graph
    X = p27._points(0); G = p27.knn_graph(X, 5); K = kneighbors_graph(X, 5, mode="distance").toarray(); assert np.allclose(G, np.maximum(K, K.T))
    from scipy.stats import spearmanr
    counts, genes, stage, fine, s_score = p27.load_pancreas(); E = p27.embedding(counts); root = p27.default_root(E, stage); pt = p27.pseudotime(E, root)
    assert round(spearmanr(pt, [p27.STAGES.index(s) for s in stage]).statistic, 2) == 0.85
    assert np.median(pt[fine == "Alpha"]) < np.median(pt[stage == "Pre-endocrine"]) < np.median(pt[fine == "Delta"])       # notebook 27: fates cannot be ranked on one axis
    assert spearmanr(pt[stage == "Ductal"], s_score[stage == "Ductal"]).statistic < -0.5                                  # and the cell cycle is in the axis


def test_p28_real_reads():
    import collections
    tx = p28.chains(p28.load_transcripts()); starts = {a for c in tx.values() for a, _ in c}; ends = {b for c in tx.values() for _, b in c}; novel = collections.Counter()
    for name in p28.LIBRARIES.values():
        for r in p28.load_reads(name):
            assert p28.introns_from_cigar(r.pos, list(r.cigar)) == list(r.junctions())                                  # our CIGAR walk agrees with the reader's
            novel.update(i for i in r.junctions() if not (i[0] in starts and i[1] in ends))
    length = np.array([b - a for a, b in novel]); support = np.array(list(novel.values()))
    assert len(novel) == 525 and round((length < 70).mean(), 2) == 0.04 and round((support == 1).mean(), 2) == 0.86 and (support >= 3).sum() == 46   # notebook 28
    assert p28.n50([10, 8, 6, 4, 2]) == 8


def test_p29():
    for pep, a, b in (("LVNESTEFAK", 4, 5), ("AASAATAAK", 2, 5), ("SAAAAAAAAS", 0, 9)):
        fa, fb = p29.fragments(pep, a), p29.fragments(pep, b); assert sorted(k for k in fa if abs(fa[k] - fb[k]) > 1e-6) == sorted(p29.site_determining_ions(pep, a, b))
    mz, inten, pre = p29.load_purity_scans(); pur = [round(p29.precursor_purity(mz, inten, m, z, 1.0), 2) for m, z in pre]; assert pur == [1.0, 0.52, 0.65, 0.53, 0.96]     # notebook 29: from complete to about half
    assert abs(p29.compressed_ratio(4, 0.7) - 3.1) < 1e-9 and p29.modified_forms("AAAA", "STY", 3) == 1


def test_p30_real_run():
    scans, rt = p30.load_run(); found = p30.find_features(scans, rt); truth = p30.openms_features()
    assert len(truth) == 74 and len(found) == 1761 and round(p30.recall(found, truth), 2) == 0.88                          # notebook 30
    r = np.random.default_rng(0); a = np.sort(r.uniform(100, 900, 300)); b = 1.02 * a - 7 + r.normal(0, 1, 300); bad = r.random(300) < 0.45; b[bad] = r.uniform(100, 900, bad.sum())
    s, i = p30.fit_alignment(a, b); assert abs(s - 1.02) < 0.005 and np.abs(s * a + i - (1.02 * a - 7)).max() < 2          # holds with 45% wrong matches


def test_p31():
    order = p31.run_order(p31.VARIANTS); assert all(order.index(d) < order.index(k) for k, v in p31.VARIANTS.items() for d in v if d in p31.VARIANTS)
    assert p31.stale(p31.RNASEQ, {"reads"}) == {"trimmed", "quant", "summary"}                                              # what the real Snakemake run redid, too
    import hashlib, tempfile, os
    f = tempfile.NamedTemporaryFile(delete=False); f.write(b"abc" * 100000); f.close(); assert p31.file_checksum(f.name) == hashlib.sha256(b"abc" * 100000).hexdigest(); os.unlink(f.name)


def test_notebook_20_cell_calling():
    drops, kind, soup, cell_type = p20.simulate_droplets(0); total = drops.sum(1); cut = p20.split_threshold(total); below = total <= cut
    assert (total[kind == "cell"] > cut).all() and (total[kind == "empty"] > cut).mean() < 0.01 and (total[kind == "small cell"] > cut).mean() < 0.15
    p = p20.ambient_test(drops[below], soup); k = kind[below]; assert 0.03 < (p[k == "empty"] < 0.05).mean() < 0.07                   # calibrated on pure soup
    q = ui.bh(p) < 0.01; t = cell_type[below]; assert q[k == "empty"].sum() == 0 and q[(k == "small cell") & (t == "CD14+ Monocytes")].mean() > 0.3 > 0.1 > q[(k == "small cell") & (t == "CD4 T cells")].mean()


def test_notebook_24_airway_numbers():
    from seqlab import data
    from seqlab.projects import p07
    c = pd.read_csv(data.fetch("airway_counts"), index_col=0); m = pd.read_csv(data.fetch("airway_meta")).set_index("id").loc[c.columns]; x = c[(c > 0).all(1)].to_numpy(float); x = x / p07.size_factors(x)
    tr = (m.dex == "treated").to_numpy(); ex = x.mean(1) > 50; assert round(float(np.median(((p07.moment_dispersion(x[:, tr]) + p07.moment_dispersion(x[:, ~tr])) / 2)[ex])), 3) == 0.014
    l = np.log2(x[ex] / x[ex].sum(0) * 1e6 + 1); d = m.celltype.to_numpy(); ic = [np.flatnonzero((d == k) & ~tr)[0] for k in np.unique(d)]; it = [np.flatnonzero((d == k) & tr)[0] for k in np.unique(d)]
    paired = (ui.bh(stats.ttest_rel(l[:, it], l[:, ic], axis=1).pvalue) < 0.05).sum(); unpaired = (ui.bh(stats.ttest_ind(l[:, it], l[:, ic], axis=1).pvalue) < 0.05).sum()
    assert 1.2 < paired / unpaired < 1.45                                                                                # "about a third more genes"


def test_diffusion_pseudotime_orders_a_noisy_line_and_is_zero_at_the_root():
    rng = np.random.default_rng(0); t = np.sort(rng.uniform(0, 10, 400))
    E = np.c_[t, np.sin(t / 3)] + rng.normal(0, 0.05, (400, 2))
    d = p27.diffusion_pseudotime(E, 0, k=10, components=5)
    from scipy.stats import spearmanr
    assert d[0] == 0 and spearmanr(d, t).statistic > 0.98


def test_breakpoint_evidence_formulas_match_a_simulation():
    """Notebook 26: expected odd pairs f·c(μ−2L)/2L and split reads f·c(L−2m)/L at one breakpoint."""
    rng = np.random.default_rng(0); G, c, mu, L, m = 2_000_000, 30, 350, 150, 20; n = int(c * G / (2 * L)); bp = rng.integers(10_000, G - 10_000, 300)
    start = np.sort(rng.integers(0, G - mu, n)); lo = np.searchsorted(start, bp - mu, "right"); pairs = split = 0
    for b, a in zip(bp, lo):
        s = start[a:np.searchsorted(start, b, "right")]
        pairs += ((s + L <= b) & (b <= s + mu - L)).sum()
        split += sum((((r + m <= b) & (b <= r + L - m)).sum() for r in (s, s + mu - L)))
    assert abs(pairs / len(bp) - c * (mu - 2 * L) / (2 * L)) < 0.4 and abs(split / len(bp) - c * (L - 2 * m) / L) < 1.2


def test_real_gene_pairs_colocalise_as_the_notebook_says():
    """Notebook 25, section 6: three shared pairs, two distinct, one undecided, and one that breaks the single-variant assumption."""
    got = {}
    for name, (a, b) in p25.REAL_PAIRS.items():
        X, ya, yb, pos, ids = p25.load_pair(a, b); ba, sa = p25.marginal_effects(X, ya); bb, sb = p25.marginal_effects(X, yb)
        post = p25.coloc_posteriors(p25.log_bayes_factor(ba, sa), p25.log_bayes_factor(bb, sb)); la, lb = np.abs(ba / sa).argmax(), np.abs(bb / sb).argmax()
        got[name] = (post[3], post[4], np.corrcoef(X[:, la], X[:, lb])[0, 1] ** 2, abs((ba / sa)[lb]), abs((ba / sa)[la]))
    assert all(got[n][1] > 0.95 for n in ("PPP4R1 and RAB31", "SEH1L and CEP192", "DSC3 and DSC2")) and all(got[n][0] > 0.95 for n in ("TUBB6 and SLMO1", "ROCK1P1 and USP14"))
    assert 0.3 < got["USP14 and THOC1"][1] < 0.7 and 0.3 < got["ROCK1P1 and USP14"][2] < 0.7
    assert got["SS18 and TAF4B"][1] > 0.9 and got["SS18 and TAF4B"][2] < 0.1
    assert 7.5 < got["SS18 and TAF4B"][3] < got["SS18 and TAF4B"][4] < 9                       # SS18 is almost as strong at TAF4B's lead as at its own


def test_notebook_32_claims_on_real_data():
    """Two signals per gene with one in common; SS18's own signal does not move TAF4B; scores lose accuracy out of sample and in the Yoruba."""
    X, ys, pos, ids = p32.standardised(p32.SS18); yt = p25.load_pair(p32.SS18, p32.TAF4B)[2]; yt = (yt - yt.mean()) / yt.std()
    ss, st = p32.credible_sets(p32.susie(X, ys), X), p32.credible_sets(p32.susie(X, yt), X)
    assert len(ss) == 2 and len(st) == 2 and sorted(len(set(a) & set(b)) for a in ss for b in st)[-2:] == [0, 12]
    assert len(p32.credible_sets(p32.susie(X, ys, 1), X)) == 0 and len(p32.credible_sets(p32.susie(X, ys, 8), X)) == 2      # one effect: an impure mix of both signals
    own = next(s for s in ss if not any(set(s) & set(t) for t in st)); j = int(own[np.abs(X[:, own].T @ ys).argmax()])
    bs, ses = (float(v[0]) for v in p25.marginal_effects(X[:, [j]], ys)); bt, set_ = (float(v[0]) for v in p25.marginal_effects(X[:, [j]], yt))
    est, err = p32.wald_ratio(bs, ses, bt, set_); assert abs(bs / ses) > 8 and abs(est) < err < 0.2
    ids_, yor = p32.people(); assert yor.sum() == 87 and len(ids_) == 445
    eur = np.random.default_rng(0).permutation(np.flatnonzero(~yor)); train, test = eur[:240], eur[240:]; lower = 0
    for g in p25.GENES:
        Xg, yg, _, _ = p32.standardised(g); b, se = p25.marginal_effects(Xg[train] - Xg[train].mean(0), yg[train] - yg[train].mean()); k = p32.clump(b / se, Xg[train], 0.1, 5.0); s = Xg[:, k] @ b[k]
        r2 = lambda who: np.corrcoef(s[who], yg[who])[0, 1] ** 2; lower += r2(np.flatnonzero(yor)) < r2(test)
        w = p32.ridge_weights(Xg[train], yg[train], 10.0); fit = Xg @ w
        assert np.corrcoef(fit[train], yg[train])[0, 1] ** 2 > 0.95 and np.corrcoef(fit[test], yg[test])[0, 1] ** 2 < 0.6          # more variants than people: a perfect fit that does not carry over
    assert lower >= 4


def test_susie_against_exhaustive_search_on_a_small_region():
    """With few variants every pair can be tried: the pair with the highest likelihood should lie in SuSiE's two sets."""
    import itertools
    r = np.random.default_rng(1); X = p32.standardised(p32.SS18)[0][:, ::60]; hits = 0
    for seed in range(8):
        causal = r.choice(X.shape[1], 2, replace=False); y = X[:, causal] @ np.array([0.6, -0.6]) + r.normal(0, 1, len(X)); y = (y - y.mean()) / y.std()
        best = min(itertools.combinations(range(X.shape[1]), 2), key=lambda p: np.linalg.lstsq(X[:, p], y, rcond=None)[1][0] if np.linalg.matrix_rank(X[:, p]) == 2 else np.inf)
        sets = p32.credible_sets(p32.susie(X, y), X); hits += all(any(b in s for s in sets) for b in best)
    assert hits >= 7
