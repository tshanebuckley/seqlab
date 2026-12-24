"""Independent checks of the reference solutions of projects P01 to P17: against scipy, statsmodels, scikit-learn, pyDESeq2, brute force or a known truth."""
import functools
import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from seqlab import data
from seqlab.projects import p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p12, p13, p14, p15, p16, p17

R = np.random.default_rng(0)


def test_p01():
    k = np.arange(60); mu, a = 9.0, 0.4
    assert np.allclose(p01.nb_logpmf(k, mu, a), stats.nbinom.logpmf(k, 1 / a, 1 / (1 + a * mu)))
    from statsmodels.stats.multitest import multipletests
    p = R.uniform(0, 1, 300) ** 2; assert np.allclose(p01.bh_adjust(p), multipletests(p, method="fdr_bh")[1])
    assert abs(p01.positive_predictive_value(0.01, 0.99, 0.99) - 0.5) < 1e-12


def test_p02_alignment_against_a_different_formulation():
    def score(a, b, m=2, x=-1, g=-2):
        @functools.lru_cache(None)
        def end(i, j):                                               # best local alignment ending exactly at a[i-1], b[j-1], or empty
            if i == 0 or j == 0: return 0
            return max(0, end(i - 1, j - 1) + (m if a[i - 1] == b[j - 1] else x), end(i - 1, j) + g, end(i, j - 1) + g)
        return max(end(i, j) for i in range(len(a) + 1) for j in range(len(b) + 1))
    for _ in range(30):
        a, b = ("".join(R.choice(list("ACGT"), R.integers(1, 25))) for _ in range(2)); assert p02.local_alignment_score(a, b) == score(a, b)
    c = p02.library_size(1e6, 6e5); assert abs(c * (1 - np.exp(-1e6 / c)) - 6e5) < 1
    assert np.allclose(p02.error_probabilities("I5+!"), [1e-4, 1e-2, 1e-1, 1])


def test_p03():
    l = p03.genotype_log_likelihoods(7, 5, 0.01); n = 12
    assert np.allclose(np.exp(l), [stats.binom.pmf(5, n, 0.01), stats.binom.pmf(5, n, 0.5), stats.binom.pmf(5, n, 0.99)])
    assert abs(p03.genotype_posteriors(7, 5, 0.01).sum() - 1) < 1e-12 and p03.genotype_posteriors(7, 5, 0.01).argmax() == 1 and p03.genotype_posteriors(30, 0, 0.01).argmax() == 0
    assert abs(p03.detection_power(100, 0.05, 4) - sum(stats.binom.pmf(k, 100, 0.05) for k in range(4, 101))) < 1e-12
    ref, alt = p03._snvs()[0]; assert 1.5 < p03.ts_tv_ratio(ref, alt) < 3                      # real human variants: about 2
    assert abs(p03.ts_tv_ratio(*p03._snvs()[1]) - 0.5) < 0.15                                     # random changes: about one half


def test_p04_round_trip_and_limits():
    for c, pu, pl in itertools.product((0, 1, 2, 3, 5), (0.2, 0.6, 1.0), (2, 3.1)):
        assert abs(p04.copies_from_log2_ratio(p04.expected_log2_ratio(c, pu, pl), pu, pl) - c) < 1e-9
    assert p04.expected_baf(0, 1, 1.0) == 0 and p04.expected_baf(1, 2, 0.3) == 0.5 and abs(p04.expected_baf(0, 1, 0.5) - 1 / 3) < 1e-12
    S = R.dirichlet(np.ones(96), 3).T; E = np.array([[100, 0], [0, 50], [30, 30.0]]); assert np.allclose(p04.signature_exposures(S @ E, S), E, atol=1e-6)


def test_p05_against_pandas_scipy_and_sklearn():
    G, names = p05.load_genotypes(500)
    assert np.allclose(p05.allele_frequency(G), pd.DataFrame(G).mean(1).to_numpy() / 2)
    assert abs(p05.ld_r2(G[3], G[4]) - pd.Series(G[3]).corr(pd.Series(G[4])) ** 2) < 1e-12
    n = np.array([120, 180, 145]); p = (2 * n[0] + n[1]) / (2 * n.sum()); exp = n.sum() * np.array([p * p, 2 * p * (1 - p), (1 - p) ** 2])
    assert abs(p05.hwe_p_value(*n) - stats.chisquare(n, exp, ddof=1).pvalue) < 1e-12
    from sklearn.decomposition import PCA
    full = G[~np.isnan(G).any(1)]; f = full.mean(1) / 2; full = full[(f > 0) & (f < 1)]; f = full.mean(1) / 2; Z = ((full - 2 * f[:, None]) / np.sqrt(2 * f * (1 - f))[:, None]).T
    ours = p05.genotype_pca(full, 2); theirs = PCA(2).fit_transform(Z - 0)                      # PCA also centres the people, a small difference
    assert abs(np.corrcoef(ours[:, 0], theirs[:, 0])[0, 1]) > 0.999


def test_p06_identities():
    c, l = p06._counts(3)
    assert np.allclose(p06.tpm(c, l).sum(0), 1e6) and np.allclose(p06.cpm(c).sum(0), 1e6)
    f = p06.fpkm(c, l); assert np.allclose(f / f.sum(0) * 1e6, p06.tpm(c, l))                   # TPM is FPKM rescaled
    assert abs(p06.spike_in_slope(np.array([1, 2, 4, 8.0]), 3 * np.array([1, 2, 4, 8.0]) ** 0.9) - 0.9) < 1e-9


def test_p07_size_factors_against_pydeseq2_on_real_counts():
    from pydeseq2.preprocessing import deseq2_norm
    counts = pd.read_csv(data.fetch("airway_counts"), index_col=0); counts = counts[counts.sum(1) > 0]
    assert np.allclose(p07.size_factors(counts.to_numpy(float)), np.asarray(deseq2_norm(counts.T)[1]), rtol=1e-6)


def test_p07_test_and_enrichment():
    counts, group, truth = p07.simulate(5); p = p07.de_p_values(counts, group)
    assert np.median(p[truth]) < 0.01 and 0.3 < np.median(p[~truth]) < 0.7                       # nulls look uniform, true effects do not
    ranked = [f"g{i}" for i in range(50)]; s = {"g0", "g1", "g2"}
    assert abs(p07.enrichment_score(ranked, s) - 1) < 1e-12 and abs(p07.enrichment_score(ranked[::-1], s) + 1) < 1e-12
    x = np.array([[10.0, 20, 30, 40]]); assert abs(p07.moment_dispersion(x)[0] - (x.var(ddof=1) - 25) / 625) < 1e-12


def test_p08_em_reaches_a_likelihood_at_least_as_high_as_the_truth():
    C, truth = p08.simulate_reads(0); est = p08.em_abundances(C, 300); ll = lambda t: np.log(C @ t).sum()
    assert ll(est) >= ll(truth) and np.abs(est - truth).max() < 0.05
    lo, hi = p08.psi_interval(30, 60); assert lo < 0.5 < hi and abs(stats.beta.cdf(hi, 31, 31) - stats.beta.cdf(lo, 31, 31) - 0.95) < 1e-9
    assert p08.psi(20, 10) == 0.5


def test_p09_morans_i_by_double_loop():
    v, W = p09._moran_cases()[2]; z = v - v.mean(); n = len(v)
    slow = n / W.sum() * sum(W[i, j] * z[i] * z[j] for i in range(n) for j in range(n)) / (z ** 2).sum()
    assert abs(p09.morans_i(v, W) - slow) < 1e-10 and p09.morans_i(v, W) > 0.3 and abs(p09.morans_i(*p09._moran_cases()[1])) < 0.2


def test_p10():
    assert abs(p10.enrichment_p(10, 2.0) - (1 - sum(stats.poisson.pmf(k, 2.0) for k in range(10)))) < 1e-12
    seq, pwm = p10._scan_cases()[0]; pos, strand, score = p10.best_motif_hit(seq, pwm); assert seq[pos:pos + 6] == "ACGGTA" and strand == "+"
    seq, pwm = p10._scan_cases()[1]; pos, strand, score = p10.best_motif_hit(seq, pwm); assert seq[pos:pos + 6] == "TACCGT" and strand == "-"


def test_p12_distribution_sums_to_one_and_pooling_is_rejected():
    assert abs(sum(np.exp(p12.beta_binomial_logpmf(k, 25, 0.3, 0.2)) for k in range(26)) - 1) < 1e-9
    mean = sum(k * np.exp(p12.beta_binomial_logpmf(k, 25, 0.3, 0.2)) for k in range(26)); assert abs(mean - 7.5) < 1e-9
    pooled = lambda k1, n1, k2, n2: stats.fisher_exact([[k1.sum(), n1.sum() - k1.sum()], [k2.sum(), n2.sum() - k2.sum()]])[1]
    score, message = p12._dm(pooled); assert score < 1, message                                # the test that ignores replicates must not pass


def test_p13():
    M = p13.simulate_map(0, 40)[0]; s = p13.insulation_score(M, 4); i = 10
    assert abs(s[i] - np.mean([M[a, b] for a in range(i - 3, i + 1) for b in range(i + 1, i + 5)])) < 1e-12 and np.isnan(s[0]) and np.isnan(s[-1])
    oe = p13.observed_over_expected(M); assert np.allclose([np.diagonal(oe, d).mean() for d in range(30)], 1)
    B = p13.ice_balance(M, 80); assert np.allclose(B.sum(1), B.sum(1).mean(), rtol=1e-6)


def test_p14_nussinov_against_exhaustive_search():
    ok = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
    def brute(s, loop):
        @functools.lru_cache(None)
        def best(i, j):                                              # try every partner of the first base
            if j - i <= loop: return 0
            out = best(i + 1, j)
            for k in range(i + loop + 1, j + 1):
                if (s[i], s[k]) in ok: out = max(out, 1 + best(i + 1, k - 1) + best(k + 1, j))
            return out
        return best(0, len(s) - 1)
    for _ in range(40):
        s = "".join(R.choice(list("ACGU"), R.integers(1, 22))); loop = int(R.integers(0, 4)); assert p14.max_base_pairs(s, loop) == brute(s, loop), (s, loop)
    assert list(p14.crosslink_positions(np.array([100]), np.array([140]), np.array(["+"]))) == [99]


def test_p15():
    t = np.array([0, 1, 3, 6.0]); assert abs(p15.half_life(t, 50 * 0.5 ** (t / 2.5)) - 2.5) < 1e-9 and abs(p15.new_fraction(3, 3) - 0.5) < 1e-12
    assert abs(p15.period3_share(np.tile([6.0, 1, 1], 50)) - 1) < 1e-9 and p15.period3_share(R.poisson(8, 300).astype(float)) < 0.05


def test_p16_against_statsmodels():
    import statsmodels.api as sm
    g, y = p16._eqtl_cases()[0]; assert abs(p16.eqtl_p_value(g, y) / sm.OLS(y, sm.add_constant(g)).fit().pvalues[1] - 1) < 1e-8
    assert abs(p16.allelic_imbalance_p(30, 10) - 2 * stats.binom.sf(29, 40, 0.5)) < 1e-12 and p16.permutation_p(5, np.zeros(99)) == 0.01


def test_p17():
    x = R.gamma(2, 10, 400); n = len(x); assert abs(p17.gini(x) - np.abs(x[:, None] - x[None]).sum() / (2 * n * n * x.mean())) < 1e-10
    assert p17.variance_inflation(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])) == 1 and np.isinf(p17.variance_inflation(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])))
    assert abs(p17.fisher_strand(25, 25, 14, 0) + 10 * np.log10(stats.fisher_exact([[25, 25], [14, 0]])[1])) < 1e-12
    rounding = lambda c, f, rng: np.round(np.asarray(c) * f).astype(int); assert p17._thin(rounding)[0] == 0                     # the tempting wrong answer fails
