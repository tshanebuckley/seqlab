"""Check the hand-written algorithms in the notebooks against brute force or an established library."""
import itertools
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from seqlab import io, ui

NB = Path(__file__).resolve().parents[1] / "notebooks"


@lru_cache
def defs(prefix):
    """Run a notebook and return everything it defines."""
    path = next(NB.glob(f"{prefix}_*.py"))
    return runpy.run_path(str(path))["app"].run()[1]


def test_bh_matches_scipy():
    p = np.random.default_rng(0).random(500) ** 2
    assert np.allclose(ui.bh(p), stats.false_discovery_control(p))


def test_revcomp():
    assert io.revcomp("AACGTN") == "NACGTT"


def test_pgen_reader_reproduces_published_allele_frequencies():
    import pandas as pd
    from seqlab import data
    af = pd.read_csv(data.fetch("geuvadis_pvar"), sep="\t", comment="#", header=None, usecols=[7])[7].str.extract(r"AF=([\d.e-]+)")[0].astype(float).to_numpy()
    ix = np.arange(0, len(af), 7); g = io.Pgen(data.fetch("geuvadis_pgen")).read(ix)
    assert (g >= 0).all() and np.abs(g.mean(1) / 2 - af[ix]).max() < 1e-4


def test_smith_waterman_score_by_brute_force():
    sw = defs("02")["smith_waterman"]

    def best(a, b, match=2, mis=-1, gap=-2):
        """Best global score over all pairs of substrings, by plain recursion."""
        @lru_cache(None)
        def g(i, j, k, m):
            if i == k: return gap * (m - j)
            if j == m: return gap * (k - i)
            return max(g(i + 1, j + 1, k, m) + (match if a[i] == b[j] else mis), g(i + 1, j, k, m) + gap, g(i, j + 1, k, m) + gap)
        return max([0] + [g(i, j, k, m) for i in range(len(a)) for k in range(i + 1, len(a) + 1) for j in range(len(b)) for m in range(j + 1, len(b) + 1)])
    rng = np.random.default_rng(1)
    for _ in range(15):
        a, b = ("".join(rng.choice(list("ACGT"), rng.integers(3, 8))) for _ in range(2))
        assert sw(a, b)[0].max() == best(a, b)


def test_viterbi_by_brute_force():
    vit = defs("04")["viterbi"]
    rng = np.random.default_rng(2); means, sd, tau = np.array([-0.5, 0, 0.5]), 0.3, 0.05
    for _ in range(5):
        x = rng.normal(0, 0.5, 7)

        def score(path):
            e = stats.t.logpdf((x - means[list(path)]) / sd, 4).sum()
            return e + sum(np.log(1 - tau) if a == b else np.log(tau / 2) for a, b in zip(path, path[1:]))
        assert score(vit(x, means, sd, tau)) == pytest.approx(max(score(p) for p in itertools.product(range(3), repeat=7)))


def test_nmf_loss_never_rises():
    loss = defs("04")["nmf_loss"]
    assert np.all(np.diff(loss) <= 1e-6 * loss[0])


def test_nb_regression_matches_statsmodels():
    import statsmodels.api as sm
    fit = defs("07")["fit_nb"]; rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(12), np.repeat([0, 1], 6), np.tile([0, 1, 0], 4)]).astype(float); off = rng.normal(0, 0.2, 12)
    y = rng.negative_binomial(5, 5 / (5 + np.exp(4 + X[:, 1] + off))).astype(float)
    b, se, *_ = fit(y, X, off, 0.2)
    ref = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=0.2), offset=off).fit(tol=1e-12)
    assert np.allclose(b, ref.params, atol=1e-5) and np.allclose(se, ref.bse, rtol=1e-3)


def test_isoform_em_increases_likelihood():
    em = defs("08")["em_isoforms"]; M = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1]]); n = np.array([500, 200, 90]); L = np.array([1000, 2000, 1500])
    ll = [(n * np.log((M * t / L).sum(1))).sum() for t in em(M, n, L, 50)[0]]
    assert np.all(np.diff(ll) >= -1e-9)


def test_ice_equalises_row_sums():
    ice = defs("13")["ice"]; rng = np.random.default_rng(4); b = rng.uniform(0.5, 2, 40)
    T = 1 / (1 + np.abs(np.subtract.outer(np.arange(40), np.arange(40)))); W = ice(T * np.outer(b, b), 60)[0]
    assert W.sum(0).std() / W.sum(0).mean() < 1e-4


def test_partition_function_by_enumeration():
    d = defs("14"); pp, PAIR = d["pair_probabilities"], d["PAIR_E"]; init = 1.8; beta = 1 / (0.0019872 * 310.15)

    def structures(seq, i, j):
        if j - i < 4:
            yield (); return
        yield from structures(seq, i, j - 1)
        for k in range(i, j - 3):
            if seq[k] + seq[j] in PAIR:
                for left in structures(seq, i, k - 1):
                    for inner in structures(seq, k + 1, j - 1):
                        yield left + ((k, j),) + inner
    for seq in ("GGGAAACCC", "GCGAAAGCUA", "GGCUUUUGCCAA"):
        Z = 0.0; P = np.zeros((len(seq),) * 2)
        for s in structures(seq, 0, len(seq) - 1):
            pairs = set(s)
            e = sum(PAIR[seq[a] + seq[b]] + (0 if (a + 1, b - 1) in pairs else init) for a, b in pairs); w = np.exp(-e * beta); Z += w
            for a, b in pairs: P[a, b] += w
        got, G = pp(seq)
        assert G == pytest.approx(-np.log(Z) / beta, abs=1e-9)
        assert np.abs(got - P / Z).max() < 0.09        # the notebook samples 400 structures


def test_morans_i_reference_values():
    m = defs("09")["morans_i"]; yy, xx = np.mgrid[:20, :20]
    assert m(((yy + xx) % 2).astype(float)) == pytest.approx(-1) and m(xx.astype(float)) > 0.9


def test_variant_calls_are_accurate():
    d = defs("03"); call = d["usable"] & (d["genotype"] > 0) & (d["qual"] >= 100); truth = d["is_true"]
    assert (call & truth).sum() / truth.sum() > 0.95 and (call & truth).sum() / call.sum() > 0.95


def test_ctcf_motif_is_found():
    d = defs("10"); s = "".join("ACGT"[i] for i in d["pwm"].argmax(1)); both = s + "|" + io.revcomp(s)
    assert "AGGGGGC" in both or "AGGTGGC" in both or "AGATGGC" in both, both


def test_reference_table_is_complete():
    a = ui.analyses(); assert (a.limitations.str.len() > 40).all() and a.notebook.isin([p.name[:2] for p in NB.glob("*.py")]).all()


def test_splicing_test_is_calibrated():
    d = defs("08"); k, n, g, changed = d["simulate_splicing"](3, 40, 0.05, 0.3, events=4000, frac=0.0, seed=7); rho = d["shared_rho"](k, n, g)
    assert abs(rho - 0.05) < 0.015
    assert (d["splicing_test"](k, n, g, rho) < 0.05).mean() < 0.08          # close to the promised 5%
    assert (d["splicing_test"](k, n, g, 1e-4) < 0.05).mean() > 0.15         # ignoring replicate spread is not


def test_dirichlet_multinomial_reduces_to_beta_binomial():
    d = defs("08"); g = np.array([0, 0, 0, 1, 1, 1]); k = np.array([10, 14, 9, 25, 22, 28]); n = np.full(6, 40)
    assert d["cluster_test"](np.column_stack([k, n - k]), g, 0.05) == pytest.approx(d["splicing_test"](k[None], n[None], g, 0.05)[0], rel=0.02)


def test_no_stop_codon_readthrough_after_removing_stacks():
    d = defs("15"); assert d["frame_p"][0] < 0.05 < d["frame_p"][1]


def test_purity_ploidy_solutions_are_tied():
    d = defs("04"); m, psi = d["misfit"], d["PSI"]
    wells = [m[:, (psi > c - 0.4) & (psi < c + 0.4)].min() for c in (2, 3, 4)]
    assert max(wells) - min(wells) < 0.005


@pytest.mark.parametrize("nb, name", [("01", "shrink_map"), ("03", "vaf_map"), ("06", "tpm_map"), ("12", "conv_map"), ("15", "turnover_map"), ("16", "pseq_map")])
def test_formula_maps_compute(nb, name):
    v = defs(nb)[name].value; assert not v["error"] and not v["output_errors"] and v["outputs"]
    if name == "tpm_map": assert v["outputs"]["t1"] + v["outputs"]["t2"] == pytest.approx(1e6)
    if name == "conv_map": assert v["outputs"]["hat"] == pytest.approx(v["values"]["beta"])
