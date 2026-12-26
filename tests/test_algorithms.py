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
    vit = defs("07")["viterbi"]
    rng = np.random.default_rng(2); means, sd, tau = np.array([-0.5, 0, 0.5]), 0.3, 0.05
    for _ in range(5):
        x = rng.normal(0, 0.5, 7)

        def score(path):
            e = stats.t.logpdf((x - means[list(path)]) / sd, 4).sum()
            return e + sum(np.log(1 - tau) if a == b else np.log(tau / 2) for a, b in zip(path, path[1:]))
        assert score(vit(x, means, sd, tau)) == pytest.approx(max(score(p) for p in itertools.product(range(3), repeat=7)))


def test_nmf_loss_never_rises():
    loss = defs("07")["nmf_loss"]
    assert np.all(np.diff(loss) <= 1e-6 * loss[0])


def test_nb_regression_matches_statsmodels():
    import statsmodels.api as sm
    fit = defs("16")["fit_nb"]; rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(12), np.repeat([0, 1], 6), np.tile([0, 1, 0], 4)]).astype(float); off = rng.normal(0, 0.2, 12)
    y = rng.negative_binomial(5, 5 / (5 + np.exp(4 + X[:, 1] + off))).astype(float)
    b, se, *_ = fit(y, X, off, 0.2)
    ref = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=0.2), offset=off).fit(tol=1e-12)
    assert np.allclose(b, ref.params, atol=1e-5) and np.allclose(se, ref.bse, rtol=1e-3)


def test_isoform_em_increases_likelihood():
    em = defs("17")["em_isoforms"]; M = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1]]); n = np.array([500, 200, 90]); L = np.array([1000, 2000, 1500])
    ll = [(n * np.log((M * t / L).sum(1))).sum() for t in em(M, n, L, 50)[0]]
    assert np.all(np.diff(ll) >= -1e-9)


def test_ice_equalises_row_sums():
    ice = defs("25")["ice"]; rng = np.random.default_rng(4); b = rng.uniform(0.5, 2, 40)
    T = 1 / (1 + np.abs(np.subtract.outer(np.arange(40), np.arange(40)))); W = ice(T * np.outer(b, b), 60)[0]
    assert W.sum(0).std() / W.sum(0).mean() < 1e-4


def test_partition_function_by_enumeration():
    d = defs("19"); pp, PAIR = d["pair_probabilities"], d["PAIR_E"]; init = 1.8; beta = 1 / (0.0019872 * 310.15)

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
    m = defs("18")["morans_i"]; yy, xx = np.mgrid[:20, :20]
    assert m(((yy + xx) % 2).astype(float)) == pytest.approx(-1) and m(xx.astype(float)) > 0.9


def test_variant_calls_are_accurate():
    d = defs("06"); call = d["usable"] & (d["genotype"] > 0) & (d["qual"] >= 100); truth = d["is_true"]
    assert (call & truth).sum() / truth.sum() > 0.95 and (call & truth).sum() / call.sum() > 0.95


def test_ctcf_motif_is_found():
    d = defs("22"); s = "".join("ACGT"[i] for i in d["pwm"].argmax(1)); both = s + "|" + io.revcomp(s)
    assert "AGGGGGC" in both or "AGGTGGC" in both or "AGATGGC" in both, both


def test_reference_table_is_complete():
    a = ui.analyses(); assert (a.limitations.str.len() > 40).all() and a.notebook.isin([p.name.split("_")[0] for p in NB.glob("*.py")]).all()


def test_splicing_test_is_calibrated():
    d = defs("17"); k, n, g, changed = d["simulate_splicing"](3, 40, 0.05, 0.3, events=4000, frac=0.0, seed=7); rho = d["shared_rho"](k, n, g)
    assert abs(rho - 0.05) < 0.015
    assert (d["splicing_test"](k, n, g, rho) < 0.05).mean() < 0.08          # close to the promised 5%
    assert (d["splicing_test"](k, n, g, 1e-4) < 0.05).mean() > 0.15         # ignoring replicate spread is not


def test_dirichlet_multinomial_reduces_to_beta_binomial():
    d = defs("17"); g = np.array([0, 0, 0, 1, 1, 1]); k = np.array([10, 14, 9, 25, 22, 28]); n = np.full(6, 40)
    assert d["cluster_test"](np.column_stack([k, n - k]), g, 0.05) == pytest.approx(d["splicing_test"](k[None], n[None], g, 0.05)[0], rel=0.02)


def test_no_stop_codon_readthrough_after_removing_stacks():
    d = defs("20"); assert d["frame_p"][0] < 0.05 < d["frame_p"][1]


def test_purity_ploidy_solutions_are_tied():
    d = defs("07"); m, psi = d["misfit"], d["PSI"]
    wells = [m[:, (psi > c - 0.4) & (psi < c + 0.4)].min() for c in (2, 3, 4)]
    assert max(wells) - min(wells) < 0.005


@pytest.mark.parametrize("nb, name", [("01", "shrink_map"), ("06", "vaf_map"), ("15", "tpm_map"), ("24", "conv_map"), ("20", "turnover_map"), ("42", "pseq_map")])
def test_formula_maps_compute(nb, name):
    v = defs(nb)[name].value; assert not v["error"] and not v["output_errors"] and v["outputs"]
    if name == "tpm_map": assert v["outputs"]["t1"] + v["outputs"]["t2"] == pytest.approx(1e6)
    if name == "conv_map": assert v["outputs"]["hat"] == pytest.approx(v["values"]["beta"])


def test_read_mapper_finds_simulated_pairs(tmp_path):
    import gzip
    from seqlab import align
    rng = np.random.default_rng(0); g = {c: "".join(rng.choice(list("ACGT"), 30_000)) for c in ("a", "b")}
    truth, r1, r2 = [], [], []
    for i in range(300):
        c = rng.choice(["a", "b"]); s = int(rng.integers(0, 29_000)); e = s + int(rng.integers(120, 500)); flip = rng.random() < 0.5
        left, right = g[c][s:s + 50], io.revcomp(g[c][e - 50:e]); truth.append((c, s, e, flip)); r1.append(right if flip else left); r2.append(left if flip else right)
    for name, reads in (("1", r1), ("2", r2)):
        with gzip.open(tmp_path / f"{name}.fq.gz", "wt") as f: f.writelines(f"@{i}\n{s}\n+\n{'I' * 50}\n" for i, s in enumerate(reads))
    ix = align.GenomeIndex(g); p = align.map_pairs(ix, tmp_path / "1.fq.gz", tmp_path / "2.fq.gz")
    got = [(ix.names[c], int(s), int(e), bool(f)) for c, s, e, f in zip(p["chrom"], p["start"], p["end"], p["read1_reverse"])]
    assert got == truth


def test_strand_settings():
    r = defs("14")["strand_res"]; assert r["reverse"][1] > 0.9 > r["unstranded"][1] > r["forward"][1]


def test_strand_scores_behave_as_described():
    f = defs("14")["strand_scores"]; big, small = f([[500, 500], [500, 250]]), f([[5, 5], [5, 0]])
    assert big[0] > 60 and big[1] < 3 and small[0] < 20 and small[1] > 3


def test_batch_model_is_calibrated_and_refuses_confounded_designs():
    f = defs("14")["batch_experiment"]; null = [f(1, 1.0, 0.0, seed=s)[3]["Batch in the model"] for s in range(5)]
    assert abs(np.mean(np.concatenate(null) < 0.05) - 0.05) < 0.01
    assert f(3, 1.0, 1.0)[3]["Batch in the model"] is None


def test_swaps_are_found_and_donor_sex_is_flagged():
    d = defs("14"); m, s = d["margin"], d["is_swapped"]; assert (m[s] >= 8).mean() > 0.8 and (m[~s] >= 8).mean() < 0.05
    assert set(d["air_sex"].query("XIST > 10").donor) == {"N061011"}


def test_contamination_estimate():
    f = defs("14")["contamination_fit"]; rng = np.random.default_rng(0); q = rng.uniform(0.05, 0.95, 2000); n = np.full(2000, 30)
    for a in (0.0, 0.05): g, ll = f(rng.binomial(n, a * rng.binomial(2, q) / 2 + (1 - a) * 0.002), n, q); assert abs(g[ll.argmax()] - a) < 0.006


def test_idr_separates_signal_from_noise():
    rng = np.random.default_rng(0); t = np.r_[rng.normal(4, 1, 400), np.zeros(800)]; a, b = t + rng.normal(0, 0.5, 1200), t + rng.normal(0, 0.5, 1200)
    p = defs("22")["fit_idr"](a, b)[0]; o = np.argsort(p); idr = np.cumsum(p[o]) / np.arange(1, 1201); passed = o[idr <= 0.05]
    assert (passed < 400).sum() > 360 and (passed >= 400).mean() < 0.08
    p = np.sort(defs("22")["fit_idr"](rng.random(1000), rng.random(1000))[0]); assert p[0] > 0.05                    # nothing passes when there is no signal


def test_stress_genes_open():
    a = defs("23")["acc"].drop_duplicates("name").set_index("name"); assert (a.loc[["HSP12", "TPS2", "PGM2", "GLC3"], "log2 change"] > 1).all()


# ---------------------------------------------------------------- the textbook track
def test_every_problem_solves_its_own_random_datasets():
    """Each reference solution must satisfy its own checker, on small and larger inputs."""
    import random

    from seqlab.algo import PROBLEMS, core
    assert len(PROBLEMS) == 124
    for pid, p in PROBLEMS.items():
        for seed in (1, 2):
            for size in (1, 3):
                args = p.read(p.make(random.Random(seed * 7 + size), size))
                answer = p.solve(*core.fresh(args))
                assert p.correct(args, answer, answer), (pid, seed, size)
                assert isinstance(p.text(answer, args), str)


def test_known_answers_from_the_book():
    from seqlab.algo import PROBLEMS
    from seqlab.algo import ch01, ch03, ch04, ch05, ch07, ch09, ch10, ch11
    assert ch01.frequent_words("ACGTTGCATGTCGCATGATGCATGAGAGCT", 4) == ["CATG", "GCAT"]
    assert ch01.minimum_skew("TAAAGACTGCCGAGAGGCCAACACGAGTGCTAGAACGAGGGGCGTAAACGCGGGTCCGAT") == [11, 24]
    assert ch03.spell_path(["ACCGA", "CCGAA", "CGAAG", "GAAGC", "AAGCT"]) == "ACCGAAGCT"
    assert ch04.translate("AUGGCCAUGGCGCCCAGAACUGAGAUCAAUAGUACCCGUAUUAACGGGUGA") == "MAMAPRTEINSTRING"
    assert ch04.cyclic_spectrum("LEQN") == [0, 113, 114, 128, 129, 227, 242, 242, 257, 355, 356, 370, 371, 484]
    assert ch04.count_peptides(1024) == 14712706211
    assert ch04.cyclic_score("NQEL", [0, 99, 113, 114, 128, 227, 257, 299, 355, 356, 370, 371, 484]) == 11
    assert ch05.min_coins(40, [50, 25, 20, 10, 5, 1]) == 2
    assert ch05.edit_distance("PLEASANTLY", "MEANLY") == 5
    assert ch09.bwt("panamabananas$") == "smnpbnnaaaaa$a"
    assert ch09.inverse_bwt("TTCCTAACG$A") == "TACATCACGT$"
    assert ch10.viterbi("xyxzzxyxyy", list("xyz"), list("AB"), {"A": {"A": 0.641, "B": 0.359}, "B": {"A": 0.729, "B": 0.271}},
                        {"A": {"x": 0.117, "y": 0.691, "z": 0.192}, "B": {"x": 0.097, "y": 0.42, "z": 0.483}}) == "AAABBAAAAA"
    assert PROBLEMS["BA11B"].correct(([57, 71, 154, 185, 301, 332, 415, 429, 486],), "GPFNA", "")
    _tree = {0: {4: 11}, 1: {4: 2}, 2: {5: 6}, 3: {5: 7}, 4: {0: 11, 1: 2, 5: 4}, 5: {4: 4, 3: 7, 2: 6}}
    assert ch07.leaf_distances(4, _tree) == [[0, 13, 21, 22], [13, 0, 12, 13], [21, 12, 0, 13], [22, 13, 13, 0]]
    assert ch07.small_parsimony(4, [(4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5)], ["CAAATCCC", "ATTGCGAC", "CTGCGCTG", "ATGGACGA"])[0] == 16


def test_the_bench_runs_a_solution_and_catches_its_mistakes(tmp_path, monkeypatch):
    from seqlab.algo import run
    monkeypatch.setattr(run, "SOLUTIONS", tmp_path)
    run.save("BA1A", "def count_pattern(text, pattern):\n    return text.count(pattern)\n")          # misses overlaps
    bad = run.check("BA1A"); assert not bad["ok"] and bad["passed"] < 10 and "BA1A" not in run.solved()
    run.save("BA1A", "def count_pattern(text, pattern):\n    return sum(text.startswith(pattern, i) for i in range(len(text)))\n")
    assert run.check("BA1A")["ok"] and "BA1A" in run.solved()
    run.save("BA1C", "def reverse_complement(text)\n    pass")
    assert "SyntaxError" in run.check("BA1C")["error"]
    run.save("BA1G", "def hamming(a, b):\n    while True:\n        pass\n")
    assert "Stopped after" in run.check("BA1G", timeout=5)["error"]
    f = tmp_path / "d.txt"; f.write_text("GCGCG\nGCG\n")
    assert run.launch("solve", "BA1A", f)["answer"] == "2"
    run.save("BA5B", "def manhattan(n, m, down, right):\n    return 0\n")
    assert "does not look like" in run.launch("solve", "BA5B", f)["error"]                        # the wrong dataset for the problem


def test_reference_matrices_and_dataset_registration():
    import pandas as pd

    from seqlab import data
    from seqlab.algo.ch05 import BLOSUM62, PAM250
    assert BLOSUM62["W", "W"] == 11 and BLOSUM62["A", "R"] == -1 and PAM250["C", "C"] == 12 and PAM250["W", "W"] == 17
    assert all(BLOSUM62[a, b] == BLOSUM62[b, a] for a, b in BLOSUM62)
    reg = data.registry()
    for name in ("hinf_genome", "bfragilis_genome", "zika_genomes", "zika_meta"): assert name in reg.index
