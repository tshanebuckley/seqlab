"""P32: immune repertoires: clonality, sampling depth, sharing between people, and receptors that see the same target."""
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .. import data
from .core import cases, project

P = project("P32", "Reading an immune repertoire",
            "T-cell receptor sequences from twelve people, and receptors of known target from 78 mice. Measure how uneven a repertoire is, correct richness for sequencing depth, "
            "compare two repertoires, and write the sequence distance behind predicting what a receptor recognises.", "32_immune_repertoires")


def load_repertoires():
    """Twelve T-cell receptor beta repertoires. Returns (repertoires, meta): a dict from sample name to a table with one row per clonotype
    (`clones` reads, `cdr3_aa`, `cdr3_nt`, `v`, `j`, `insertions`: nucleotides added at the two junctions, NaN where unknown), and one row per sample with `status` (MS or C), `lane`, `age`, `sex`."""
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); d = rdata.read_rda(str(data.fetch("tcr_repertoires")))["immdata"]
    reps = {}
    for name, x in d["data"].items():
        known = (x["VD.ins"] >= 0) & (x["DJ.ins"] >= 0)
        reps[str(name)] = pd.DataFrame(dict(clones=x["Clones"].astype(int).to_numpy(), cdr3_aa=x["CDR3.aa"].astype(str).to_numpy(), cdr3_nt=x["CDR3.nt"].astype(str).to_numpy(), v=x["V.name"].astype(str).to_numpy(),
                                            j=x["J.name"].astype(str).to_numpy(), insertions=np.where(known, x["VD.ins"] + x["DJ.ins"], np.nan)))
    m = d["meta"]; meta = pd.DataFrame(dict(status=m["Status"].astype(str).to_numpy(), lane=m["Lane"].astype(str).to_numpy(), age=m["Age"].to_numpy(), sex=m["Sex"].astype(str).to_numpy()), index=m["Sample"].astype(str).to_numpy())
    return reps, meta


def load_epitopes():
    """Paired receptors of known target (Dash et al. 2017): one row per T cell clone with `subject` (mouse), `epitope`, `count`, `v_a`, `cdr3_a`, `v_b`, `cdr3_b`."""
    t = pd.read_csv(data.fetch("tcr_epitopes")).dropna(subset=["cdr3_a_aa", "cdr3_b_aa"]).reset_index(drop=True)
    return t.rename(columns=dict(v_a_gene="v_a", v_b_gene="v_b", cdr3_a_aa="cdr3_a", cdr3_b_aa="cdr3_b"))[["subject", "epitope", "count", "v_a", "cdr3_a", "v_b", "cdr3_b"]]


def edit_distances(seqs):
    """All pairwise edit distances between the strings in `seqs` (a square integer matrix), computed for the distinct strings with numpy and expanded."""
    seqs = np.asarray(seqs, dtype=str); uniq, inverse = np.unique(seqs, return_inverse=True); n = len(uniq); width = max(map(len, uniq))
    codes = np.zeros((n, width), np.int16); length = np.array([len(s) for s in uniq])
    for i, s in enumerate(uniq): codes[i, :len(s)] = np.frombuffer(s.encode(), np.uint8)
    steps = np.arange(width + 1); M = np.zeros((n, n), np.int16)
    for i, s in enumerate(uniq):
        prev = np.broadcast_to(steps, (n, width + 1)).copy()
        for k, ch in enumerate(np.frombuffer(s.encode(), np.uint8), 1):
            cur = np.empty_like(prev); cur[:, 0] = k; cur[:, 1:] = np.minimum(prev[:, 1:] + 1, prev[:, :-1] + (codes != ch))
            prev = np.minimum.accumulate(cur - steps, axis=1) + steps
        M[i] = prev[np.arange(n), length]
    return M[np.ix_(inverse, inverse)].astype(int)


def _counts(seed, n=400, shape=0.4):
    r = np.random.default_rng(seed); return np.maximum(1, np.round(r.pareto(shape + 1, n) * 3)).astype(int)


def _real_counts(i): return list(load_repertoires()[0].values())[i].clones.to_numpy()


@P.task(3, "The Hill number of order `q` for a vector of clone sizes: with p the sizes divided by their sum, (Σ p^q)^(1/(1−q)). At q = 1 the formula has no value; return its limit, exp(−Σ p·ln p). "
           "q = 0 gives the number of clones, q = 2 the inverse of the chance that two reads drawn at random come from the same clone.",
        "Drop clones of size 0 first. Test `q == 1` and branch.",
        cases(lambda c, q: hill(c, q), lambda: [(_counts(0), 0), (_counts(0), 1), (_counts(0), 2), (np.array([5, 5, 5, 5]), 1), (np.array([97, 1, 1, 1, 0]), 2), (_real_counts(6), 1), (_real_counts(3), 0.5)], label=lambda a: f"{len(a[0])} clones, q = {a[1]}"))
def hill(counts, q):
    p = np.asarray(counts, float); p = p[p > 0] / p.sum()
    return float(np.exp(-(p * np.log(p)).sum())) if q == 1 else float((p ** q).sum() ** (1 / (1 - q)))


@P.task(4, "Rarefaction without simulation. A repertoire has clones of the sizes in `counts` (N reads in total). Return the expected number of distinct clones among `depth` reads drawn without replacement: "
           "Σ over clones of 1 − C(N − c, depth) / C(N, depth), the chance that a clone of size c is seen at least once.",
        "Binomial coefficients overflow: work with logs. ln C(n, k) = gammaln(n+1) − gammaln(k+1) − gammaln(n−k+1). When N − c < depth the clone is certain to be seen.",
        cases(lambda c, d: expected_richness(c, d), lambda: [(_counts(1), 50), (_counts(1), int(_counts(1).sum())), (np.array([3, 1]), 1), (np.array([3, 1]), 2), (_real_counts(0), 1000), (_real_counts(6), 4000)], label=lambda a: f"{int(np.sum(a[0])):,} reads, depth {a[1]:,}"))
def expected_richness(counts, depth):
    c = np.asarray(counts, float); c = c[c > 0]; N = c.sum()
    def log_choose(n, k): return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    missed = np.where(N - c >= depth, np.exp(log_choose(np.maximum(N - c, depth), depth) - log_choose(N, depth)), 0.0)
    return float((1 - missed).sum())


def _aligned(seed):
    r = np.random.default_rng(seed); a = _counts(seed, 60); b = np.where(r.random(60) < 0.5, _counts(seed + 9, 60), 0); return a * (r.random(60) < 0.7), b


@P.task(3, "The Morisita-Horn overlap of two repertoires. `a` and `b` are the read counts of the same list of clonotypes in two samples (0 where absent). With A and B the two totals, return 2·Σ aᵢbᵢ / ((Σaᵢ²/A² + Σbᵢ²/B²)·A·B). "
           "It is 1 for identical proportions and 0 with nothing shared, and it is dominated by the large clones.",
        "One line once A and B are computed. Check: a against itself gives 1.",
        cases(lambda a, b: morisita_horn(a, b), lambda: [_aligned(0), _aligned(1), (np.array([4, 0, 6]), np.array([40, 0, 60])), (np.array([1, 0]), np.array([0, 1])), (np.array([90, 5, 5]), np.array([5, 5, 90]))], label=lambda a: f"{len(a[0])} clonotypes"))
def morisita_horn(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); A, B = a.sum(), b.sum()
    return float(2 * (a * b).sum() / (((a ** 2).sum() / A ** 2 + (b ** 2).sum() / B ** 2) * A * B))


@P.task(5, "The edit distance between two strings: the smallest number of substitutions, insertions and deletions that turns `a` into `b`. Notebook A05 built the table for alignment; this is the same table with cost 1 for every change.",
        "Keep one row of the table. The entry for (i, j) is the minimum of: the entry above + 1, the entry to the left + 1, the entry diagonally above + (0 if the letters agree, else 1).",
        cases(lambda a, b: edit_distance(a, b), [("CASSLGQAYEQYF", "CASSLGQAYEQYF"), ("CASSLGQAYEQYF", "CASSLGGAYEQYF"), ("CASSDFDWGGDAETLYF", "CASSPDRGEVFF"), ("", "CASS"), ("CAVSLDSNYQLIW", "CALGDRATGGNNKLTF"), ("ABC", "CAB")], label=lambda a: f"{a[0] or '(empty)'} → {a[1]}"))
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1): new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def _nn_cases():
    r = np.random.default_rng(5); out = []
    for n, g in ((12, 3), (40, 6), (30, 30)):
        X = r.integers(0, 6, (n, 4)); D = np.abs(X[:, None] - X[None]).sum(2); out.append((D, r.integers(0, g, n) if g < n else np.arange(n)))
    return out


@P.task(4, "Honest nearest neighbours. `D` is a square matrix of distances between receptors and `groups` says which animal each receptor came from. For every receptor return the index of its nearest receptor "
           "**from a different animal** (the lowest index among ties). Predicting a receptor's target from its nearest neighbour is only a fair test when that neighbour comes from another animal.",
        "Copy D as floats, set the entries where the two groups are equal to infinity (this also removes the diagonal), and take argmin along each row.",
        cases(lambda D, g: nearest_outside(D, g), _nn_cases, label=lambda a: f"{len(a[0])} receptors, {len(set(a[1].tolist()))} animals"))
def nearest_outside(D, groups):
    D = np.asarray(D, float).copy(); groups = np.asarray(groups); D[groups[:, None] == groups[None, :]] = np.inf
    return D.argmin(1)
