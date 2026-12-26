"""P41: the gut microbiome: compositions, diversity, and many samples from few people."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, project, threshold

P = project("P41", "A microbiome study, done carefully",
            "Stool samples from people with and without inflammatory bowel disease, about twelve per person. Compute diversity within a sample and distance between samples, lay the samples out by "
            "principal coordinates, transform compositions so that they can be compared, and test a difference between groups in a way that respects who the samples came from.", "41_microbiome")


def load_hmp2():
    """The HMP2 gut microbiome table. Returns (abundance, meta): relative abundances (samples × 87 species; a row sums to at most 1, the rest is unclassified)
    and one row per sample with `subject`, `diagnosis` (CD, UC or nonIBD), `antibiotics`, `age`, `site` and `collection` (visit number)."""
    t = pd.read_csv(data.fetch("hmp2_taxonomy"), sep="\t", index_col=0); m = pd.read_csv(data.fetch("hmp2_metadata"), sep="\t", index_col=0)
    m = m.loc[t.index]
    return t, m[["subject", "diagnosis", "antibiotics", "age", "site", "collection"]]


def _compositions(seed, n=12, d=9, zeros=0.3):
    r = np.random.default_rng(seed); x = r.gamma(0.5, 1, (n, d)); x[r.random((n, d)) < zeros] = 0; x[:, 0] += 0.1; return x / x.sum(1, keepdims=True)


def _real(n=60, step=25): return load_hmp2()[0].to_numpy()[::step][:n]


@P.task(3, "`P` holds one sample per row and one species per column (abundances; a row need not sum to 1). Return the Shannon diversity of every sample: −Σ p·ln p over the species that are present, with p the row divided by its sum.",
        "Renormalise each row, and treat 0·ln 0 as 0 (np.where, or mask the zeros).", cases(lambda P_: shannon(P_), lambda: [(_compositions(0),), (np.array([[1.0, 0, 0], [1, 1, 1], [2, 2, 0]]),), (_real(),)], label=lambda a: f"{a[0].shape[0]} samples, {a[0].shape[1]} species"))
def shannon(P_):
    p = P_ / P_.sum(1, keepdims=True); return -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1)


@P.task(4, "Return the samples × samples matrix of Bray-Curtis dissimilarities: for two samples, Σ|a − b| / Σ(a + b) over the species, after each row has been divided by its sum. 0 means identical composition, 1 means no species in common.",
        "Broadcast: np.abs(p[:, None, :] − p[None, :, :]).sum(2). After renormalising, the denominator is 2 for every pair.",
        cases(lambda P_: bray_curtis(P_), lambda: [(_compositions(1),), (np.array([[1.0, 0], [0, 1], [1, 1]]),), (_real(),)], label=lambda a: f"{a[0].shape[0]} samples"))
def bray_curtis(P_):
    p = P_ / P_.sum(1, keepdims=True); return np.abs(p[:, None, :] - p[None, :, :]).sum(2) / 2


def _coords_ok(fn):
    r = np.random.default_rng(0); X = r.normal(0, 1, (30, 5)) * [5, 3, 1, 0.5, 0.1]; flat = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)); curved = bray_curtis(_real(80))
    for name, D, k in (("distances between 30 points in 5 dimensions", flat, 5), ("Bray-Curtis between 80 real samples", curved, 3)):
        Y, share = fn(D.copy(), k); Y = np.asarray(Y); want_Y, want_share = pcoa(D, k)
        if Y.shape != (len(D), k): return 0.0, f"For {name}: return coordinates of shape ({len(D)}, {k})."
        if not np.allclose(np.asarray(share), want_share, atol=1e-6): return 0.0, f"For {name}: the shares of variation should be {np.round(want_share, 3)}, you returned {np.round(share, 3)}."
        got = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(2)); ref = np.sqrt(((want_Y[:, None] - want_Y[None]) ** 2).sum(2))
        if not np.allclose(got, ref, atol=1e-6): return 0.0, f"For {name}: the distances between your coordinates differ from those of the reference by up to {np.abs(got - ref).max():.3g}."
    return 1.0, "Coordinates reproduce the distances in both cases (any rotation or sign is accepted)."


@P.task(6, "Principal coordinates. `D` is a symmetric matrix of distances. Return (coordinates, share): the first `k` coordinates of every sample, and the share of the total variation each of those axes carries. "
           "Square the distances, centre the result twice (B = −½·J·D²·J with J = I − 1/n), take the eigenvectors of B with the largest eigenvalues, and scale each by the square root of its eigenvalue. "
           "The share of an axis is its eigenvalue divided by the sum of the positive eigenvalues. Graded by the distances between your coordinates, so signs and rotations do not matter.",
        "np.linalg.eigh returns eigenvalues in increasing order: reverse them. Bray-Curtis is not a Euclidean distance, so some eigenvalues are negative: leave them out of the total.", _coords_ok)
def pcoa(D, k=2):
    n = len(D); J = np.eye(n) - 1 / n; B = -0.5 * J @ (np.asarray(D, float) ** 2) @ J; val, vec = np.linalg.eigh(B); val, vec = val[::-1], vec[:, ::-1]
    return vec[:, :k] * np.sqrt(np.maximum(val[:k], 0)), val[:k] / val[val > 0].sum()


@P.task(3, "Centred log-ratio for compositions with zeros: add `pseudo` to every entry, divide each row by its sum, take logs, and subtract each row's mean log. Return the array.",
        "Three lines. The row means of the result are 0.", cases(lambda *a: clr(*a), lambda: [(_compositions(2), 1e-4), (np.array([[0.5, 0.5, 0.0]]), 0.01), (_real(), 1e-5)], label=lambda a: f"{a[0].shape[0]} samples, pseudo = {a[1]}"))
def clr(P_, pseudo=1e-5):
    L = np.log((P_ + pseudo) / (P_ + pseudo).sum(1, keepdims=True)); return L - L.mean(1, keepdims=True)


def _f_cases():
    r = np.random.default_rng(3); X = r.normal(0, 1, (40, 4)); lab = np.repeat(["a", "b"], 20); X[lab == "b", 0] += 1.5; D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)); t, m = load_hmp2()
    return [(D, lab), (D, r.permutation(lab)), (D, np.repeat(["a", "b", "c", "d"], 10)), (bray_curtis(t.to_numpy()[::20]), m.diagnosis.to_numpy()[::20])]


@P.task(4, "The statistic of PERMANOVA. `D` is a distance matrix and `labels` the group of every sample (g groups, n samples). With SS_total = (1/n)·Σ over all pairs i<j of D², and SS_within = Σ over groups of (1/n_group)·Σ over pairs within the group of D², "
           "return the pseudo-F: ((SS_total − SS_within) / (g − 1)) / (SS_within / (n − g)).",
        "Sum the squared distances of the upper triangle once for the total, and once per group for the within part.",
        cases(lambda *a: pseudo_f(*a), _f_cases, label=lambda a: f"{len(a[0])} samples, {len(set(a[1]))} groups"))
def pseudo_f(D, labels):
    D2 = np.asarray(D, float) ** 2; n = len(D2); groups = np.unique(labels); total = np.triu(D2, 1).sum() / n
    within = sum(np.triu(D2[np.ix_(labels == g, labels == g)], 1).sum() / (labels == g).sum() for g in groups)
    return float(((total - within) / (len(groups) - 1)) / (within / (n - len(groups))))


def _calibration(fn):
    """Samples cluster by person and the label belongs to the person. Under no group difference, a correct test rejects at 0.05 about one time in twenty."""
    r = np.random.default_rng(0); rejected = 0; trials = 60
    for _ in range(trials):
        subject = np.repeat(np.arange(16), 8); centre = r.normal(0, 1, (16, 3))[subject]; X = centre + r.normal(0, 0.5, (len(subject), 3)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2))
        label = np.array(["a", "b"])[(np.arange(16) % 2)[subject]]; p = float(fn(D, label, subject, 199, np.random.default_rng(int(r.integers(1 << 30))))); rejected += p < 0.05
    X = r.normal(0, 0.5, (128, 3)) + r.normal(0, 1, (16, 3))[np.repeat(np.arange(16), 8)]; lab = np.array(["a", "b"])[(np.arange(16) % 2)[np.repeat(np.arange(16), 8)]]; X[lab == "b", 0] += 4.0
    power = float(fn(np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)), lab, np.repeat(np.arange(16), 8), 199, np.random.default_rng(1)))
    return rejected / trials if power < 0.05 else 1.0


@P.task(7, "A permutation test for many samples from few people. Every sample of a person carries that person's label. Return the p-value of the pseudo-F: shuffle the labels **between people** (every sample of a person keeps the same label), "
           "`n_perm` times with the generator `rng`, and return (1 + number of shuffles with F at least as large as observed) / (1 + n_perm). "
           "Graded on 60 simulated studies with no group difference, 16 people with 8 samples each: at most 12% may come out below 0.05 (shuffling single samples gives about 80%), and a real difference must still be found.",
        "Find one label per person (the label of their first sample), permute that short array, and expand it back to the samples by the person index (np.unique with return_inverse).",
        threshold(_calibration, 0.12, 0.25, text="{:.0%} of null studies rejected at 0.05", better="lower"))
def permanova(D, labels, subjects, n_perm=999, rng=None):
    rng = rng or np.random.default_rng(0); people, first, index = np.unique(subjects, return_index=True, return_inverse=True); per_person = np.asarray(labels)[first]
    observed = pseudo_f(D, np.asarray(labels)); hits = sum(pseudo_f(D, rng.permutation(per_person)[index]) >= observed for _ in range(n_perm))
    return (1 + hits) / (1 + n_perm)
