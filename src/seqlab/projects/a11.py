"""A11: match a mass spectrum to a protein."""
import numpy as np

from .core import cases, project

P = project("A11", "Match a spectrum to a protein, and ask how lucky that was",
            "Turn a peptide into the vector a spectrum is scored against, find the piece of a real protein (bovine serum albumin) that best explains a noisy spectrum, "
            "and compute the probability that a random peptide would score as well.", "A11_mass_spectra")

MASS = dict(G=57, A=71, S=87, P=97, V=99, T=101, C=103, I=113, L=113, N=114, D=115, K=128, Q=128, E=129, M=131, H=137, F=147, R=156, Y=163, W=186)


def albumin():
    from .p36 import bsa
    return "".join(c for c in bsa() if c in MASS)


def spectral_vector(peptide, seed, noise=3.0):
    """A simulated spectral vector for a peptide: high values at most of its prefix masses, noise elsewhere."""
    r = np.random.default_rng(seed); v = np.round(r.normal(-1, noise, sum(MASS[a] for a in peptide))).astype(int)
    for at in np.flatnonzero(peptide_vector(peptide)):
        if r.random() < 0.8: v[at] = int(r.integers(8, 20))
    return v.tolist()


@P.task(3, "Return the peptide vector of `peptide`: a list of 0s and 1s whose length is the peptide's integer mass, with a 1 at position m − 1 for the mass m of every prefix (the whole peptide included). Masses are in `MASS`.",
        "Running total of the masses; set that position (minus one) to 1.", cases(lambda *a: peptide_vector(*a), [("XZZXX".replace("X", "G").replace("Z", "A"),), ("G",), ("PEPTIDE",), ("WWWWKQIL",)], same=lambda a, b: list(a) == list(b)))
def peptide_vector(peptide):
    v = [0] * sum(MASS[a] for a in peptide); total = 0
    for a in peptide: total += MASS[a]; v[total - 1] = 1
    return v


def _best_inputs():
    p = albumin(); out = [(spectral_vector("GAS", 1), "SAGASGAA")]                                                                             # a hand-sized case
    for seed, (i, n) in enumerate(((40, 7), (200, 12), (411, 9), (520, 15))): out.append((spectral_vector(p[i:i + n], seed), p))
    out.append((spectral_vector("WWWWWW", 9), p)); return out


def _best_ok(fn):
    for n, (vector, protein) in enumerate(_best_inputs(), 1):
        want = best_peptide(vector, protein); got = fn(list(vector), protein)
        if want[0] is None:
            if got[0] is not None: return 0.0, f"Case {n}: no piece of the protein has mass {len(vector)}; return (None, None)."
            continue
        peptide, score = got
        if not isinstance(peptide, str) or peptide not in protein or sum(MASS[a] for a in peptide) != len(vector): return 0.0, f"Case {n}: return a piece of the protein whose mass equals the length of the vector ({len(vector)}); got {peptide!r}."
        real = int(np.dot(peptide_vector(peptide), vector))
        if score != real or real != want[1]: return 0.0, f"Case {n}: the best score is {want[1]} ({want[0]}); you returned {peptide} with a stated score of {score} (it scores {real})."
    return 1.0, "All 6 cases: the best piece of albumin, or none when no piece has the right mass."


@P.task(6, "`vector` is a spectral vector (a list of integers; its length is the peptide's mass) and `protein` a sequence. The score of a peptide of the right mass is the sum of the vector's entries at its prefix masses. "
           "Return (peptide, score) for the best-scoring piece of the protein whose mass equals len(vector), or (None, None) if there is none. Ties: any best piece.",
        "Two pointers over the prefix masses of the protein find every piece of the right mass in one pass; score each with its own prefix masses.", _best_ok)
def best_peptide(vector, protein):
    target = len(vector); prefix = np.r_[0, np.cumsum([MASS[a] for a in protein])]; best = (None, None); j = 0
    for i in range(len(protein)):
        while j < len(protein) and prefix[j] - prefix[i] < target: j += 1
        if prefix[j] - prefix[i] == target and j > i:
            score = int(sum(vector[m - prefix[i] - 1] for m in prefix[i + 1:j + 1]))
            if best[1] is None or score > best[1]: best = (protein[i:j], score)
    return best


def _chance_cases():
    p = albumin(); r = np.random.default_rng(5); out = [(r.integers(-6, 9, 171).tolist(), 3, 40)]
    for seed, (i, n) in enumerate(((40, 5), (200, 7), (411, 6))):
        v = spectral_vector(p[i:i + n], seed + 20, 1.5); s = int(np.dot(peptide_vector(p[i:i + n]), v)); out += [(v, s, s + 30), (v, max(s // 2, 1), s + 30)]
    return out


@P.task(6, "Return the probability that a random peptide (each of the 20 amino acids equally likely at every position) has mass len(vector) and scores at least `threshold` against `vector`. "
           "Use the table size(i, t): the probability of reaching mass i with score t. size(0, 0) = 1; size(i, t) = (1/20) · the sum over the 20 amino acids a of size(i − mass(a), t − vector[i − 1]); "
           "it is 0 for i < 0 or t outside 0 … `max_score`. The answer is the sum of size(len(vector), t) for t from `threshold` to `max_score`.",
        "One row of the table per mass, one column per score. Note that I and L, and K and Q, have the same mass but are different amino acids: each counts.",
        cases(lambda *a: chance_of_score(*a), _chance_cases, same=lambda a, b: bool(np.isclose(a, b, rtol=1e-6, atol=0)), label=lambda a: f"mass {len(a[0])}, threshold {a[1]}"))
def chance_of_score(vector, threshold, max_score):
    masses = list(MASS.values()); size = np.zeros((len(vector) + 1, max_score + 1)); size[0, 0] = 1
    for i in range(1, len(vector) + 1):
        reach = np.sum([size[i - m] for m in masses if m <= i] or [np.zeros(max_score + 1)], axis=0) / 20; s = vector[i - 1]      # by score before this position
        if 0 <= s <= max_score: size[i, s:] = reach[:max_score + 1 - s]
        elif -max_score <= s < 0: size[i, :max_score + 1 + s] = reach[-s:]
    return float(size[-1, threshold:].sum())
