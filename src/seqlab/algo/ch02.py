"""Chapter 2: which DNA patterns play the role of molecular clocks? Finding motifs."""
import math
from itertools import product

import numpy as np

from .ch01 import hamming, neighbors
from .core import any_order, dna, num, problem, rows, words


def _planted(r, k, t, length, rate=0.15):
    motif = dna(r, k); out = []
    for _ in range(t):
        s = list(dna(r, length)); i = r.randrange(length - k + 1)
        s[i:i + k] = [c if r.random() > rate else r.choice("ACGT") for c in motif]; out.append("".join(s))
    return out


def _kt(r, n): k = r.randint(4, 6); t = 4 + n; return f"{k} {t}\n" + "\n".join(_planted(r, k, t, 20 + 5 * n))


@problem("BA2A", "ii *s", words, lambda r, n: "3 1\n" + "\n".join(_planted(r, 3, 3, 8 + 2 * n)),
         "Return every `k`-long word that occurs in all strings with at most `d` mismatches.",
         "A motif must be a neighbour of some word in the first string. Test only those.", "O(L · neighbourhood · t · L · k)", any_order)
def motif_enumeration(k, d, strings):
    first = strings[0]
    candidates = set().union(*(neighbors(first[i:i + k], d) for i in range(len(first) - k + 1)))
    return sorted(w for w in candidates if all(distance_one(w, s) <= d for s in strings))


def distance_one(pattern, string):
    """Smallest Hamming distance between the pattern and any window of the string."""
    k = len(pattern); return min(hamming(pattern, string[i:i + k]) for i in range(len(string) - k + 1))


@problem("BA2B", "i *s", str, lambda r, n: "4\n" + "\n".join(_planted(r, 4, 4, 12 + 4 * n)),
         "Return a `k`-long word with the smallest total distance to the strings.",
         "Try all 4^k words. The total is the sum of the best match in each string.", "O(4^k · t · L · k)",
         valid=lambda a, x, ref: len(x) == a[0] and total_distance(x, a[1]) == total_distance(ref, a[1]))
def median_string(k, strings):
    return min(("".join(w) for w in product("ACGT", repeat=k)), key=lambda w: total_distance(w, strings))


def _profile(r, n):
    k = r.randint(3, 6); cols = []
    for _ in range(k): w = [r.randint(1, 9) for _ in range(4)]; cols.append([x / sum(w) for x in w])
    return f"{dna(r, 25 * n)}\n{k}\n" + "\n".join(" ".join(f"{c[b]:.3f}" for c in cols) for b in range(4))


def word_probability(word, profile):
    return math.prod(profile["ACGT".index(c)][j] for j, c in enumerate(word))


@problem("BA2C", "s i *F", str, _profile, "Return the `k`-long word in `text` that the profile makes most likely. `profile` has rows A, C, G, T.",
         "Multiply one number per column. Keep the first of equally good words.", "O(L k)",
         valid=lambda a, x, ref: x in a[0] and len(x) == a[1] and math.isclose(word_probability(x, a[2]), word_probability(ref, a[2]), rel_tol=1e-9))
def most_probable(text, k, profile):
    return max((text[i:i + k] for i in range(len(text) - k + 1)), key=lambda w: word_probability(w, profile))


def make_profile(motifs, pseudo):
    total = len(motifs) + 4 * pseudo
    return [[(sum(m[j] == b for m in motifs) + pseudo) / total for j in range(len(motifs[0]))] for b in "ACGT"]


def motif_score(motifs):
    """Letters that disagree with the most common letter of their column."""
    return sum(len(c) - max(map(c.count, "ACGT")) for c in map("".join, zip(*motifs)))


def _greedy(k, strings, pseudo):
    best = [s[:k] for s in strings]
    for i in range(len(strings[0]) - k + 1):
        motifs = [strings[0][i:i + k]]
        for s in strings[1:]: motifs.append(most_probable(s, k, make_profile(motifs, pseudo)))
        if motif_score(motifs) < motif_score(best): best = motifs
    return best


@problem("BA2D", "ii *s", rows, _kt, "Greedy search without pseudocounts: start from each word of the first string, then add the most probable word of each next string. Return the best set.",
         "Rebuild the profile after each string. Replace the best set only if the new score is strictly smaller, and break ties by first position.", "O(L² t k)")
def greedy_motif_search(k, t, strings):
    return _greedy(k, strings, 0)


@problem("BA2E", "ii *s", rows, _kt, "As BA2D, but add a pseudocount of 1 to every cell of the profile.",
         "One zero makes a whole product zero. Pseudocounts remove that, and only the profile changes.", "O(L² t k)")
def greedy_with_pseudocounts(k, t, strings):
    return _greedy(k, strings, 1)


def _good(args, x, ref):
    k, strings = args[0], args[-1]
    return len(x) == len(strings) and all(len(m) == k and m in s for m, s in zip(x, strings)) and motif_score(x) <= motif_score(ref) + max(1, 0.05 * motif_score(ref))


def _windows(strings, k):
    codes = [np.array(["ACGT".index(c) for c in s]) for s in strings]
    return [np.lib.stride_tricks.sliding_window_view(c, k) for c in codes]


def _logprofile(picked):
    counts = (picked[None] == np.arange(4)[:, None, None]).sum(1) + 1                 # letters x columns, with pseudocounts
    return np.log(counts / counts.sum(0))


def _array_score(picked): return picked.size - (picked[None] == np.arange(4)[:, None, None]).sum(1).max(0).sum()
def _spell(picked): return ["".join("ACGT"[c] for c in row) for row in picked]


@problem("BA2F", "ii *s", rows, _kt, "Randomized search: random words, then profile and best words in turn until the score stops improving. Repeat 1,000 times and return the best set.",
         "A single run often ends in a poor local optimum. The restarts do the work. Any set with a score as good as the reference is accepted.", "O(runs · steps · t L k)", valid=_good)
def randomized_motif_search(k, t, strings, runs=1000, seed=0):
    rng = np.random.default_rng(seed); win = _windows(strings, k); col = np.arange(k); best, best_score = None, np.inf
    for _ in range(runs):
        now = np.array([w[rng.integers(len(w))] for w in win]); score = _array_score(now)
        while True:
            P = _logprofile(now); new = np.array([w[P[w, col].sum(1).argmax()] for w in win]); s = _array_score(new)
            if s >= score: break
            now, score = new, s
        if score < best_score: best, best_score = now, score
    return _spell(best)


@problem("BA2G", "iii *s", rows, lambda r, n: (lambda k, t: f"{k} {t} 100\n" + "\n".join(_planted(r, k, t, 20 + 5 * n)))(r.randint(4, 6), 4 + n),
         "Gibbs sampling: in each of `N` steps, drop one random string and draw its new word with probability proportional to the profile of the others. Use 20 random starts.",
         "Draw, do not take the best: the randomness lets the search leave a local optimum. Remember the best set seen on the way.", "O(starts · N · (t + L) k)", valid=_good)
def gibbs_sampler(k, t, N, strings, starts=20, seed=0):
    rng = np.random.default_rng(seed); win = _windows(strings, k); col = np.arange(k); best, best_score = None, np.inf
    for _ in range(starts):
        now = np.array([w[rng.integers(len(w))] for w in win])
        for _ in range(N):
            i = rng.integers(t); P = _logprofile(np.delete(now, i, axis=0)); p = np.exp(P[win[i], col].sum(1))
            now[i] = win[i][rng.choice(len(p), p=p / p.sum())]
            if (s := _array_score(now)) < best_score: best, best_score = now.copy(), s
    return _spell(best)


@problem("BA2H", "s W", num, lambda r, n: dna(r, 3) + "\n" + " ".join(dna(r, 10 * n) for _ in range(4)),
         "Sum, over the strings, the smallest Hamming distance between `pattern` and any window.",
         "This is the function that BA2B minimises.", "O(t L k)")
def total_distance(pattern, strings):
    return sum(distance_one(pattern, s) for s in strings)
