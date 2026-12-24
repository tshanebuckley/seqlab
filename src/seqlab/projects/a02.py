"""A02: find a hidden motif."""
import numpy as np

from .core import cases, project, threshold

P = project("A02", "Find a motif nobody told you about",
            "Twenty sequences each hide one copy of the same 15-letter motif, every copy with a few mutations. Build the profile tools, then write a search that finds the copies.", "A02_motif_search")


def planted(seed, t=20, n=300, k=15, mutations=3):
    """Sequences with one mutated copy of a motif each, and where it was put."""
    r = np.random.default_rng(seed); motif = r.choice(list("ACGT"), k); seqs, where = [], []
    for _ in range(t):
        s = r.choice(list("ACGT"), n); m = motif.copy(); hit = r.choice(k, mutations, replace=False); m[hit] = r.choice(list("ACGT"), mutations)
        at = int(r.integers(0, n - k + 1)); s[at:at + k] = m; seqs.append("".join(s)); where.append(at)
    return seqs, where


def _profile_cases():
    r = np.random.default_rng(0); return [(["ACGT", "ACGA", "TCGA"], 1), (["AAAA"], 0), (["".join(r.choice(list("ACGT"), 12)) for _ in range(9)], 1), (["".join(r.choice(list("ACGT"), 8)) for _ in range(5)], 0.5)]


@P.task(3, "`motifs` is a list of words of equal length k. Return a 4 × k array: row 0 for A, 1 for C, 2 for G, 3 for T; entry = (count of that letter in that column + pseudocount) divided so that every column sums to 1.",
        "Count per column, add the pseudocount to all four rows, divide by the column total.", cases(lambda *a: profile_matrix(*a), _profile_cases))
def profile_matrix(motifs, pseudocount=1):
    letters = np.array([list(m) for m in motifs]); counts = np.array([(letters == c).sum(0) for c in "ACGT"]) + pseudocount
    return counts / counts.sum(0)


def _probable_cases():
    r = np.random.default_rng(1); out = []
    for k, n in ((3, 20), (6, 200), (12, 1000)):
        p = r.dirichlet(np.ones(4), k).T; out.append(("".join(r.choice(list("ACGT"), n)), p))
    return out


@P.task(3, "Return the k-letter word of `text` that is most probable under the 4 × k `profile` (the product of the entries of its letters, column by column). If several tie, return the first.",
        "Slide a window; multiply, or add logarithms.", cases(lambda *a: most_probable(*a), _probable_cases, same=lambda a, b: a == b, label=lambda a: f"{len(a[0])} letters, k = {a[1].shape[1]}"))
def most_probable(text, profile):
    k = profile.shape[1]; code = np.array(["ACGT".index(c) for c in text]); windows = np.lib.stride_tricks.sliding_window_view(code, k)
    return text[int(np.argmax(profile[windows, np.arange(k)].prod(1))):][:k]


def _recovered(fn):
    found = total = 0
    for seed in (11, 12):
        seqs, where = planted(seed); got = list(fn(list(seqs), 15))
        if len(got) != len(seqs) or any(not isinstance(g, str) or len(g) != 15 or g not in s for g, s in zip(got, seqs)): raise ValueError("Return one 15-letter word from each sequence, in order.")
        found += sum(abs(s.find(g) - w) <= 3 for g, s, w in zip(got, seqs, where)); total += len(seqs)
    return found / total


@P.task(6, "`dna` is a list of sequences. Return a list with one k-letter word from each, chosen so that the words are as alike as you can make them. "
           "Graded on two sets of 20 sequences of 300 letters with a planted 15-letter motif (3 mutations per copy): the share of sequences in which your word lies within 3 letters of the planted copy.",
        "Randomised motif search or a Gibbs sampler, restarted many times; keep the set with the lowest score (letters that differ from the column majority). Greedy search without restarts will not get there. Fix the random seed.",
        threshold(_recovered, 0.8, 0.5, text="{:.0%} of planted copies found"))
def motif_search(dna, k):
    rng = np.random.default_rng(0); code = np.array([["ACGT".index(c) for c in s] for s in dna]); windows = np.lib.stride_tricks.sliding_window_view(code, k, axis=1)
    t, m = windows.shape[:2]; columns = np.arange(k); best, best_score = None, np.inf
    for _ in range(400):
        at = rng.integers(0, m, t)
        while True:
            chosen = windows[np.arange(t), at]; counts = np.array([(chosen == c).sum(0) for c in range(4)]); score = (t - counts.max(0)).sum()
            profile = (counts + 1) / (t + 4); new = np.log(profile)[windows, columns].sum(2).argmax(1)
            if (new == at).all(): break
            at = new
        if score < best_score: best, best_score = at.copy(), score
    return [s[a:a + k] for s, a in zip(dna, best)]
