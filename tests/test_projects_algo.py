"""The algorithm-track projects: references against the textbook track's own solutions and against brute force, and slow-but-correct answers still pass."""
import itertools
import random

import numpy as np

from seqlab.algo import ch01, ch04, ch05, ch06, ch09, ch11
from seqlab.projects import PROJECTS, a01, a03, a04, a05, a06, a07, a09, a10, a11


def test_there_is_a_project_for_every_algorithm_chapter():
    assert [p for p in PROJECTS if p.startswith("A")] == [f"A{i:02d}" for i in range(1, 12)]
    assert all(PROJECTS[f"A{i:02d}"].notebook.startswith(f"A{i:02d}_") for i in range(1, 12))


def test_a01_against_the_textbook_track():
    t = a01._random(400, 5)
    assert a01.skew_minima(t) == list(ch01.minimum_skew(t)) or a01.skew_minima(t) == [i for i in ch01.minimum_skew(t) if i > 0]
    assert set(a01.frequent_words_both_strands(t[:120], 5, 1)) == set(ch01.frequent_words_both_strands(t[:120], 5, 1))
    assert set(a01.clumps(t, 3, 40, 3)) == set(ch01.clumps(t, 3, 40, 3))


def test_a03_contigs_spell_the_genome_and_nothing_else():
    g = a01.genome()[100_000:130_000]
    for k in (15, 31):
        found = a03.contigs(a03.kmers_of(g, k)); assert all(c in g for c in found)
        covered = np.zeros(len(g), bool)
        for c in found:
            i = g.find(c)
            while i >= 0: covered[i:i + len(c)] = True; i = g.find(c, i + 1)        # a repeat is one contig used several times
        assert covered.all()
    words = [g[i:i + 16] for i in range(3000)]; path = a03.eulerian_path(a03.de_bruijn(words))
    assert len(path) == len(words) + 1


def test_a04_and_a05_against_the_textbook_track():
    r = random.Random(3)
    for _ in range(20):
        p = [r.choice(a04.MASSES) for _ in range(r.randint(1, 9))]; assert a04.cyclic_spectrum(p) == sorted(ch04.cyclic_spectrum(p))
    for seed in range(6):
        a, b = a05._mutated(40, seed); assert a05.global_score(a, b, 0, -1, -1) == -ch05.edit_distance(a, b)


def test_a05_scores_against_exhaustive_recursion():
    from functools import lru_cache

    def affine(a, b, match, mismatch, go, ge):
        @lru_cache(None)
        def best(i, j, state):                                              # state: 0 after a match column, 1 after a gap in b, 2 after a gap in a
            if i == len(a) and j == len(b): return 0
            out = []
            if i < len(a) and j < len(b): out.append((match if a[i] == b[j] else mismatch) + best(i + 1, j + 1, 0))
            if i < len(a): out.append((ge if state == 1 else go) + best(i + 1, j, 1))
            if j < len(b): out.append((ge if state == 2 else go) + best(i, j + 1, 2))
            return max(out)
        return best(0, 0, 0)
    for seed in range(8):
        a, b = a05._mutated(14, seed, 0.3)
        assert a05.affine_score(a, b, 1, -1, -3, -1) == affine(a, b, 1, -1, -3, -1)
        assert a05.affine_score(a, b, 1, -1, -2, -2) == a05.global_score(a, b, 1, -1, -2)             # open = extend is a linear gap
        local = a05.local_alignment(a, b, 2, -3, -4)[0]
        brute = max([0] + [a05.global_score(a[i:j], b[k:l], 2, -3, -4) for i in range(len(a)) for j in range(i + 1, len(a) + 1, 3) for k in range(len(b)) for l in range(k + 1, len(b) + 1, 3)])
        assert local >= brute


def test_a06_a07_a09_against_the_textbook_track_and_brute_force():
    for s in range(15):
        p, q = a06._genome(15, 2, s), a06._genome(15, 3, s + 100); assert a06.two_break_distance(p, q) == ch06.two_break_distance(p, q)
    edges, D = a07.random_tree(7, 1); assert np.allclose(a07.leaf_distances(a07.neighbor_joining(D), 7), D)
    tree, seqs = a07._evolve(5, 6, 3)

    def brute(tree, seqs, site):                                             # every labelling of the inner nodes
        inner = []
        def walk(n):
            if isinstance(n, str): return
            inner.append(n); walk(n[0]); walk(n[1])
        walk(tree); best = 99
        for labels in itertools.product("ACGT", repeat=len(inner)):
            lab = dict(zip(map(id, inner), labels)); get = lambda n: seqs[n][site] if isinstance(n, str) else lab[id(n)]
            best = min(best, sum((get(n) != get(n[0])) + (get(n) != get(n[1])) for n in inner))
        return best
    assert a07.parsimony_score(tree, seqs) == sum(brute(tree, seqs, s) for s in range(6))
    t = a09._random(400, 5); assert a09.suffix_array(t) == sorted(range(len(t)), key=lambda i: t[i:]) and a09.bwt_of(t) == ch09.bwt(t) and a09.inverse_bwt(a09.bwt_of(t)) == t


def test_a10_against_a_sum_over_every_path():
    o, s, T, E = a10.simulate(7, 3); total, best, post = 0.0, -np.inf, np.zeros((7, 3))
    for z in itertools.product(range(3), repeat=7):
        lp = a10.path_log_probability(z, o, s, T, E); total += np.exp(lp); best = max(best, lp)
        for i, k in enumerate(z): post[i, k] += np.exp(lp)
    assert np.isclose(a10.log_likelihood(o, s, T, E), np.log(total)) and np.allclose(a10.posterior(o, s, T, E), post / total)
    assert np.isclose(a10.path_log_probability(a10.viterbi(o, s, T, E), o, s, T, E), best)


def test_a11_against_the_textbook_track():
    r = random.Random(1)
    for _ in range(4):
        v = [r.randint(-6, 8) for _ in range(r.randint(130, 200))]; th = r.randint(1, 6)
        assert np.isclose(a11.chance_of_score(v, th, 40), ch11.spectral_dictionary_probability(v, th, 40), rtol=1e-9)
    assert a11.peptide_vector("PEPTIDE") == ch11.peptide_vector("PEPTIDE")


def test_plain_python_answers_are_fast_enough_and_accepted(tmp_path, monkeypatch):
    """What a learner writes first: loops and slices, no numpy. It must pass within the time limit."""
    from seqlab.projects import core
    monkeypatch.setenv("SEQLAB_SOLUTIONS", str(tmp_path))
    (tmp_path / "A01.py").write_text('''
def skew_minima(text):
    s, best, out = 0, 10**9, []
    for i, c in enumerate(text, 1):
        s += (c == "G") - (c == "C")
        if s < best: best, out = s, [i]
        elif s == best: out.append(i)
    return out
def clumps(text, k, L, t):
    out = set()
    from collections import Counter
    c = Counter(text[i:i + k] for i in range(L - k + 1)); out.update(w for w, v in c.items() if v >= t)
    for i in range(1, len(text) - L + 1):
        c[text[i - 1:i - 1 + k]] -= 1; w = text[i + L - k:i + L]; c[w] += 1
        if c[w] >= t: out.add(w)
    return out
''')
    (tmp_path / "A05.py").write_text('''
def global_score(a, b, match, mismatch, gap):
    row = [gap * j for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        new = [gap * i]
        for j in range(1, len(b) + 1): new.append(max(row[j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), row[j] + gap, new[j - 1] + gap))
        row = new
    return row[-1]
''')
    (tmp_path / "A09.py").write_text('''
def suffix_array(text): return sorted(range(len(text)), key=lambda i: text[i:])
def inverse_bwt(transform):
    first = sorted((c, i) for i, c in enumerate(transform)); row = first[0][1]; out = []
    for _ in transform: c, row = first[row]; out.append(c)
    return "".join(out)
def count_matches(transform, patterns):
    text = inverse_bwt(transform); return [sum(text.startswith(p, i) for i in range(len(text))) for p in patterns]
''')
    (tmp_path / "A10.py").write_text('''
import math
def log_likelihood(obs, start, trans, emit):
    k = len(start); f = [start[s] * emit[s][obs[0]] for s in range(k)]; total = 0.0
    for t in range(1, len(obs)):
        z = sum(f); total += math.log(z); f = [x / z for x in f]
        f = [sum(f[j] * trans[j][s] for j in range(k)) * emit[s][obs[t]] for s in range(k)]
    return total + math.log(sum(f))
''')
    for pid, names in (("A01", ("skew_minima", "clumps")), ("A05", ("global_score",)), ("A09", ("suffix_array", "inverse_bwt", "count_matches")), ("A10", ("log_likelihood",))):
        result = core.grade(pid); rows = {t["task"]: t for t in result["tasks"]}
        for n in names: assert rows[n]["earned"] == rows[n]["points"], (pid, n, rows[n]["message"])
